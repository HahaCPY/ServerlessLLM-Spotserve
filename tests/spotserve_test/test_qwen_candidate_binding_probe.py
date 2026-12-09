"""CPU synthetic fixtures; no Ray, CUDA, NIXL, native engine or real Qwen."""

import ast
from pathlib import Path
import unittest
import weakref
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_expert_packing import ExpertPackingContract, PackedCPUExpertCandidate
import sllm.spot.qwen_candidate_binding_probe as binding
from sllm.vllm_model_context import tensor_digest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class CandidateBindingProbeTests(unittest.TestCase):
    def setUp(self):
        for owner, name in ((torch.cuda, "_lazy_init"), (torch.distributed, "init_process_group")):
            guard = patch.object(owner, name, side_effect=AssertionError("GPU/distributed forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def fixture(self, selected=(30, 0), owned=(0, 30), h=4, m=3):
        contract = ExpertPackingContract("a" * 64, 0, 60, selected, h, m)
        inputs = {}
        for i, name in enumerate(contract.names):
            shape = (h, m) if name.endswith("down_proj.weight") else (m, h)
            inputs[name] = ((torch.arange(h*m).reshape(shape) % 7) / 32 + i / 16).to(torch.bfloat16)
        expected = {name: tensor_digest(t) for name, t in inputs.items()}
        candidate = PackedCPUExpertCandidate(contract, inputs, expected, contract.candidate_bytes)
        module = torch.nn.Module().eval()
        module.CPU_test_fixture_only = True
        module.CPU_checkpoint_revision = contract.metadata_signature
        module.CPU_layer = contract.layer
        module.CPU_layout = contract.layout
        module.global_num_experts = 60
        module.local_num_experts = len(owned)
        module.enable_eplb = False
        module.kernel_metadata = object()
        module.w13_weight = torch.nn.Parameter(torch.full((len(owned), 2*m, h), .02,
            dtype=torch.bfloat16), requires_grad=False)
        module.w2_weight = torch.nn.Parameter(torch.full((len(owned), h, m), .03,
            dtype=torch.bfloat16), requires_grad=False)
        mapping = torch.full((60,), -1, dtype=torch.int32)
        for slot, expert in enumerate(owned):
            mapping[expert] = slot
        module.register_buffer("expert_map", mapping)
        for p in module.parameters():
            p.weight_loader = object()
        hidden = torch.arange(h, dtype=torch.float32).reshape(1, h) / (h * 4)
        return module, candidate, hidden

    def snapshot(self, module):
        return binding._snapshot(tuple(getattr(module, n) for n in binding.NAMES)), binding._metadata(module)

    def test_explicit_slot_reorder_formula_and_exact_rollback_preserve_Parameter_attributes(self):
        module, candidate, hidden = self.fixture()
        before = self.snapshot(module)
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        record = probe.run(hidden)
        self.assertEqual(record["status"], "passed_CPU_binding_rollback_only")
        self.assertTrue(record["CPU_reference_forward_verified"])
        self.assertTrue(record["exact_original_binding_restored"])
        self.assertFalse(record["cleanup_unconfirmed"])
        self.assertEqual(record["selected_experts"], [30, 0])
        self.assertEqual(self.snapshot(module), before)
        self.assertEqual(candidate.verify()["status"], "verified_CPU_only")

    def test_no_GPU_or_serving_success_flags_or_commit_API(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        report = probe.run(hidden)
        for name in ("active_model_rebound", "runtime_rebinding_verified", "gpu_transition_verified",
                     "native_NIXL_verified", "native_inference_verified",
                     "live_runtime_quiescence_verified", "formal_ready"):
            self.assertIs(report[name], False)
        for name in ("install", "commit", "activate", "publish", "release_sources"):
            self.assertFalse(hasattr(probe, name))

    def test_real_r3_expert0_cannot_replace_rank1_expert30(self):
        module, candidate, _ = self.fixture(selected=(0,), owned=(30,))
        before = self.snapshot(module)
        with self.assertRaisesRegex(ModelContextError, "selected_ownership"):
            binding.CPUCandidateBindingProbe(module, candidate)
        self.assertEqual(self.snapshot(module), before)

    def test_partial_coverage_cannot_drop_other_owned_experts(self):
        module, candidate, _ = self.fixture(selected=(0,), owned=(0, 30))
        before = self.snapshot(module)
        with self.assertRaisesRegex(ModelContextError, "complete_unchanged_expert_ownership"):
            binding.CPUCandidateBindingProbe(module, candidate)
        self.assertEqual(self.snapshot(module), before)

    def test_target_revision_layer_and_layout_cannot_be_guessed_from_tensor_shapes(self):
        for name, value in (("CPU_checkpoint_revision", "b" * 64),
                            ("CPU_layer", 1), ("CPU_layer", False),
                            ("CPU_layout", "unknown_GPU_layout"), ("CPU_layout", None)):
            module, candidate, _ = self.fixture()
            setattr(module, name, value)
            with self.subTest(name=name, value=value), patch.object(binding, "_set_data",
                    side_effect=AssertionError("no write")):
                with self.assertRaisesRegex(ModelContextError, "revision_layer_and_layout"):
                    binding.CPUCandidateBindingProbe(module, candidate)

    def test_unmarked_training_subclass_children_and_hooks_rejected(self):
        for kind in ("marker", "training", "subclass", "children", "hooks", "metadata"):
            module, candidate, _ = self.fixture()
            if kind == "marker":
                module.CPU_test_fixture_only = 1
            elif kind == "training":
                module.train()
            elif kind == "subclass":
                module.__class__ = type("PretendLiveModule", (torch.nn.Module,), {})
            elif kind == "children":
                module.child = torch.nn.Identity()
            elif kind == "hooks":
                module.register_forward_pre_hook(lambda *a: None)
            else:
                del module.kernel_metadata
            with self.subTest(kind=kind), self.assertRaisesRegex(ModelContextError, "bare_eval"):
                binding.CPUCandidateBindingProbe(module, candidate)

    def test_meta_float_autograd_noncontiguous_and_nonParameter_targets_rejected(self):
        for kind in ("meta", "float", "grad", "stride", "nonParameter"):
            module, candidate, _ = self.fixture()
            if kind == "meta":
                module.w13_weight = torch.nn.Parameter(torch.empty((2, 6, 4), device="meta",
                    dtype=torch.bfloat16), requires_grad=False)
            elif kind == "float":
                module.w13_weight.data = module.w13_weight.float()
            elif kind == "grad":
                module.w13_weight.requires_grad_(True)
            elif kind == "stride":
                module.w13_weight.data = module.w13_weight.transpose(1, 2)
            else:
                # Bare Tensor inside the registry is a deliberately broken fixture.
                module._parameters["w13_weight"] = module.w13_weight.detach()
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                binding.CPUCandidateBindingProbe(module, candidate)

    def test_candidate_rejected_when_invalid_or_aliasing_original_storage(self):
        module, candidate, _ = self.fixture()
        candidate.discard()
        with self.assertRaisesRegex(ModelContextError, "owned_live"):
            binding.CPUCandidateBindingProbe(module, candidate)
        module, candidate, _ = self.fixture()
        module.w13_weight.data = candidate.w13_weight
        with self.assertRaisesRegex(ModelContextError, "alias_original"):
            binding.CPUCandidateBindingProbe(module, candidate)

    def test_source_storage_and_candidate_are_retained_not_forcibly_freed(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        owners = [weakref.ref(x) for x in probe._owners]
        views = [weakref.ref(x) for x in probe._old_data]
        probe.run(hidden)
        self.assertTrue(all(x() is not None for x in owners + views))
        self.assertIsNotNone(candidate.w13_weight)
        self.assertTrue(probe.report["old_CPU_storage_owners_retained"])

    def test_partial_install_failures_after_each_write_restore_exact_original(self):
        for step in (1, 2, 3):
            module, candidate, hidden = self.fixture()
            before = self.snapshot(module)
            probe = binding.CPUCandidateBindingProbe(module, candidate)
            original_set = binding._set_data
            original_map = module.register_buffer
            calls = []
            def set_data(*args):
                original_set(*args)
                calls.append(1)
                if len(calls) == step:
                    raise RuntimeError("injected_partial_install")
            def map_data(*args, **kw):
                result = original_map(*args, **kw)
                calls.append(1)
                if len(calls) == step:
                    raise RuntimeError("injected_partial_install")
                return result
            with self.subTest(step=step), patch.object(binding, "_set_data", set_data), \
                    patch.object(module, "register_buffer", map_data):
                with self.assertRaisesRegex(RuntimeError, "injected_partial_install"):
                    probe.run(hidden)
            self.assertEqual(self.snapshot(module), before)
            self.assertEqual(probe.status, "aborted_CPU_probe_rolled_back")
            self.assertFalse(probe.report["cleanup_unconfirmed"])

    def test_bad_bound_formula_rolls_back_without_accepting_API_success(self):
        module, candidate, hidden = self.fixture()
        before = self.snapshot(module)
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        original = binding._formula
        def wrong_if_bound(w13, *args):
            value = original(w13, *args)
            return value + 1 if w13.data_ptr() == candidate.w13_weight.data_ptr() else value
        with patch.object(binding, "_formula", wrong_if_bound):
            with self.assertRaisesRegex(ModelContextError, "formula_mismatch"):
                probe.run(hidden)
        self.assertEqual(self.snapshot(module), before)
        self.assertFalse(probe.report["CPU_reference_forward_verified"])

    def test_candidate_corruption_while_bound_rolls_back_and_retains_old_weights(self):
        module, candidate, hidden = self.fixture()
        before = self.snapshot(module)
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        install = probe._install
        def corrupt():
            install()
            candidate.w2_weight.zero_()
        with patch.object(probe, "_install", corrupt):
            with self.assertRaisesRegex(ModelContextError, "packed_projection"):
                probe.run(hidden)
        self.assertEqual(self.snapshot(module), before)
        self.assertFalse(probe.report["cleanup_unconfirmed"])

    def test_KeyboardInterrupt_and_SystemExit_during_binding_always_attempt_rollback(self):
        for error in (KeyboardInterrupt(), SystemExit(2)):
            module, candidate, hidden = self.fixture()
            before = self.snapshot(module)
            probe = binding.CPUCandidateBindingProbe(module, candidate)
            install = probe._install
            def interrupt():
                install()
                raise error
            with self.subTest(error=type(error).__name__), patch.object(probe, "_install", interrupt):
                with self.assertRaises(type(error)):
                    probe.run(hidden)
            self.assertEqual(self.snapshot(module), before)
            self.assertFalse(probe.report["cleanup_unconfirmed"])

    def test_rollback_failure_is_sticky_retains_owners_and_never_claims_success(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        with patch.object(probe, "_rollback", side_effect=RuntimeError("injected_rollback_failure")):
            with self.assertRaisesRegex(ModelContextError, "rollback_unconfirmed"):
                probe.run(hidden)
        self.assertTrue(probe.report["cleanup_unconfirmed"])
        self.assertFalse(probe.report["exact_original_binding_restored"])
        self.assertTrue(all(t is not None for t in probe._owners + probe._old_data))
        with self.assertRaisesRegex(ModelContextError, "single_attempt"):
            probe.run(hidden)

    def test_foreign_Parameter_owner_is_not_silently_overwritten_during_rollback(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        install = probe._install
        foreign = torch.nn.Parameter(module.w13_weight.clone(), requires_grad=False)
        def replace():
            install()
            module.w13_weight = foreign
        with patch.object(probe, "_install", replace):
            with self.assertRaisesRegex(ModelContextError, "rollback_unconfirmed"):
                probe.run(hidden)
        self.assertIs(module.w13_weight, foreign)
        self.assertTrue(probe.report["cleanup_unconfirmed"])

    def test_original_storage_corruption_is_not_hidden_by_pointer_only_rollback(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        install = probe._install
        def corrupt():
            install()
            probe._old_data[0].zero_()
        with patch.object(probe, "_install", corrupt):
            with self.assertRaisesRegex(ModelContextError, "rollback_unconfirmed"):
                probe.run(hidden)
        self.assertTrue(probe.report["cleanup_unconfirmed"])

    def test_source_or_candidate_change_between_prepare_and_run_stops_before_writes(self):
        for kind in ("source", "Parameter", "metadata", "candidate", "candidate_discard"):
            module, candidate, hidden = self.fixture()
            probe = binding.CPUCandidateBindingProbe(module, candidate)
            if kind == "source":
                module.w2_weight.zero_()
            elif kind == "Parameter":
                module.w2_weight = torch.nn.Parameter(module.w2_weight.detach(), requires_grad=False)
            elif kind == "metadata":
                module.kernel_metadata = object()
            elif kind == "candidate":
                candidate.w2_weight.zero_()
            else:
                candidate.discard()
            current = self.snapshot(module)
            with self.subTest(kind=kind), patch.object(binding, "_set_data", side_effect=AssertionError):
                with self.assertRaises(ModelContextError):
                    probe.run(hidden)
            self.assertEqual(self.snapshot(module), current)
            self.assertEqual(probe.status, "preflight_rejected_CPU_probe")

    def test_invalid_hidden_inputs_never_start_binding(self):
        for kind in ("nan", "float64", "shape", "batch", "grad", "meta"):
            module, candidate, hidden = self.fixture()
            probe = binding.CPUCandidateBindingProbe(module, candidate)
            if kind == "nan": hidden.fill_(float("nan"))
            elif kind == "float64": hidden = hidden.double()
            elif kind == "shape": hidden = hidden.flatten()
            elif kind == "batch": hidden = hidden.repeat(9, 1)
            elif kind == "grad": hidden.requires_grad_()
            else: hidden = torch.empty((1, 4), dtype=torch.float32, device="meta")
            with self.subTest(kind=kind), patch.object(binding, "_set_data", side_effect=AssertionError):
                with self.assertRaisesRegex(ModelContextError, "probe_input"):
                    probe.run(hidden)

    def test_success_is_single_use_and_never_auto_retries(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        probe.run(hidden)
        with self.assertRaisesRegex(ModelContextError, "single_attempt"):
            probe.run(hidden)

    def test_nonpersistent_buffer_registration_is_preserved_during_and_after_probe(self):
        module, candidate, hidden = self.fixture()
        module.register_buffer("expert_map", module.expert_map, persistent=False)
        before = self.snapshot(module)
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        original = probe._verify_bound
        def verify():
            self.assertIn("expert_map", module._non_persistent_buffers_set)
            original()
        with patch.object(probe, "_verify_bound", verify):
            probe.run(hidden)
        self.assertEqual(self.snapshot(module), before)
        self.assertIn("expert_map", module._non_persistent_buffers_set)

    def test_nonfinite_original_computation_rejected_before_any_binding(self):
        module, candidate, hidden = self.fixture()
        module.w13_weight.fill_(float("nan"))
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        with patch.object(binding, "_set_data", side_effect=AssertionError("no write")):
            with self.assertRaisesRegex(ModelContextError, "finite_CPU_reference_outputs"):
                probe.run(hidden)
        self.assertEqual(probe.status, "preflight_rejected_CPU_probe")

    def test_foreign_expert_map_is_not_overwritten_on_failed_rollback(self):
        module, candidate, hidden = self.fixture()
        probe = binding.CPUCandidateBindingProbe(module, candidate)
        install = probe._install
        foreign = module.expert_map.clone()
        def replace():
            install()
            module.register_buffer("expert_map", foreign)
        with patch.object(probe, "_install", replace):
            with self.assertRaisesRegex(ModelContextError, "rollback_unconfirmed"):
                probe.run(hidden)
        self.assertIs(module.expert_map, foreign)
        self.assertTrue(probe.report["cleanup_unconfirmed"])

    def test_bound_target_may_share_original_projection_sources_without_releasing_old_storage(self):
        module, _, hidden = self.fixture(selected=(0,), owned=(0,))
        contract = ExpertPackingContract("a" * 64, 0, 60, (0,), 4, 3)
        inputs = dict(zip(contract.names, (
            module.w13_weight[0, :3], module.w13_weight[0, 3:], module.w2_weight[0])))
        candidate = PackedCPUExpertCandidate(contract, inputs,
            {n: tensor_digest(t) for n, t in inputs.items()}, contract.candidate_bytes)
        before = self.snapshot(module)
        report = binding.CPUCandidateBindingProbe(module, candidate).run(hidden)
        self.assertFalse(report["cleanup_unconfirmed"])
        self.assertEqual(self.snapshot(module), before)
        candidate.verify()

    def test_real_selected_tensor_geometry_uses_synthetic_values_only(self):
        module, candidate, hidden = self.fixture(selected=(0,), owned=(0,), h=2048, m=1408)
        report = binding.CPUCandidateBindingProbe(module, candidate).run(hidden)
        self.assertEqual(report["candidate_bytes"], 17301744)
        self.assertTrue(report["CPU_reference_forward_verified"])
        self.assertFalse(report["native_inference_verified"])


class ScopeTests(unittest.TestCase):
    def test_no_live_runtime_import_or_gpu_submission_and_Python311_syntax(self):
        raw = Path(binding.__file__).read_bytes()
        tree = ast.parse(raw, feature_version=(3, 11))
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                self.assertFalse({a.name.split('.')[0] for a in n.names} & {'ray', 'vllm', 'nixl'})
            elif isinstance(n, ast.ImportFrom):
                self.assertNotIn((n.module or '').split('.')[0], {'ray', 'vllm', 'nixl'})


if __name__ == "__main__":
    unittest.main()
