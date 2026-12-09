"""Synthetic CPU fixtures only; no Ray, CUDA, NIXL or real model is loaded."""

import unittest
import weakref
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_expert_packing import ExpertPackingContract
from sllm.spot.qwen_loaded_expert_candidate import LoadedCPUExpertCandidate
from sllm.vllm_model_context import tensor_digest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class LoadedCandidateTests(unittest.TestCase):
    def setUp(self):
        guard = patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def fixture(self, selected=(30, 0), h=4, m=3):
        contract = ExpertPackingContract("a" * 64, 0, 60, selected, h, m)
        module = torch.nn.Module()
        module.CPU_test_fixture_only = True
        module.global_num_experts, module.local_num_experts = 60, 2
        module.enable_eplb = False
        module.w13_weight = torch.nn.Parameter(
            torch.zeros((2, 2 * m, h), dtype=torch.bfloat16), requires_grad=False)
        module.w2_weight = torch.nn.Parameter(
            torch.zeros((2, h, m), dtype=torch.bfloat16), requires_grad=False)
        mapping = torch.full((60,), -1, dtype=torch.int32)
        mapping[0], mapping[30] = 1, 0  # Intentionally NOT the global-ID sort order.
        module.register_buffer("expert_map", mapping)
        projections = {}
        for expert in (0, 30):
            prefix = f"model.layers.0.mlp.experts.{expert}."
            base = torch.arange(h * m).reshape(m, h).to(torch.bfloat16) / 16
            gate, up, down = base + expert + 1, base + expert + 2, base.T.contiguous() + expert + 3
            slot = mapping[expert].item()
            module.w13_weight[slot, :m].copy_(gate)
            module.w13_weight[slot, m:].copy_(up)
            module.w2_weight[slot].copy_(down)
            for name, tensor in zip(("gate_proj", "up_proj", "down_proj"), (gate, up, down)):
                projections[prefix + name + ".weight"] = tensor
        expected = {name: tensor_digest(projections[name]) for name in contract.names if name in projections}
        return module, contract, expected, projections

    def stage(self, selected=(30, 0)):
        module, contract, expected, projections = self.fixture(selected)
        owner = LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        return owner, module, projections

    def snapshot(self, module):
        return tuple((id(t), t.data_ptr(), tensor_digest(t)) for t in (
            module.w13_weight, module.w2_weight, module.expert_map))

    def test_model_slot_mapping_and_declared_candidate_order_both_control_copy(self):
        module, contract, expected, projections = self.fixture((0, 30))
        before = self.snapshot(module)
        owner = LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        for slot, expert in enumerate((0, 30)):
            prefix = f"model.layers.0.mlp.experts.{expert}."
            for actual, projection in zip((owner.candidate.w13_weight[slot, :3],
                    owner.candidate.w13_weight[slot, 3:], owner.candidate.w2_weight[slot]),
                    ("gate_proj", "up_proj", "down_proj")):
                self.assertTrue(torch.equal(actual, projections[prefix + projection + ".weight"]))
        self.assertEqual(owner.candidate.expert_map[0].item(), 0)
        self.assertEqual(owner.candidate.expert_map[30].item(), 1)
        self.assertEqual(self.snapshot(module), before)

    def test_CPU_evidence_does_not_authorize_live_runtime_or_migration(self):
        owner, _, _ = self.stage()
        report = owner.verify()
        self.assertEqual(report["status"], "verified_loaded_CPU_fixture_only")
        for key in ("runtime_layout_verified", "active_model_rebound", "gpu_transition_verified",
                    "formal_ready", "native_NIXL_verified", "live_runtime_quiescence_verified"):
            self.assertIs(report[key], False)
        for name in ("install", "commit", "publish", "rollback"):
            self.assertFalse(hasattr(owner, name))

    def test_unmarked_or_nonmodule_fixture_rejected_before_candidate_allocation(self):
        module, contract, expected, _ = self.fixture()
        for value in (False, 1, None):
            module.CPU_test_fixture_only = value
            with self.subTest(value=value), patch.object(torch, "empty", side_effect=AssertionError):
                with self.assertRaisesRegex(ModelContextError, "explicit_CPU_loaded"):
                    LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        with self.assertRaises(ModelContextError):
            LoadedCPUExpertCandidate(object(), contract, expected, contract.candidate_bytes)

    def test_incomplete_or_ambiguous_expert_maps_rejected(self):
        for changes in ({0: -1}, {0: 0}, {1: 1}, {0: 2}, {0: -2}):
            module, contract, expected, _ = self.fixture()
            for expert, slot in changes.items():
                module.expert_map[expert] = slot
            with self.subTest(changes=changes), self.assertRaisesRegex(ModelContextError, "source_map"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)

    def test_selected_expert_must_be_owned_by_source(self):
        module, contract, _, _ = self.fixture((1,))
        # fixture independently builds projections for 0 and 30 only.
        with self.assertRaisesRegex(ModelContextError, "selected_ownership"):
            LoadedCPUExpertCandidate(module, contract, {}, contract.candidate_bytes)

    def test_source_geometry_or_EPLB_mismatch_rejected(self):
        for name, value in (("global_num_experts", 59), ("local_num_experts", True),
                            ("enable_eplb", True), ("enable_eplb", None)):
            module, contract, expected, _ = self.fixture()
            setattr(module, name, value)
            with self.subTest(name=name), self.assertRaisesRegex(ModelContextError, "geometry"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)

    def test_nonCPU_dtype_autograd_and_noncontiguous_storage_rejected(self):
        for kind in ("meta", "float", "autograd", "stride"):
            module, contract, expected, _ = self.fixture()
            if kind == "meta":
                module.w13_weight = torch.nn.Parameter(
                    torch.empty((2, 6, 4), device="meta", dtype=torch.bfloat16), requires_grad=False)
            elif kind == "float":
                module.w13_weight.data = module.w13_weight.float()
            elif kind == "autograd":
                module.w13_weight.requires_grad_(True)
            else:
                module.w13_weight.data = module.w13_weight.transpose(1, 2)
            with self.subTest(kind=kind), self.assertRaisesRegex(ModelContextError, "CPU_fixture_storage"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)

    def test_candidate_budget_checked_before_hashing_or_allocating(self):
        module, contract, expected, _ = self.fixture()
        for budget in (True, 0, contract.tensor_bytes, contract.candidate_bytes - 1):
            with self.subTest(budget=budget), patch(
                    "sllm.spot.qwen_loaded_expert_candidate.tensor_digest", side_effect=AssertionError):
                with self.assertRaisesRegex(ModelContextError, "budget"):
                    LoadedCPUExpertCandidate(module, contract, expected, budget)

    def test_source_budget_checked_before_hashing(self):
        module, contract, expected, _ = self.fixture((0,))
        with patch("sllm.spot.qwen_loaded_expert_candidate.MAX_CANDIDATE_BYTES", 350), patch(
                "sllm.spot.qwen_loaded_expert_candidate.tensor_digest", side_effect=AssertionError):
            with self.assertRaisesRegex(ModelContextError, "bounded_independent"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)

    def test_bad_independent_checkpoint_hash_never_mutates_source(self):
        module, contract, expected, _ = self.fixture()
        before = self.snapshot(module)
        expected[contract.names[0]] = "0" * 64
        with self.assertRaisesRegex(ModelContextError, "source_digest"):
            LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        self.assertEqual(self.snapshot(module), before)

    def test_equal_content_parameter_replacement_is_not_hidden_by_old_views(self):
        owner, module, _ = self.stage()
        old_owner = weakref.ref(module.w13_weight)
        module.w13_weight = torch.nn.Parameter(module.w13_weight.detach(), requires_grad=False)
        # Projection views alone still look valid: the extra module-owner check
        # is essential, rather than a repeat of the existing packing checks.
        self.assertEqual(owner.candidate.verify()["status"], "verified_CPU_only")
        with self.assertRaisesRegex(ModelContextError, "source_changed"):
            owner.verify()
        self.assertEqual(owner.status, "invalid_CPU_candidate")
        self.assertIsNone(owner.candidate.w13_weight)
        self.assertIsNotNone(old_owner())  # Source owner retained, never forcibly released.

    def test_source_allocation_replacement_and_unselected_content_changes_detected(self):
        for kind in ("allocation", "unselected", "map"):
            owner, module, _ = self.stage((0,))
            if kind == "allocation":
                module.w2_weight.data = module.w2_weight.clone()
            elif kind == "unselected":
                module.w13_weight[0].zero_()  # Expert 30, not selected.
            else:
                module.expert_map[0], module.expert_map[30] = 0, 1
            with self.subTest(kind=kind), self.assertRaisesRegex(ModelContextError, "source_changed"):
                owner.verify()
            self.assertIsNone(owner.candidate.w2_weight)

    def test_candidate_corruption_discards_without_changing_source(self):
        for kind in ("gate_up_swap", "down", "map", "allocation"):
            owner, module, _ = self.stage()
            before = self.snapshot(module)
            if kind == "gate_up_swap":
                old = owner.candidate.w13_weight.clone()
                owner.candidate.w13_weight[:, :3].copy_(old[:, 3:])
                owner.candidate.w13_weight[:, 3:].copy_(old[:, :3])
            elif kind == "down":
                owner.candidate.w2_weight.zero_()
            elif kind == "map":
                owner.candidate.expert_map.zero_()
            else:
                owner.candidate.w2_weight = owner.candidate.w2_weight.clone()
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                owner.verify()
            self.assertEqual(self.snapshot(module), before)
            self.assertIsNone(owner.candidate.w13_weight)
            self.assertEqual(owner.status, "invalid_CPU_candidate")
            with self.assertRaisesRegex(ModelContextError, "live_CPU_fixture"):
                owner.verify()

    def test_copy_failure_leaves_all_source_owners_and_content_unchanged(self):
        module, contract, expected, _ = self.fixture()
        before = self.snapshot(module)
        original = torch.Tensor.copy_
        calls = []
        def fail_after_gate(tensor, other, *args, **kwargs):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("injected_partial_CPU_copy")
            return original(tensor, other, *args, **kwargs)
        with patch.object(torch.Tensor, "copy_", fail_after_gate):
            with self.assertRaisesRegex(RuntimeError, "injected_partial_CPU_copy"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        self.assertEqual(self.snapshot(module), before)

    def test_source_change_during_pack_invalidates_new_candidate(self):
        from sllm.spot.qwen_expert_packing import PackedCPUExpertCandidate
        module, contract, expected, _ = self.fixture()
        created = []
        def packing_then_replace(*args):
            candidate = PackedCPUExpertCandidate(*args)
            created.append(candidate)
            module.w2_weight = torch.nn.Parameter(module.w2_weight.detach(), requires_grad=False)
            return candidate
        with patch("sllm.spot.qwen_loaded_expert_candidate.PackedCPUExpertCandidate", packing_then_replace):
            with self.assertRaisesRegex(ModelContextError, "source_changed"):
                LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        self.assertEqual(created[0].status, "discarded")

    def test_discard_does_not_free_rebind_or_modify_source_and_is_idempotent(self):
        owner, module, _ = self.stage()
        before = self.snapshot(module)
        owner.discard()
        owner.discard()
        self.assertEqual(self.snapshot(module), before)
        self.assertTrue(owner.verify_source()["source_CPU_owners_held"])
        self.assertIsNone(owner.candidate.w13_weight)
        with self.assertRaisesRegex(ModelContextError, "live_CPU_fixture"):
            owner.verify()

    def test_no_alias_with_any_source_and_discard_does_not_claim_external_alias_freed(self):
        owner, module, _ = self.stage()
        source_ptrs = {t.untyped_storage().data_ptr() for t in (
            module.w13_weight, module.w2_weight, module.expert_map)}
        for value in (owner.candidate.w13_weight, owner.candidate.w2_weight, owner.candidate.expert_map):
            self.assertNotIn(value.untyped_storage().data_ptr(), source_ptrs)
        external = owner.candidate.w13_weight
        checksum = tensor_digest(external)
        owner.discard()
        self.assertEqual(tensor_digest(external), checksum)
        self.assertTrue(owner.verify_source()["source_contents_and_Parameter_identities_unchanged"])

    def test_selected_real_geometry_with_synthetic_values_not_real_checkpoint(self):
        module, contract, expected, _ = self.fixture((30,), h=2048, m=1408)
        owner = LoadedCPUExpertCandidate(module, contract, expected, contract.candidate_bytes)
        result = owner.verify()
        self.assertEqual(result["selected_tensor_bytes"], 17301504)
        self.assertEqual(result["candidate_bytes"], 17301744)
        self.assertEqual(owner.candidate.w13_weight.shape, (1, 2816, 2048))
        self.assertEqual(owner.candidate.w2_weight.shape, (1, 2048, 1408))
        owner.discard()
        self.assertTrue(owner.verify_source()["source_CPU_owners_held"])


if __name__ == "__main__":
    unittest.main()
