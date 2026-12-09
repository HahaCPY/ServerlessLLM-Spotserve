"""CPU reference candidate and test-only binding/restore, never a live runtime."""

from dataclasses import replace
from contextlib import contextmanager
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_expert_packing import (
    ExpertPackingContract, LAYOUT, MAX_CANDIDATE_BYTES, PackedCPUExpertCandidate,
)
from sllm.vllm_model_context import WorkerModelContext, tensor_digest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class PackingTests(unittest.TestCase):
    def contract(self, ids=(30, 0), **kwargs):
        return ExpertPackingContract("a" * 64, 0, 60, ids, 4, 3, **kwargs)

    def inputs(self, contract):
        result = {}
        h, m = contract.hidden_size, contract.intermediate_size
        for name in contract.names:
            shape = (h, m) if name.endswith("down_proj.weight") else (m, h)
            result[name] = (torch.arange(h * m).reshape(shape) + len(result) * 20).to(torch.bfloat16)
        return result

    def candidate(self, contract=None):
        contract = contract or self.contract()
        inputs = self.inputs(contract)
        expected = {name: tensor_digest(t) for name, t in inputs.items()}
        candidate = PackedCPUExpertCandidate(contract, inputs, expected, contract.candidate_bytes)
        return candidate, inputs, expected

    def test_exact_gate_up_down_packing_uses_declared_global_order_not_sorting(self):
        candidate, inputs, _ = self.candidate()
        for slot, expert in enumerate((30, 0)):
            prefix = f"model.layers.0.mlp.experts.{expert}."
            self.assertTrue(torch.equal(candidate.w13_weight[slot, :3], inputs[prefix + "gate_proj.weight"]))
            self.assertTrue(torch.equal(candidate.w13_weight[slot, 3:], inputs[prefix + "up_proj.weight"]))
            self.assertTrue(torch.equal(candidate.w2_weight[slot], inputs[prefix + "down_proj.weight"]))
        self.assertEqual(candidate.expert_map[30].item(), 0)
        self.assertEqual(candidate.expert_map[0].item(), 1)
        self.assertTrue(all(candidate.expert_map[e] == -1 for e in range(60) if e not in (30, 0)))

    def test_reference_evidence_never_authorizes_live_runtime_or_GPU_transition(self):
        candidate, _, _ = self.candidate()
        report = candidate.verify()
        self.assertEqual(report["status"], "verified_CPU_only")
        for key in ("runtime_layout_verified", "active_model_rebound",
                    "gpu_transition_verified", "formal_ready"):
            self.assertIs(report[key], False)
        self.assertFalse(hasattr(candidate, "install"))
        self.assertFalse(hasattr(candidate, "commit"))

    def test_contract_rejects_implicit_mapping_duplicates_and_unknown_layouts(self):
        for ids in ([0], (), (0, 0), (-1,), (60,), (True,)):
            with self.subTest(ids=ids), self.assertRaises(ModelContextError):
                self.contract(ids)
        for layout in ("auto", "cutlass_up_gate", "rocm_shuffled", "quantized"):
            with self.subTest(layout=layout), self.assertRaises(ModelContextError):
                self.contract(layout=layout)
        for changes in ({"layer": -1}, {"hidden_size": True},
                        {"intermediate_size": 0}, {"metadata_signature": "unverified"}):
            with self.subTest(changes=changes), self.assertRaises(ModelContextError):
                replace(self.contract(), **changes)

    def test_contract_identity_binds_global_order_geometry_revision_and_layer(self):
        contract = self.contract()
        for changes in ({"local_expert_ids": (0, 30)}, {"layer": 1},
                        {"hidden_size": 5}, {"metadata_signature": "b" * 64}):
            self.assertNotEqual(contract.digest, replace(contract, **changes).digest)

    def test_exact_input_and_digest_name_coverage_is_required(self):
        contract = self.contract((0,))
        inputs = self.inputs(contract)
        expected = {name: tensor_digest(t) for name, t in inputs.items()}
        for changed_inputs, changed_expected in (
                ({}, expected), (inputs, {}), ({**inputs, "foreign": next(iter(inputs.values()))}, expected),
                (inputs, {**expected, "foreign": "a" * 64})):
            with self.subTest(), self.assertRaisesRegex(ModelContextError, "coverage"):
                PackedCPUExpertCandidate(contract, changed_inputs, changed_expected, contract.candidate_bytes)

    def test_dtype_shape_stride_and_autograd_rejected_before_allocation(self):
        contract = self.contract((0,))
        inputs = self.inputs(contract)
        name = contract.names[0]
        invalid = (inputs[name].float(), inputs[name].T,
                   inputs[name].clone().requires_grad_(True),
                   torch.zeros((3, 8), dtype=torch.bfloat16)[:, ::2])
        for value in invalid:
            changed = dict(inputs, **{name: value})
            expected = {n: tensor_digest(t) for n, t in changed.items()}
            with self.subTest(), patch.object(torch, "empty", side_effect=AssertionError("must not allocate")):
                with self.assertRaisesRegex(ModelContextError, "BF16_CPU"):
                    PackedCPUExpertCandidate(contract, changed, expected, contract.candidate_bytes)

    def test_GPU_like_nonCPU_device_is_rejected_without_cuda_initialization(self):
        contract = self.contract((0,))
        inputs = self.inputs(contract)
        inputs[contract.names[0]] = torch.empty((3, 4), device="meta", dtype=torch.bfloat16)
        expected = {name: "a" * 64 for name in inputs}
        with self.assertRaisesRegex(ModelContextError, "BF16_CPU"):
            PackedCPUExpertCandidate(contract, inputs, expected, contract.candidate_bytes)

    def test_budget_includes_expert_map_and_is_checked_before_allocation(self):
        contract = self.contract()
        for budget in (0, True, contract.tensor_bytes, contract.candidate_bytes - 1,
                       MAX_CANDIDATE_BYTES + 1):
            with self.subTest(budget=budget), patch.object(torch, "empty", side_effect=AssertionError("must not allocate")):
                with self.assertRaisesRegex(ModelContextError, "budget"):
                    PackedCPUExpertCandidate(contract, {}, {}, budget)

    def test_bad_source_hash_is_rejected_before_allocation(self):
        contract = self.contract((0,))
        inputs = self.inputs(contract)
        for checksum in ("0" * 64, "bad-digest"):
            with self.subTest(checksum=checksum), patch.object(torch, "empty", side_effect=AssertionError("must not allocate")):
                with self.assertRaisesRegex(ModelContextError, "source_digest"):
                    PackedCPUExpertCandidate(contract, inputs,
                        {name: checksum for name in inputs}, contract.candidate_bytes)

    def test_no_source_alias_or_source_allocation_mutation(self):
        candidate, inputs, expected = self.candidate()
        ptrs = {t.untyped_storage().data_ptr() for t in inputs.values()}
        for t in (candidate.w13_weight, candidate.w2_weight, candidate.expert_map):
            self.assertNotIn(t.untyped_storage().data_ptr(), ptrs)
        candidate.w13_weight.zero_()
        self.assertEqual(expected, {name: tensor_digest(t) for name, t in inputs.items()})
        with self.assertRaisesRegex(ModelContextError, "packed_projection"):
            candidate.verify()
        self.assertEqual(candidate.status, "invalid_CPU_candidate")

    def test_source_content_and_equal_content_allocation_replacement_are_detected(self):
        for change in ("content", "allocation", "autograd"):
            candidate, inputs, _ = self.candidate()
            tensor = inputs[candidate.contract.names[0]]
            if change == "content":
                tensor.zero_()
            elif change == "allocation":
                tensor.data = tensor.clone()
            else:
                tensor.requires_grad_(True)
            with self.subTest(change=change), self.assertRaisesRegex(ModelContextError, "source_changed"):
                candidate.verify()

    def test_candidate_content_allocation_and_map_changes_are_detected(self):
        for change in ("map", "allocation", "w2"):
            candidate, _, _ = self.candidate()
            if change == "map":
                candidate.expert_map[30] = 1
            elif change == "allocation":
                candidate.w13_weight = candidate.w13_weight.clone()
            else:
                candidate.w2_weight.zero_()
            with self.subTest(change=change), self.assertRaises(ModelContextError):
                candidate.verify()

    def test_discard_is_idempotent_preserves_sources_and_disallows_candidate_reuse(self):
        candidate, inputs, expected = self.candidate()
        candidate.discard()
        candidate.discard()
        self.assertIsNone(candidate.w13_weight)
        self.assertIsNone(candidate.w2_weight)
        self.assertIsNone(candidate.expert_map)
        self.assertEqual(expected, {name: tensor_digest(t) for name, t in inputs.items()})
        with self.assertRaisesRegex(ModelContextError, "owned_live"):
            candidate.verify()

    def test_independent_candidates_do_not_share_buffers(self):
        left, _, _ = self.candidate()
        right, _, _ = self.candidate()
        self.assertNotEqual(left.w13_weight.data_ptr(), right.w13_weight.data_ptr())
        left.discard()
        self.assertEqual(right.verify()["status"], "verified_CPU_only")

    def test_real_single_expert_geometry_is_bounded_and_bit_preserving(self):
        contract = ExpertPackingContract("a" * 64, 0, 60, (0,), 2048, 1408)
        candidate, inputs, expected = self.candidate(contract)
        self.assertEqual(candidate.w13_weight.shape, (1, 2816, 2048))
        self.assertEqual(candidate.w2_weight.shape, (1, 2048, 1408))
        self.assertEqual(contract.tensor_bytes, 17301504)
        self.assertEqual(contract.candidate_bytes, 17301744)
        self.assertEqual(expected, {name: tensor_digest(t) for name, t in inputs.items()})


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class PinnedLoaderComparisonTests(unittest.TestCase):
    contract = PackingTests.contract
    inputs = PackingTests.inputs
    candidate = PackingTests.candidate
    @classmethod
    def setUpClass(cls):
        import test_qwen_runtime_layout_contract as pinned
        pinned.QwenRuntimeLayoutContractTests.setUpClass()
        cls.pinned = pinned.QwenRuntimeLayoutContractTests()

    def test_candidate_matches_actual_pinned_unquantized_loader_for_selected_expert(self):
        contract = self.contract((30,))
        candidate, inputs, _ = self.candidate(contract)
        layer, loader, _ = self.pinned.layer(rank=1)
        values = {p: inputs[f"model.layers.0.mlp.experts.30.{p}.weight"]
                  for p in ("gate_proj", "up_proj", "down_proj")}
        self.assertEqual(self.pinned.load(layer, loader, values, expert=30), [True] * 3)
        self.assertTrue(torch.equal(candidate.w13_weight[0], layer.w13_weight[0]))
        self.assertTrue(torch.equal(candidate.w2_weight[0], layer.w2_weight[0]))


@contextmanager
def cpu_fixture_binding(module, candidate, fail_after=None):
    """Test-only swap/restore demonstration, not an exported runtime adapter."""
    if (getattr(module, "CPU_test_fixture_only", False) is not True
            or any(p.device.type != "cpu" for p in module.parameters())):
        raise ModelContextError("explicit_CPU_test_fixture_required")
    candidate.verify()
    old = (module.w13_weight.detach(), module.w2_weight.detach(),
           module.expert_map, module.local_num_experts, module.kernel_metadata)
    try:
        for stage, action in (
            ("w13", lambda: setattr(module.w13_weight, "data", candidate.w13_weight)),
            ("w2", lambda: setattr(module.w2_weight, "data", candidate.w2_weight)),
            ("map", lambda: module.register_buffer("expert_map", candidate.expert_map)),
            ("metadata", lambda: setattr(module, "kernel_metadata", object())),
        ):
            action()
            if fail_after == stage:
                raise ModelContextError("injected_CPU_fixture_" + stage + "_failure")
        module.local_num_experts = len(candidate.contract.local_expert_ids)
        yield module
    finally:
        module.w13_weight.data, module.w2_weight.data = old[:2]
        module.register_buffer("expert_map", old[2])
        module.local_num_experts, module.kernel_metadata = old[3:]


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class CPUFixtureBindingTests(unittest.TestCase):
    contract = PackingTests.contract
    inputs = PackingTests.inputs
    candidate = PackingTests.candidate

    def fixture(self):
        module = torch.nn.Module()
        module.CPU_test_fixture_only = True
        module.global_num_experts, module.local_num_experts = 60, 1
        module.enable_eplb = False
        module.w13_weight = torch.nn.Parameter(torch.full((1, 6, 4), .01), requires_grad=False)
        module.w2_weight = torch.nn.Parameter(torch.full((1, 4, 3), .02), requires_grad=False)
        module.register_buffer("expert_map", torch.tensor([0] + [-1] * 59, dtype=torch.int32))
        module.kernel_metadata = object()
        module.w13_weight.weight_loader = module.w2_weight.weight_loader = "fixture-loader"
        return module.to(dtype=torch.bfloat16)

    def original(self, module):
        return (id(module.w13_weight), id(module.w2_weight), module.w13_weight.data_ptr(),
                module.w2_weight.data_ptr(), tensor_digest(module.w13_weight),
                tensor_digest(module.w2_weight), id(module.expert_map),
                tensor_digest(module.expert_map), module.local_num_experts, id(module.kernel_metadata))

    def formula(self, module, x):
        linear = torch.nn.functional.linear
        gate, up = linear(x, module.w13_weight[0].float()).chunk(2, dim=-1)
        return linear(torch.nn.functional.silu(gate) * up, module.w2_weight[0].float())

    def test_CPU_fixture_can_use_candidate_formula_then_restore_exact_source(self):
        candidate, inputs, _ = self.candidate(self.contract((0,)))
        module = self.fixture()
        original = self.original(module)
        owner = WorkerModelContext("CPU-test-fixture-only")
        owner.inventory(module, "CPU-test", include_digests=True, pin=True, snapshot_id="old")
        pin = owner.pins["old"]["w13_weight/logical-expert:0"]
        before_pin = pin.data_ptr(), tensor_digest(pin)
        x = torch.tensor([[.01, -.02, .03, -.04]])
        before_output = self.formula(module, x)
        linear = torch.nn.functional.linear
        gate, up, down = (inputs[f"model.layers.0.mlp.experts.0.{p}.weight"].float()
                          for p in ("gate_proj", "up_proj", "down_proj"))
        expected = linear(torch.nn.functional.silu(linear(x, gate)) * linear(x, up), down)
        with cpu_fixture_binding(module, candidate):
            torch.testing.assert_close(self.formula(module, x), expected, rtol=0, atol=0)
            self.assertEqual((pin.data_ptr(), tensor_digest(pin)), before_pin)
            self.assertEqual(module.w13_weight.weight_loader, "fixture-loader")
        self.assertEqual(self.original(module), original)
        torch.testing.assert_close(self.formula(module, x), before_output, rtol=0, atol=0)
        self.assertEqual(candidate.verify()["status"], "verified_CPU_only")

    def test_partial_binding_failures_restore_parameters_map_and_metadata(self):
        for stage in ("w13", "w2", "map", "metadata"):
            candidate, _, _ = self.candidate(self.contract((0,)))
            module = self.fixture()
            original = self.original(module)
            with self.subTest(stage=stage), self.assertRaisesRegex(ModelContextError, "injected"):
                with cpu_fixture_binding(module, candidate, fail_after=stage):
                    self.fail("injected failure must precede inference")
            self.assertEqual(self.original(module), original)

    def test_validation_failure_during_binding_restores_original_fixture(self):
        candidate, _, _ = self.candidate(self.contract((0,)))
        module = self.fixture()
        original = self.original(module)
        with self.assertRaisesRegex(ModelContextError, "packed_projection"):
            with cpu_fixture_binding(module, candidate):
                candidate.w2_weight.zero_()
                candidate.verify()
        self.assertEqual(self.original(module), original)

    def test_invalid_candidate_never_modifies_original_fixture(self):
        candidate, _, _ = self.candidate(self.contract((0,)))
        module = self.fixture()
        original = self.original(module)
        candidate.discard()
        with self.assertRaisesRegex(ModelContextError, "owned_live"):
            with cpu_fixture_binding(module, candidate):
                self.fail("discarded candidate cannot enter fixture")
        self.assertEqual(self.original(module), original)

    def test_unmarked_module_is_not_a_supported_runtime_adapter(self):
        candidate, _, _ = self.candidate(self.contract((0,)))
        module = self.fixture()
        del module.CPU_test_fixture_only
        with self.assertRaisesRegex(ModelContextError, "CPU_test_fixture"):
            with cpu_fixture_binding(module, candidate):
                self.fail("no live-runtime path")


if __name__ == "__main__":
    unittest.main()
