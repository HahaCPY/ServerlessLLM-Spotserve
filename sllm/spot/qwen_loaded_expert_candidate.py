"""CPU-fixture bridge from model-owned fused weights to independent candidates.

This is NOT a CUDA adapter, a serving hook or a runtime installer. The explicit
fixture marker and CPU-only tensors prevent use against a live vLLM worker.
Source checks sample identity/content invariants; they are not a concurrency
fence, CUDA pin protocol or proof of service availability. Expected projection
hashes must come from an independent checkpoint audit, not from this bridge.
"""

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_expert_packing import (
    ExpertPackingContract, MAX_CANDIDATE_BYTES, PackedCPUExpertCandidate,
)
from sllm.vllm_model_context import tensor_digest

NAMES = ("w13_weight", "w2_weight", "expert_map")


def _identity(tensor):
    return (id(tensor), tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(), tensor.data_ptr(),
            tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.dtype), str(tensor.device), tensor.requires_grad)


def _source(module, contract):
    import torch

    if (not isinstance(module, torch.nn.Module)
            or getattr(module, "CPU_test_fixture_only", None) is not True):
        raise ModelContextError("explicit_CPU_loaded_expert_fixture_required")
    count = getattr(module, "local_num_experts", None)
    if (type(count) is not int or not 0 < count <= contract.global_num_experts
            or type(getattr(module, "global_num_experts", None)) is not int
            or module.global_num_experts != contract.global_num_experts
            or getattr(module, "enable_eplb", None) is not False):
        raise ModelContextError("explicit_CPU_fixture_expert_geometry_required")
    h, m = contract.hidden_size, contract.intermediate_size
    tensors = tuple(getattr(module, name, None) for name in NAMES)
    for tensor, shape, dtype in zip(tensors,
            ((count, 2 * m, h), (count, h, m), (contract.global_num_experts,)),
            (torch.bfloat16, torch.bfloat16, torch.int32)):
        if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                or tensor.dtype != dtype or tuple(tensor.shape) != shape
                or not tensor.is_contiguous() or tensor.requires_grad
                or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()):
            raise ModelContextError("plain_BF16_CPU_fixture_storage_required")
    if (sum(t.untyped_storage().nbytes() for t in tensors) > MAX_CANDIDATE_BYTES
            or len({t.untyped_storage().data_ptr() for t in tensors}) != 3):
        raise ModelContextError("bounded_independent_CPU_source_storage_required")
    mapping = tensors[2].tolist()
    if (any(slot < -1 or slot >= count for slot in mapping)
            or sorted(slot for slot in mapping if slot >= 0) != list(range(count))
            or any(mapping[e] < 0 for e in contract.local_expert_ids)):
        raise ModelContextError("complete_CPU_source_map_and_selected_ownership_required")
    return tensors, mapping


class LoadedCPUExpertCandidate:
    """Hold CPU source owners; copy selected views without rebinding Parameters.

    All source expert slots (not only selected slots) are fingerprinted within a
    64 MiB source cap. The independent candidate has a separate 64 MiB cap.
    Discard drops this object's candidate references, not source allocations or
    external aliases. No install/commit API is provided.
    """

    def __init__(self, module, contract, expected, budget_bytes):
        if not isinstance(contract, ExpertPackingContract):
            raise ModelContextError("explicit_CPU_packing_contract_required")
        if (type(budget_bytes) is not int or not 0 < budget_bytes <= MAX_CANDIDATE_BYTES
                or contract.candidate_bytes > budget_bytes):
            raise ModelContextError("CPU_candidate_budget_exceeded_before_allocation")
        self.module, self.contract = module, contract
        self.candidate = None
        self.status = "capturing_CPU_source"
        tensors, mapping = _source(module, contract)
        self._owners = tensors
        self._snapshot = tuple((_identity(t), tensor_digest(t)) for t in tensors)
        self._contract_digest = contract.digest
        m = contract.intermediate_size
        inputs = {}
        for expert in contract.local_expert_ids:
            slot = mapping[expert]
            prefix = f"model.layers.{contract.layer}.mlp.experts.{expert}."
            inputs.update({prefix + "gate_proj.weight": tensors[0][slot, :m],
                           prefix + "up_proj.weight": tensors[0][slot, m:],
                           prefix + "down_proj.weight": tensors[1][slot]})
        try:
            self.candidate = PackedCPUExpertCandidate(contract, inputs, expected, budget_bytes)
            self.verify()
        except BaseException:
            self._invalidate()
            raise

    def verify_source(self):
        tensors, _ = _source(self.module, self.contract)
        if (self.contract.digest != self._contract_digest
                or any(current is not old for current, old in zip(tensors, self._owners))
                or tuple((_identity(t), tensor_digest(t)) for t in tensors) != self._snapshot):
            raise ModelContextError("CPU_model_owned_source_changed")
        return dict(source_contents_and_Parameter_identities_unchanged=True,
                    source_CPU_owners_held=True, live_runtime_quiescence_verified=False)

    def _invalidate(self):
        if self.candidate is not None:
            self.candidate.discard()
        self.status = "invalid_CPU_candidate"

    def verify(self):
        if self.status in {"discarded", "invalid_CPU_candidate"}:
            raise ModelContextError("live_CPU_fixture_candidate_required")
        try:
            source = self.verify_source()
            result = self.candidate.verify()
            self.verify_source()
            self.status = "verified_loaded_CPU_fixture_only"
            return dict(result, **source, status=self.status,
                        source_origin="explicit_CPU_fused_module_fixture_not_live_Qwen",
                        native_NIXL_verified=False)
        except BaseException:
            self._invalidate()
            raise

    def discard(self):
        if self.candidate is not None:
            self.candidate.discard()
        self.status = "discarded"
