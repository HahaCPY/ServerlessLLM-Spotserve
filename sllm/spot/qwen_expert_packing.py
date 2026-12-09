"""CPU-only checkpoint packing reference, NOT a vLLM runtime installer.

Explicit global IDs define candidate slot order, not a full observed EP map.
Only the pinned plain unquantized
TP1 [gate;up]/down reference layout is supported. Image source, active backend,
quiescence, CUDA lifetime and runtime rollback require separate evidence.
No serving hook imports this module; no model/Parameter binding API is exposed.
"""

from dataclasses import asdict, dataclass
import hashlib
import json

from sllm.spot.model_context import ModelContextError
from sllm.vllm_model_context import tensor_digest

LAYOUT = "vllm_0_11_2_plain_gate_up_tp1_CPU_reference"
MAX_CANDIDATE_BYTES = 64 * 1024**2
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


@dataclass(frozen=True)
class ExpertPackingContract:
    metadata_signature: str
    layer: int
    global_num_experts: int
    local_expert_ids: tuple[int, ...]
    hidden_size: int
    intermediate_size: int
    layout: str = LAYOUT

    def __post_init__(self):
        if (not _sha(self.metadata_signature) or self.layout != LAYOUT
                or type(self.layer) is not int or self.layer < 0
                or any(type(x) is not int or x <= 0 for x in (
                    self.global_num_experts, self.hidden_size, self.intermediate_size))
                or type(self.local_expert_ids) is not tuple or not self.local_expert_ids
                or any(type(e) is not int or not 0 <= e < self.global_num_experts
                       for e in self.local_expert_ids)
                or len(set(self.local_expert_ids)) != len(self.local_expert_ids)):
            raise ModelContextError("explicit_plain_CPU_expert_contract_required")

    @property
    def names(self):
        return tuple(f"model.layers.{self.layer}.mlp.experts.{e}.{p}.weight"
                     for e in self.local_expert_ids for p in PROJECTIONS)

    @property
    def tensor_bytes(self):
        return len(self.local_expert_ids) * 3 * self.hidden_size * self.intermediate_size * 2

    @property
    def candidate_bytes(self):
        return self.tensor_bytes + self.global_num_experts * 4

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
            separators=(",", ":")).encode()).hexdigest()


def _cpu_tensor(tensor, shape):
    import torch

    if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
            or tensor.dtype != torch.bfloat16 or tuple(tensor.shape) != shape
            or not tensor.is_contiguous() or tensor.requires_grad):
        raise ModelContextError("contiguous_BF16_CPU_reference_tensor_required")


def _allocation(tensor):
    return (tensor.untyped_storage().data_ptr(), tensor.data_ptr(),
            tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.dtype), str(tensor.device), tensor.requires_grad)


class PackedCPUExpertCandidate:
    """Own independent candidate storage; verify/discard only, never install.

    Verification samples CPU content/allocation invariants. It is not a lock,
    proof of live-engine quiescence, CUDA pin protocol or serving transaction.
    """

    def __init__(self, contract, inputs, expected, budget_bytes):
        import torch

        if not isinstance(contract, ExpertPackingContract):
            raise ModelContextError("explicit_CPU_packing_contract_required")
        if (type(budget_bytes) is not int or not 0 < budget_bytes <= MAX_CANDIDATE_BYTES
                or contract.candidate_bytes > budget_bytes):
            raise ModelContextError("CPU_candidate_budget_exceeded_before_allocation")
        if set(inputs) != set(contract.names) or set(expected) != set(contract.names):
            raise ModelContextError("exact_checkpoint_projection_coverage_required")
        self.contract = contract
        self.contract_digest = contract.digest
        self._sources = dict(inputs)
        self._expected = tuple((name, expected[name]) for name in contract.names)
        self._source_allocations = {}
        h, m = contract.hidden_size, contract.intermediate_size
        for name, checksum in self._expected:
            shape = (h, m) if name.endswith("down_proj.weight") else (m, h)
            _cpu_tensor(self._sources[name], shape)
            if not _sha(checksum) or tensor_digest(self._sources[name]) != checksum:
                raise ModelContextError("CPU_source_digest_mismatch_before_allocation")
            self._source_allocations[name] = _allocation(self._sources[name])

        self.status = "packing"
        count = len(contract.local_expert_ids)
        self.w13_weight = torch.empty((count, 2 * m, h), dtype=torch.bfloat16, device="cpu")
        self.w2_weight = torch.empty((count, h, m), dtype=torch.bfloat16, device="cpu")
        self.expert_map = torch.full((contract.global_num_experts,), -1,
                                     dtype=torch.int32, device="cpu")
        with torch.no_grad():
            for slot, expert in enumerate(contract.local_expert_ids):
                prefix = f"model.layers.{contract.layer}.mlp.experts.{expert}."
                self.w13_weight[slot, :m].copy_(self._sources[prefix + "gate_proj.weight"])
                self.w13_weight[slot, m:].copy_(self._sources[prefix + "up_proj.weight"])
                self.w2_weight[slot].copy_(self._sources[prefix + "down_proj.weight"])
                self.expert_map[expert] = slot
        self._candidate_allocations = tuple(_allocation(t) for t in (
            self.w13_weight, self.w2_weight, self.expert_map))
        self.status = "packed"
        self.verify()

    def verify(self):
        import torch

        if self.status not in {"packed", "verified_CPU_only"}:
            raise ModelContextError("owned_live_CPU_candidate_required")
        try:
            if self.contract.digest != self.contract_digest:
                raise ModelContextError("CPU_candidate_contract_changed")
            c, m = self.contract, self.contract.intermediate_size
            _cpu_tensor(self.w13_weight, (len(c.local_expert_ids), 2 * m, c.hidden_size))
            _cpu_tensor(self.w2_weight, (len(c.local_expert_ids), c.hidden_size, m))
            if (not isinstance(self.expert_map, torch.Tensor)
                    or self.expert_map.device.type != "cpu"
                    or self.expert_map.dtype != torch.int32
                    or tuple(self.expert_map.shape) != (c.global_num_experts,)
                    or not self.expert_map.is_contiguous()
                    or tuple(_allocation(t) for t in (
                        self.w13_weight, self.w2_weight, self.expert_map)) != self._candidate_allocations):
                raise ModelContextError("CPU_candidate_storage_or_map_layout_changed")
            pointers = {t.untyped_storage().data_ptr() for t in (
                self.w13_weight, self.w2_weight, self.expert_map)}
            if len(pointers) != 3 or pointers & {
                    t.untyped_storage().data_ptr() for t in self._sources.values()}:
                raise ModelContextError("CPU_candidate_must_not_alias_sources")
            actual_map = [-1] * c.global_num_experts
            for slot, expert in enumerate(c.local_expert_ids):
                actual_map[expert] = slot
            if self.expert_map.tolist() != actual_map:
                raise ModelContextError("CPU_global_to_local_expert_map_changed")
            expected = dict(self._expected)
            for slot, expert in enumerate(c.local_expert_ids):
                prefix = f"model.layers.{c.layer}.mlp.experts.{expert}."
                views = (self.w13_weight[slot, :m], self.w13_weight[slot, m:],
                         self.w2_weight[slot])
                for projection, view in zip(PROJECTIONS, views):
                    name = prefix + projection + ".weight"
                    source = self._sources[name]
                    if (_allocation(source) != self._source_allocations[name]
                            or tensor_digest(source) != expected[name]):
                        raise ModelContextError("CPU_source_changed_keep_original_owner")
                    if tensor_digest(view) != expected[name]:
                        raise ModelContextError("CPU_packed_projection_digest_mismatch")
            self.status = "verified_CPU_only"
            return dict(status=self.status, contract_digest=self.contract_digest,
                selected_tensor_bytes=c.tensor_bytes, candidate_bytes=c.candidate_bytes,
                local_expert_ids=list(c.local_expert_ids), source_unchanged_at_verification=True,
                candidate_storage_independent=True, runtime_layout_verified=False,
                active_model_rebound=False, gpu_transition_verified=False, formal_ready=False)
        except BaseException:
            self.status = "invalid_CPU_candidate"
            raise

    def discard(self):
        if self.status == "discarded":
            return
        self.w13_weight = self.w2_weight = self.expert_map = None
        self._sources.clear()
        self.status = "discarded"
