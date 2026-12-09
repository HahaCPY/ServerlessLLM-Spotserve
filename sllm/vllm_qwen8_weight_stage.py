"""Opt-in plan-bound NIXL weight staging, independent of native EP groups.

The controller must quiesce the affected source before constructing these
objects, store each object BEFORE publish/prepare/stage, and reconcile failures.
It must revalidate fresh topology/resource evidence at each distributed phase;
this local buffer owner does not discover other workers or renew an epoch.
No serving hook imports this module yet. It neither loads a checkpoint nor
installs weights, changes groups, acknowledges KV, or releases source pins.
CPU execution requires an explicitly injected test transport, never a fallback.
The caller must pass the remaining preemption budget, charging publication,
preparation and RPC latency; a fresh 30 seconds per receiver is not authorized.
"""

import base64
import copy
import time
import uuid
from dataclasses import asdict

from sllm.spot.model_context import (
    ModelContextError,
    WeightReceipt,
    validate_weight_receipt,
)
from sllm.spot.resident_peer_plan import EXPERT, verify_peer_agent_identity
from sllm.vllm_model_context import allocation_identity, tensor_digest
from sllm.vllm_nixl_handoff import digest


def _agent():
    from nixl._api import nixl_agent, nixl_agent_config

    return nixl_agent("qwen-resident-" + uuid.uuid4().hex,
                      nixl_agent_config(backends=["UCX"], num_threads=1))


def _plan_digest(transition):
    return digest(asdict(transition))


def _registrations(tensors):
    return sorted({(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(),
                    t.device.index or 0, "") for t in tensors})


def _tensor_check(tensor, spec):
    if (tuple(tensor.shape) != spec.shape or str(tensor.dtype) != spec.dtype
            or not tensor.is_contiguous() or tensor.numel() * tensor.element_size() != spec.nbytes):
        raise ModelContextError("qwen8_source_or_target_tensor_differs_from_plan")


def _scope(transition, evidence, report, owner, ray_node_id, device, factory):
    import torch

    transition.verify_before_staging(evidence, report)
    worker = next((w for w in evidence["workers"] if w["owner"] == owner.owner_id), None)
    if worker is None or (worker["ray_node_id"], worker["gpu_uuid"]) != (ray_node_id, owner.device_identity):
        raise ModelContextError("qwen8_native_stage_owner_GPU_or_Ray_node_mismatch")
    device = torch.device(device)
    if device.type == "cuda":
        import ray

        if not ray.is_initialized():
            raise ModelContextError("qwen8_existing_Ray_worker_context_required_no_auto_init")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if (str(torch.cuda.get_device_properties(device).uuid) != owner.device_identity
                or str(ray.get_runtime_context().get_node_id()) != ray_node_id):
            raise ModelContextError("qwen8_current_native_GPU_or_Ray_node_changed")
    elif device.type != "cpu" or factory is None:
        raise ModelContextError("qwen8_CUDA_required_CPU_only_with_explicit_test_transport")
    return device, worker


def _source_tensor(transition, owner, move):
    binding = next((b for b in transition.source_bindings if b[1] == owner.owner_id), None)
    pin = owner.pins.get(binding[3]) if binding is not None else None
    tensor = pin.get(move.source.shard.name) if pin is not None else None
    if (tensor is None or move.source.owner != owner.owner_id
            or allocation_identity(owner.owner_id, tensor) != move.source.allocation):
        raise ModelContextError("qwen8_pinned_source_allocation_changed_keep_sources")
    _tensor_check(tensor, move.source.shard)
    return tensor


class Qwen8WeightPublisher:
    """Register immutable pinned source views; close only after exact peer ACKs."""

    def __init__(self, transition, evidence, source_report, owner, ray_node_id, device,
                 *, agent_factory=None):
        self.transition, self.owner = transition, owner
        self.device, _ = _scope(transition, evidence, source_report, owner, ray_node_id, device, agent_factory)
        if owner.owner_id not in {b[1] for b in transition.source_bindings}:
            raise ModelContextError("qwen8_only_affected_instance_may_publish_weights")
        self.node, self.factory = ray_node_id, agent_factory or _agent
        self.moves = tuple(m for m in transition.plan.moves
                           if m.mode == "peer" and m.source.owner == owner.owner_id)
        self.status, self.agent, self.registrations, self.manifest = "new", None, None, None
        self.tensors = {}  # Own published allocations even if an external pin ledger changes.

    def publish(self):
        import torch

        if self.status != "new":
            raise ModelContextError("qwen8_weight_publication_cannot_be_replayed")
        self.status = "publishing"
        try:
            tensors = self.tensors = {m.source.shard.name: _source_tensor(self.transition, self.owner, m) for m in self.moves}
            if any(t.device != self.device for t in tensors.values()):
                raise ModelContextError("qwen8_published_views_must_share_owner_device")
            self.agent = self.factory()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if tensors:
                self.registrations = self.agent.register_memory(_registrations(tensors.values()), "VRAM", backends=["UCX"])
            views = {name: {"address": t.data_ptr(), "nbytes": t.numel() * t.element_size(),
                            "nixl_device": t.device.index or 0} for name, t in tensors.items()}
            self.manifest = {"transaction_id": self.transition.plan.transaction_id,
                "topology_epoch": self.transition.topology_epoch, "plan_digest": _plan_digest(self.transition),
                "owner": self.owner.owner_id, "gpu_uuid": self.owner.device_identity, "ray_node_id": self.node,
                "agent_name": self.agent.name,
                "agent_metadata_b64": base64.b64encode(self.agent.get_agent_metadata()).decode(), "views": views,
                "transport_scope": "CUDA_NIXL_UCX" if self.device.type == "cuda" else "injected_CPU_test_only"}
            self.manifest["manifest_digest"] = digest(self.manifest)
            self.status = "published"
            return copy.deepcopy(self.manifest)
        except BaseException:
            self.status = "publication_in_doubt_keep_source_pins"
            raise

    def close_after_peer_receipts(self, receipts):
        if self.status != "published":
            raise ModelContextError("qwen8_published_weight_owner_required_for_close")
        expected = {(m.target.owner, m.target.shard): m for m in self.moves}
        actual = {}
        for receipt in receipts:
            if not isinstance(receipt, WeightReceipt):
                raise ModelContextError("qwen8_all_peer_weight_receipts_required_before_deregister")
            key = receipt.target.owner, receipt.target.shard
            if key not in expected or key in actual:
                raise ModelContextError("qwen8_exact_peer_receipt_coverage_required_before_deregister")
            validate_weight_receipt(self.transition.plan, expected[key], receipt)
            actual[key] = receipt
        if set(actual) != set(expected):
            raise ModelContextError("qwen8_all_peer_weight_receipts_required_before_deregister")
        for move in self.moves:
            _source_tensor(self.transition, self.owner, move)
        self.status = "closing"
        try:
            if self.registrations is not None:
                self.agent.deregister_memory(self.registrations, backends=["UCX"])
                self.registrations = None
            self.status = "closed_source_still_pinned"
            return {"status": self.status, "source_release_authorized": False}
        except BaseException:
            self.status = "publication_cleanup_requires_reconciliation"
            raise


class Qwen8WeightReceiver:
    """Fill retained, repacked and new dense/expert views; never bind the model."""

    def __init__(self, transition, evidence, source_report, owner, ray_node_id, device,
                 *, agent_factory=None, clock=time.monotonic, pause=time.sleep):
        self.transition, self.owner = transition, owner
        self.device, worker = _scope(transition, evidence, source_report, owner, ray_node_id, device, agent_factory)
        self.moves = tuple(m for m in transition.plan.moves if m.target.owner == owner.owner_id)
        if not self.moves:
            raise ModelContextError("qwen8_receiver_must_be_a_selected_target_not_unaffected_instance")
        self.factory, self.clock, self.pause = agent_factory or _agent, clock, pause
        self.planned_stage_bytes = dict(transition.stage_bytes_by_owner)[owner.owner_id]
        self.budget = worker["stage_budget_bytes"]
        self.status, self.targets, self.buffers, self.receipts = "new", {}, {}, []
        self.agent, self.registrations, self.handles, self.remotes = None, None, [], []
        self.all_transfers_done = False
        self.peer_bytes = self.local_repack_bytes = self.allocated_bytes = 0

    def _local_tensor(self, move):
        tensor = _source_tensor(self.transition, self.owner, move)
        if tensor.device != self.device:
            raise ModelContextError("qwen8_local_source_and_receiver_device_must_match")
        return tensor

    def prepare(self):
        import torch

        if self.status != "new":
            raise ModelContextError("qwen8_weight_receiver_prepare_cannot_be_replayed")
        self.status = "preparing"
        try:
            required = sum(m.target.shard.nbytes for m in self.moves if m.mode != "retain")
            layouts = {}
            for move in self.moves:
                if move.mode == "checkpoint" or move.source is None:
                    raise ModelContextError("qwen8_stage_checkpoint_fallback_forbidden")
                match = EXPERT.fullmatch(move.target.shard.name)
                if match:
                    if move.mode == "retain":
                        raise ModelContextError("qwen8_expert_packed_buffer_requires_explicit_repack")
                    layouts.setdefault(match[1], {}).setdefault(match[2], []).append(move)
            global_counts = {}
            for spec in self.transition.required_shards:
                if match := EXPERT.fullmatch(spec.name):
                    global_counts[match[1]] = max(global_counts.get(match[1], 0), int(match[3]) + 1)
            maps_bytes = sum(global_counts[name] * 4 for name in layouts)
            if required + maps_bytes > self.planned_stage_bytes:
                raise ModelContextError("qwen8_plan_stage_overhead_does_not_cover_expert_maps")
            if self.planned_stage_bytes > self.budget or (self.device.type == "cuda"
                    and self.planned_stage_bytes > torch.cuda.mem_get_info(self.device)[0]):
                raise ModelContextError("qwen8_observed_stage_budget_insufficient_before_allocation")
            for name, weights in layouts.items():
                self.buffers[name] = {}
                local_ids = None
                for weight, moves in sorted(weights.items()):
                    moves = sorted(moves, key=lambda m: int(EXPERT.fullmatch(m.target.shard.name)[3]))
                    ids = [int(EXPERT.fullmatch(m.target.shard.name)[3]) for m in moves]
                    if local_ids is not None and local_ids != ids:
                        raise ModelContextError("qwen8_packed_w13_w2_expert_maps_must_match")
                    local_ids = ids
                    spec = moves[0].target.shard
                    if any(m.target.shard.shape != spec.shape for m in moves):
                        raise ModelContextError("qwen8_uniform_expert_view_shape_required")
                    packed = torch.empty((len(moves), *spec.shape), dtype=torch.bfloat16, device=self.device)
                    self.buffers[name][weight] = packed
                    for slot, move in enumerate(moves):
                        self.targets[move.target.shard.name] = packed[slot]
                mapping = torch.full((global_counts[name],), -1, dtype=torch.int32, device=self.device)
                for slot, expert in enumerate(local_ids):
                    mapping[expert] = slot
                self.buffers[name]["expert_map"] = mapping
            for move in self.moves:
                name, spec = move.target.shard.name, move.target.shard
                if move.mode == "retain":
                    self.targets[name] = self._local_tensor(move)
                elif name not in self.targets:
                    self.targets[name] = torch.empty(spec.shape, dtype=torch.bfloat16, device=self.device)
                _tensor_check(self.targets[name], spec)
            self.allocated_bytes = required + maps_bytes
            self.status = "prepared"
            return {"status": self.status, "allocated_weight_and_map_bytes": self.allocated_bytes,
                    "planned_stage_bytes_including_reserved_overhead": self.planned_stage_bytes,
                    "active_model_rebound": False}
        except BaseException:
            self.status = "prepare_failed_no_transfer"
            raise

    def _manifest(self, owner, manifests):
        original = manifests.get(owner)
        value = copy.deepcopy(original) if isinstance(original, dict) else {}
        recorded = value.pop("manifest_digest", None)
        binding = next((b for b in self.transition.pool_bindings if b[0] == owner), None)
        if (recorded != digest(value) or value.get("plan_digest") != _plan_digest(self.transition)
                or value.get("transaction_id") != self.transition.plan.transaction_id
                or value.get("topology_epoch") != self.transition.topology_epoch
                or binding is None or (value.get("owner"), value.get("ray_node_id"), value.get("gpu_uuid"))
                   != binding[:3]
                or value.get("transport_scope") != ("CUDA_NIXL_UCX" if self.device.type == "cuda" else "injected_CPU_test_only")):
            raise ModelContextError("qwen8_native_source_manifest_plan_epoch_or_owner_mismatch")
        expected = {m.source.shard.name: m for m in self.transition.plan.moves
                    if m.mode == "peer" and m.source.owner == owner}
        views = value.get("views", {})
        if set(views) != set(expected):
            raise ModelContextError("qwen8_source_publication_view_coverage_mismatch")
        for name, view in views.items():
            if (type(view.get("address")) is not int or view["address"] <= 0
                    or type(view.get("nixl_device")) is not int or view["nixl_device"] < 0
                    or view.get("nbytes") != expected[name].source.shard.nbytes):
                raise ModelContextError("qwen8_source_publication_view_size_or_address_invalid")
        return value

    def stage(self, manifests, *, timeout_s):
        import math
        import torch

        if (self.status != "prepared" or type(timeout_s) not in (int, float)
                or not math.isfinite(timeout_s) or not 0 < timeout_s <= 30):
            raise ModelContextError("qwen8_prepared_receiver_and_bounded_transfer_duration_required")
        peers = sorted({m.source.owner for m in self.moves if m.mode == "peer"})
        # Validate every supplied source before initiating any READ.
        verified = {owner: self._manifest(owner, manifests) for owner in peers}
        for move in self.moves:
            if move.mode in ("retain", "local_repack"):
                self._local_tensor(move)
        self.status = "transferring"
        deadline = self.clock() + timeout_s  # Local duration, never a remote clock value.
        try:
            with torch.no_grad():
                for move in self.moves:
                    if move.mode == "local_repack":
                        self.targets[move.target.shard.name].copy_(self._local_tensor(move))
                        self.local_repack_bytes += move.target.shard.nbytes
                if peers:
                    self.agent = self.factory()
                    self.registrations = self.agent.register_memory(_registrations(
                        self.targets[m.target.shard.name] for m in self.moves if m.mode == "peer"), "VRAM", backends=["UCX"])
                for owner in peers:
                    if self.clock() >= deadline:
                        raise ModelContextError("qwen8_transfer_duration_exhausted_before_next_peer_READ")
                    manifest = verified[owner]
                    remote = self.agent.add_remote_agent(base64.b64decode(manifest["agent_metadata_b64"], validate=True))
                    self.remotes.append(remote)
                    verify_peer_agent_identity(remote, manifest["agent_name"])
                    local, source = [], []
                    for move in self.moves:
                        if move.mode != "peer" or move.source.owner != owner:
                            continue
                        tensor, view = self.targets[move.target.shard.name], manifest["views"][move.source.shard.name]
                        local.append((tensor.data_ptr(), move.target.shard.nbytes, tensor.device.index or 0))
                        source.append((view["address"], view["nbytes"], view["nixl_device"]))
                    handle = self.agent.initialize_xfer("READ", self.agent.get_xfer_descs(local, "VRAM"),
                        self.agent.get_xfer_descs(source, "VRAM"), remote, backends=["UCX"])
                    self.handles.append(handle)
                    self.agent.transfer(handle)
                    while True:
                        state = self.agent.check_xfer_state(handle)
                        if state == "DONE":
                            if self.clock() >= deadline:
                                raise ModelContextError("qwen8_READ_completed_after_deadline_keep_buffers")
                            break
                        if state != "PROC" or self.clock() >= deadline:
                            raise ModelContextError("qwen8_peer_READ_not_completed_no_automatic_release:" + state)
                        self.pause(.001)
                    self.peer_bytes += sum(row[1] for row in local)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            self.all_transfers_done = True
        except BaseException:
            self.status = "transport_in_doubt_keep_all_buffers_and_sources"
            raise
        self.status = "verifying"
        try:
            for move in self.moves:
                tensor = self.targets[move.target.shard.name]
                receipt = WeightReceipt(self.transition.plan.transaction_id, move.target, move.mode,
                    move.source.owner, move.source.allocation, allocation_identity(self.owner.owner_id, tensor),
                    tensor_digest(tensor), 0, True)
                validate_weight_receipt(self.transition.plan, move, receipt)
                self.receipts.append(receipt)
        except BaseException:
            self.status = "verification_failed_source_unchanged"
            raise
        self._cleanup_completed_transport()
        self.status = "staged"
        return {"status": self.status, "transaction_id": self.transition.plan.transaction_id,
            "owner": self.owner.owner_id, "peer_received_bytes": self.peer_bytes,
            "local_repack_bytes": self.local_repack_bytes, "local_receipts": [asdict(r) for r in self.receipts],
            "transport_scope": "CUDA_NIXL_UCX" if self.device.type == "cuda" else "injected_CPU_test_only",
            "active_model_rebound": False, "checkpoint_fallback_used": False,
            "source_release_authorized": False, "gpu_transition_verified": False, "formal_ready": False}

    def _cleanup_completed_transport(self):
        if not self.all_transfers_done:
            raise ModelContextError("qwen8_transfer_completion_required_before_deregister")
        try:
            while self.handles:
                self.agent.release_xfer_handle(self.handles[-1])
                self.handles.pop()
            if self.registrations is not None:
                self.agent.deregister_memory(self.registrations, backends=["UCX"])
                self.registrations = None
            while self.remotes:
                self.agent.remove_remote_agent(self.remotes[-1])
                self.remotes.pop()
        except BaseException:
            self.status = "completed_transport_cleanup_requires_reconciliation"
            raise

    def discard(self):
        if self.status not in ("prepared", "prepare_failed_no_transfer", "staged", "verification_failed_source_unchanged"):
            raise ModelContextError("qwen8_cannot_discard_buffers_while_transport_is_uncertain")
        if self.status == "verification_failed_source_unchanged":
            self._cleanup_completed_transport()
        self.targets.clear()
        self.buffers.clear()
        self.status = "discarded_source_unchanged"
        return {"status": self.status, "source_release_authorized": False, "active_model_rebound": False}
