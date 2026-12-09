"""Quiescent EP4-to-EP3 weight staging on retained workers.

Prepare allocates destination expert buffers without rebinding the active model.
Stage uses the OLD four-rank process group and sends only peer-owned shards.
It does not rebuild communicators, install model metadata, migrate KV, or report
an inference-ready resize. No checkpoint or replacement engine is used.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict

from sllm.spot.model_context import (
    ModelContextError, ModelContextPlan, RequiredShard, WeightReceipt,
    model_context_plan_from_wire, model_context_plan_to_wire,
    plan_model_context, residents_from_runtime_inventory,
    validate_weight_receipt,
)
from sllm.vllm_model_context import allocation_identity, tensor_digest


_EXPERT = re.compile(r"^(.*)\.(w13_weight|w2_weight)/logical-expert:(\d+)$")


def build_ep4_to_ep3_weight_plan(report, transaction_id):
    """First diagnostic: linear placement, retaining old ranks 0/1/2.

    Arbitrary departing ranks and online device remapping need frontend rank
    identity handling and are deliberately not inferred here.
    """
    rows = residents_from_runtime_inventory(report, 4)
    workers = sorted(report["workers"], key=lambda w: w["data_parallel_rank"])
    if ([w["data_parallel_rank"] for w in workers] != [0, 1, 2, 3]
            or any(w.get("data_parallel_size") != 4 or not w.get("pinned") for w in workers)
            or len({w.get("snapshot_id") for w in workers}) != 1):
        raise ModelContextError("pinned_four_rank_inventory_required")
    rank_owners = [w["owner"] for w in workers]
    survivors = rank_owners[:3]
    devices = {w["owner"]:w["device"] for w in workers}
    canonical = {}
    for row in rows:
        existing = canonical.setdefault(row.shard.name, row)
        if existing.shard != row.shard or existing.digest != row.digest:
            raise ModelContextError("replicated_model_shard_identity_mismatch")
    experts = {}
    for name in canonical:
        match = _EXPERT.fullmatch(name)
        if match:
            experts.setdefault(match[1], set()).add(int(match[3]))
    if not experts or any(sorted(ids) != list(range(len(ids))) or len(ids) % 12
                          for ids in experts.values()):
        raise ModelContextError("complete_even_ep4_ep3_expert_coverage_required")
    targets, repack = [], []
    for name, row in sorted(canonical.items()):
        match = _EXPERT.fullmatch(name)
        owners = ([survivors[int(match[3]) // (len(experts[match[1]]) // 3)]]
                  if match else survivors)
        for owner in owners:
            targets.append(RequiredShard(row.shard, owner, devices[owner], row.digest))
            if match:
                repack.append((owner, row.shard))
    plan = plan_model_context(transaction_id, rows, targets, rank_owners,
                              repack_shards=repack)
    return plan, rank_owners, workers[0]["snapshot_id"]


class RetainedEPWeightStager:
    """Real tensor buffers/transport; never installs them on the live model."""

    def __init__(self, *, model, owner, snapshot_id: str,
                 plan: ModelContextPlan, rank_owners, group, stage_budget_bytes: int):
        import torch
        import torch.distributed as dist

        self.torch, self.dist, self.group = torch, dist, group
        self.plan, self.owner = plan, owner
        self.rank_owners = tuple(rank_owners)
        self.rank = dist.get_rank(group)
        if (dist.get_world_size(group) != 4 or len(self.rank_owners) != 4
                or len(set(self.rank_owners)) != 4
                or self.rank_owners[self.rank] != owner.owner_id
                or {m.target.owner for m in plan.moves} != set(self.rank_owners[:3])):
            raise ModelContextError("ep4_to_ep3_old_rank_identity_mismatch")
        if type(stage_budget_bytes) is not int or stage_budget_bytes < 0:
            raise ModelContextError("observed_staging_budget_required")
        if snapshot_id not in owner.pins:
            raise ModelContextError("pinned_model_snapshot_required")
        self.sources = owner.pins[snapshot_id]
        self.targets, self.buffers = {}, {}
        self.status = "preparing"
        self.sent_bytes = self.received_bytes = self.local_repack_bytes = 0
        self.receipts = []
        modules = dict(model.named_modules())
        layouts = {}
        for move in plan.moves:
            if move.mode == "checkpoint" or move.source.owner not in self.rank_owners:
                raise ModelContextError("staging_requires_live_old_group_weight_sources")
            match = _EXPERT.fullmatch(move.target.shard.name)
            if match:
                module = modules.get(match[1])
                if (module is None or getattr(module, "enable_eplb", False)
                        or getattr(module, "num_fused_shared_experts", 0)
                        or getattr(module, "rocm_aiter_fmoe_enabled", False)):
                    raise ModelContextError("unsupported_retained_moe_layout")
                layouts[match[1]] = module
                if move.target.owner == owner.owner_id and move.mode == "retain":
                    raise ModelContextError("grown_expert_buffers_require_local_repack")
            elif move.mode != "retain":
                raise ModelContextError("nonrouted_weights_must_remain_on_survivors")
            if move.source.owner == owner.owner_id:
                tensor = self.sources.get(move.source.shard.name)
                if tensor is None or allocation_identity(owner.owner_id, tensor) != move.source.allocation:
                    raise ModelContextError("source_allocation_changed_since_inventory")
                self._check_tensor(tensor, move.source.shard)

        local_layouts = {}
        required_bytes = 0
        for name, module in layouts.items():
            count = int(module.global_num_experts)
            if count % 12:
                raise ModelContextError("even_ep4_ep3_partition_required")
            ids_by_weight = {}
            for weight_name in ("w13_weight", "w2_weight"):
                moves = [m for m in plan.moves
                         if m.target.shard.name.startswith(f"{name}.{weight_name}/logical-expert:")]
                ids = [int(_EXPERT.fullmatch(m.target.shard.name)[3]) for m in moves]
                if sorted(ids) != list(range(count)):
                    raise ModelContextError("target_expert_weight_coverage_invalid")
                local = sorted(int(_EXPERT.fullmatch(m.target.shard.name)[3]) for m in moves
                               if m.target.owner == owner.owner_id)
                ids_by_weight[weight_name] = local
                weight = getattr(module, weight_name)
                if (not weight.is_contiguous() or str(weight.dtype) not in
                        {"torch.bfloat16", "torch.float16", "torch.float32"}):
                    raise ModelContextError("unquantized_contiguous_expert_weights_required")
                if local:
                    if len(local) != count // 3:
                        raise ModelContextError("uneven_target_expert_partition")
                    required_bytes += len(local) * weight[0].numel() * weight.element_size()
            if ids_by_weight["w13_weight"] != ids_by_weight["w2_weight"]:
                raise ModelContextError("w13_w2_expert_ownership_mismatch")
            if ids_by_weight["w13_weight"]:
                required_bytes += module.expert_map.numel() * module.expert_map.element_size()
                local_layouts[name] = (module, ids_by_weight["w13_weight"])
        if required_bytes > stage_budget_bytes:
            raise ModelContextError("expert_staging_peak_memory_budget_exceeded")
        if any(m.target.owner == owner.owner_id and m.target.shard.name not in self.sources
               and _EXPERT.fullmatch(m.target.shard.name) is None for m in plan.moves):
            raise ModelContextError("survivor_nonrouted_model_context_missing")

        device = next(iter(self.sources.values())).device
        if any(tensor.device != device for tensor in self.sources.values()):
            raise ModelContextError("mixed_or_offloaded_model_storage_not_supported")
        if device.type == "cuda":
            if str(dist.get_backend(group)).lower() != "nccl":
                raise ModelContextError("cuda_staging_requires_nccl_old_group")
            if required_bytes > torch.cuda.mem_get_info(device)[0]:
                raise ModelContextError("observed_cuda_staging_memory_insufficient")
        elif device.type != "cpu" or str(dist.get_backend(group)).lower() != "gloo":
            raise ModelContextError("unsupported_staging_transport_device")
        self.required_stage_bytes = required_bytes
        with torch.no_grad():
            for name, (module, ids) in local_layouts.items():
                buffers = {}
                for weight_name in ("w13_weight", "w2_weight"):
                    old = getattr(module, weight_name)
                    new = old.new_empty((len(ids), *old.shape[1:]))
                    buffers[weight_name] = new
                    for slot, expert in enumerate(ids):
                        self.targets[f"{name}.{weight_name}/logical-expert:{expert}"] = new[slot]
                new_map = torch.full_like(module.expert_map, -1)
                for slot, expert in enumerate(ids):
                    new_map[expert] = slot
                buffers["expert_map"] = new_map
                self.buffers[name] = buffers
            for move in plan.moves:
                if move.target.owner == owner.owner_id and move.mode == "retain":
                    self.targets[move.target.shard.name] = self.sources[move.target.shard.name]
            for move in plan.moves:
                if move.target.owner == owner.owner_id:
                    self._check_tensor(self.targets[move.target.shard.name], move.target.shard)
        self.status = "prepared"

    @staticmethod
    def _check_tensor(tensor, spec):
        if (tuple(tensor.shape) != spec.shape or str(tensor.dtype) != spec.dtype
                or tensor.numel() * tensor.element_size() != spec.nbytes
                or not tensor.is_contiguous()):
            raise ModelContextError("model_tensor_differs_from_transfer_spec")

    def stage(self):
        """Every old rank must enter once, only after all ranks prepared."""
        if self.status != "prepared":
            raise ModelContextError("weight_stage_cannot_be_replayed")
        torch, dist = self.torch, self.dist
        payload = {"plan":model_context_plan_to_wire(self.plan), "rank_owners":self.rank_owners}
        fingerprint = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        all_fingerprints = [None] * 4
        try:
            dist.all_gather_object(all_fingerprints, fingerprint, group=self.group)
        except BaseException:
            self.status = "transport_failed"
            raise
        if len(set(all_fingerprints)) != 1:
            self.status = "rejected"
            raise ModelContextError("old_ranks_disagree_on_weight_stage_plan")
        self.status = "transferring"
        try:
            with torch.no_grad():
                for move in self.plan.moves:
                    source_rank = self.rank_owners.index(move.source.owner)
                    target_rank = self.rank_owners.index(move.target.owner)
                    name = move.target.shard.name
                    if move.mode == "local_repack" and target_rank == self.rank:
                        self.targets[name].copy_(self.sources[name])
                        self.local_repack_bytes += move.target.shard.nbytes
                    elif move.mode == "peer":
                        if source_rank == self.rank:
                            dist.send(self.sources[name], dst=dist.get_global_rank(self.group, target_rank),
                                      group=self.group)
                            self.sent_bytes += move.target.shard.nbytes
                        elif target_rank == self.rank:
                            dist.recv(self.targets[name], src=dist.get_global_rank(self.group, source_rank),
                                      group=self.group)
                            self.received_bytes += move.target.shard.nbytes
            # Each rank must report local validation errors collectively; one
            # failed hash must not strand its peers inside the final gather.
            error = None
            try:
                for move in self.plan.moves:
                    if move.target.owner == self.owner.owner_id:
                        tensor = self.targets[move.target.shard.name]
                        receipt = WeightReceipt(self.plan.transaction_id, move.target, move.mode,
                                                move.source.owner, move.source.allocation,
                                                allocation_identity(self.owner.owner_id, tensor),
                                                tensor_digest(tensor), 0, True)
                        validate_weight_receipt(self.plan, move, receipt)
                        self.receipts.append(receipt)
            except Exception as exc:
                error = str(exc)
            reports = [None] * 4
            dist.all_gather_object(
                reports, {"owner": self.owner.owner_id, "error": error}, group=self.group)
            if any(row["error"] for row in reports):
                self.status = "verification_failed"
                raise ModelContextError("staged_weight_verification_failed:" + str(reports))
        except BaseException:
            if self.status != "verification_failed":
                self.status = "transport_failed"
            raise
        self.status = "staged"
        return {"status":self.status, "transaction_id":self.plan.transaction_id,
                "owner":self.owner.owner_id, "sent_bytes":self.sent_bytes,
                "received_bytes":self.received_bytes, "local_repack_bytes":self.local_repack_bytes,
                "stage_buffer_bytes":self.required_stage_bytes,
                "local_receipts":[asdict(r) for r in self.receipts],
                "active_model_rebound":False, "checkpoint_fallback_used":False,
                "checkpoint_io_measured":False,
                "inference_ready":False, "gpu_resize_verified":False,
                "scope":"weight_staging_only_not_communicator_or_kv_commit"}

    def abort(self):
        if self.status == "bound_pending_commit":
            raise ModelContextError("bound_expert_storage_requires_rollback_before_abort")
        if self.status in {"transport_failed", "transferring", "runtime_reconciliation_required"}:
            raise ModelContextError("broken_transport_requires_worker_reconciliation")
        self.targets.clear()
        self.buffers.clear()
        self.status = "aborted"
        return {"status":"aborted", "active_model_rebound":False,
                "source_snapshot_still_pinned":True}


def prepare_worker_weight_stage(worker, payload, rank_owners, snapshot_id, reserve_bytes):
    """Called only through the EngineCore's explicit quiescent barrier."""
    import torch
    from vllm.distributed.parallel_state import get_ep_group

    config = worker.vllm_config.parallel_config
    if (config.tensor_parallel_size != 1 or config.pipeline_parallel_size != 1
            or config.data_parallel_size != 4 or config.enable_eplb
            or getattr(worker.vllm_config.model_config, "quantization", None) is not None
            or worker.device is None or worker.device.type != "cuda"):
        raise ModelContextError("retained_stage_requires_unquantized_tp1_pp1_dp4_cuda")
    if type(reserve_bytes) is not int or reserve_bytes < 0:
        raise ModelContextError("explicit_nonnegative_staging_reserve_required")
    if getattr(worker, "_spotserve_retained_ep_stage", None) is not None:
        raise ModelContextError("previous_weight_stage_must_be_reconciled")
    owner = getattr(worker, "_spotserve_model_context", None)
    if owner is None:
        raise ModelContextError("pinned_model_owner_required")
    budget = max(0, int(torch.cuda.mem_get_info(worker.device)[0]) - reserve_bytes)
    stage = RetainedEPWeightStager(model=worker.get_model(), owner=owner,
                                   snapshot_id=snapshot_id,
                                   plan=model_context_plan_from_wire(payload),
                                   rank_owners=rank_owners, group=get_ep_group().device_group,
                                   stage_budget_bytes=budget)
    worker._spotserve_retained_ep_stage = stage
    return {"status":"prepared", "transaction_id":stage.plan.transaction_id,
            "owner":owner.owner_id, "stage_buffer_bytes":stage.required_stage_bytes,
            "observed_stage_budget_bytes":budget, "active_model_rebound":False}


def stage_worker_weights(worker, transaction_id):
    stage = getattr(worker, "_spotserve_retained_ep_stage", None)
    if stage is None or stage.plan.transaction_id != transaction_id:
        raise ModelContextError("prepared_weight_stage_transaction_required")
    try:
        return stage.stage()
    except Exception as exc:
        # The caller distinguishes collective verification rejection (safe to
        # abort) from broken/ambiguous transport (keep admission closed/pins).
        return {"status":stage.status, "transaction_id":transaction_id,
                "owner":stage.owner.owner_id, "error":str(exc),
                "inference_ready":False, "active_model_rebound":False}


def abort_worker_weight_stage(worker, transaction_id):
    stage = getattr(worker, "_spotserve_retained_ep_stage", None)
    if stage is None:
        return {"status":"not_prepared", "transaction_id":transaction_id}
    if stage.plan.transaction_id != transaction_id:
        raise ModelContextError("cannot_abort_another_weight_stage")
    result = stage.abort()
    del worker._spotserve_retained_ep_stage
    return {**result, "transaction_id":transaction_id}
