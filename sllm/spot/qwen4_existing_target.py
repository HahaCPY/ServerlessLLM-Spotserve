"""Opt-in four-GPU weight plan for two already-loaded EP2 instances.

This is not the EP1-to-new-EP2 peer-loader path. B retains its own allocations;
no checkpoint, engine, GPU reservation or transfer is created here. The caller
must supply complete model requirements and pinned, content-verified native
inventories. Completeness is relative to that declared model manifest, not
inferred from matching A/B subsets. Inventory collection is outside this module.

This plan does not authorize source release. Native EP2 source fencing, KV
receiver acknowledgement, routing publication and physical retirement must be
connected before a caller may execute its releases. No formal-ready override.
Nothing imports this module in the existing eight-GPU serving path.
"""

from dataclasses import dataclass

from sllm.spot.model_context import (
    ModelContextError,
    ModelContextPlan,
    RequiredShard,
    ResidentShard,
    Shard,
    plan_model_context,
    residents_from_runtime_inventory,
)
from sllm.spot.resident_peer_plan import EXPERT


def _requirements(required_shards):
    rows = tuple(required_shards)
    if (not rows or any(not isinstance(row, Shard) for row in rows)
            or len({row.name for row in rows}) != len(rows)
            or len({row.revision for row in rows}) != 1
            or any(row.dtype != "torch.bfloat16" or row.layout != "contiguous" for row in rows)):
        raise ModelContextError("qwen4_complete_unique_BF16_model_requirements_required")
    expected = {row.name: row for row in rows}
    groups = {}
    for name in expected:
        match = EXPERT.fullmatch(name)
        if match:
            groups.setdefault((match[1], match[2]), set()).add(int(match[3]))
    if not groups or not any(EXPERT.fullmatch(name) is None for name in expected):
        raise ModelContextError("qwen4_routed_and_nonrouted_requirements_required")
    for (layer, weight), ids in groups.items():
        other = "w2_weight" if weight == "w13_weight" else "w13_weight"
        if (len(ids) % 2 or ids != set(range(len(ids)))
                or groups.get((layer, other)) != ids):
            raise ModelContextError("qwen4_complete_paired_EP2_expert_requirements_required")
    return expected, groups


def _inventory(report, expected, groups):
    workers = report.get("workers", [])
    if (type(report.get("worker_count")) is not int or report["worker_count"] != 2
            or len(workers) != 2
            or any(type(w.get("data_parallel_size")) is not int
                   or w["data_parallel_size"] != 2
                   or type(w.get("data_parallel_rank")) is not int for w in workers)
            or {w["data_parallel_rank"] for w in workers} != {0, 1}):
        raise ModelContextError("qwen4_two_native_EP2_rank_inventories_required")
    if any(w.get("pinned") is not True or not w.get("snapshot_id")
           or w.get("owner_lifetime") != "worker_process"
           or w.get("shard_count") != len(w.get("shards", [])) for w in workers):
        raise ModelContextError("qwen4_pinned_complete_worker_inventory_required")
    residents = residents_from_runtime_inventory(report, 2)
    if len({w["device"] for w in workers}) != 2:
        raise ModelContextError("qwen4_distinct_GPU_owners_required")
    owners = {w["owner"]: [] for w in workers}
    for row in residents:
        if expected.get(row.shard.name) != row.shard:
            raise ModelContextError("qwen4_runtime_shard_not_in_model_requirements:" + row.shard.name)
        owners[row.owner].append(row)
    seen = {}
    dense = {name for name in expected if EXPERT.fullmatch(name) is None}
    for rows in owners.values():
        names = {row.shard.name for row in rows}
        if len(names) != len(rows) or {n for n in names if EXPERT.fullmatch(n) is None} != dense:
            raise ModelContextError("qwen4_nonrouted_replica_coverage_incomplete")
        for (layer, weight), ids in groups.items():
            own = {int(m[3]) for name in names
                   if (m := EXPERT.fullmatch(name)) and (m[1], m[2]) == (layer, weight)}
            other = "w2_weight" if weight == "w13_weight" else "w13_weight"
            paired = {int(m[3]) for name in names
                      if (m := EXPERT.fullmatch(name)) and (m[1], m[2]) == (layer, other)}
            if len(own) != len(ids) // 2 or own != paired:
                raise ModelContextError("qwen4_local_expert_partition_incomplete")
        for row in rows:
            seen.setdefault(row.shard.name, []).append(row)
    if set(seen) != set(expected):
        raise ModelContextError("qwen4_instance_model_coverage_incomplete")
    for name, copies in seen.items():
        if len(copies) != (1 if EXPERT.fullmatch(name) else 2):
            raise ModelContextError("qwen4_instance_shard_copy_coverage_invalid")
        if len({row.digest for row in copies}) != 1:
            raise ModelContextError("qwen4_instance_replicated_weight_digest_mismatch")
    bindings = tuple(sorted((w["data_parallel_rank"], w["owner"], w["device"], w["snapshot_id"])
                            for w in workers))
    return tuple(sorted(residents, key=lambda r: (r.owner, r.shard.name))), bindings


@dataclass(frozen=True)
class ExistingEp2TargetPlan:
    """Immutable allocation evidence; not a KV receipt or release permission."""

    plan: ModelContextPlan
    required_shards: tuple[Shard, ...]
    target_allocations: tuple[ResidentShard, ...]
    target_bindings: tuple[tuple, ...]

    def verify_target_unchanged(self, current_report):
        expected, groups = _requirements(self.required_shards)
        current, bindings = _inventory(current_report, expected, groups)
        if current != self.target_allocations or bindings != self.target_bindings:
            raise ModelContextError("qwen4_existing_target_owner_allocation_or_content_changed")


def plan_existing_ep2_target(transaction_id, source_report, target_report, *, required_shards):
    """Validate both declared model replicas, then retain B; only A is releasable.

    Expert maps may differ between instances. Every declared routed shard must
    appear once per instance; every non-routed shard must appear on both ranks.
    No peer-load provenance is required for an independently loaded target.
    Physical identities must come from native worker evidence, not cuda indices.
    """
    expected, groups = _requirements(required_shards)
    source, source_bindings = _inventory(source_report, expected, groups)
    target, target_bindings = _inventory(target_report, expected, groups)
    if (len({b[1] for b in (*source_bindings, *target_bindings)}) != 4
            or len({b[2] for b in (*source_bindings, *target_bindings)}) != 4):
        raise ModelContextError("qwen4_four_distinct_worker_and_GPU_owners_required")
    source_content = {row.shard.name: row.digest for row in source}
    if any(row.digest != source_content[row.shard.name] for row in target):
        raise ModelContextError("qwen4_source_target_weight_content_mismatch")
    requirements = tuple(RequiredShard(row.shard, row.owner, row.device, row.digest) for row in target)
    plan = plan_model_context(transaction_id, (*source, *target), requirements,
                              [b[1] for b in (*source_bindings, *target_bindings)])
    if (any(move.mode != "retain" for move in plan.moves)
            or set(plan.releases) != set(source)):
        raise ModelContextError("qwen4_existing_target_must_retain_only_target_allocations")
    return ExistingEp2TargetPlan(plan, tuple(expected.values()), target, target_bindings)
