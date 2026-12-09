"""Eight one-GPU Ray-node planning boundary, not a serving transition executor.

Inputs must be actual per-job resource/owner evidence and a complete declared
logical model manifest. No hostname, historical node ID or physical-host count
is inferred. The affected instance alone supplies resident weights; other
instances' GPUs are excluded even when they contain a matching model replica.
This neither creates an engine nor authorizes KV handoff or source release.
"""

from dataclasses import dataclass

from sllm.spot.model_context import (
    ModelContextError, ModelContextPlan, Shard, map_context_devices,
    plan_model_context, residents_from_runtime_inventory,
)
from sllm.spot.resident_peer_plan import EXPERT


def _manifest(required_shards):
    specs = tuple(required_shards)
    if (not specs or any(not isinstance(s, Shard) for s in specs)
            or len({s.name for s in specs}) != len(specs)
            or len({s.revision for s in specs}) != 1
            or any(s.dtype != "torch.bfloat16" or s.layout != "contiguous" for s in specs)):
        raise ModelContextError("qwen8_complete_unique_BF16_logical_model_manifest_required")
    expected, groups = {s.name: s for s in specs}, {}
    for name in expected:
        if match := EXPERT.fullmatch(name):
            groups.setdefault((match[1], match[2]), set()).add(int(match[3]))
    if not groups or not any(EXPERT.fullmatch(name) is None for name in expected):
        raise ModelContextError("qwen8_routed_and_nonrouted_model_manifest_required")
    for (layer, weight), ids in groups.items():
        other = "w2_weight" if weight == "w13_weight" else "w13_weight"
        if ids != set(range(len(ids))) or groups.get((layer, other)) != ids:
            raise ModelContextError("qwen8_complete_paired_expert_manifest_required")
    return expected, groups


def _source(report, expected, groups):
    size, workers = report.get("worker_count"), report.get("workers", [])
    if (type(size) is not int or size not in (2, 3, 4) or len(workers) != size
            or any(type(w.get("data_parallel_rank")) is not int
                   or type(w.get("data_parallel_size")) is not int
                   or w["data_parallel_size"] != size for w in workers)
            or {w["data_parallel_rank"] for w in workers} != set(range(size))):
        raise ModelContextError("qwen8_source_requires_complete_native_EP2_EP3_or_EP4_ranks")
    if (len({w.get("device") for w in workers}) != size
            or any(w.get("pinned") is not True or not w.get("snapshot_id")
                   or w.get("owner_lifetime") != "worker_process"
                   or w.get("shard_count") != len(w.get("shards", [])) for w in workers)):
        raise ModelContextError("qwen8_pinned_distinct_native_source_GPU_inventories_required")
    rows = residents_from_runtime_inventory(report, size)
    dense = {n for n in expected if EXPERT.fullmatch(n) is None}
    by_owner, seen = {w["owner"]: [] for w in workers}, {}
    for row in rows:
        if expected.get(row.shard.name) != row.shard:
            raise ModelContextError("qwen8_source_shard_not_in_declared_model_manifest")
        by_owner[row.owner].append(row)
        seen.setdefault(row.shard.name, []).append(row)
    for owned in by_owner.values():
        names = {r.shard.name for r in owned}
        if {n for n in names if EXPERT.fullmatch(n) is None} != dense:
            raise ModelContextError("qwen8_attention_shared_and_other_dense_coverage_incomplete")
        for (layer, weight), ids in groups.items():
            local = {int(m[3]) for n in names
                     if (m := EXPERT.fullmatch(n)) and (m[1], m[2]) == (layer, weight)}
            other = "w2_weight" if weight == "w13_weight" else "w13_weight"
            paired = {int(m[3]) for n in names
                      if (m := EXPERT.fullmatch(n)) and (m[1], m[2]) == (layer, other)}
            if len(ids) % size or len(local) != len(ids) // size or local != paired:
                raise ModelContextError("qwen8_source_expert_partition_incomplete")
    if (set(seen) != set(expected)
            or any(len(copies) != (1 if EXPERT.fullmatch(name) else size)
                   or len({r.digest for r in copies}) != 1 for name, copies in seen.items())):
        raise ModelContextError("qwen8_source_full_model_copy_or_digest_coverage_invalid")
    bindings = tuple(sorted((w["data_parallel_rank"], w["owner"], w["device"], w["snapshot_id"])
                            for w in workers))
    return tuple(sorted(rows, key=lambda r: (r.owner, r.shard.name))), bindings


def _pool(evidence):
    epoch, workers = evidence.get("topology_epoch"), evidence.get("workers", [])
    if not isinstance(epoch, str) or not epoch or len(workers) != 8:
        raise ModelContextError("qwen8_current_epoch_and_exact_eight_worker_evidence_required")
    for worker in workers:
        if (any(not isinstance(worker.get(k), str) or not worker[k]
                for k in ("owner", "ray_node_id", "gpu_uuid"))
                or worker.get("state") != "ALIVE"
                or type(worker.get("GPU_capacity")) not in (int, float)
                or worker["GPU_capacity"] != 1
                or type(worker.get("CPU_capacity")) not in (int, float) or not worker["CPU_capacity"] >= 1
                or type(worker.get("stage_budget_bytes")) is not int or worker["stage_budget_bytes"] < 0
                or type(worker.get("target_eligible")) is not bool
                or type(worker.get("source_readable")) is not bool
                or (worker.get("instance_id") is not None
                    and (not isinstance(worker["instance_id"], str) or not worker["instance_id"]))):
            raise ModelContextError("qwen8_native_owner_node_GPU_and_observed_stage_budget_required")
    if any(len({w[k] for w in workers}) != 8 for k in ("owner", "ray_node_id", "gpu_uuid")):
        raise ModelContextError("qwen8_eight_distinct_one_GPU_Ray_nodes_required")
    # Kubernetes node/physical-host evidence may remain unknown. Distinct Ray
    # nodes never establish distinct physical machines; this plan is agnostic.
    bindings = tuple(sorted((w["owner"], w["ray_node_id"], w["gpu_uuid"], w.get("instance_id"),
                             w["state"], w["GPU_capacity"], w["CPU_capacity"], w["target_eligible"], w["source_readable"],
                             w.get("pod_uid"), w.get("kubernetes_node"), w.get("physical_host_identity"))
                            for w in workers))
    return epoch, {w["owner"]: w for w in workers}, bindings


@dataclass(frozen=True)
class Qwen8TransitionPlan:
    plan: ModelContextPlan
    required_shards: tuple[Shard, ...]
    source_allocations: tuple
    source_bindings: tuple
    topology_epoch: str
    pool_bindings: tuple
    target_assignment: tuple[tuple[str, str], ...]
    stage_bytes_by_owner: tuple[tuple[str, int], ...]
    protected_instances: tuple[str, ...]

    def verify_before_staging(self, evidence, source_report):
        """Revalidate evidence; never wait, repair placement or expand demand."""
        epoch, pool, bindings = _pool(evidence)
        if epoch != self.topology_epoch or bindings != self.pool_bindings:
            raise ModelContextError("qwen8_topology_epoch_or_worker_ownership_changed_replan_required")
        expected, groups = _manifest(self.required_shards)
        rows, source_bindings = _source(source_report, expected, groups)
        if rows != self.source_allocations or source_bindings != self.source_bindings:
            raise ModelContextError("qwen8_source_owner_content_or_allocation_changed")
        if any(pool[owner]["stage_budget_bytes"] < needed for owner, needed in self.stage_bytes_by_owner):
            raise ModelContextError("qwen8_observed_staging_headroom_no_longer_sufficient")


def plan_qwen8_transition(transaction_id, source_instance_id, source_report, evidence, *,
                          required_shards, target_ep_size, stage_overhead_bytes):
    """Plan a single affected instance using <=8 existing one-GPU Ray nodes.

    All source/target expert maps are described by logical shard identities.
    Target slots follow native linear EP partitioning. Every routed weight is
    conservatively repacked into a new buffer; exact pointer retention is used
    only for compatible non-routed weights. Free bytes must already exclude
    ordinary KV/workspace use; overhead explicitly covers candidate KV/maps/
    transfer workspaces. These declarations still need runtime verification.
    """
    if (not isinstance(transaction_id, str) or not transaction_id
            or not isinstance(source_instance_id, str) or not source_instance_id
            or type(target_ep_size) is not int or target_ep_size not in (2, 3, 4)):
        raise ModelContextError("qwen8_explicit_transaction_instance_and_supported_target_EP_required")
    expected, groups = _manifest(required_shards)
    rows, source_bindings = _source(source_report, expected, groups)
    epoch, pool, pool_bindings = _pool(evidence)
    source_owners = {b[1] for b in source_bindings}
    if (source_owners != {o for o, w in pool.items() if w["instance_id"] == source_instance_id}
            or any(pool.get(owner, {}).get("gpu_uuid") != device
                   or pool[owner]["source_readable"] is not True for _, owner, device, _ in source_bindings)):
        raise ModelContextError("qwen8_source_membership_GPU_or_live_copy_mismatch")
    eligible = {o: w for o, w in pool.items()
                if w["target_eligible"] and w["instance_id"] in (None, source_instance_id)}
    if len(eligible) < target_ep_size:
        raise ModelContextError("qwen8_insufficient_unprotected_eligible_GPU_workers_no_new_demand")
    if any(len(ids) % target_ep_size for ids in groups.values()):
        raise ModelContextError("qwen8_target_EP_does_not_evenly_partition_experts")
    digests = {r.shard.name: r.digest for r in rows}
    positions = {}
    for rank in range(target_ep_size):
        needs = []
        for name, spec in expected.items():
            match = EXPERT.fullmatch(name)
            if match:
                ids = groups[match[1], match[2]]
                width = len(ids) // target_ep_size
                if not rank * width <= int(match[3]) < (rank + 1) * width:
                    continue
            needs.append((spec, digests[name]))
        positions[str(rank)] = tuple(needs)
    if (set(stage_overhead_bytes) != set(positions)
            or any(type(v) is not int or v < 0 for v in stage_overhead_bytes.values())):
        raise ModelContextError("qwen8_explicit_per_rank_KV_and_transfer_overhead_required")
    repacked = {spec for name, spec in expected.items() if EXPERT.fullmatch(name)}
    targets, mapping = map_context_devices(positions, rows,
        {o: w["gpu_uuid"] for o, w in eligible.items()},
        {o: w["stage_budget_bytes"] for o, w in eligible.items()},
        repack_shards=repacked, stage_overhead_bytes=stage_overhead_bytes)
    plan = plan_model_context(transaction_id, rows, targets, source_owners,
        repack_shards={(t.owner, t.shard) for t in targets if t.shard in repacked})
    if plan.checkpoint_bytes or any(m.source.owner not in source_owners for m in plan.moves):
        raise ModelContextError("qwen8_transition_must_use_affected_instance_live_weights_only")
    protected = tuple(sorted({w["instance_id"] for w in pool.values()
                              if w["instance_id"] not in (None, source_instance_id)}))
    return Qwen8TransitionPlan(plan, tuple(expected.values()), rows, source_bindings,
        epoch, pool_bindings, tuple(sorted(mapping["assignment"].items())),
        tuple(sorted(mapping["stage_bytes_by_owner"].items())), protected)
