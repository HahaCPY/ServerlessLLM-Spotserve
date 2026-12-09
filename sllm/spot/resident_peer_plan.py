"""Strict target requirements for an existing full GPU model replica.

This is the joining-worker case: target GPUs have no resident allocations to
reuse. Existing owners stay intact. Transport must fill every required routed
and non-routed shard from a verified live peer; checkpoint fallback is absent.
"""

import re

from sllm.spot.model_context import (
    ModelContextError, RequiredShard, Shard, plan_model_context,
    residents_from_runtime_inventory,
)

EXPERT = re.compile(r"^(.*)\.(w13_weight|w2_weight)/logical-expert:(\d+)$")


def verify_peer_agent_identity(remote_name, expected_name):
    # NIXL 1.5 loadRemoteMD returns bytes although nixl_agent.name is str.
    # Normalize only for identity comparison; retain the SDK's original key
    # for transfer/disconnection calls. Never accept a different identity.
    try:
        actual = remote_name.decode("utf-8", errors="strict") if isinstance(remote_name, bytes) else remote_name
    except UnicodeDecodeError as exc:
        raise ModelContextError("resident_peer_agent_identity_mismatch") from exc
    if not isinstance(expected_name, str) or not expected_name or actual != expected_name:
        raise ModelContextError("resident_peer_agent_identity_mismatch")
    return remote_name


def shard_from_row(row):
    value = dict(row["shard"])
    value["shape"] = tuple(value["shape"])
    return Shard(**value)


def joining_peer_plan(manifest, target_inventory, *, expected_fingerprint, expected_transaction):
    if (manifest.get("transaction_id") != expected_transaction
            or manifest.get("model_fingerprint") != expected_fingerprint
            or not expected_fingerprint or not expected_transaction):
        raise ModelContextError("resident_peer_transaction_or_model_mismatch")
    source = manifest["inventory"]
    if (source.get("pinned") is not True or source.get("data_parallel_size") != 1
            or source.get("data_parallel_rank") != 0 or not source.get("snapshot_id")
            or target_inventory.get("device") == source.get("device")
            or target_inventory.get("owner") == source.get("owner")):
        raise ModelContextError("resident_peer_requires_pinned_full_replica_and_new_target_GPU")
    residents = residents_from_runtime_inventory({"worker_count": 1, "workers": [source]}, 1)
    by_name = {row.shard.name: row for row in residents}
    if len(by_name) != len(residents):
        raise ModelContextError("resident_peer_source_shard_names_not_unique")
    targets = []
    seen = set()
    for row in target_inventory.get("shards", []):
        spec = shard_from_row(row)
        original = by_name.get(spec.name)
        if (spec.name in seen or original is None or original.shard != spec
                or spec.revision != expected_fingerprint
                or row.get("owner") != target_inventory.get("owner")
                or row.get("device") != target_inventory.get("device")):
            raise ModelContextError("resident_peer_target_shard_identity_mismatch:" + spec.name)
        seen.add(spec.name)
        targets.append(RequiredShard(spec, row["owner"], row["device"], original.digest))
    source_dense = {name for name in by_name if EXPERT.fullmatch(name) is None}
    target_dense = {name for name in seen if EXPERT.fullmatch(name) is None}
    if not targets or source_dense != target_dense:
        raise ModelContextError("resident_peer_nonrouted_weight_coverage_incomplete")
    source_experts, target_experts = {}, {}
    for names, collection in ((by_name, source_experts), (seen, target_experts)):
        for name in names:
            match = EXPERT.fullmatch(name)
            if match:
                collection.setdefault((match[1], match[2]), set()).add(int(match[3]))
    size, rank = target_inventory.get("data_parallel_size"), target_inventory.get("data_parallel_rank")
    if type(size) is not int or size != 2 or type(rank) is not int or rank not in range(size):
        raise ModelContextError("resident_peer_join_requires_explicit_EP2_rank")
    if not source_experts or set(source_experts) != set(target_experts):
        raise ModelContextError("resident_peer_expert_layer_coverage_incomplete")
    for key, ids in source_experts.items():
        count = len(ids)
        expected = set(range(rank * (count // size), (rank + 1) * (count // size)))
        if (count % size or ids != set(range(count)) or not expected
                or target_experts[key] != expected
                or source_experts.get((key[0], "w2_weight")) != ids
                or target_experts.get((key[0], "w2_weight")) != expected):
            raise ModelContextError("resident_peer_linear_expert_partition_invalid")
    plan = plan_model_context(expected_transaction, residents, targets, (source["owner"],))
    if any(move.mode != "peer" for move in plan.moves):
        raise ModelContextError("resident_peer_new_GPU_requires_live_peer_not_checkpoint")
    return plan
