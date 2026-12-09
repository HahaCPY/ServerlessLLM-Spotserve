"""Full-model Qwen EP2 -> fresh EP4 peer-load contract, not a route commit.

Both old workers remain pinned. Native EP4 initialization owns target groups
and allocations; the loader fills those allocations, never an Expert-0 view
over the old rank-1 Expert-30 slot. No checkpoint fallback is planned.
"""

import copy

from sllm.spot.model_context import (
    ModelContextError, RequiredShard, plan_model_context,
    residents_from_runtime_inventory, validate_weight_receipt,
)
from sllm.spot.resident_peer_plan import EXPERT, shard_from_row
from sllm.vllm_nixl_handoff import digest

SOURCE_EP = 2
TARGET_EP = 4
LAYERS = 24
EXPERTS = 60
HIDDEN = 2048
INTERMEDIATE = 1408
SCOPE = "Qwen_EP2_to_fresh_EP4_full_model_peer_load_not_serving_commit"


def _require(ok, reason):
    if not ok:
        raise ModelContextError("qwen_peer_" + reason)


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _expert_names(rank, size):
    return {
        f"model.layers.{layer}.mlp.experts.{weight}/logical-expert:{expert}"
        for layer in range(LAYERS) for weight in ("w13_weight", "w2_weight")
        for expert in range(rank * (EXPERTS // size), (rank + 1) * (EXPERTS // size))
    }


def validate_sources(manifests, *, transaction, fingerprint, config_sha256):
    """Validate complete pinned EP2 inventories and exact public READ views.

    A signed/trusted controller channel still supplies the manifests: a content
    hash is identity/integrity binding, not independent authentication.
    """
    _require(isinstance(transaction, str) and transaction and _sha(fingerprint)
             and _sha(config_sha256), "explicit_transaction_model_config_required")
    _require(isinstance(manifests, (list, tuple)) and len(manifests) == SOURCE_EP,
             "two_source_manifests_required")
    by_rank, residents, canonical = {}, [], {}
    owners, devices, dense_sets = set(), set(), []
    for original in manifests:
        _require(isinstance(original, dict), "source_manifest_required")
        manifest = copy.deepcopy(original)
        recorded = manifest.pop("manifest_digest", None)
        _require(recorded == digest(manifest), "source_manifest_digest_mismatch")
        _require(manifest.get("transaction_id") == transaction
                 and manifest.get("model_fingerprint") == fingerprint
                 and manifest.get("config_sha256") == config_sha256
                 and manifest.get("scope") == SCOPE, "source_identity_mismatch")
        source = manifest.get("inventory", {})
        rank = source.get("data_parallel_rank")
        _require(type(rank) is int and rank in range(SOURCE_EP) and rank not in by_rank
                 and source.get("data_parallel_size") == SOURCE_EP
                 and type(source.get("data_parallel_size")) is int
                 and source.get("pinned") is True and source.get("snapshot_id")
                 and source.get("owner_lifetime") == "worker_process",
                 "complete_pinned_EP2_ranks_required")
        _require(isinstance(source.get("owner"), str) and source["owner"]
                 and isinstance(source.get("device"), str) and source["device"]
                 and source["owner"] not in owners and source["device"] not in devices,
                 "distinct_source_owners_and_GPUs_required")
        owners.add(source["owner"])
        devices.add(source["device"])
        rows = residents_from_runtime_inventory({"worker_count": 1, "workers": [source]}, 1)
        names = {r.shard.name for r in rows}
        _require(len(names) == len(rows) == source.get("shard_count"),
                 "unique_source_shards_required")
        expert_names = {n for n in names if EXPERT.fullmatch(n)}
        _require(expert_names == _expert_names(rank, SOURCE_EP),
                 "complete_linear_EP2_experts_required")
        dense = names - expert_names
        _require(bool(dense), "nonrouted_weights_required")
        dense_sets.append(dense)
        views = manifest.get("views", {})
        _require(set(views) == names and isinstance(manifest.get("agent_name"), str)
                 and manifest["agent_name"] and isinstance(manifest.get("agent_metadata_b64"), str)
                 and manifest["agent_metadata_b64"], "exact_source_views_and_agent_required")
        for row in rows:
            spec, view = row.shard, views[row.shard.name]
            _require(spec.revision == fingerprint and spec.dtype == "torch.bfloat16"
                     and spec.layout == "contiguous" and _sha(row.digest)
                     and spec.nbytes == 2 * _elements(spec.shape), "source_spec_or_digest_invalid")
            if match := EXPERT.fullmatch(spec.name):
                shape = ((2 * INTERMEDIATE, HIDDEN) if match[2] == "w13_weight"
                         else (HIDDEN, INTERMEDIATE))
                _require(spec.shape == shape, "plain_Qwen_expert_geometry_required")
            _require(isinstance(view, dict) and type(view.get("address")) is int
                     and view["address"] > 0 and type(view.get("nbytes")) is int
                     and view["nbytes"] == spec.nbytes and type(view.get("nixl_device")) is int
                     and view["nixl_device"] >= 0, "source_READ_descriptor_invalid")
            previous = canonical.setdefault(spec.name, row)
            _require(previous.shard == spec and previous.digest == row.digest,
                     "replicated_nonrouted_weights_disagree")
        residents.extend(rows)
        by_rank[rank] = original
    _require(dense_sets[0] == dense_sets[1], "source_dense_coverage_disagrees")
    return tuple(residents), canonical, by_rank


def _elements(shape):
    count = 1
    for size in shape:
        count *= size
    return count


def joining_qwen_ep4_plan(manifests, target, *, transaction, fingerprint, config_sha256):
    rows, canonical, _ = validate_sources(manifests, transaction=transaction,
        fingerprint=fingerprint, config_sha256=config_sha256)
    rank = target.get("data_parallel_rank")
    _require(type(rank) is int and rank in range(TARGET_EP)
             and type(target.get("data_parallel_size")) is int
             and target["data_parallel_size"] == TARGET_EP
             and isinstance(target.get("owner"), str) and target["owner"]
             and isinstance(target.get("device"), str) and target["device"]
             and target["owner"] not in {r.owner for r in rows}
             and target["device"] not in {r.device for r in rows},
             "fresh_distinct_EP4_target_required")
    wanted = _expert_names(rank, TARGET_EP) | {
        name for name in canonical if not EXPERT.fullmatch(name)}
    requirements, seen = [], set()
    for row in target.get("shards", []):
        spec = shard_from_row(row)
        _require(spec.name not in seen and spec.name in wanted
                 and spec == canonical[spec.name].shard
                 and row.get("owner") == target["owner"]
                 and row.get("device") == target["device"], "target_shard_identity_mismatch")
        seen.add(spec.name)
        requirements.append(RequiredShard(spec, target["owner"], target["device"],
                                         canonical[spec.name].digest))
    _require(seen == wanted and len(seen) == target.get("shard_count"),
             "complete_target_model_coverage_required")
    result = plan_model_context(transaction, rows, requirements, {r.owner for r in rows})
    _require(result.checkpoint_bytes == 0 and all(m.mode == "peer" for m in result.moves),
             "only_live_peer_weights_allowed")
    return result


def verify_ep4_receipts(manifests, targets, *, transaction, fingerprint, config_sha256):
    """Four target post-load receipts, not a KV/route/source-release ACK."""
    _, _, ranked = validate_sources(manifests, transaction=transaction,
        fingerprint=fingerprint, config_sha256=config_sha256)
    _require(isinstance(targets, (list, tuple)) and len(targets) == TARGET_EP,
             "four_target_model_receipts_required")
    ranks, owners, devices, total = set(), set(), set(), 0
    manifest_digests = [ranked[r]["manifest_digest"] for r in range(SOURCE_EP)]
    for report in targets:
        target = report.get("target_inventory", {})
        rank = target.get("data_parallel_rank")
        _require(rank not in ranks and target.get("owner") not in owners
                 and target.get("device") not in devices, "duplicate_target_identity")
        plan = joining_qwen_ep4_plan(manifests, target, transaction=transaction,
            fingerprint=fingerprint, config_sha256=config_sha256)
        _require(report.get("status") == "verified_full_Qwen_peer_model_weights"
                 and report.get("transaction_id") == transaction
                 and report.get("model_fingerprint") == fingerprint
                 and report.get("config_sha256") == config_sha256
                 and report.get("source_manifest_digests") == manifest_digests
                 and report.get("checkpoint_fallback_bytes") == 0
                 and report.get("post_load_verified") is True
                 and report.get("native_NIXL_DONE") is True,
                 "post_load_weight_receipt_required")
        receipts = report.get("receipts", [])
        moves = {m.target.shard.name: m for m in plan.moves}
        _require(len(receipts) == len(moves), "exact_receipt_coverage_required")
        seen = set()
        from sllm.spot.model_context import WeightReceipt
        for wire in receipts:
            data = copy.deepcopy(wire)
            required = data.pop("target")
            row = dict(shard=required.pop("shard"))
            receipt = WeightReceipt(target=RequiredShard(shard_from_row(row), **required), **data)
            name = receipt.target.shard.name
            _require(name in moves and name not in seen, "duplicate_or_foreign_receipt")
            validate_weight_receipt(plan, moves[name], receipt)
            seen.add(name)
        _require(report.get("logical_peer_bytes") == plan.peer_bytes,
                 "receipt_byte_accounting_mismatch")
        ranks.add(rank)
        owners.add(target["owner"])
        devices.add(target["device"])
        total += plan.peer_bytes
    _require(ranks == set(range(TARGET_EP)), "all_EP4_ranks_required")
    return dict(weight_coverage_verified=True, target_EP=TARGET_EP,
                logical_peer_bytes=total, source_release_authorized=False,
                runtime_rebinding_verified=False, KV_handoff_verified=False,
                formal_ready=False)
