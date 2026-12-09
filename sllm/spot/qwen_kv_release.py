"""Opt-in EP4 held-KV release proof for this owned Ray smoke only.

This module authorizes no route switch. All four target identities/receipts must
match both source exports and their live peer publications. Each frozen source
core independently checks its own unchanged request snapshot and lease before
returning a permit. Actor death still requires a separate controller observation.
"""

import time

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest, validate_descriptor


def require(ok, reason):
    if not ok:
        raise ModelContextError("qwen_KV_release_" + reason)


def validate_receipts(reports, identities, receipts, transaction, fingerprint):
    require(isinstance(reports, list) and len(reports) == 2
            and isinstance(identities, list) and len(identities) == 4
            and isinstance(receipts, list) and len(receipts) == 4,
            "all_source_and_target_ranks_required")
    exports, source_gpus = {}, set()
    for rank, report in enumerate(reports):
        require(report.get("status") == "source_held_exported"
                and report.get("transaction_id") == transaction
                and type(report.get("dp_rank")) is int and report["dp_rank"] == rank
                and report.get("ep_size") == 2
                and report.get("request_count") == len(report.get("exports", [])),
                "source_report_identity_mismatch")
        for export in report["exports"]:
            d = validate_descriptor(export["descriptor"])
            source = export["source_identity"]
            provenance = source.get("qwen_peer_source", {})
            key = digest(d)
            require(key not in exports and d["transaction_id"] == transaction
                    and d["model_fingerprint"] == fingerprint
                    and source.get("parallel") == dict(ep_size=2, ep_rank=rank, tp_size=1, pp_size=1)
                    and source.get("engine_id") == d["source_engine_id"]
                    and source.get("gpu_uuid") == d["source_gpu_uuid"]
                    and provenance.get("transaction_id") == transaction
                    and provenance.get("model_fingerprint") == fingerprint
                    and provenance.get("ep_rank") == rank
                    and provenance.get("gpu_uuid") == source["gpu_uuid"]
                    and provenance.get("manifest_digest") == d.get("weight_manifest_digest"),
                    "source_export_not_bound_to_peer_weights")
            exports[key] = export
            source_gpus.add(source["gpu_uuid"])
    require(bool(exports), "nonempty_active_request_required")
    seen, request_ids, target_gpus, engines = set(), set(), set(), set()
    for rank, (identity, rows) in enumerate(zip(identities, receipts)):
        weights = identity.get("existing_weights", {})
        manifests = weights.get("source_manifest_digests", [])
        require(isinstance(rows, dict)
                and identity.get("parallel") == dict(ep_size=4, ep_rank=rank, tp_size=1, pp_size=1)
                and isinstance(identity.get("gpu_uuid"), str) and identity["gpu_uuid"]
                and identity["gpu_uuid"] not in source_gpus | target_gpus
                and isinstance(identity.get("engine_id"), str) and identity["engine_id"]
                and identity["engine_id"] not in engines
                and weights.get("status") == "verified_peer_EP4_weights"
                and weights.get("transaction_id") == transaction
                and weights.get("model_fingerprint") == fingerprint
                and isinstance(manifests, list) and len(manifests) == len(set(manifests)) == 2
                and all(isinstance(v, str) and len(v) == 64
                        and all(c in "0123456789abcdef" for c in v)
                        for v in manifests + [weights.get("peer_receipt_digest")]),
                "target_identity_or_peer_provenance_mismatch")
        target_gpus.add(identity["gpu_uuid"])
        engines.add(identity["engine_id"])
        for export in exports.values():
            source, d = export["source_identity"], export["descriptor"]
            require(manifests[source["parallel"]["ep_rank"]] == d["weight_manifest_digest"]
                    and identity["engine_id"] != source["engine_id"]
                    and all(identity.get(k) is not None and identity[k] == source.get(k)
                            for k in ("cache_layers", "cache_dtypes", "layout", "block_size",
                                      "physical_kernel_block_size")), "target_layout_or_manifests_changed")
        for rid, receipt in rows.items():
            key = receipt.get("descriptor_digest")
            require(key in exports and key not in seen and rid not in request_ids
                    and receipt.get("status") == "target_owned_received_held"
                    and receipt.get("transaction_id") == transaction
                    and receipt.get("target_request_id") == rid
                    and receipt.get("target_identity") == identity
                    and receipt.get("native_receive_success") is True
                    and receipt.get("target_owned") is True
                    and receipt.get("source_dependent_lease") is False
                    and receipt.get("resumed_output_tokens") == 0,
                    "complete_unique_held_receipts_required")
            d = exports[key]["descriptor"]
            blocks = receipt.get("target_block_ids")
            require(receipt.get("computed_tokens") == d["computed_tokens"]
                    and isinstance(blocks, list) and len(blocks) == len(d["source_block_ids"])
                    and len(set(blocks)) == len(blocks)
                    and all(type(b) is int and b >= 0 for b in blocks), "KV_block_coverage_mismatch")
            seen.add(key); request_ids.add(rid)
    require(seen == set(exports), "every_source_export_must_have_one_target_receipt")
    return digest(dict(reports=reports, target_identities=identities, receipts_by_rank=receipts))


def source_control(core, action, transaction_id, payload):
    from sllm.vllm_qwen4_source import source_control as existing, validate_source
    if action not in ("smoke_identity", "peer_identity", "authorize_EP4_received_retirement"):
        return existing(core, action, transaction_id, payload)
    from sllm.vllm_context_fence import core_fence_state, core_frozen, _transaction
    from sllm.vllm_qwen_ep4_target import source_peer_identity
    _transaction(transaction_id)
    _, fingerprint = validate_source(core)
    rows = core.model_executor.collective_rpc(source_peer_identity, timeout=10, args=())
    require(isinstance(rows, list) and len(rows) == 1, "native_source_identity_required")
    identity = rows[0]
    provenance = identity.get("qwen_peer_source", {})
    require(identity.get("parallel") == dict(ep_size=2, ep_rank=core.dp_rank, tp_size=1, pp_size=1)
            and provenance.get("transaction_id") == transaction_id,
            "native_source_publication_mismatch")
    if action == "peer_identity":
        return dict(transaction_id=transaction_id, dp_rank=core.dp_rank, identity=identity)
    if action == "smoke_identity":
        import sys
        overlay = getattr(sys.modules["vllm.v1.engine.core"], "_spotserve_qwen_kv_overlay", None)
        require(bool(overlay), "native_core_overlay_missing")
        return dict(transaction_id=transaction_id, dp_rank=core.dp_rank,
                    identity=identity, core_overlay=overlay)
    ledger = getattr(core, "_spotserve_qwen4_exports", None)
    require(core_frozen(core) and not core.engines_running and ledger is not None
            and ledger["transaction_id"] == transaction_id and ledger["phase"] == "source_held_exported"
            and time.monotonic() < ledger["deadline_local"], "unchanged_live_frozen_source_required")
    report = payload["source_reports"][core.dp_rank]
    require(report.get("snapshot_digest") == ledger["snapshot_digest"]
            and report.get("exports") == ledger["exports"]
            and core_fence_state(core, transaction_id).get("metadata_digest") == ledger["snapshot_digest"],
            "source_snapshot_changed")
    for target in payload["target_identities"]:
        require(target["gpu_uuid"] != identity["gpu_uuid"]
                and target["engine_id"] != identity["engine_id"]
                and target["existing_weights"]["source_manifest_digests"][core.dp_rank]
                    == provenance["manifest_digest"], "idle_or_busy_source_not_bound_to_targets")
    proof = validate_receipts(payload["source_reports"], payload["target_identities"],
                              payload["receipts_by_rank"], transaction_id, fingerprint)
    require(time.monotonic() < ledger["deadline_local"], "source_lease_expired_before_permit")
    ledger.update(phase="retirement_permitted", target_receipt_set_digest=proof)
    return dict(status="source_retirement_permitted", transaction_id=transaction_id,
                dp_rank=core.dp_rank, receipt_set_digest=proof,
                source_snapshot_digest=ledger["snapshot_digest"], actor_death_verified=False)
