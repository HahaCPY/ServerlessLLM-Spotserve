"""Native EP4 KV admission bound to the new full-model peer-load receipts.

Reuses the existing Qwen receiver hold/prepare/commit/progress state machine.
No Source release, route publication, recompute fallback or formal-ready flag.
Model metadata reads deliberately never hash CUDA tensors on one live EP rank.
"""

import copy

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest, worker_identity
from sllm.vllm_qwen_peer_loader import LOAD_FORMAT, model_binding_metadata

OPT_IN = "spotserve_qwen_ep4_peer_target"
WEIGHT_STATUS = "verified_peer_EP4_weights"


def enabled(config):
    return (config.additional_config or {}).get(OPT_IN) is True


def _require(ok, message):
    if not ok:
        raise ModelContextError("qwen_EP4_" + message)


def _peer_model(worker, transaction_id):
    config, p, model = worker.vllm_config, worker.vllm_config.parallel_config, worker.get_model()
    report = getattr(model, "_spotserve_qwen_peer_receipt", {})
    owner = getattr(model, "_spotserve_qwen_peer_owner", None)
    inventory = report.get("target_inventory", {})
    fingerprint = (config.additional_config or {}).get("spotserve_checkpoint_fingerprint")
    _require(enabled(config) and config.load_config.load_format == LOAD_FORMAT
             and type(p.data_parallel_size) is int and p.data_parallel_size == 4
             and type(p.data_parallel_rank) is int and p.data_parallel_rank in range(4)
             and report.get("status") == "verified_full_Qwen_peer_model_weights"
             and report.get("execution_scope") == "native_CUDA_NIXL_UCX"
             and report.get("transaction_id") == transaction_id
             and report.get("model_fingerprint") == fingerprint
             and report.get("post_load_verified") is True and report.get("native_NIXL_DONE") is True
             and report.get("checkpoint_fallback_bytes") == 0
             and inventory.get("data_parallel_size") == 4
             and inventory.get("data_parallel_rank") == p.data_parallel_rank
             and owner is not None and owner.owner_id == inventory.get("owner")
             and owner.device_identity == inventory.get("device")
             and isinstance(report.get("source_manifest_digests"), list)
             and len(report["source_manifest_digests"]) == 2
             and all(isinstance(v, str) and len(v) == 64
                     and all(c in "0123456789abcdef" for c in v)
                     for v in report["source_manifest_digests"])
             and len(set(report["source_manifest_digests"])) == 2,
             "native_full_model_peer_receipt_required")
    _require(model_binding_metadata(model, owner.owner_id) ==
             getattr(model, "_spotserve_qwen_peer_bindings", None),
             "post_load_model_bindings_changed")
    return model, owner, report


def collect_peer_inventory(worker, transaction_id):
    model, owner, report = _peer_model(worker, transaction_id)
    _require(getattr(worker, "_spotserve_qwen4_target_inventory", None) is None,
             "target_inventory_already_owned_no_replay")
    _require(getattr(worker, "_spotserve_model_context", owner) is owner,
             "target_model_context_owner_changed")
    inventory = copy.deepcopy(report["target_inventory"])
    snapshot = inventory["snapshot_id"]
    _require(snapshot not in owner.pins, "target_snapshot_not_owned")
    # Retain the exact views captured by the loader, without map.cpu()/hashing
    # during serving. Checking the raw Parameter/map pointers precedes this.
    ledger = model._spotserve_qwen_peer_ledger
    _require(ledger.get("status") == "verified_after_native_post_load"
             and ledger.get("native_NIXL_DONE") is True and ledger.get("cleanup_confirmed") is True
             and ledger.get("READ_may_be_active") is False,
             "target_transport_or_cleanup_unconfirmed")
    worker._spotserve_model_context = owner
    owner.pins[snapshot] = dict(ledger["tensors"])
    inventory["pinned"] = True
    worker._spotserve_qwen4_target_inventory = dict(transaction_id=transaction_id,
        inventory=copy.deepcopy(inventory), model_bindings=model_binding_metadata(model, owner.owner_id),
        peer_receipt_digest=digest(report))
    return inventory


def peer_weight_summary(worker, transaction_id):
    _, _, report = _peer_model(worker, transaction_id)
    cached = getattr(worker, "_spotserve_qwen4_target_inventory", {})
    _require(cached.get("peer_receipt_digest") == digest(report), "peer_receipt_changed")
    return dict(status=WEIGHT_STATUS,
                source_manifest_digests=copy.deepcopy(report["source_manifest_digests"]),
                peer_receipt_digest=digest(report))


def source_peer_identity(worker):
    """Export identity from the actual pinned Source ledger, not caller input."""
    identity = worker_identity(worker)
    ledger = getattr(worker, "_spotserve_qwen_peer_source", None)
    if ledger is None:
        return identity  # Existing EP2->EP2 protocol remains unchanged.
    manifest, owner, inventory = ledger.get("manifest", {}), ledger.get("owner"), ledger.get("inventory", {})
    _require(ledger.get("status") == "published_keep_source_pins"
             and manifest.get("inventory") == inventory
             and manifest.get("model_fingerprint") ==
                 (worker.vllm_config.additional_config or {}).get("spotserve_checkpoint_fingerprint")
             and identity.get("gpu_uuid") == inventory.get("device")
             and owner is not None and owner.owner_id == inventory.get("owner")
             and owner.pins.get(inventory.get("snapshot_id")) is ledger.get("tensors")
             and identity.get("parallel") == dict(ep_size=2,
                 ep_rank=inventory.get("data_parallel_rank"), tp_size=1, pp_size=1)
             and all(type(v) is int for v in identity["parallel"].values()),
             "source_publication_owner_or_GPU_changed")
    identity["qwen_peer_source"] = dict(transaction_id=manifest["transaction_id"],
        manifest_digest=manifest["manifest_digest"], model_fingerprint=manifest["model_fingerprint"],
        owner=owner.owner_id, gpu_uuid=inventory["device"], ep_rank=inventory["data_parallel_rank"])
    return identity


def validate_export_binding(identity, export, transaction_id, fingerprint):
    descriptor, source = export["descriptor"], export["source_identity"]
    weights = identity.get("existing_weights", {})
    provenance, rank = source.get("qwen_peer_source", {}), source.get("parallel", {}).get("ep_rank")
    digests = weights.get("source_manifest_digests", [])
    _require(weights.get("status") == WEIGHT_STATUS and len(digests) == 2
             and type(rank) is int and rank in (0, 1)
             and provenance.get("transaction_id") == transaction_id
             and provenance.get("model_fingerprint") == fingerprint
             and provenance.get("ep_rank") == rank
             and provenance.get("gpu_uuid") == source.get("gpu_uuid")
             and isinstance(provenance.get("owner"), str) and provenance["owner"]
             and provenance.get("manifest_digest") == digests[rank]
             and descriptor.get("weight_manifest_digest") == digests[rank],
             "KV_export_not_bound_to_loaded_source_weights")


def validate_received_abort(source, exports, payload, transaction_id, fingerprint):
    """Exact four-rank, receipt-bound precommit abort; never a commit permit."""
    acks, receipts = payload.get("abort_acks"), payload.get("receipts_by_rank")
    _require(isinstance(acks, list) and len(acks) == 4
             and isinstance(receipts, list) and len(receipts) == 4,
             "all_four_received_abort_ACKs_required")
    expected = {digest(row["descriptor"]): row["descriptor"] for row in exports}
    _require(len(expected) == len(exports), "duplicate_local_source_export")
    seen, target_GPUs, target_engines, request_ids = set(), set(), set(), set()
    source_rank = source["parallel"]["ep_rank"]
    publication = source["qwen_peer_source"]
    _require(publication.get("transaction_id") == transaction_id
             and publication.get("model_fingerprint") == fingerprint,
             "abort_source_weight_publication_mismatch")
    for rank, (ack, rows) in enumerate(zip(acks, receipts)):
        _require(isinstance(rows, dict) and isinstance(ack, dict), "received_abort_payload_required")
        identity = ack.get("identity", {})
        weights = identity.get("existing_weights", {})
        digests = weights.get("source_manifest_digests", [])
        _require(ack.get("status") == "target_aborted_after_native_receive"
                 and ack.get("transaction_id") == transaction_id
                 and type(ack.get("dp_rank")) is int and ack["dp_rank"] == rank
                 and ack.get("native_receive_success") is True
                 and ack.get("target_request_freed") is True and ack.get("target_committed") is False
                 and ack.get("receipt_digests") == {rid: digest(r) for rid, r in rows.items()}
                 and identity.get("parallel") == dict(ep_size=4, ep_rank=rank, tp_size=1, pp_size=1)
                 and weights.get("status") == WEIGHT_STATUS
                 and weights.get("transaction_id") == transaction_id
                 and weights.get("model_fingerprint") == fingerprint
                 and isinstance(digests, list) and len(digests) == 2
                 and digests[source_rank] == publication["manifest_digest"]
                 and isinstance(identity.get("gpu_uuid"), str) and identity["gpu_uuid"]
                 and isinstance(identity.get("engine_id"), str) and identity["engine_id"]
                 and identity["gpu_uuid"] != source["gpu_uuid"]
                 and identity["engine_id"] != source["engine_id"]
                 and all(identity.get(k) is not None and identity[k] == source.get(k)
                         for k in ("cache_layers", "cache_dtypes", "layout", "block_size", "physical_kernel_block_size")),
                 "received_abort_identity_or_receipt_mismatch")
        _require(identity["gpu_uuid"] not in target_GPUs and identity["engine_id"] not in target_engines,
                 "distinct_four_abort_targets_required")
        target_GPUs.add(identity["gpu_uuid"])
        target_engines.add(identity["engine_id"])
        for rid, receipt in rows.items():
            descriptor_hash = receipt.get("descriptor_digest")
            _require(rid not in request_ids and receipt.get("target_request_id") == rid
                     and receipt.get("status") == "target_owned_received_held"
                     and receipt.get("transaction_id") == transaction_id
                     and receipt.get("target_identity") == identity
                     and receipt.get("native_receive_success") is True
                     and receipt.get("target_owned") is True
                     and receipt.get("source_dependent_lease") is False
                     and receipt.get("resumed_output_tokens") == 0,
                     "received_abort_requires_held_KV_not_progress_or_recompute")
            request_ids.add(rid)
            if descriptor_hash in expected:
                descriptor = expected[descriptor_hash]
                blocks = receipt.get("target_block_ids")
                _require(descriptor_hash not in seen
                         and receipt.get("computed_tokens") == descriptor["computed_tokens"]
                         and isinstance(blocks, list) and len(blocks) == len(descriptor["source_block_ids"])
                         and all(type(b) is int and b >= 0 for b in blocks)
                         and len(set(blocks)) == len(blocks),
                         "received_abort_local_export_coverage_mismatch")
                seen.add(descriptor_hash)
    _require(seen == set(expected), "every_local_export_must_be_received_and_aborted")


def unpin_aborted_requests(worker, transaction_id, request_ids):
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    ledger = getattr(worker, "_spotserve_qwen4_KV_pins", None)
    _require((ledger is None and not request_ids) or (ledger is not None
             and ledger["transaction_id"] == transaction_id
             and ledger["requests"] == set(request_ids)), "exact_owned_KV_pins_required_for_abort")
    state = get_kv_transfer_group().connector_worker
    _require(isinstance(state._reqs_to_process, set) and isinstance(state._reqs_to_send, dict),
             "native_source_pin_ledger_required")
    for rid in request_ids:
        state._reqs_to_process.discard(rid)
        state._reqs_to_send.pop(rid, None)
    worker._spotserve_qwen4_KV_pins = None
    return dict(status="aborted_export_pins_removed", transaction_id=transaction_id,
                request_ids=sorted(request_ids), model_weight_pins_released=False)


def reconcile_source_after_abort(core, transaction_id, payload):
    """Remove only transport export pins; the all-rank fence still owns resume."""
    from sllm.vllm_context_fence import core_fence_state, core_frozen
    from sllm.vllm_qwen4_source import validate_source
    connector, fingerprint = validate_source(core)
    ledger = getattr(core, "_spotserve_qwen4_exports", None)
    row = core_fence_state(core, transaction_id)
    _require(core_frozen(core) and not core.engines_running and row.get("status") == "frozen"
             and ledger is not None and ledger.get("transaction_id") == transaction_id
             and ledger.get("phase") == "source_held_exported"
             and row.get("metadata_digest") == ledger.get("snapshot_digest"),
             "source_abort_requires_unchanged_owned_frozen_export")
    identities = core.model_executor.collective_rpc(source_peer_identity, timeout=30, args=())
    _require(isinstance(identities, list) and len(identities) == 1,
             "one_native_source_worker_required")
    identity = identities[0]
    _require(identity.get("parallel") == dict(ep_size=2, ep_rank=core.dp_rank, tp_size=1, pp_size=1),
             "source_abort_rank_changed")
    validate_received_abort(identity, ledger["exports"], payload, transaction_id, fingerprint)
    native = connector.connector_scheduler
    _require(isinstance(native._spotserve_exported_requests, set)
             and isinstance(native._spotserve_export_params, dict)
             and isinstance(native._reqs_in_batch, set), "native_export_metadata_required")
    ids = [r["descriptor"]["source_request_id"] for r in ledger["exports"]]
    ledger["phase"] = "unpin_unknown_after_received_abort"  # No retry on a lost worker ACK.
    rows = core.model_executor.collective_rpc(unpin_aborted_requests, timeout=30,
                                              args=(transaction_id, ids))
    _require(rows == [dict(status="aborted_export_pins_removed", transaction_id=transaction_id,
                          request_ids=sorted(ids), model_weight_pins_released=False)],
             "source_KV_unpin_not_acknowledged_keep_frozen")
    _require(core_fence_state(core, transaction_id).get("metadata_digest") == ledger["snapshot_digest"],
             "source_changed_during_abort_reconciliation")
    for rid in ids:
        native._spotserve_exported_requests.discard(rid)
        native._spotserve_export_params.pop(rid, None)
        native._reqs_in_batch.discard(rid)
    ledger["phase"] = "received_abort_reconciled"
    core._spotserve_qwen4_exports = None
    return dict(status="source_exports_reconciled_after_EP4_received_abort",
                transaction_id=transaction_id, dp_rank=core.dp_rank,
                source_still_frozen=True, source_release_authorized=False,
                model_weight_pins_released=False)
