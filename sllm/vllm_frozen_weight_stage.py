"""Transaction-bound weight staging under an already verified source pause.

Only the dedicated EngineCore entrypoint may enter these worker RPCs while
frozen. Generic collective_rpc and the legacy idle-only barrier stay blocked.
Targets are normally staged then discarded. An explicit binding probe can
temporarily bind and roll back before discard; it never activates candidate
groups, hands off KV, releases the source or automatically resumes it.
"""

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _transaction, core_fence_state, core_frozen
from sllm.vllm_model_context import worker_inventory
from sllm.vllm_retained_ep import abort_worker_weight_stage

FROZEN_WEIGHT_STAGE_ABI = 1


def _identity(value, label):
    if not isinstance(value, str) or not value or len(value) > 256:
        raise ModelContextError("frozen_weight_stage_invalid_" + label)
    return value


def pin_frozen_worker_weights(worker, transaction_id, revision, snapshot_id):
    """Claim only a new pin; a collision must never authorize unpinning it."""
    _transaction(transaction_id)
    _identity(revision, "revision")
    _identity(snapshot_id, "snapshot")
    previous = getattr(worker, "_spotserve_frozen_weight_pin", None)
    if previous is not None and (previous["phase"] != "discarded"
                                  or previous["transaction_id"] == transaction_id):
        raise ModelContextError("frozen_weight_pin_already_claimed_or_replayed")
    owner = getattr(worker, "_spotserve_model_context", None)
    if owner is not None and snapshot_id in owner.pins:
        raise ModelContextError("frozen_weight_pin_collision_not_owned")
    record = {"transaction_id": transaction_id, "snapshot_id": snapshot_id,
              "revision": revision, "phase": "pinning", "inventory": None}
    worker._spotserve_frozen_weight_pin = record
    try:
        result = worker_inventory(worker, revision, True, True, snapshot_id)
    except BaseException:
        record["phase"] = "pin_uncertain"
        raise
    record.update(phase="pinned", inventory=result)
    return result


def discard_frozen_worker_weights(worker, transaction_id, snapshot_id):
    _transaction(transaction_id)
    record = getattr(worker, "_spotserve_frozen_weight_pin", None)
    if (record is None or record["transaction_id"] != transaction_id
            or record["snapshot_id"] != snapshot_id):
        raise ModelContextError("frozen_weight_pin_cleanup_not_owned")
    if record["phase"] == "discarded":
        return dict(record["receipt"])
    if record["phase"] != "pinned" or record["inventory"] is None:
        raise ModelContextError("frozen_weight_pin_requires_reconciliation")
    result = abort_worker_weight_stage(worker, transaction_id)
    if result.get("status") not in {"aborted", "not_prepared"}:
        raise ModelContextError("frozen_weight_buffers_not_discarded")
    owner = worker._spotserve_model_context
    original = record["inventory"]
    # Staging must not have rebound or modified any active routed/nonrouted
    # tensor. Recheck content AND allocations before dropping our references.
    current = owner.inventory(worker.get_model(), record["revision"], include_digests=True)
    if (current["owner"] != original["owner"]
            or current["device"] != original["device"]
            or current["shards"] != original["shards"]):
        raise ModelContextError("frozen_weight_source_changed_keep_pin")
    if not owner.unpin(snapshot_id):
        raise ModelContextError("frozen_weight_owned_pin_disappeared")
    receipt = {"status": "discarded", "transaction_id": transaction_id,
               "snapshot_id": snapshot_id, "owner": owner.owner_id,
               "source_weights_unchanged": True, "active_model_rebound": False}
    record.update(phase="discarded", receipt=receipt)
    return dict(receipt)


def _frozen(core, transaction_id, metadata_digest):
    _transaction(transaction_id)
    if (not core_frozen(core) or core.engines_running
            or getattr(core, "_spotserve_context_txn", None) != transaction_id
            or core.async_scheduling or core.batch_queue is not None):
        raise ModelContextError("frozen_weight_stage_requires_matching_quiescent_source")
    row = core_fence_state(core, transaction_id)
    if (row["status"] != "frozen" or not isinstance(metadata_digest, str)
            or row["metadata_digest"] != metadata_digest):
        raise ModelContextError("frozen_weight_stage_snapshot_mismatch")
    return row


def inspect_frozen_idle_tail(core, transaction_id, metadata_digest, payload):
    """Read on the ordinary ordered utility channel; never dequeue inputs.

    A source request snapshot intentionally excludes deferred ADD/ABORT. Empty
    requests alone therefore cannot prove that a departing Core is idle.
    This observation is not an activation permit or a target-owned KV ACK.
    """
    if (not isinstance(payload, dict) or set(payload) != {"target_size"}
            or type(payload["target_size"]) is not int or payload["target_size"] not in (2, 3)):
        raise ModelContextError("idle_tail_requires_target_two_or_three")
    source = _frozen(core, transaction_id, metadata_digest)
    config = core.vllm_config.parallel_config
    deferred = getattr(core, "_spotserve_context_deferred", None)
    if (type(core.dp_rank) is not int or core.dp_rank not in range(4)
            or (config.data_parallel_size, config.tensor_parallel_size,
                config.pipeline_parallel_size, config.data_parallel_rank) != (4, 1, 1, core.dp_rank)
            or config.enable_eplb or core.dp_group.size() != 4 or core.dp_group.rank() != core.dp_rank
            or not isinstance(deferred, list)):
        raise ModelContextError("idle_tail_requires_original_frozen_four_core_geometry")
    request_ids = sorted(core.scheduler.requests)
    return {"status": "idle_tail_source_observed", "transaction_id": transaction_id,
            "dp_rank": core.dp_rank, "wave": source["wave"], "metadata_digest": metadata_digest,
            "target_size": payload["target_size"], "request_ids": request_ids,
            "deferred_input_count": len(deferred), "source_still_frozen": True,
            "idle": not request_ids and not deferred,
            "serving_topology_activated": False, "kv_recovery_verified": False, "formal_ready": False}


def frozen_context_weight_stage(core, transaction_id, metadata_digest, action, payload):
    """Scoped idle-tail observation, weight/control staging and rollback probes.

    A partial/uncertain RPC keeps both the source fence and pin barrier closed.
    This function never calls _idle(), relaxes legacy admission or replays ADDs.
    """
    if action == "probe_moe_forward":
        from sllm.vllm_frozen_moe_forward import frozen_moe_forward

        return frozen_moe_forward(core, transaction_id, metadata_digest, payload)
    if action == "inspect_idle_tail":
        return inspect_frozen_idle_tail(core, transaction_id, metadata_digest, payload)
    if action in ("control_prepare", "control_probe", "control_bind", "control_discard"):
        from sllm.vllm_frozen_control_probe import frozen_control_probe

        return frozen_control_probe(core, transaction_id, metadata_digest, action, payload)
    if (not isinstance(action, str) or action not in {
            "pin", "prepare", "stage", "probe_binding", "discard"}
            or not isinstance(payload, dict)):
        raise ModelContextError("frozen_weight_stage_action_or_payload_invalid")
    _frozen(core, transaction_id, metadata_digest)
    record = getattr(core, "_spotserve_frozen_weight_stage", None)
    active = getattr(core, "_spotserve_weight_stage_txn", None)
    if (record is not None and record["phase"] == "discarded"
            and record["transaction_id"] != transaction_id and active is None):
        record = None  # A previous fully discarded transaction owns no pin.
    if (active not in (None, transaction_id) or (active is not None and record is None)
            or (record is not None and (record["transaction_id"] != transaction_id
                                       or record["metadata_digest"] != metadata_digest))):
        raise ModelContextError("frozen_weight_stage_conflicting_transaction")
    if record is not None and record["phase"] != "discarded" and active != transaction_id:
        raise ModelContextError("frozen_weight_stage_active_barrier_missing")
    if action == "discard" and record is None:
        if payload:
            raise ModelContextError("frozen_weight_discard_payload_must_be_empty")
        return {"status": "not_started", "transaction_id": transaction_id}
    if action == "pin":
        if record is not None or set(payload) != {"revision", "snapshot_id"}:
            raise ModelContextError("frozen_weight_pin_not_new_or_invalid")
        revision = _identity(payload["revision"], "revision")
        snapshot = _identity(payload["snapshot_id"], "snapshot")
        record = {"transaction_id": transaction_id, "metadata_digest": metadata_digest,
                  "snapshot_id": snapshot, "phase": "pinning", "owner": None}
        core._spotserve_frozen_weight_stage = record
        # prepare_core_resume already refuses this flag; never open it until
        # the worker has acknowledged scratch discard AND owned-pin removal.
        core._spotserve_weight_stage_txn = transaction_id
        method, args = "pin_frozen_context_weights", (transaction_id, revision, snapshot)
    elif action == "prepare":
        if (record is None or record["phase"] != "pinned"
                or set(payload) != {"plan", "rank_owners", "snapshot_id", "reserve_bytes"}
                or not isinstance(payload["plan"], dict)
                or payload["plan"].get("transaction_id") != transaction_id
                or payload["snapshot_id"] != record["snapshot_id"]
                or not isinstance(payload["rank_owners"], (list, tuple))
                or len(payload["rank_owners"]) != 4
                or any(not isinstance(owner, str) or not owner for owner in payload["rank_owners"])
                or len(set(payload["rank_owners"])) != 4
                or payload["rank_owners"][core.dp_rank] != record["owner"]
                or type(payload["reserve_bytes"]) is not int or payload["reserve_bytes"] < 0):
            raise ModelContextError("frozen_weight_prepare_binding_or_phase_mismatch")
        record["phase"] = "preparing"
        method, args = "prepare_retained_ep_weights", (
            payload["plan"], payload["rank_owners"], record["snapshot_id"], payload["reserve_bytes"])
    elif action == "stage":
        if record is None or record["phase"] != "prepared" or payload:
            raise ModelContextError("frozen_weight_stage_requires_prepared_source")
        record["phase"] = "collective_entered"
        method, args = "stage_retained_ep_weights", (transaction_id,)
    elif action == "probe_binding":
        if (record is None or record["phase"] != "staged" or payload
                or "binding_probe" in record or "moe_forward_probe" in record):
            raise ModelContextError("frozen_binding_probe_requires_new_verified_stage")
        record["phase"] = "binding_probe_entered"
        method, args = "probe_frozen_context_binding", (transaction_id, record["snapshot_id"])
    else:
        if payload or record["phase"] not in {"pinned", "prepared", "staged", "rejected", "discarded"}:
            raise ModelContextError("frozen_weight_discard_requires_known_transport_completion")
        if record["phase"] == "discarded":
            return {"status": "aborted", "transaction_id": transaction_id,
                    "source_still_frozen": True, "owned_pin_released": True}
        record["phase"] = "discarding"
        method, args = "discard_frozen_context_weights", (transaction_id, record["snapshot_id"])
    try:
        rows = core.model_executor.collective_rpc(method, args=args)
        _frozen(core, transaction_id, metadata_digest)
        if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
            raise ModelContextError("frozen_weight_worker_coverage_mismatch")
        row = rows[0]
        if action == "pin":
            if (row.get("pinned") is not True or row.get("snapshot_id") != record["snapshot_id"]
                    or not row.get("owner") or row.get("data_parallel_rank") != core.dp_rank
                    or row.get("data_parallel_size") != 4
                    or row.get("content_digests_available") is not True):
                raise ModelContextError("frozen_weight_inventory_not_verified")
            record.update(phase="pinned", owner=row["owner"])
            return {"status": "pinned", "transaction_id": transaction_id, "workers": rows}
        if row.get("transaction_id") != transaction_id:
            raise ModelContextError("frozen_weight_worker_transaction_mismatch")
        if action == "prepare":
            if (row.get("status") != "prepared" or row.get("owner") != record["owner"]
                    or row.get("active_model_rebound") is not False):
                raise ModelContextError("frozen_weight_prepare_not_acknowledged")
            record["phase"] = "prepared"
        elif action == "stage":
            if (row.get("owner") != record["owner"]
                    or row.get("active_model_rebound") is not False
                    or row.get("status") not in {"staged", "rejected", "verification_failed"}):
                raise ModelContextError("frozen_weight_transport_requires_reconciliation")
            record["phase"] = "staged" if row["status"] == "staged" else "rejected"
        elif action == "probe_binding":
            if (row.get("status") != "binding_probe_rolled_back"
                    or row.get("owner") != record["owner"]
                    or row.get("snapshot_id") != record["snapshot_id"]
                    or row.get("rank") != core.dp_rank
                    or row.get("weight_bindings_exercised") is not (core.dp_rank < 3)
                    or any(row.get(key) is not True for key in (
                        "source_weights_unchanged", "source_metadata_restored",
                        "source_worker_groups_unchanged", "all_ranks_rollback_verified",
                        "owned_pin_retained"))
                    or any(row.get(key) is not False for key in (
                        "active_model_rebound", "candidate_worker_groups_activated",
                        "resize_committed", "kv_recovery_verified", "formal_ready"))):
                raise ModelContextError("frozen_binding_rollback_not_acknowledged")
            record.update(phase="staged", binding_probe=dict(row))
        else:
            if (row.get("status") != "discarded" or row.get("owner") != record["owner"]
                    or row.get("snapshot_id") != record["snapshot_id"]
                    or row.get("source_weights_unchanged") is not True
                    or row.get("active_model_rebound") is not False):
                raise ModelContextError("frozen_weight_discard_not_acknowledged")
            record["phase"] = "discarded"
            core._spotserve_weight_stage_txn = None
            return {"status": "aborted", "transaction_id": transaction_id,
                    "source_still_frozen": True, "owned_pin_released": True}
        return rows
    except BaseException:
        record["phase"] = "reconciliation_required"
        raise
