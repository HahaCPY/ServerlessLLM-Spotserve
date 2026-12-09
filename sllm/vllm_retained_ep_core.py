"""EngineCore-side barriers for an exclusive, weight-only diagnostic.

Requests and DP start-wave messages are deferred by the companion vLLM patch,
not rejected by throwing from add_request (which would kill EngineCore).
No communicator, scheduler/KV ownership, or serving configuration is changed.
"""

from sllm.spot.model_context import ModelContextError


def _idle(core):
    if (core.async_scheduling or core.batch_queue is not None
            or core.scheduler.has_requests() or core.engines_running
            or getattr(core, "_spotserve_context_frozen", False)):
        raise ModelContextError("weight_stage_requires_idle_synchronous_dp_engines")


def _require(core, transaction_id):
    if (not transaction_id
            or getattr(core, "_spotserve_weight_stage_txn", None) != transaction_id):
        raise ModelContextError("weight_stage_barrier_transaction_mismatch")
    _idle(core)


def begin_core_weight_stage(core, transaction_id):
    config = core.vllm_config.parallel_config
    if (not isinstance(transaction_id, str) or not transaction_id
            or config.data_parallel_size != 4 or config.tensor_parallel_size != 1
            or config.pipeline_parallel_size != 1 or config.enable_eplb
            or not hasattr(core, "engines_running")):
        raise ModelContextError("weight_stage_requires_explicit_tp1_pp1_dp4_diagnostic")
    if getattr(core, "_spotserve_weight_stage_txn", None) is not None:
        raise ModelContextError("previous_weight_stage_barrier_must_be_reconciled")
    _idle(core)
    core._spotserve_weight_stage_deferred = []
    core._spotserve_weight_stage_phase = "idle_barrier"
    core._spotserve_weight_stage_txn = transaction_id
    return {"status": "admission_deferred", "transaction_id": transaction_id}


def prepare_core_weight_stage(core, transaction_id, payload, rank_owners,
                              snapshot_id, reserve_bytes):
    _require(core, transaction_id)
    if (core._spotserve_weight_stage_phase != "idle_barrier"
            or payload.get("transaction_id") != transaction_id):
        raise ModelContextError("weight_stage_prepare_transaction_or_phase_mismatch")
    result = core.model_executor.collective_rpc(
        "prepare_retained_ep_weights",
        args=(payload, rank_owners, snapshot_id, reserve_bytes),
    )
    core._spotserve_weight_stage_phase = "prepared"
    return result


def stage_core_weights(core, transaction_id):
    _require(core, transaction_id)
    if core._spotserve_weight_stage_phase != "prepared":
        raise ModelContextError("weight_stage_requires_all_workers_prepared")
    core._spotserve_weight_stage_phase = "collective_entered"
    return core.model_executor.collective_rpc(
        "stage_retained_ep_weights", args=(transaction_id,))


def abort_core_weight_stage(core, transaction_id):
    active = getattr(core, "_spotserve_weight_stage_txn", None)
    if active is None:
        return {"status": "not_started", "transaction_id": transaction_id}
    if active != transaction_id:
        raise ModelContextError("cannot_abort_another_weight_stage_barrier")
    result = core.model_executor.collective_rpc(
        "abort_retained_ep_weights", args=(transaction_id,))
    if (len(result) != 1 or any(
            row.get("status") not in {"aborted", "not_prepared"}
            or row.get("transaction_id") != transaction_id for row in result)):
        raise ModelContextError("weight_stage_abort_not_acknowledged_keep_barrier_closed")
    deferred = core._spotserve_weight_stage_deferred
    core._spotserve_weight_stage_deferred = []
    core._spotserve_weight_stage_txn = None
    core._spotserve_weight_stage_phase = "aborted"
    # Execute on the core loop, preserving order ahead of later queued input.
    for request_type, request in deferred:
        core._handle_client_request(request_type, request)
    return {"status": "aborted", "transaction_id": transaction_id,
            "deferred_messages_replayed": len(deferred),
            "active_model_rebound": False}
