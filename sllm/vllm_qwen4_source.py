"""Opt-in EP2 Qwen source fence and native KV export for the four-GPU path.

The existing EP4/no-connector and EP1/NIXL protocols are unchanged. Coordinator
freeze still travels on the ordered DP control stream and must reach native
all-rank idle before export. This module never constructs an engine, transfers
weights, changes B's admission, or authorizes source retirement. Export failure
keeps every existing source allocation and any transport pins for reconciliation.
"""

import copy
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import LEASE_PROTOCOL, lease_duration
from sllm.vllm_context_fence import (
    FENCE_ABI, _request_snapshot, _transaction, core_fence_state, core_frozen,
    prepare_core_resume,
)
from sllm.vllm_nixl_handoff import NixlHandoffMixin, digest, validate_descriptor, worker_identity

OPT_IN = "spotserve_qwen4_ep2_source"
SOURCE_ABI = 1


def enabled(core):
    return (core.vllm_config.additional_config or {}).get(OPT_IN) is True


def validate_source(core):
    c, p = core.vllm_config, core.vllm_config.parallel_config
    connector = core.scheduler.get_kv_connector()
    kv = c.kv_transfer_config
    model = c.model_config
    if (not enabled(core) or type(p.data_parallel_size) is not int or p.data_parallel_size != 2
            or type(p.data_parallel_rank) is not int or p.data_parallel_rank not in (0, 1)
            or (p.tensor_parallel_size, p.pipeline_parallel_size) != (1, 1)
            or not p.enable_expert_parallel or p.enable_eplb
            or p.data_parallel_external_lb or p.data_parallel_hybrid_lb
            or not core.has_coordinator or not hasattr(core, "dp_group")
            or core.dp_group.size() != 2 or core.dp_group.rank() != p.data_parallel_rank
            or core.dp_rank != p.data_parallel_rank or core.client_count != 1
            or core.async_scheduling or core.batch_queue is not None
            or c.speculative_config is not None or c.lora_config is not None
            or not model.enforce_eager or model.is_encoder_decoder
            or model.multimodal_config is not None or model.quantization is not None
            or str(model.dtype) != "torch.bfloat16"
            or list(model.hf_config.architectures or []) != ["Qwen2MoeForCausalLM"]
            or not isinstance(core.scheduler, NixlHandoffMixin)
            or type(connector).__name__ != "SpotServeNixlConnector"
            or kv is None or kv.kv_buffer_device != "cuda"
            or kv.kv_role not in ("kv_producer", "kv_both")
            or not callable(getattr(connector, "export_active_request", None))):
        raise ModelContextError("qwen4_source_requires_opt_in_sync_BF16_Qwen_EP2_native_CUDA_NIXL")
    fingerprint = (c.additional_config or {}).get("spotserve_checkpoint_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ModelContextError("qwen4_source_model_fingerprint_required")
    if any(request.sampling_params is None or request.sampling_params.temperature != 0
           or request.kv_transfer_params for request in core.scheduler.requests.values()):
        raise ModelContextError("qwen4_source_requires_greedy_locally_computed_requests")
    return connector, fingerprint


def prepare_source(core, transaction_id):
    _transaction(transaction_id)
    validate_source(core)
    if (core_frozen(core) or getattr(core, "_spotserve_qwen4_exports", None) is not None
            or getattr(core, "_spotserve_weight_stage_txn", None) is not None):
        raise ModelContextError("qwen4_source_existing_transaction_requires_reconciliation")
    return {"status": "eligible", "transaction_id": transaction_id, "dp_rank": core.dp_rank,
            "fence_abi": FENCE_ABI, "qwen4_source_abi": SOURCE_ABI, "ep_size": 2}


def prepare_resume(core, transaction_id):
    validate_source(core)
    if getattr(core, "_spotserve_qwen4_exports", None) is not None:
        # Until every receiver is reconciled, even a timed-out export might
        # have been consumed. Never restart A and silently duplicate a request.
        raise ModelContextError("qwen4_exported_source_requires_receiver_reconciliation_before_resume")
    return prepare_core_resume(core, transaction_id)


def fence_control(core, message):
    """Same native DP-idle protocol, with an explicit EP2/NIXL preflight."""
    try:
        action, txn = message
        _transaction(txn)
        if action == "freeze":
            prepare_source(core, txn)
            core._spotserve_context_txn = txn
            core._spotserve_context_phase = "quiescing"
            core._spotserve_context_deferred = []
            core._spotserve_context_snapshot = None
            core._spotserve_context_error = None
            core._spotserve_context_frozen = True
            core.engines_running = True  # Idle peers also join native reduction.
        elif action == "resume":
            if (getattr(core, "_spotserve_context_txn", None) != txn
                    or getattr(core, "_spotserve_context_phase", None) != "resume_prepared"
                    or getattr(core, "_spotserve_context_error", None) is not None):
                raise ModelContextError("qwen4_source_resume_not_prepared")
            prepare_resume(core, txn)
            deferred = core._spotserve_context_deferred
            core._spotserve_context_deferred = []
            core._spotserve_context_frozen = False
            core._spotserve_context_phase = "resumed"
            core.engines_running = True
            for kind, request in deferred:
                core._handle_client_request(kind, request)
        else:
            raise ModelContextError("qwen4_source_unknown_fence_control")
    except Exception as exc:
        if "txn" in locals() and getattr(core, "_spotserve_context_txn", None) == txn:
            core._spotserve_context_frozen = True
        core._spotserve_context_error = str(exc)
        core._spotserve_context_phase = "reconciliation_required"


def guard_utility(core, method_name):
    if core_frozen(core) and method_name not in (
            "get_context_fence_state", "prepare_context_fence_resume", "qwen4_source_control"):
        raise ModelContextError("qwen4_source_mutating_utility_blocked")


def pin_request(worker, transaction_id, request_id):
    """Native NIXL publication with per-request pins, without another token step."""
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    _transaction(transaction_id)
    if getattr(worker, "_spotserve_qwen_peer_source", None) is not None:
        from sllm.vllm_qwen_ep4_target import source_peer_identity
        identity = source_peer_identity(worker)
        if identity["qwen_peer_source"].get("transaction_id") != transaction_id:
            raise ModelContextError("qwen_EP4_weight_and_KV_pin_transaction_mismatch")
    else:
        identity = worker_identity(worker)
    ledger = getattr(worker, "_spotserve_qwen4_KV_pins", None)
    if ledger is not None and ledger["transaction_id"] != transaction_id:
        raise ModelContextError("qwen4_source_worker_pin_owner_conflict")
    if ledger is None:
        ledger = worker._spotserve_qwen4_KV_pins = {
            "transaction_id": transaction_id, "requests": set()}
    get_kv_transfer_group().connector_worker._reqs_to_process.add(request_id)
    ledger["requests"].add(request_id)
    return identity


def export_requests(core, transaction_id, duration_s):
    """Export every request on one already-quiesced native DP core, once.

    The frontend must collect BOTH rank replies, including an empty rank. Only
    relative lease duration crosses hosts. This is not a receiver-owned ACK.
    """
    _transaction(transaction_id)
    connector, fingerprint = validate_source(core)
    state = core_fence_state(core, transaction_id)
    if (not core_frozen(core) or core.engines_running or state["status"] != "frozen"
            or getattr(core, "_spotserve_qwen4_exports", None) is not None):
        raise ModelContextError("qwen4_export_requires_frozen_owned_source_without_replay")
    duration = lease_duration(duration_s)
    snapshot, snapshot_hash = _request_snapshot(core)
    rows = snapshot["requests"]
    # Validate the ENTIRE local request set before adding even the first pin.
    for row in rows:
        if (not isinstance(row["request_id"], str) or not row["request_id"]
                or not row["output_token_ids"] or len(row["pending_token_ids"]) != 1
                or len(row["kv_block_ids"]) != 1
                or type(row["num_computed_tokens"]) is not int or row["num_computed_tokens"] < 1):
            raise ModelContextError("qwen4_export_requires_single_pending_token_per_request")
        blocks = row["kv_block_ids"][0]
        block_size = core.scheduler.block_size
        if (type(block_size) is not int or block_size < 1
                or len(blocks) != (row["num_computed_tokens"] + block_size - 1) // block_size
                or any(type(block) is not int or block < 0 for block in blocks)
                or len(set(blocks)) != len(blocks)):
            raise ModelContextError("qwen4_export_source_block_coverage_invalid")
    started = time.monotonic()
    ledger = core._spotserve_qwen4_exports = {
        "transaction_id": transaction_id, "phase": "exporting",
        "snapshot_digest": snapshot_hash, "deadline_local": started + duration,
        "exports": [], "source_release_authorized": False}
    try:
        for row in rows:
            remaining = ledger["deadline_local"] - time.monotonic()
            if remaining <= 0:
                raise ModelContextError("qwen4_source_export_lease_expired_keep_pins")
            identities = core.model_executor.collective_rpc(
                pin_request, timeout=remaining, args=(transaction_id, row["request_id"]))
            if (not isinstance(identities, list) or len(identities) != 1
                    or not isinstance(identities[0], dict)):
                raise ModelContextError("qwen4_source_requires_one_native_TP_worker_per_rank")
            identity = identities[0]
            if identity.get("parallel") != {
                    "ep_size": 2, "ep_rank": core.dp_rank, "tp_size": 1, "pp_size": 1}:
                raise ModelContextError("qwen4_source_native_rank_identity_mismatch")
            request = core.scheduler.requests[row["request_id"]]
            params = connector.export_active_request(request, row["kv_block_ids"][0])
            remaining = ledger["deadline_local"] - time.monotonic()
            if remaining <= 0:
                raise ModelContextError("qwen4_source_export_lease_expired_keep_pins")
            descriptor = validate_descriptor({
                "transaction_id": transaction_id, "source_engine_id": identity["engine_id"],
                "source_request_id": row["request_id"], "source_gpu_uuid": identity["gpu_uuid"],
                "snapshot_digest": snapshot_hash, "all_tokens_digest": digest(row["all_token_ids"]),
                "computed_prefix_digest": digest(row["all_token_ids"][:row["num_computed_tokens"]]),
                "model_fingerprint": fingerprint, "computed_tokens": row["num_computed_tokens"],
                "all_tokens_count": len(row["all_token_ids"]), "source_block_ids": row["kv_block_ids"][0],
                "block_size": core.scheduler.block_size, "lease_protocol": LEASE_PROTOCOL,
                "lease_duration_s": remaining})
            if identity.get("qwen_peer_source") is not None:
                provenance = identity["qwen_peer_source"]
                if (provenance.get("transaction_id") != transaction_id
                        or provenance.get("model_fingerprint") != fingerprint):
                    raise ModelContextError("qwen_EP4_source_weight_and_KV_transaction_mismatch")
                descriptor["weight_manifest_digest"] = provenance["manifest_digest"]
            ledger["exports"].append({"descriptor": descriptor, "kv_transfer_params": copy.deepcopy(params),
                "source_identity": copy.deepcopy(identity), "request_snapshot": copy.deepcopy(row)})
        current = core_fence_state(core, transaction_id)
        if current.get("metadata_digest") != snapshot_hash:
            raise ModelContextError("qwen4_source_changed_during_export_keep_pins")
        ledger["phase"] = "source_held_exported"
        return {"status": ledger["phase"], "transaction_id": transaction_id, "dp_rank": core.dp_rank,
                "ep_size": 2, "snapshot_digest": snapshot_hash, "request_count": len(rows),
                "exports": copy.deepcopy(ledger["exports"]), "source_release_authorized": False,
                "target_owned_kv_ack": False, "formal_ready": False}
    except BaseException:
        ledger["phase"] = "reconciliation_required"
        raise


def source_control(core, action, transaction_id, payload):
    if action in ("peer_identity", "authorize_EP4_received_retirement"):
        from sllm.spot.qwen_kv_release import source_control as release_control
        return release_control(core, action, transaction_id, payload)
    _transaction(transaction_id)
    validate_source(core)
    if action == "publish_weights":
        state = core_fence_state(core, transaction_id)
        if (not core_frozen(core) or core.engines_running or state.get("status") != "frozen"
                or getattr(core, "_spotserve_qwen4_exports", None) is not None):
            raise ModelContextError("qwen_publication_requires_frozen_source_before_KV_export")
        rows = core.model_executor.collective_rpc("export_qwen_ep2_peer_weights", timeout=30,
            args=(transaction_id, payload["fingerprint"], payload["config_sha256"]))
        if not isinstance(rows, list) or len(rows) != 1:
            raise ModelContextError("qwen_publication_one_owned_GPU_worker_required")
        return dict(transaction_id=transaction_id, dp_rank=core.dp_rank, manifest=rows[0])
    if action == "capabilities":
        return {"transaction_id": transaction_id, "qwen4_source_abi": SOURCE_ABI,
                "ep_size": 2, "dp_rank": core.dp_rank, "lease_protocol": LEASE_PROTOCOL,
                "source_release_supported": False, "formal_ready": False}
    if action == "export_requests":
        return export_requests(core, transaction_id, payload["lease_duration_s"])
    if action == "reconcile_EP4_received_abort":
        from sllm.vllm_qwen_ep4_target import reconcile_source_after_abort
        return reconcile_source_after_abort(core, transaction_id, payload)
    raise ModelContextError("qwen4_source_action_not_supported_no_release_or_implicit_resume")
