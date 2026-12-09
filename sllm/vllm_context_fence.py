"""Ordered, source-preserving pause/resume for synchronous vLLM 0.11.2 DP.

This is not a resize or a KV-transfer acknowledgement. The companion patch
places freeze/resume on the coordinator's existing ordered control stream.
Only after all ranks finish the native DP idle reduction may a snapshot be
observed. No Request, KV block or model allocation is freed here.
"""

import hashlib
import json

from sllm.spot.model_context import ModelContextError

FENCE_ABI = 1
CONTROL_MARKER = "SPOTSERVE_CONTEXT_FENCE"


def _transaction(value):
    if (not isinstance(value, str) or not value or len(value) > 128
            or not value.isascii()):
        raise ModelContextError("context_fence_invalid_transaction")
    return value


class CoordinatorContextFence:
    """Serial coordinator state; callbacks use the SAME socket as START_DP_WAVE.

    Invalid/repeated controls are reported in capability frames, not thrown
    through the coordinator event loop. A resume is only source-side rollback;
    the caller must first obtain every core's prepare-resume acknowledgement.
    """

    def __init__(self):
        self.active = None
        self.last_transaction = None
        self.used_transactions = set()
        self.phase = "open"
        self.error = None

    def capabilities(self):
        return {"spotserve_context_fence": FENCE_ABI,
                "active_transaction": self.active,
                "last_transaction": self.last_transaction,
                "phase": self.phase, "error": self.error}

    def handle(self, message, send_control, send_wave):
        if not isinstance(message, (list, tuple)) or not message or message[0] != CONTROL_MARKER:
            return None
        try:
            if len(message) != 3:
                raise ModelContextError("context_fence_invalid_control")
            _, action, txn = message
            _transaction(txn)
            if action == "freeze":
                if self.active == txn:
                    return "duplicate"
                if (self.active is not None or txn in self.used_transactions
                        or len(self.used_transactions) >= 1024):
                    raise ModelContextError("context_fence_transaction_conflict")
                # Set the fence before publishing. Even an uncertain send must
                # not permit a later FIRST_REQ/start_wave to pass the barrier.
                self.active = txn
                self.used_transactions.add(txn)
                self.phase = "holding"
                self.error = None
                send_control((action, txn))
                return "freeze"
            if action == "resume":
                if self.active is None and self.last_transaction == txn and self.phase == "resumed":
                    return "duplicate"
                if self.active != txn or self.error is not None:
                    raise ModelContextError("context_fence_resume_transaction_mismatch")
                send_control((action, txn))
                # Wake all ranks, including ranks without a retained request.
                send_wave()
                self.active = None
                self.last_transaction = txn
                self.phase = "resumed"
                return "resume"
            raise ModelContextError("context_fence_unknown_control")
        except Exception as exc:
            self.error = str(exc)
            return "error"


def core_frozen(core):
    return bool(getattr(core, "_spotserve_context_frozen", False))


def _geometry(core):
    p = core.vllm_config.parallel_config
    return (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
            p.data_parallel_rank, bool(p.enable_eplb))


def prepare_core_fence(core, transaction_id):
    """Read-only preflight. Unsupported cases do not close admission."""
    _transaction(transaction_id)
    p = core.vllm_config.parallel_config
    config = core.vllm_config
    if (not hasattr(core, "dp_group") or not core.has_coordinator
            or _geometry(core)[:3] != (4, 1, 1) or p.enable_eplb
            or p.data_parallel_external_lb or p.data_parallel_hybrid_lb
            or core.async_scheduling or core.batch_queue is not None
            or config.speculative_config is not None
            or not config.model_config.enforce_eager
            or config.model_config.is_encoder_decoder
            or config.model_config.multimodal_config is not None
            or config.lora_config is not None
            or core.scheduler.get_kv_connector() is not None):
        raise ModelContextError("context_fence_requires_sync_eager_internal_dp4_no_connector_lora_mm")
    # vLLM's eager dummy pass uses no attention metadata. Full CUDA graphs may
    # instead construct attention metadata, and LoRA dummy setup may change
    # adapters. Neither is admitted by this first source-only diagnostic.
    # Greedy requests also avoid claiming that dummy RNG consumption preserves
    # an unseeded sampling stream. RNG migration is a separate capability.
    if any(request.sampling_params is None or request.sampling_params.temperature != 0
           for request in core.scheduler.requests.values()):
        raise ModelContextError("context_fence_requires_greedy_requests")
    if (core_frozen(core)
            or getattr(core, "_spotserve_weight_stage_txn", None) is not None):
        raise ModelContextError("context_fence_existing_transaction_requires_reconciliation")
    return {"status": "eligible", "transaction_id": transaction_id,
            "dp_rank": core.dp_rank, "fence_abi": FENCE_ABI}


def _request_snapshot(core):
    rows = []
    for key, request in sorted(core.scheduler.requests.items()):
        tokens = list(request.all_token_ids)
        computed = request.num_computed_tokens
        if (not isinstance(computed, int) or not 0 <= computed <= len(tokens)
                or request.num_output_placeholders or request.spec_token_ids):
            raise ModelContextError("context_fence_unsupported_token_boundary")
        groups = core.scheduler.kv_cache_manager.get_block_ids(key)
        rows.append({"request_id": key, "source_object_id": id(request),
                     "status": str(request.status), "all_token_ids": tokens,
                     "output_token_ids": list(request.output_token_ids),
                     "num_computed_tokens": computed,
                     # Last sampled token often does not yet have KV. Never
                     # mislabel all sampled tokens as a computed prefix.
                     "pending_token_ids": tokens[computed:],
                     "kv_block_ids": [list(group) for group in groups]})
    value = {"requests": rows, "geometry": list(_geometry(core)),
             "scheduler_object_id": id(core.scheduler),
             "kv_manager_object_id": id(core.scheduler.kv_cache_manager),
             "executor_object_id": id(core.model_executor)}
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return value, hashlib.sha256(encoded).hexdigest()


def core_fence_control(core, message):
    """Called only from the core loop, after the previous synchronous step.

    Errors remain inspectable via utility RPCs. Raising from the input handler
    would kill the source and destroy exactly the state we need to preserve.
    """
    try:
        action, txn = message
        _transaction(txn)
        if action == "freeze":
            prepare_core_fence(core, txn)
            core._spotserve_context_txn = txn
            core._spotserve_context_phase = "quiescing"
            core._spotserve_context_deferred = []
            core._spotserve_context_snapshot = None
            core._spotserve_context_error = None
            core._spotserve_context_frozen = True
            # Idle ranks must join the same dummy loop as busy ranks until the
            # normal all-rank idle reduction completes (every 32 steps).
            core.engines_running = True
        elif action == "resume":
            if (getattr(core, "_spotserve_context_txn", None) != txn
                    or getattr(core, "_spotserve_context_phase", None) != "resume_prepared"
                    or getattr(core, "_spotserve_context_error", None) is not None):
                raise ModelContextError("context_fence_resume_not_prepared")
            prepare_core_resume(core, txn)
            deferred = core._spotserve_context_deferred
            core._spotserve_context_deferred = []
            core._spotserve_context_frozen = False
            core._spotserve_context_phase = "resumed"
            core.engines_running = True
            for kind, request in deferred:
                core._handle_client_request(kind, request)
        else:
            raise ModelContextError("context_fence_unknown_core_control")
    except Exception as exc:
        core._spotserve_context_error = str(exc)
        core._spotserve_context_phase = "reconciliation_required"


def defer_core_message(core, request_type, request, request_types):
    if not core_frozen(core):
        return False
    if request_type in (request_types.ADD, request_types.ABORT):
        core._spotserve_context_deferred.append((request_type, request))
        return True
    if request_type == request_types.START_DP_WAVE:
        # A later wave would invalidate quiescence. The ordered coordinator
        # fence must suppress it, rather than quietly replaying it during copy.
        core._spotserve_context_error = "context_fence_unexpected_start_wave"
        core._spotserve_context_phase = "reconciliation_required"
        return True
    return False


def guard_core_utility(core, method_name):
    # Other mutating utility RPCs (native reinitialize, restore, remap, etc.)
    # must not bypass the pause. The existing utility handler returns this
    # rejection to its caller without killing the source engine.
    if core_frozen(core) and method_name not in (
            "get_context_fence_state", "prepare_context_fence_resume",
            # This narrow entrypoint independently verifies transaction,
            # frozen metadata and worker ownership. Generic RPC stays blocked.
            "frozen_context_weight_stage"):
        raise ModelContextError("context_fence_mutating_utility_blocked")


def core_fence_state(core, transaction_id):
    _transaction(transaction_id)
    if getattr(core, "_spotserve_context_txn", None) != transaction_id:
        return {"status": "not_started", "transaction_id": transaction_id,
                "dp_rank": core.dp_rank}
    if error := getattr(core, "_spotserve_context_error", None):
        raise ModelContextError(error)
    phase = core._spotserve_context_phase
    if core_frozen(core) and not core.engines_running:
        snapshot, digest = _request_snapshot(core)
        saved = core._spotserve_context_snapshot
        if saved is None:
            core._spotserve_context_snapshot = (snapshot, digest)
        elif saved[1] != digest:
            core._spotserve_context_error = "context_fence_source_changed_while_frozen"
            raise ModelContextError(core._spotserve_context_error)
        if phase == "quiescing":
            phase = core._spotserve_context_phase = "frozen"
        return {"status": phase, "transaction_id": transaction_id,
                "dp_rank": core.dp_rank, "wave": core.current_wave,
                "source_snapshot": snapshot, "metadata_digest": digest,
                "target_owned_kv_ack": False, "resize_committed": False}
    return {"status": phase, "transaction_id": transaction_id,
            "dp_rank": core.dp_rank, "wave": core.current_wave}


def prepare_core_resume(core, transaction_id):
    if (not core_frozen(core) or core.engines_running
            or getattr(core, "_spotserve_weight_stage_txn", None) is not None):
        raise ModelContextError("context_fence_source_resume_not_safe")
    result = core_fence_state(core, transaction_id)
    if result["status"] not in ("frozen", "resume_prepared"):
        raise ModelContextError("context_fence_source_resume_missing_snapshot")
    core._spotserve_context_phase = "resume_prepared"
    return {"status": "resume_prepared", "transaction_id": transaction_id,
            "dp_rank": core.dp_rank, "wave": core.current_wave}
