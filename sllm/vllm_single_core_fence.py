"""Single-core source-only fence for synchronous eager TP1/PP1/DP1 vLLM.

Separate from the four-core coordinator protocol. Utility calls run on the
native core loop after the previous synchronous GPU step. No weight, request,
KV allocation or token is moved or freed. A timeout never authorizes release.
"""

import asyncio
import math

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _request_snapshot, _transaction

SINGLE_CORE_FENCE_ABI = 1


def validate_scope(core):
    config = core.vllm_config
    p = config.parallel_config
    if (type(p.data_parallel_size) is not int or p.data_parallel_size != 1
            or p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1
            or p.data_parallel_rank != 0 or p.enable_eplb
            or p.data_parallel_external_lb or p.data_parallel_hybrid_lb
            or core.has_coordinator or hasattr(core, "dp_group")
            or core.client_count != 1 or core.async_scheduling or core.batch_queue is not None
            or config.speculative_config is not None or config.lora_config is not None
            or not config.model_config.enforce_eager or config.model_config.is_encoder_decoder
            or config.model_config.multimodal_config is not None
            or core.scheduler.get_kv_connector() is not None):
        raise ModelContextError("single_core_fence_requires_sync_eager_dp1_tp1_pp1_no_connector")
    if any(request.sampling_params is None or request.sampling_params.temperature != 0
           for request in core.scheduler.requests.values()):
        raise ModelContextError("single_core_fence_requires_greedy_requests")


def frozen(core):
    return bool(getattr(core, "_spotserve_single_core_frozen", False))


def capabilities(core):
    validate_scope(core)
    return {"single_core_fence_abi": SINGLE_CORE_FENCE_ABI, "geometry": [1, 1, 1, 0],
            "source_only": True, "target_owned_kv_ack": False, "resize_committed": False}


def source_state(core, transaction_id):
    _transaction(transaction_id)
    validate_scope(core)
    if getattr(core, "_spotserve_single_core_transaction", None) != transaction_id:
        raise ModelContextError("single_core_fence_transaction_mismatch")
    if getattr(core, "_spotserve_single_core_error", None):
        raise ModelContextError(core._spotserve_single_core_error)
    phase = core._spotserve_single_core_phase
    if frozen(core):
        snapshot, digest = _request_snapshot(core)
        if digest != core._spotserve_single_core_snapshot[1]:
            core._spotserve_single_core_error = "single_core_source_metadata_changed"
            raise ModelContextError(core._spotserve_single_core_error)
    else:
        snapshot, digest = core._spotserve_single_core_snapshot
    return {"status": phase, "transaction_id": transaction_id,
            "source_snapshot": snapshot, "metadata_digest": digest,
            "source_only": True, "target_owned_kv_ack": False,
            "resize_committed": False, "formal_ready": False}


def freeze_source(core, transaction_id):
    _transaction(transaction_id)
    validate_scope(core)
    if frozen(core):
        return source_state(core, transaction_id)
    used = getattr(core, "_spotserve_single_core_used_transactions", set())
    if transaction_id in used or len(used) >= 1024:
        raise ModelContextError("single_core_fence_transaction_replayed_or_limit_reached")
    if getattr(core, "_spotserve_weight_stage_txn", None) is not None:
        raise ModelContextError("single_core_existing_weight_transaction")
    # Snapshot BEFORE closing: validation failure has no mutation. This utility
    # executes in the sole native core loop; no model step can interleave.
    snapshot = _request_snapshot(core)
    core._spotserve_single_core_snapshot = snapshot
    core._spotserve_single_core_transaction = transaction_id
    core._spotserve_single_core_error = None
    core._spotserve_single_core_phase = "frozen"
    core._spotserve_single_core_deferred = []
    core._spotserve_single_core_used_transactions = used | {transaction_id}
    core._spotserve_single_core_frozen = True
    return source_state(core, transaction_id)


def prepare_resume(core, transaction_id):
    result = source_state(core, transaction_id)
    if not frozen(core) or result["status"] not in ("frozen", "resume_prepared"):
        raise ModelContextError("single_core_source_resume_not_safe")
    if getattr(core, "_spotserve_weight_stage_txn", None) is not None:
        raise ModelContextError("single_core_source_has_owned_staging")
    core._spotserve_single_core_phase = "resume_prepared"
    return source_state(core, transaction_id)


def resume_source(core, transaction_id):
    result = source_state(core, transaction_id)
    if not frozen(core) and result["status"] == "resumed":
        return result
    if not frozen(core) or result["status"] != "resume_prepared":
        raise ModelContextError("single_core_resume_requires_prepare_ack")
    deferred = core._spotserve_single_core_deferred
    core._spotserve_single_core_deferred = []
    core._spotserve_single_core_frozen = False
    core._spotserve_single_core_phase = "resumed"
    try:
        for kind, request in deferred:
            core._handle_client_request(kind, request)
    except BaseException:
        # A partially replayed input sequence is not a verified rollback.
        core._spotserve_single_core_frozen = True
        core._spotserve_single_core_phase = "reconciliation_required"
        core._spotserve_single_core_error = "single_core_deferred_replay_failed"
        raise
    return source_state(core, transaction_id)


def defer_message(core, kind, request, request_types):
    if frozen(core) and kind in (request_types.ADD, request_types.ABORT):
        core._spotserve_single_core_deferred.append((kind, request))
        return True
    return False


def guard_utility(core, method):
    if frozen(core) and method not in (
            "get_single_core_source_state", "prepare_single_core_source_resume",
            "resume_single_core_source", "freeze_single_core_source",
            "get_single_core_context_capabilities"):
        raise ModelContextError("single_core_fence_mutating_utility_blocked")


async def fenced_add(client, request):
    fence = admission_fence(client)
    while True:
        await fence.gate.wait()
        async with fence.lock:
            if fence.gate.is_set():
                return await client._spotserve_single_core_add_unfenced(request)


class SingleCoreSourceFence:
    def __init__(self, client, transaction_id, timeout_s=30.0):
        self.client, self.transaction_id = client, _transaction(transaction_id)
        if type(timeout_s) not in (float, int) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ModelContextError("single_core_fence_timeout_invalid")
        self.timeout_s, self.status = timeout_s, "new"
        self.admission = admission_fence(client)

    def _scope(self):
        if (self.client.vllm_config.parallel_config.data_parallel_size != 1
                or self.client.client_count != 1 or list(self.client.engine_ranks_managed) != [0]
                or self.client.core_engines != [self.client.core_engine]):
            raise ModelContextError("single_core_fence_requires_one_frontend_one_core")

    async def _rpc(self, method):
        row = await self.client.call_utility_async(method, self.transaction_id)
        if not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id:
            raise ModelContextError("single_core_fence_receipt_identity_mismatch")
        return row

    async def pause(self):
        self._scope()
        if self.status != "new":
            raise ModelContextError("single_core_fence_adapter_single_use")
        async with asyncio.timeout(self.timeout_s):
            caps = await self.client.call_utility_async("get_single_core_context_capabilities")
            if not isinstance(caps, dict) or caps.get("single_core_fence_abi") != SINGLE_CORE_FENCE_ABI:
                raise ModelContextError("single_core_fence_native_capability_missing")
            async with self.admission.lock:
                if self.admission.transaction is not None:
                    raise ModelContextError("single_core_fence_frontend_already_closed")
                self.admission.transaction = self.transaction_id
                self.admission.gate.clear()
                self.admission.phase = self.status = "freeze_sent"
                # Cancellation/lost receipt may follow a successful freeze.
                # Never automatically reopen admission or release source state.
                try:
                    row = await self._rpc("freeze_single_core_source")
                    if row.get("status") != "frozen":
                        raise ModelContextError("single_core_freeze_not_acknowledged")
                    self.admission.phase = self.status = "frozen"
                    self.metadata_digest = row["metadata_digest"]
                    return row
                except BaseException:
                    self.admission.phase = self.status = "reconciliation_required"
                    raise

    async def inspect(self):
        return await asyncio.wait_for(self._rpc("get_single_core_source_state"), self.timeout_s)

    async def resume_source(self):
        self._scope()
        if (self.admission.transaction != self.transaction_id
                or self.status not in ("frozen", "reconciliation_required")):
            raise ModelContextError("single_core_resume_no_matching_source")
        try:
            async with asyncio.timeout(self.timeout_s):
                row = await self._rpc("prepare_single_core_source_resume")
                if row.get("status") != "resume_prepared":
                    raise ModelContextError("single_core_prepare_resume_not_acknowledged")
                row = await self._rpc("resume_single_core_source")
                if row.get("status") != "resumed":
                    raise ModelContextError("single_core_resume_not_acknowledged")
            self.admission.transaction = None
            self.admission.phase = self.status = "resumed"
            self.admission.gate.set()
            return row
        except BaseException:
            self.admission.phase = self.status = "reconciliation_required"
            raise
