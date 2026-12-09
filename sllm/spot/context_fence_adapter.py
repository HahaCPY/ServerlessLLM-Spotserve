"""Explicit single-client source pause/resume, NOT the resize commit path.

An uncertain control send or missing acknowledgement keeps client admission
closed. There is deliberately no timeout-triggered release or blind retry.
The companion vLLM patch must gate every DPAsyncMPClient.add_request_async.
"""

import asyncio
import math
import time

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import CONTROL_MARKER, FENCE_ABI, _transaction


class ClientAdmissionFence:
    def __init__(self):
        self.gate = asyncio.Event()
        self.gate.set()
        self.lock = asyncio.Lock()
        self.transaction = None
        self.phase = "open"


def admission_fence(client):
    # Called synchronously before the first await on *every* add. An add that
    # started before begin_pause must not escape the same admission lock.
    value = getattr(client, "_spotserve_context_admission", None)
    if value is None:
        value = client._spotserve_context_admission = ClientAdmissionFence()
    return value


async def fenced_add_request(client, request):
    fence = admission_fence(client)
    while True:
        await fence.gate.wait()
        async with fence.lock:
            if not fence.gate.is_set():
                continue
            return await client._spotserve_add_request_unfenced_async(request)


class SourceContextFence:
    def __init__(self, client, transaction_id, timeout_s=30.0):
        self.client = client
        self.transaction_id = _transaction(transaction_id)
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ModelContextError("context_fence_timeout_must_be_positive")
        self.timeout_s = timeout_s
        self.fence = admission_fence(client)
        self.status = "not_started"

    def _scope(self):
        if (self.client.client_count != 1
                or list(self.client.engine_ranks_managed) != list(range(4))
                or len(self.client.core_engines) != 4):
            raise ModelContextError("context_fence_requires_one_client_managing_all_four_cores")

    async def _all(self, method, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelContextError("context_fence_deadline_exceeded")
        rows = await asyncio.wait_for(asyncio.gather(*(
            self.client._call_utility_async(method, self.transaction_id, engine=engine)
            for engine in self.client.core_engines
        ), return_exceptions=True), timeout=remaining)
        if any(isinstance(row, BaseException) for row in rows):
            raise ModelContextError("context_fence_core_rpc_failed")
        if (any(not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id
                for row in rows) or {row.get("dp_rank") for row in rows} != set(range(4))):
            raise ModelContextError("context_fence_core_coverage_mismatch")
        return rows

    async def _send(self, action, deadline):
        import msgspec.msgpack

        self.client._ensure_stats_update_task()
        await asyncio.wait_for(self.client.first_req_send_socket.send(
            msgspec.msgpack.encode((CONTROL_MARKER, action, self.transaction_id))),
            timeout=max(.001, deadline - time.monotonic()))

    async def _wait(self, check, deadline):
        while not check():
            if time.monotonic() >= deadline:
                raise ModelContextError("context_fence_deadline_exceeded")
            task = self.client.resources.stats_update_task
            if task is not None and task.done():
                raise ModelContextError("context_fence_stats_task_stopped")
            await asyncio.sleep(min(.02, max(.001, deadline - time.monotonic())))

    def _capabilities(self):
        return getattr(self.client, "_spotserve_context_capabilities", {})

    async def pause(self):
        self._scope()
        if self.status != "not_started":
            raise ModelContextError("context_fence_adapter_is_single_use")
        deadline = time.monotonic() + self.timeout_s
        self.client._ensure_stats_update_task()
        # Runtime advertisement matters: source markers alone do not prove the
        # already-running coordinator understands this control message.
        await self._wait(lambda: self._capabilities().get("spotserve_context_fence") == FENCE_ABI,
                         deadline)
        sent = False
        claimed = False
        try:
            await asyncio.wait_for(self.fence.lock.acquire(),
                                   timeout=max(.001, deadline - time.monotonic()))
            try:
                if self.fence.transaction is not None:
                    raise ModelContextError("context_fence_client_already_closed")
                self.fence.transaction = self.transaction_id
                claimed = True
                self.fence.phase = self.status = "preflight"
                self.fence.gate.clear()
                rows = await self._all("prepare_context_fence", deadline)
                if any(row.get("status") != "eligible" or row.get("fence_abi") != FENCE_ABI
                       for row in rows):
                    raise ModelContextError("context_fence_preflight_rejected")
                # Set before await: a timeout/cancellation may still have sent.
                sent = True
                self.fence.phase = self.status = "quiescing"
                await self._send("freeze", deadline)
            finally:
                self.fence.lock.release()
            while True:
                rows = await self._all("get_context_fence_state", deadline)
                caps = self._capabilities()
                if caps.get("error"):
                    raise ModelContextError("context_fence_coordinator_rejected_control")
                if all(row.get("status") == "frozen" for row in rows):
                    waves = {row.get("wave") for row in rows}
                    if (len(waves) == 1 and self.client.current_wave in waves
                            and not self.client.engines_running
                            and caps.get("active_transaction") == self.transaction_id):
                        self.fence.phase = self.status = "frozen"
                        return {"status": "source_frozen", "transaction_id": self.transaction_id,
                                "cores": rows, "target_owned_kv_ack": False,
                                "resize_committed": False}
                if time.monotonic() >= deadline:
                    raise ModelContextError("context_fence_deadline_exceeded")
                await asyncio.sleep(min(.02, deadline - time.monotonic()))
        except BaseException:
            # Preflight only reads state; no source action was sent yet.
            if not sent and claimed:
                self.fence.transaction = None
                self.fence.phase = "open"
                self.fence.gate.set()
                self.status = "preflight_failed"
            elif sent:
                self.fence.phase = self.status = "reconciliation_required"
            raise

    async def resume_source(self):
        self._scope()
        if self.fence.transaction != self.transaction_id or self.status not in (
                "frozen", "reconciliation_required"):
            raise ModelContextError("context_fence_no_matching_paused_source")
        deadline = time.monotonic() + self.timeout_s
        try:
            rows = await self._all("prepare_context_fence_resume", deadline)
            if any(row.get("status") != "resume_prepared" for row in rows):
                raise ModelContextError("context_fence_source_resume_not_acknowledged")
            self.fence.phase = self.status = "resuming"
            await self._send("resume", deadline)
            while True:
                rows = await self._all("get_context_fence_state", deadline)
                caps = self._capabilities()
                if caps.get("error"):
                    raise ModelContextError("context_fence_coordinator_rejected_resume")
                if (all(row.get("status") == "resumed" for row in rows)
                        and caps.get("active_transaction") is None
                        and caps.get("last_transaction") == self.transaction_id
                        and caps.get("phase") == "resumed"):
                    self.fence.transaction = None
                    self.fence.phase = self.status = "resumed"
                    self.fence.gate.set()
                    return {"status": "source_resumed", "transaction_id": self.transaction_id,
                            "requests_preserved_in_source": True, "resize_committed": False}
                if time.monotonic() >= deadline:
                    raise ModelContextError("context_fence_deadline_exceeded")
                await asyncio.sleep(.02)
        except BaseException:
            self.fence.phase = self.status = "reconciliation_required"
            raise
