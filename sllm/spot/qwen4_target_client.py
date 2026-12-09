"""Explicit two/four-rank target commit and native DP wake, without pausing B.

The caller owns exact source-export coverage, admission tasks, route publication
and source retirement. This adapter verifies per-rank receiver/commit/progress
coverage but never releases A. An ambiguous commit or wake has no blind retry.
"""

import asyncio
import math
import time

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _transaction
from sllm.vllm_nixl_handoff import digest


class Qwen4TargetClient:
    def __init__(self, client, transaction_id, *, ep_size=2):
        self.client, self.transaction_id = client, _transaction(transaction_id)
        if (type(ep_size) is not int or ep_size not in (2, 4)
                or client.client_count != 1 or list(client.engine_ranks_managed) != list(range(ep_size))
                or len(client.core_engines) != ep_size or len(set(client.core_engines)) != ep_size):
            raise ModelContextError("qwen4_target_client_must_cover_both_EP2_cores")
        self.size = ep_size
        self.engines = tuple(client.core_engines)
        self.phase = "new"
        self.commit_dispatched = False
        self.receipts = self.commit_acks = None

    def _scope(self):
        if (self.client.client_count != 1 or list(self.client.engine_ranks_managed) != list(range(self.size))
                or tuple(self.client.core_engines) != self.engines):
            raise ModelContextError("qwen4_target_client_native_cores_changed")

    async def _all(self, action, payloads, deadline):
        self._scope()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelContextError("qwen4_target_control_deadline_exceeded")
        rows = await asyncio.wait_for(asyncio.gather(*(
            self.client._call_utility_async("qwen4_target_control", action, self.transaction_id,
                payloads[rank], engine=engine) for rank, engine in enumerate(self.engines)
        )), timeout=remaining)
        if any(not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id
               or type(row.get("dp_rank")) is not int or row["dp_rank"] != rank
               for rank, row in enumerate(rows)):
            raise ModelContextError("qwen4_target_all_rank_transaction_coverage_required")
        return rows

    async def _wake(self, deadline):
        import msgspec.msgpack

        self._scope()
        self.client._ensure_stats_update_task()
        task = self.client.resources.stats_update_task
        if task is None or task.done():
            raise ModelContextError("qwen4_target_native_stats_forwarder_not_running")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelContextError("qwen4_target_wake_deadline_exceeded")
        # Native DPAsyncMPClient forwards this as (None, current_wave).
        # None means wake ALL native ranks, including those without imports.
        # Never change per-core engines_running or create a new DP group.
        await asyncio.wait_for(self.client.first_req_send_socket.send(
            msgspec.msgpack.encode(("FIRST_REQ", None))), timeout=remaining)

    async def commit_and_observe(self, receipts_by_rank, *, timeout_s):
        if (self.phase != "new" or type(timeout_s) not in (int, float)
                or not math.isfinite(timeout_s) or not 0 < timeout_s <= 30
                or len(receipts_by_rank) != self.size or not any(receipts_by_rank)):
            raise ModelContextError("qwen4_target_single_use_bounded_commit_and_two_rank_receipts_required")
        deadline = time.monotonic() + timeout_s
        payloads = [{"receipt_digests": {rid: digest(receipt) for rid, receipt in receipts.items()}}
                    for receipts in receipts_by_rank]
        self.receipts, self.phase = receipts_by_rank, "preparing"
        try:
            prepared = await self._all("prepare_commit", payloads, deadline)
            if any(row.get("status") != "target_commit_prepared"
                   or row.get("receipt_digests") != payloads[rank]["receipt_digests"]
                   for rank, row in enumerate(prepared)):
                raise ModelContextError("qwen4_target_prepare_commit_not_acknowledged")
            self.phase = "commit_unknown"
            self.commit_dispatched = True  # Before sending; never infer rollback from a lost ACK.
            acks = await self._all("commit", payloads, deadline)
            if any(row.get("status") != "target_committed"
                   or row.get("receipt_digests") != payloads[rank]["receipt_digests"]
                   for rank, row in enumerate(acks)):
                raise ModelContextError("qwen4_target_commit_not_acknowledged")
            self.commit_acks, self.phase = acks, "wake_unknown"
            await self._wake(deadline)
            while True:
                progress = await self._all("progress", [{} for _ in range(self.size)], deadline)
                for rank, row in enumerate(progress):
                    if (row.get("status") != "target_progress"
                            or row.get("receipt_digests") != payloads[rank]["receipt_digests"]
                            or set(row.get("output_tokens", {})) != set(receipts_by_rank[rank])
                            or any(type(count) is not int or count < 0 for count in row["output_tokens"].values())):
                        raise ModelContextError("qwen4_target_progress_owner_or_request_coverage_changed")
                if all(count > 0 for row in progress for count in row["output_tokens"].values()):
                    self.phase = "target_progress_observed"
                    return {"status": self.phase, "transaction_id": self.transaction_id,
                            "commit_acks": acks, "progress": progress,
                            "source_release_authorized": False, "formal_ready": False}
                await asyncio.sleep(min(.02, max(0, deadline - time.monotonic())))
        except BaseException:
            self.phase = "reconciliation_required"
            raise
