"""Native precommit EP4 received-abort -> both EP2 cores -> ordered resume.

No automatic rollback after an ambiguous receive or commit. Callers must have
complete held receipts and persist every transition. This never changes routing,
retires a source, retries an RPC, or claims inference/F1/F2 correctness.
"""

import asyncio
import copy
import inspect
import math
import time

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest


class QwenEP4ReceivedRollback:
    def __init__(self, source_fence, target_client, *, save):
        if not callable(save):
            raise ModelContextError("qwen_EP4_rollback_requires_durable_phase_recorder")
        self.source, self.target, self.save = source_fence, target_client, save
        self.phase = "new"
        self.transaction_id = source_fence.transaction_id

    async def _phase(self, value):
        self.phase = value
        result = self.save(dict(phase=value, transaction_id=self.transaction_id,
                               source_release_authorized=False, formal_ready=False))
        if inspect.isawaitable(result):
            await result

    async def run(self, receipts_by_rank, *, deadline):
        if (self.phase != "new" or self.source.status != "frozen"
                or self.source.fence.gate.is_set()
                or self.source.fence.transaction != self.transaction_id
                or self.target.transaction_id != self.transaction_id
                or self.target.size != 4 or self.target.commit_dispatched
                or self.target.phase not in ("new", "reconciliation_required")
                or type(deadline) not in (int, float) or not math.isfinite(deadline)
                or deadline <= time.monotonic()
                or not isinstance(receipts_by_rank, list) or len(receipts_by_rank) != 4
                or any(not isinstance(row, dict) for row in receipts_by_rank)):
            raise ModelContextError("qwen_EP4_rollback_requires_uncommitted_owned_frozen_source_and_four_receipt_sets")
        self.source._scope()
        self.target._scope()
        receipts = copy.deepcopy(receipts_by_rank)
        payloads = [dict(receipt_digests={rid: digest(receipt) for rid, receipt in row.items()})
                    for row in receipts]
        try:
            await self._phase("target_abort_unknown")
            acks = await self.target._all("abort_received", payloads, deadline)
            if any(ack.get("status") != "target_aborted_after_native_receive"
                   or ack.get("target_request_freed") is not True
                   or ack.get("native_receive_success") is not True
                   or ack.get("target_committed") is not False
                   or ack.get("receipt_digests") != payloads[rank]["receipt_digests"]
                   or not isinstance(ack.get("identity"), dict)
                   for rank, ack in enumerate(acks)):
                raise ModelContextError("qwen_EP4_rollback_all_native_target_abort_ACKs_required")
            self.target.phase = "received_abort_acknowledged"
            await self._phase("source_export_unpin_unknown")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("qwen_EP4_abort_deadline_before_source_reconciliation")
            replies = await asyncio.wait_for(asyncio.gather(*(
                self.source.client._call_utility_async("qwen4_source_control",
                    "reconcile_EP4_received_abort", self.transaction_id,
                    dict(abort_acks=acks, receipts_by_rank=receipts), engine=engine)
                for engine in self.source.client.core_engines)), timeout=remaining)
            if (len(replies) != 2 or {r.get("dp_rank") for r in replies} != {0, 1}
                    or any(r.get("status") != "source_exports_reconciled_after_EP4_received_abort"
                           or r.get("transaction_id") != self.transaction_id
                           or r.get("source_still_frozen") is not True
                           or r.get("model_weight_pins_released") is not False for r in replies)):
                raise ModelContextError("qwen_EP4_rollback_both_source_reconciliation_ACKs_required")
            await self._phase("ordered_source_resume_unknown")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("qwen_EP4_abort_deadline_before_ordered_resume")
            resumed = await asyncio.wait_for(self.source.resume_source(), timeout=remaining)
            if (resumed.get("status") != "source_resumed"
                    or resumed.get("transaction_id") != self.transaction_id
                    or resumed.get("requests_preserved_in_source") is not True
                    or not self.source.fence.gate.is_set()):
                raise ModelContextError("qwen_EP4_rollback_native_resume_not_acknowledged")
            await self._phase("source_resumed_after_confirmed_EP4_abort")
            return dict(status=self.phase, transaction_id=self.transaction_id,
                        target_abort_acks=acks, source_reconciliation=replies,
                        source_release_authorized=False, formal_ready=False)
        except BaseException:
            # Even if native resume may have happened, an unknown ACK must not
            # admit new requests or advertise a successful service rollback.
            self.source.fence.gate.clear()
            self.source.fence.phase = self.source.status = "reconciliation_required"
            await self._phase("reconciliation_required_no_retry_keep_source")
            raise
