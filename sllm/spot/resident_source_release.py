"""Explicit, receipt-bound release of an owned native EP1 UniProc source.

This is not Ray actor/node termination or a universal GPU-free-memory proof.
Unsupported managers/executors fail before shutdown; an uncertain shutdown is
never retried automatically or converted to a success acknowledgement.
"""

import asyncio

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest


class NativeResidentSourceRelease:
    def __init__(self, engine, handoff):
        self.engine, self.handoff = engine, handoff
        self.transaction_id, self.phase, self.receipt = handoff.transaction_id, "new", None

    async def release(self, transaction):
        if transaction != self.transaction_id or self.phase != "new":
            raise ModelContextError("resident_source_release_not_new_or_not_owned")
        h, engine = self.handoff, self.engine
        if (engine.engine_core is not h.source or not h.receipt_verified or not h.commit_sent
                or h.transaction is None or h.transaction.status != "committed"
                or h.commit_ack != {"status": "target_committed", "transaction_id": transaction}
                or not isinstance(h.receipt, dict) or h.receipt.get("transaction_id") != transaction
                or not isinstance(h.authorization, dict)
                or h.authorization.get("status") != "source_release_authorized"
                or h.authorization.get("transaction_id") != transaction
                or h.authorization.get("receipt_digest") != digest(h.receipt)):
            raise ModelContextError("resident_source_release_requires_committed_transaction_and_target_owned_KV")
        parallel = engine.vllm_config.parallel_config
        manager = getattr(getattr(engine.engine_core, "resources", None), "engine_manager", None)
        processes = tuple(getattr(manager, "processes", ()) or ())
        if ((parallel.data_parallel_size, parallel.data_parallel_rank,
             parallel.tensor_parallel_size, parallel.pipeline_parallel_size) != (1, 0, 1, 1)
                or parallel.distributed_executor_backend != "uni"
                or len(processes) != 1 or not callable(getattr(engine, "shutdown", None))
                or any(type(getattr(p, "pid", None)) is not int or p.pid <= 0
                       or not callable(getattr(p, "is_alive", None)) or not p.is_alive()
                       for p in processes)):
            raise ModelContextError("resident_source_release_requires_one_owned_local_UniProc_engine")
        self.phase = "authorizing"
        try:
            # Revalidate the held source's unchanged snapshot, deadline and
            # all-rank target weight/KV ownership immediately before shutdown.
            result = await h.source_control("authorize_source_release", {
                "receipt": h.receipt, "target_weight_identities": h.target_weight_identities})
            if (not isinstance(result, dict) or result.get("status") != "source_release_authorized"
                    or result.get("transaction_id") != transaction
                    or result.get("receipt_digest") != digest(h.receipt)):
                raise ModelContextError("resident_source_release_reauthorization_not_acknowledged")
            if engine.engine_core is not h.source or tuple(manager.processes) != processes:
                raise ModelContextError("resident_source_engine_owner_changed_before_shutdown")
            self.phase = "shutdown_entered"
            # Native AsyncLLM/MPClient shutdown explicitly supports thread-safe
            # task/socket cancellation; avoid blocking the router event loop.
            await asyncio.to_thread(engine.shutdown)
            if any(p.is_alive() for p in processes):
                raise ModelContextError("resident_source_process_exit_not_observed")
            self.receipt = {"status": "source_released", "transaction_id": transaction}
            self.phase = "released"
            return dict(self.receipt)
        except BaseException:
            self.phase = "release_requires_reconciliation"
            raise
