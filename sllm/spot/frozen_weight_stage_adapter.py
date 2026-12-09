"""Compose a verified source pause with staging/discard, never serving resize.

The existing receipt/accounting validator is reused through a narrow backend
facade. All actual worker operations go through the transaction/digest-bound
EngineCore entrypoint; generic collective_rpc is never enabled while frozen.
"""

import asyncio
import math
import time
from types import SimpleNamespace

from .model_context import ModelContextError
from .retained_ep_adapter import RetainedEPStagingAdapter


class FrozenSourceWeightStaging:
    def __init__(self, fence, *, revision, reserve_bytes, timeout_s=60, probe_binding=False):
        if (not isinstance(revision, str) or not revision or type(reserve_bytes) is not int
                or reserve_bytes < 0 or not math.isfinite(timeout_s) or timeout_s <= 0
                or type(probe_binding) is not bool):
            raise ValueError("frozen_stage_identity_budget_timeout_required")
        self.fence, self.client = fence, fence.client
        self.revision, self.reserve_bytes, self.timeout_s = revision, reserve_bytes, timeout_s
        self.transaction_id = fence.transaction_id
        self.snapshot_id = "weights-" + self.transaction_id
        self.status, self.digests, self.discarded = "new", {}, set()
        self.probe_binding, self.binding_report = probe_binding, None
        self.engine = SimpleNamespace(engine_core=SimpleNamespace(
            core_engines=list(self.client.core_engines), _call_utility_async=self._call))

    async def _operation(self, engine, action, payload):
        return await self.client._call_utility_async(
            "frozen_context_weight_stage", self.transaction_id, self.digests[engine],
            action, payload, engine=engine)

    async def _call(self, method, *args, engine):
        if not args or args[0] != self.transaction_id or engine not in self.digests:
            raise ModelContextError("frozen_stage_adapter_transaction_or_engine_mismatch")
        if method == "begin_retained_ep_weight_stage" and len(args) == 1:
            # SourceContextFence has already gated admission and all ranks.
            # Do NOT call the incompatible legacy idle-only barrier.
            return {"status": "admission_deferred", "transaction_id": self.transaction_id}
        if method == "prepare_retained_ep_weight_stage" and len(args) == 5:
            _, plan, owners, snapshot, reserve = args
            return await self._operation(engine, "prepare", {
                "plan": plan, "rank_owners": owners,
                "snapshot_id": snapshot, "reserve_bytes": reserve,
            })
        if method == "stage_retained_ep_weight_stage" and len(args) == 1:
            return await self._operation(engine, "stage", {})
        if method == "abort_retained_ep_weight_stage" and len(args) == 1:
            result = await self._operation(engine, "discard", {})
            if (isinstance(result, dict) and result.get("status") in {"aborted", "not_started"}
                    and result.get("transaction_id") == self.transaction_id):
                self.discarded.add(engine)
            return result
        raise ModelContextError("frozen_stage_adapter_generic_rpc_not_permitted")

    async def get_model_context_inventory(self, revision, *, include_digests, pin,
                                          timeout_s, snapshot_id):
        if (revision != self.revision or include_digests is not True or pin is not True
                or snapshot_id != self.snapshot_id):
            raise ModelContextError("frozen_stage_inventory_must_match_owned_snapshot")
        rows = await asyncio.gather(*(
            asyncio.wait_for(self._operation(engine, "pin", {
                "revision": revision, "snapshot_id": snapshot_id,
            }), timeout_s) for engine in self.client.core_engines
        ), return_exceptions=True)
        if any(isinstance(row, BaseException) for row in rows):
            raise ModelContextError("frozen_stage_pin_rpc_failed")
        if any(not isinstance(row, dict) or row.get("status") != "pinned"
               or row.get("transaction_id") != self.transaction_id
               or not isinstance(row.get("workers"), list) or len(row["workers"]) != 1
               for row in rows):
            raise ModelContextError("frozen_stage_pin_coverage_invalid")
        workers = [row["workers"][0] for row in rows]
        return {"workers": workers, "worker_count": len(workers)}

    async def unpin_model_context_inventory(self, snapshot_id, *, timeout_s):
        # Atomic owned discard already verified originals and released pins.
        # A general unpin RPC here would reopen the old guard bypass.
        if snapshot_id != self.snapshot_id or self.discarded != set(self.client.core_engines):
            raise ModelContextError("frozen_stage_discard_not_acknowledged_on_all_cores")
        return {"snapshot_id": snapshot_id, "owned_pins_released": True}

    async def _probe_binding(self):
        rows = await asyncio.gather(*(
            asyncio.wait_for(self._operation(engine, "probe_binding", {}), self.timeout_s)
            for engine in self.client.core_engines
        ), return_exceptions=True)
        if (any(not isinstance(row, list) or len(row) != 1
                or not isinstance(row[0], dict) for row in rows)):
            raise ModelContextError("frozen_binding_probe_rpc_incomplete_keep_sources")
        workers = [row[0] for row in rows]
        if (len(workers) != 4 or {row.get("rank") for row in workers} != set(range(4))
                or len({row.get("owner") for row in workers}) != 4
                or any(row.get("status") != "binding_probe_rolled_back"
                       or row.get("transaction_id") != self.transaction_id
                       or row.get("snapshot_id") != self.snapshot_id
                       or not isinstance(row.get("owner"), str) or not row["owner"]
                       or row.get("weight_bindings_exercised") is not (row["rank"] < 3)
                       or any(row.get(key) is not True for key in (
                           "source_weights_unchanged", "source_metadata_restored",
                           "source_worker_groups_unchanged", "all_ranks_rollback_verified",
                           "owned_pin_retained"))
                       or any(row.get(key) is not False for key in (
                           "active_model_rebound", "candidate_worker_groups_activated",
                           "resize_committed", "kv_recovery_verified", "formal_ready"))
                       for row in workers)):
            raise ModelContextError("frozen_binding_probe_acknowledgement_invalid")
        self.binding_report = {"status": "four_rank_bindings_rolled_back",
                               "workers": workers, "resize_committed": False,
                               "kv_recovery_verified": False, "formal_ready": False}

    async def run(self):
        if self.status != "new":
            raise ModelContextError("frozen_stage_adapter_is_single_use")
        self.status = "preflight"
        self.fence._scope()
        if (self.fence.status != "frozen" or self.fence.fence.gate.is_set()
                or self.fence.fence.transaction != self.transaction_id):
            raise ModelContextError("frozen_stage_requires_verified_closed_source")
        before = await self.fence._all("get_context_fence_state", time.monotonic() + self.timeout_s)
        if any(row.get("status") != "frozen" or not row.get("metadata_digest") for row in before):
            raise ModelContextError("frozen_stage_requires_all_four_frozen_snapshots")
        self.digests = {engine: row["metadata_digest"]
                        for engine, row in zip(self.client.core_engines, before)}
        adapter = RetainedEPStagingAdapter(
            self, revision=self.revision, transaction_id=self.transaction_id,
            reserve_bytes=self.reserve_bytes, timeout_s=self.timeout_s,
            after_verified_stage=self._probe_binding if self.probe_binding else None)
        try:
            result = await adapter.run()
            after = await self.fence._all("get_context_fence_state", time.monotonic() + self.timeout_s)
            if (any(row.get("status") != "frozen" for row in after)
                    or [row.get("metadata_digest") for row in after] != list(self.digests.values())
                    or self.fence.fence.gate.is_set()):
                raise ModelContextError("frozen_stage_source_changed_before_explicit_resume")
        except BaseException:
            self.status = "reconciliation_required"
            raise
        self.status = "staging_verified_and_discarded_source_still_frozen"
        return {**result, "status": self.status, "binding_probe": self.binding_report,
                "scope": ("paused_source_temporary_binding_rollback_not_resize_or_kv_transfer"
                          if self.probe_binding else
                          "paused_source_weight_staging_discard_not_install_resize_or_kv_transfer"),
                "source_still_frozen": True, "source_metadata_unchanged": True,
                "target_owned_kv_ack": False, "resize_committed": False, "formal_ready": False}
