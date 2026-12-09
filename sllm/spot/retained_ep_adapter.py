"""Explicit weight-only diagnostic adapter; never switches serving traffic.

All four old EngineCores enter a quiescent admission barrier. Successful staged
weights are verified then discarded, leaving the original EP4 model installed.
An uncertain collective failure keeps pins/admission closed for reconciliation.
This adapter deliberately does not supply a fake transaction commit/KV ACK.
"""

from __future__ import annotations

import asyncio
import math

from .model_context import (
    ModelContextError, RequiredShard, Shard, WeightReceipt,
    model_context_plan_to_wire, validate_weight_receipt,
)
from sllm.vllm_retained_ep import build_ep4_to_ep3_weight_plan


class RetainedEPStagingAdapter:
    def __init__(self, backend, *, revision, transaction_id, reserve_bytes, timeout_s=60,
                 after_verified_stage=None):
        if (not revision or not transaction_id or type(reserve_bytes) is not int
                or reserve_bytes < 0 or not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("explicit_weight_stage_identity_budget_timeout_required")
        self.backend = backend
        self.revision, self.transaction_id = revision, transaction_id
        self.snapshot_id = "weights-" + transaction_id
        self.reserve_bytes, self.timeout_s = reserve_bytes, timeout_s
        self.status = "new"
        self.cleanup_errors = []
        self._collective_uncertain = False
        if after_verified_stage is not None and not callable(after_verified_stage):
            raise ValueError("verified_stage_hook_must_be_callable")
        self.after_verified_stage = after_verified_stage

    async def _all(self, method, *args):
        core = self.backend.engine.engine_core
        engines = list(getattr(core, "core_engines", ()) or ())
        call = getattr(core, "_call_utility_async", None)
        if len(engines) != 4 or not callable(call):
            raise ModelContextError("four_old_dp_engine_utility_rpcs_required")
        # Wait for every RPC outcome before cleanup; no background prepare task
        # may race an abort request sent after an early gather exception.
        try:
            results = await asyncio.gather(*(
                asyncio.wait_for(call(method, *args, engine=engine), self.timeout_s)
                for engine in engines
            ), return_exceptions=True)
        except BaseException:
            if method == "stage_retained_ep_weight_stage":
                self._collective_uncertain = True
            raise
        if any(isinstance(row, BaseException) for row in results):
            if method == "stage_retained_ep_weight_stage":
                self._collective_uncertain = True
            raise ModelContextError(f"{method}_rpc_failed:{results}")
        return results

    async def _cleanup(self):
        try:
            results = await self._all("abort_retained_ep_weight_stage", self.transaction_id)
            if any(row.get("status") not in {"aborted", "not_started"}
                   or row.get("transaction_id") != self.transaction_id for row in results):
                raise ModelContextError("weight_stage_abort_not_acknowledged")
        except Exception as exc:
            self.cleanup_errors.append(str(exc))
            return
        try:
            await self.backend.unpin_model_context_inventory(self.snapshot_id, timeout_s=self.timeout_s)
        except Exception as exc:
            self.cleanup_errors.append(str(exc))

    async def run(self):
        if self.status != "new":
            raise ModelContextError("weight_stage_adapter_cannot_be_replayed")
        self.status = "beginning"
        try:
            barriers = await self._all("begin_retained_ep_weight_stage", self.transaction_id)
            if any(not isinstance(row, dict) or row.get("status") != "admission_deferred"
                   or row.get("transaction_id") != self.transaction_id for row in barriers):
                raise ModelContextError("all_old_cores_must_acknowledge_idle_barrier")
            report = await self.backend.get_model_context_inventory(
                self.revision, include_digests=True, pin=True,
                timeout_s=self.timeout_s, snapshot_id=self.snapshot_id)
            plan, owners, snapshot = build_ep4_to_ep3_weight_plan(report, self.transaction_id)
            self.status = "preparing"
            prepared = await self._all("prepare_retained_ep_weight_stage", self.transaction_id,
                                       model_context_plan_to_wire(plan), owners, snapshot,
                                       self.reserve_bytes)
            local_prepared = [row for rows in prepared for row in rows]
            if (len(local_prepared) != 4
                    or {r.get("owner") for r in local_prepared} != set(owners)
                    or any(r.get("status") != "prepared"
                           or r.get("transaction_id") != self.transaction_id
                           for r in local_prepared)):
                raise ModelContextError("all_old_workers_must_prepare_before_transfer")
            self.status = "transferring"
            staged = await self._all("stage_retained_ep_weight_stage", self.transaction_id)
            # Treat malformed/missing outcomes as ambiguous, not as proof that
            # no peer remains in transport. Clear only after complete coverage.
            self._collective_uncertain = True
            if any(not isinstance(result, list) or len(result) != 1
                   or not isinstance(result[0], dict) for result in staged):
                raise ModelContextError("weight_stage_worker_reports_malformed")
            rows = [row for result in staged for row in result]
            if (len(rows) == 4 and {r.get("owner") for r in rows} == set(owners)
                    and all(row.get("transaction_id") == self.transaction_id
                            and row.get("status") in {"staged", "verification_failed", "rejected"}
                            for row in rows)):
                self._collective_uncertain = False
            if (len(rows) != 4 or {r.get("owner") for r in rows} != set(owners)
                    or any(r.get("status") != "staged" for r in rows)):
                raise ModelContextError("weight_stage_rejected:" + str(rows))
            expected = {(move.target.owner, move.target.shard):move for move in plan.moves}
            seen = set()
            for row in rows:
                for raw in row["local_receipts"]:
                    spec = dict(raw["target"]["shard"])
                    spec["shape"] = tuple(spec["shape"])
                    target = RequiredShard(**{**raw["target"], "shard":Shard(**spec)})
                    key = target.owner, target.shard
                    if target.owner != row["owner"] or key in seen or key not in expected:
                        raise ModelContextError("staged_receipt_owner_or_coverage_mismatch")
                    validate_weight_receipt(plan, expected[key], WeightReceipt(**{**raw, "target":target}))
                    seen.add(key)
            if seen != set(expected):
                raise ModelContextError("staged_weight_receipts_incomplete")
            if (sum(row["sent_bytes"] for row in rows) != plan.peer_bytes
                    or sum(row["received_bytes"] for row in rows) != plan.peer_bytes
                    or sum(row["local_repack_bytes"] for row in rows) != plan.local_repack_bytes):
                raise ModelContextError("staged_weight_transfer_accounting_mismatch")
            self.status = "staged_not_committed"
            if self.after_verified_stage is not None:
                # Only a completely acknowledged hook may authorize discard.
                # A timeout/cancellation might leave a worker bound or in a
                # collective; retain pins and the source barrier in that case.
                self._collective_uncertain = True
                await self.after_verified_stage()
                self._collective_uncertain = False
        except BaseException:
            if self._collective_uncertain:
                self.status = "reconciliation_required"
            else:
                await self._cleanup()
                self.status = "cleanup_pending" if self.cleanup_errors else "aborted"
            raise
        # This diagnostic ends with abort, NOT an invented serving/KV commit.
        await self._cleanup()
        if self.cleanup_errors:
            self.status = "cleanup_pending"
            raise ModelContextError("weight_stage_cleanup_failed:" + str(self.cleanup_errors))
        self.status = "staging_verified_and_discarded"
        return {"status":self.status, "transaction_id":self.transaction_id,
                "local_repack_bytes":plan.local_repack_bytes, "peer_bytes":plan.peer_bytes,
                "retained_bytes":plan.retained_bytes, "workers":rows,
                "original_ep4_still_installed":True, "inference_ready_resize":False,
                "gpu_resize_verified":False, "kv_recovery_verified":False,
                "scope":"quiescent_weight_staging_not_committed_resize"}
