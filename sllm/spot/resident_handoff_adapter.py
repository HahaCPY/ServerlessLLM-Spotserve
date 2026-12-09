"""Native EP1 -> prepared, peer-loaded EP2 weight/KV transaction adapter.

The caller must own target admission, router epoch publication and source
release. This module is not a readiness override: actual router integration
and native combined-transaction evidence are still required for F1/F2.
"""

import asyncio
import time

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import (
    KVReceipt, KVRequirement, ModelContextError, ModelContextPlan,
    ModelContextTransaction, WeightReceipt, validate_weight_receipt,
)
from sllm.spot.resident_peer_plan import joining_peer_plan
from sllm.spot.resident_lease import LEASE_PROTOCOL, MAX_LEASE_S, descriptor_duration, local_deadline
from sllm.vllm_nixl_handoff import ABI, digest


def prepared_peer_plan(manifest, reports):
    if (len(reports) != 2 or {row.get("ep_rank") for row in reports} != {0, 1}
            or len({row.get("target_owner") for row in reports}) != 2
            or len({row.get("target_GPU") for row in reports}) != 2):
        raise ModelContextError("resident_handoff_all_target_weight_reports_required")
    originals = {row["shard"]["name"]: row["shard"] for row in manifest["inventory"]["shards"]}
    moves, releases, receipts = [], None, {}
    for report in reports:
        if (report.get("status") != "verified_peer_model_weights" or report.get("ep_size") != 2
                or report.get("manifest_digest") != manifest["manifest_digest"]
                or report.get("model_fingerprint") != manifest["model_fingerprint"]
                or report.get("transaction_id") != manifest["transaction_id"]
                or report.get("source_owner") != manifest["inventory"]["owner"]
                or report.get("source_GPU") != manifest["inventory"]["device"]
                or report.get("checkpoint_fallback_allowed") is not False):
            raise ModelContextError("resident_handoff_weight_report_identity_mismatch")
        rows = report.get("receipts", [])
        if len(rows) != report.get("logical_shard_count") or any(row.get("name") not in originals for row in rows):
            raise ModelContextError("resident_handoff_weight_receipt_coverage_invalid")
        target = {"owner": report["target_owner"], "device": report["target_GPU"],
                  "data_parallel_size": 2, "data_parallel_rank": report["ep_rank"],
                  "shards": [{"shard": originals[row["name"]], "owner": report["target_owner"],
                              "device": report["target_GPU"]} for row in rows]}
        partial = joining_peer_plan(manifest, target,
            expected_fingerprint=manifest["model_fingerprint"], expected_transaction=manifest["transaction_id"])
        by_name = {row["name"]: row for row in rows}
        for move in partial.moves:
            row = by_name[move.target.shard.name]
            if row.get("nbytes") != move.target.shard.nbytes:
                raise ModelContextError("resident_handoff_weight_size_mismatch")
            receipt = WeightReceipt(partial.transaction_id, move.target, "peer", report["source_owner"],
                                    row["source_allocation"], row.get("target_allocation"), row["digest"], 0, True)
            validate_weight_receipt(partial, move, receipt)
            receipts[move.target.owner, move.target.shard] = receipt
        moves.extend(partial.moves)
        releases = partial.releases
    return ModelContextPlan(manifest["transaction_id"], tuple(moves), releases), receipts


class ResidentHandoffAdapter:
    """One transaction, explicit per-core coverage and no timeout-driven release.

    Target models must already have verified peer-loaded weights. The caller's
    notice_deadline must include target preparation when used for performance
    experiments; starting a fresh timer after cold setup is not recovery latency.
    admit_target(export, rank) returns a *Task*, without waiting for decoding.
    publish_target and release_source return explicit transaction-bound ACKs.
    """

    def __init__(self, source_client, target_client, manifest, *, ingress_rank=0):
        if (ingress_rank not in (0, 1) or type(ingress_rank) is not int
                or list(target_client.engine_ranks_managed) != [0, 1]
                or len(target_client.core_engines) != 2 or target_client.client_count != 1):
            raise ModelContextError("resident_handoff_requires_one_client_covering_native_EP2")
        self.source, self.target, self.manifest = source_client, target_client, manifest
        self.transaction_id, self.rank = manifest["transaction_id"], ingress_rank
        self.fence = admission_fence(source_client)
        self.status, self.export, self.receipt, self.target_task = "new", None, None, None
        self.freeze_sent = self.commit_sent = False
        self.receipt_verified = False
        self.transaction = None
        self.target_weight_identities = self.authorization = self.commit_ack = None

    async def source_control(self, action, payload=None):
        return await self.source.call_utility_async("nixl_handoff_control", action,
                                                  self.transaction_id, payload or {})

    async def target_control(self, rank, action, payload=None):
        if type(rank) is not int or rank not in (0, 1):
            raise ModelContextError("resident_handoff_target_rank_not_owned")
        return await self.target._call_utility_async("nixl_handoff_control", action,
            self.transaction_id, payload or {}, engine=self.target.core_engines[rank])

    async def execute(self, *, notice_deadline, admit_target, publish_target, release_source,
                      audit_KV_content=None):
        if self.status != "new":
            raise ModelContextError("resident_handoff_cannot_replay_transaction")
        if not 0 < notice_deadline < float("inf") or time.monotonic() >= notice_deadline:
            raise ModelContextError("resident_handoff_notice_deadline_expired")
        if not all(callable(fn) for fn in (admit_target, publish_target, release_source)):
            raise ModelContextError("resident_handoff_frontend_router_release_callbacks_required")
        self.status = "preflight"
        plan = receipts = identities = None
        try:
            remaining = lambda: max(.001, notice_deadline - time.monotonic())
            source_capability = await asyncio.wait_for(self.source_control("capabilities"), remaining())
            if (not isinstance(source_capability, dict)
                    or source_capability.get("transaction_id") != self.transaction_id
                    or source_capability.get("abi") != ABI
                    or source_capability.get("lease_protocol") != LEASE_PROTOCOL):
                raise ModelContextError("resident_handoff_source_ABI_or_duration_protocol_mismatch")
            capabilities = await asyncio.wait_for(asyncio.gather(*(
                self.target_control(rank, "capabilities") for rank in range(2))), remaining())
            if any(not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id
                   or row.get("abi") != ABI or row.get("lease_protocol") != LEASE_PROTOCOL
                   for row in capabilities):
                raise ModelContextError("resident_handoff_capability_transaction_or_ABI_mismatch")
            identities = [row["identity"] for row in capabilities]
            reports = await asyncio.wait_for(asyncio.gather(*(
                self.target._call_utility_async("collective_rpc", "resident_peer_receipt", 30, (), None,
                                               engine=self.target.core_engines[rank])
                for rank in range(2))), remaining())
            if any(len(rows) != 1 for rows in reports):
                raise ModelContextError("resident_handoff_one_TP_worker_per_rank_required")
            reports = [rows[0] for rows in reports]
            for rank, (identity, report) in enumerate(zip(identities, reports)):
                if (identity.get("parallel", {}).get("ep_rank") != rank
                        or identity.get("resident_weights", {}).get("target_owner") != report["target_owner"]
                        or identity.get("gpu_uuid") != report["target_GPU"]):
                    raise ModelContextError("resident_handoff_native_weight_owner_coverage_mismatch")
            plan, receipts = prepared_peer_plan(self.manifest, reports)
            self.target_weight_identities = identities
            async with self.fence.lock:
                if self.fence.transaction is not None:
                    raise ModelContextError("resident_handoff_source_admission_already_owned")
                self.fence.transaction, self.fence.phase = self.transaction_id, "quiescing"
                self.fence.gate.clear()
                self.freeze_sent = True  # A missing reply might still have frozen.
                freeze_started = time.monotonic()
                self.export = await asyncio.wait_for(self.source_control("freeze_export", {
                    "model_fingerprint": self.manifest["model_fingerprint"],
                    "lease_duration_s": min(MAX_LEASE_S, remaining())}), remaining())
            if (not isinstance(self.export, dict)
                    or self.export.get("status") != "source_held_exported"
                    or self.export.get("transaction_id") != self.transaction_id
                    or self.export.get("descriptor", {}).get("transaction_id") != self.transaction_id
                    or self.export["descriptor"].get("weight_manifest_digest") != self.manifest["manifest_digest"]):
                raise ModelContextError("resident_handoff_source_weight_export_mismatch")
            self.fence.phase, self.status = "frozen", "frozen"
            descriptor = self.export["descriptor"]
            target_owner = reports[self.rank]["target_owner"]
            requirement = KVRequirement(descriptor["source_request_id"], self.manifest["inventory"]["owner"],
                                        target_owner, descriptor["computed_tokens"], descriptor["computed_prefix_digest"])
            # Charge the entire RPC round trip, including export and network
            # time. Never restart the source lease when a delayed reply arrives.
            deadline = local_deadline(freeze_started, descriptor_duration(descriptor), hard_deadline=notice_deadline)

            async def prepare(_plan):
                if self.fence.phase != "frozen":
                    raise ModelContextError("resident_handoff_source_not_frozen")

            def stage(_plan, move):
                return receipts[move.target.owner, move.target.shard]

            async def handoff(_plan, required):
                self.target_task = admit_target(self.export, self.rank)
                if not isinstance(self.target_task, asyncio.Task):
                    raise ModelContextError("resident_handoff_admission_must_return_owned_Task")
                while True:
                    if self.target_task.done():
                        await self.target_task
                        raise ModelContextError("resident_handoff_decoded_before_KV_commit")
                    self.receipt = await self.target_control(self.rank, "target_receipt")
                    if (not isinstance(self.receipt, dict)
                            or self.receipt.get("transaction_id") != self.transaction_id):
                        raise ModelContextError("resident_handoff_KV_receipt_transaction_mismatch")
                    if self.receipt["status"] == "target_owned_received_held":
                        break
                    if self.receipt["status"] not in ("not_admitted", "receiving"):
                        raise ModelContextError("resident_handoff_native_receive_failed_no_recompute")
                    if time.monotonic() >= deadline:
                        raise ModelContextError("resident_handoff_KV_ACK_deadline_expired")
                    await asyncio.sleep(.02)
                identity = self.receipt["target_identity"]
                if (identity != identities[self.rank] or self.receipt["computed_tokens"] != requirement.cached_tokens
                        or self.receipt["descriptor_digest"] != digest(descriptor)
                        or self.receipt["resumed_output_tokens"] != 0
                        or self.receipt.get("native_receive_success") is not True
                        or self.receipt.get("target_owned") is not True
                        or self.receipt.get("source_dependent_lease") is not False):
                    raise ModelContextError("resident_handoff_KV_owner_prefix_or_decode_mismatch")
                self.receipt_verified = True
                if audit_KV_content is not None:
                    await audit_KV_content(self)
                return (KVReceipt(plan.transaction_id, requirement, identity["KV_allocation_digest"],
                                  self.receipt["target_owned"], self.receipt["source_dependent_lease"]),)

            async def commit(_plan):
                self.authorization = await self.source_control("authorize_source_release", {
                    "receipt": self.receipt, "target_weight_identities": identities})
                if (self.authorization.get("status") != "source_release_authorized"
                        or self.authorization.get("transaction_id") != self.transaction_id
                        or self.authorization.get("receipt_digest") != digest(self.receipt)):
                    raise ModelContextError("resident_handoff_source_release_authorization_invalid")
                self.commit_sent = True
                result = await self.target_control(self.rank, "commit_target", {"receipt_digest": digest(self.receipt)})
                if (not isinstance(result, dict) or result.get("status") != "target_committed"
                        or result.get("transaction_id") != self.transaction_id):
                    raise ModelContextError("resident_handoff_target_commit_not_acknowledged")
                self.commit_ack = dict(result)
                published = await publish_target(self.transaction_id, target_owner)
                if published != {"status": "target_active", "transaction_id": self.transaction_id,
                                 "target_owner": target_owner}:
                    raise ModelContextError("resident_handoff_router_epoch_not_acknowledged")

            async def release(_plan):
                result = await release_source(self.transaction_id)
                if result != {"status": "source_released", "transaction_id": self.transaction_id}:
                    raise ModelContextError("resident_handoff_source_release_not_acknowledged")

            async def abort(_plan):
                if (self.commit_sent or not self.receipt_verified or not self.receipt
                        or self.receipt.get("status") != "target_owned_received_held"):
                    raise ModelContextError("resident_handoff_uncertain_receive_requires_reconciliation_keep_source")
                aborted = await self.target_control(self.rank, "abort_target", {"receipt_digest": digest(self.receipt)})
                if (not isinstance(aborted, dict)
                        or aborted.get("transaction_id") != self.transaction_id
                        or aborted.get("descriptor_digest") != digest(descriptor)
                        or aborted.get("status") != "target_aborted_after_native_receive"
                        or aborted.get("native_receive_success") is not True
                        or aborted.get("target_request_freed") is not True
                        or aborted.get("target_committed") is not False):
                    raise ModelContextError("resident_handoff_target_abort_not_acknowledged")
                result = await self.source_control("resume_source_after_received_abort", {"abort_receipt": aborted})
                if (not isinstance(result, dict) or result.get("status") != "source_resumed_after_certain_abort"
                        or result.get("transaction_id") != self.transaction_id):
                    raise ModelContextError("resident_handoff_source_resume_not_acknowledged")
                if self.target_task is not None and not self.target_task.done():
                    self.target_task.cancel()
                    await asyncio.gather(self.target_task, return_exceptions=True)
                self.fence.transaction, self.fence.phase = None, "open"
                self.fence.gate.set()

            self.transaction = ModelContextTransaction(prepare=prepare, stage=stage, handoff_kv=handoff,
                commit=commit, release=release, abort=abort, abort_timeout_s=10)
            result = await self.transaction.run(plan, required_kv=(requirement,), deadline=deadline)
            self.status, self.fence.phase = "released", "source_released"
            return {**result, "native_weight_and_KV_receipts_verified": True,
                    "source_release_authorization": self.authorization,
                    "formal_ready": False, "scope": "native_handoff_requires_real_router_and_GPU_evidence"}
        except BaseException:
            if self.freeze_sent:
                self.status = self.transaction.status if self.transaction else "reconciliation_required"
                if self.fence.phase != "open":
                    self.fence.phase = "reconciliation_required"
            else:
                self.status = "preflight_failed_source_unchanged"
            raise
