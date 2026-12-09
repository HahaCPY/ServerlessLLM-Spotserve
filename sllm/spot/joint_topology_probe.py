"""One bounded EP4->EP3 rollback diagnostic, NOT a serving resize transaction.

Composes installed worker weight-binding rollback, Core control-group binding,
coordinator membership and frontend routing checks under one frozen source.
Every stage is explicit. Unknown outcomes never trigger cleanup/resume/retry.
No target-owned KV receipt, commit, target inference or GPU release is claimed.
"""

import asyncio
import math
import time

from sllm.spot.context_fence_adapter import SourceContextFence
from sllm.spot.frozen_weight_stage_adapter import FrozenSourceWeightStaging
from sllm.spot.idle_tail_topology import IdleTailFrontendPreparation
from sllm.spot.model_context import ModelContextError
from sllm.spot.topology_control import validate_prepared_control_groups
from sllm.vllm_candidate_control_group import ControlGroupSpec


class JointTopologyRollbackProbe:
    def __init__(self, fence, spec, *, revision, reserve_bytes, timeout_s=60):
        if (not isinstance(fence, SourceContextFence) or not isinstance(spec, ControlGroupSpec)
                or fence.transaction_id != spec.transaction_id or spec.target_size != 3
                or not isinstance(revision, str) or not revision
                or type(reserve_bytes) is not int or reserve_bytes < 0
                or type(timeout_s) not in (int, float) or not math.isfinite(timeout_s)
                or not 0 < timeout_s <= 120):
            raise ModelContextError("joint_probe_requires_owned_ep4_ep3_identity_and_bounded_budget")
        self.fence, self.spec, self.client = fence, spec, fence.client
        self.revision, self.reserve_bytes, self.timeout_s = revision, reserve_bytes, timeout_s
        self.status, self.sources, self.reports = "new", None, {}

    def _owned(self):
        if (self.client._spotserve_joint_topology_probe is not self
                or self.fence.fence.transaction != self.spec.transaction_id
                or self.fence.fence.gate.is_set()
                or self.fence.status != self.fence.fence.phase
                or self.fence.status not in ("frozen", "joint_control_preparing",
                    "joint_coordinator_probe", "joint_control_discarding")):
            raise ModelContextError("joint_probe_exclusive_admission_ownership_changed")

    def _phase(self, name):
        self._owned()
        self.fence.status = self.fence.fence.phase = name

    async def _all(self, action, payload):
        self._owned()
        sources = {row["dp_rank"]: row for row in self.sources}
        rows = await asyncio.wait_for(asyncio.gather(*(
            self.client._call_utility_async("frozen_context_weight_stage", self.spec.transaction_id,
                sources[rank]["metadata_digest"], action, payload, engine=engine)
            for rank, engine in enumerate(self.engines)
        ), return_exceptions=True), self.timeout_s)
        if any(isinstance(row, BaseException) for row in rows):
            raise ModelContextError("joint_probe_rpc_outcome_uncertain:" + action)
        self._owned()
        return rows

    def _control_rows(self, rows, status):
        sources = {row["dp_rank"]: row for row in self.sources}
        if not isinstance(rows, list) or len(rows) != 4:
            raise ModelContextError("joint_probe_all_four_control_acknowledgements_required")
        for rank, row in enumerate(rows):
            member = rank < self.spec.target_size
            if (not isinstance(row, dict) or type(row.get("rank")) is not int or row["rank"] != rank
                    or row.get("transaction_id") != self.spec.transaction_id
                    or row.get("descriptor_id") != self.spec.identity
                    or row.get("source_metadata_digest") != sources[rank]["metadata_digest"]
                    or row.get("status") != status or row.get("candidate_size") != self.spec.target_size
                    or row.get("candidate_member") is not member
                    or row.get("candidate_group_present") is not (member and status != "discarded")
                    or any(row.get(key) is not True for key in (
                        "source_control_group_unchanged", "source_configuration_unchanged",
                        "source_request_metadata_unchanged", "source_still_frozen"))
                    or any(row.get(key) is not False for key in (
                        "serving_topology_activated", "kv_recovery_verified", "formal_ready"))):
                raise ModelContextError("joint_probe_control_receipt_identity_or_state_mismatch")
            if status == "binding_rolled_back" and (
                    row.get("core_binding_exercised") is not member
                    or row.get("native_idle_reduction_verified") is not member
                    or row.get("standby_kept_original_group") is not (not member)
                    or row.get("source_snapshot_restored") is not True
                    or row.get("source_step_counter_restored") is not True
                    or any(row.get(key) is not False for key in (
                        "worker_groups_activated", "coordinator_membership_changed", "resize_committed"))):
                raise ModelContextError("joint_probe_core_binding_rollback_not_verified")

    def _weights(self, report):
        if not isinstance(report, dict):
            raise ModelContextError("joint_probe_worker_report_required")
        binding = report.get("binding_probe") if isinstance(report, dict) else None
        rows = binding.get("workers") if isinstance(binding, dict) else None
        if (report.get("status") != "staging_verified_and_discarded_source_still_frozen"
                or report.get("transaction_id") != self.spec.transaction_id
                or report.get("source_still_frozen") is not True
                or report.get("source_metadata_unchanged") is not True
                or report.get("original_ep4_still_installed") is not True
                or not isinstance(rows, list) or len(rows) != 4
                or binding.get("status") != "four_rank_bindings_rolled_back"
                or {row.get("rank") for row in rows} != set(range(4))
                or len({row.get("owner") for row in rows}) != 4):
            raise ModelContextError("joint_probe_worker_binding_and_discard_coverage_invalid")
        for row in rows:
            if (row.get("transaction_id") != self.spec.transaction_id
                    or row.get("snapshot_id") != "weights-" + self.spec.transaction_id
                    or type(row.get("rank")) is not int
                    or not isinstance(row.get("owner"), str) or not row["owner"]
                    or row.get("status") != "binding_probe_rolled_back"
                    or row.get("weight_bindings_exercised") is not (row["rank"] < 3)
                    or any(row.get(key) is not True for key in (
                        "source_weights_unchanged", "source_metadata_restored", "source_worker_groups_unchanged",
                        "all_ranks_rollback_verified", "owned_pin_retained"))
                    or any(row.get(key) is not False for key in (
                        "active_model_rebound", "candidate_worker_groups_activated", "resize_committed",
                        "kv_recovery_verified", "formal_ready"))):
                raise ModelContextError("joint_probe_worker_binding_identity_or_rollback_invalid")
        if any(report.get(key) is not False for key in (
                "target_owned_kv_ack", "resize_committed", "formal_ready")):
            raise ModelContextError("joint_probe_worker_report_scope_invalid")

    async def _coordinator(self):
        self._phase("joint_coordinator_probe")
        deadline = time.monotonic() + self.timeout_s
        await self.fence._send({"action": "probe_idle_tail", "target_size": 3,
            "source_wave": self.sources[0]["wave"], "descriptor_id": self.spec.identity}, deadline)
        def complete():
            caps = self.fence._capabilities()
            if caps.get("error") is not None:
                raise ModelContextError("joint_probe_coordinator_rejected_control")
            receipt = caps.get("idle_tail_probe")
            return isinstance(receipt, dict) and receipt.get("transaction_id") == self.spec.transaction_id
        await self.fence._wait(complete, deadline)
        caps = self.fence._capabilities()
        row = caps["idle_tail_probe"]
        if (caps.get("active_transaction") != self.spec.transaction_id or caps.get("phase") != "holding"
                or row.get("status") != "binding_rolled_back" or row.get("descriptor_id") != self.spec.identity
                or row.get("target_size") != 3 or row.get("source_wave") != self.sources[0]["wave"]
                or type(row.get("source_wave")) is not int
                or row.get("candidate_engine_count") != 3 or row.get("source_engine_count") != 4
                or any(row.get(key) is not True for key in (
                    "source_membership_restored", "source_count_references_restored", "cached_counts_unchanged"))
                or any(row.get(key) is not False for key in (
                    "coordinator_membership_changed", "candidate_frame_published", "wave_started",
                    "core_group_readiness_verified", "worker_installation_verified", "target_owned_kv_ack",
                    "serving_topology_activated", "resize_committed", "kv_recovery_verified", "formal_ready"))):
            raise ModelContextError("joint_probe_coordinator_descriptor_or_rollback_mismatch")
        self._phase("frozen")
        return row

    async def run(self):
        if self.status != "new" or getattr(self.client, "_spotserve_joint_topology_probe", None) is not None:
            raise ModelContextError("joint_probe_is_single_use_no_implicit_retry")
        self.fence._scope()
        if (self.fence.status != "frozen" or self.fence.fence.phase != "frozen"
                or self.fence.fence.transaction != self.spec.transaction_id or self.fence.fence.gate.is_set()
                or self.client.core_engines != [rank.to_bytes(2, "little") for rank in range(4)]):
            raise ModelContextError("joint_probe_requires_original_verified_frozen_source")
        self.client._spotserve_joint_topology_probe = self
        self.engines = list(self.client.core_engines)
        self.status = "running"
        self._phase("joint_control_preparing")
        try:
            self.sources = await self.fence._all("get_context_fence_state", time.monotonic() + self.timeout_s)
            self.sources.sort(key=lambda row: row["dp_rank"])
            prepare = await self._all("control_prepare", {
                "target_size": 3, "host": self.spec.host, "port": self.spec.port,
                "timeout_s": self.spec.timeout_s, "descriptor_id": self.spec.identity})
            self._control_rows(prepare, "prepared")
            probed = await self._all("control_probe", {"descriptor_id": self.spec.identity})
            validate_prepared_control_groups(self.spec, self.sources, probed)
            self.reports["control_groups"] = probed
            # The native per-Core resume guard now blocks every source resume.
            # Existing sub-adapters can use their frozen phase while it remains
            # impossible to broadcast resume before all candidate discards.
            self._phase("frozen")
            frontend = IdleTailFrontendPreparation(self.fence, self.spec, self.sources, probed,
                                                    timeout_s=self.timeout_s)
            await frontend.prepare()
            weights = await FrozenSourceWeightStaging(self.fence, revision=self.revision,
                reserve_bytes=self.reserve_bytes, timeout_s=self.timeout_s, probe_binding=True).run()
            self._weights(weights)
            self.reports["worker_binding"] = weights
            bound = await self._all("control_bind", {"descriptor_id": self.spec.identity})
            self._control_rows(bound, "binding_rolled_back")
            self.reports["core_binding"] = bound
            self.reports["coordinator_binding"] = await self._coordinator()
            self.reports["frontend_binding"] = frontend.probe_routing_binding()
            self._phase("joint_control_discarding")
            discarded = await self._all("control_discard", {"descriptor_id": self.spec.identity})
            self._control_rows(discarded, "discarded")
            after = await self.fence._all("get_context_fence_state", time.monotonic() + self.timeout_s)
            if sorted(after, key=lambda row: row["dp_rank"]) != self.sources:
                raise ModelContextError("joint_probe_source_changed_before_explicit_resume")
            self.reports["control_discard"] = discarded
            self._phase("frozen")
        except BaseException:
            self.status = "reconciliation_required"
            # Deliberately NOT the legacy 'reconciliation_required' adapter
            # phase, which permits an explicit source-resume attempt.
            if self.fence.fence.transaction == self.spec.transaction_id:
                self.fence.status = self.fence.fence.phase = "topology_reconciliation_required"
                self.fence.fence.gate.clear()
            raise
        self.status = "joint_binding_rollback_verified_source_still_frozen"
        return {"status": self.status, "transaction_id": self.spec.transaction_id,
                "descriptor_id": self.spec.identity, "target_size": 3, "reports": self.reports,
                "scope": "joined_rollback_diagnostic_not_joint_serving_commit",
                "source_still_frozen": True, "candidate_forward_tested": False,
                "resize_committed": False, "kv_recovery_verified": False, "formal_ready": False}
