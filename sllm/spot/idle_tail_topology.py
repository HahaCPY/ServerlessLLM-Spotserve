"""Idle-tail frontend preparation and reversible routing-only binding probe.

No worker/Core/coordinator serving group is activated here. Source admission
remains closed. A successful probe is NOT permission to release a GPU or KV.
"""

import asyncio
import math
from types import SimpleNamespace
import uuid

from sllm.spot.context_fence_adapter import SourceContextFence
from sllm.spot.model_context import ModelContextError
from sllm.spot.topology_control import validate_prepared_control_groups
from sllm.vllm_candidate_control_group import ControlGroupSpec
from sllm.vllm_context_fence import FENCE_ABI


class IdleTailFrontendPreparation:
    FIELDS = ("core_engines", "engine_ranks_managed", "core_engine", "lb_engines",
              "reqs_in_flight", "eng_start_index")

    def __init__(self, fence, spec, source_snapshots, control_receipts, *, timeout_s=30):
        if (not isinstance(fence, SourceContextFence) or not isinstance(spec, ControlGroupSpec)
                or fence.transaction_id != spec.transaction_id
                or type(timeout_s) not in (int, float) or not math.isfinite(timeout_s)
                or not 0 < timeout_s <= 120):
            raise ModelContextError("idle_tail_fence_identity_and_bounded_timeout_required")
        self.fence, self.client, self.spec = fence, fence.client, spec
        self.sources, self.control_receipts = source_snapshots, control_receipts
        self.timeout_s, self.status = timeout_s, "new"
        self.routing_view = None
        self.observations = None
        self.loop = None

    def _closed_source(self):
        client, fence = self.client, self.fence
        fence._scope()
        p = client.vllm_config.parallel_config
        caps = getattr(client, "_spotserve_context_capabilities", None)
        old = [rank.to_bytes(2, "little") for rank in range(4)]
        if (fence.status != "frozen" or fence.fence.phase != "frozen"
                or fence.fence.transaction != self.spec.transaction_id or fence.fence.gate.is_set()
                or client.client_index != 0 or client.core_engines != old or client.core_engine != old[0]
                or client.eng_start_index != 0 or client.engines_running is not False
                or type(client.current_wave) is not int or client.current_wave != self.sources[0]["wave"]
                or getattr(client.resources, "engine_dead", True) is not False
                or not isinstance(caps, dict) or caps.get("spotserve_context_fence") != FENCE_ABI
                or caps.get("active_transaction") != self.spec.transaction_id
                or caps.get("phase") != "holding" or caps.get("error") is not None
                or (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size) != (4, 1, 1)
                or p.enable_eplb or p.data_parallel_external_lb or p.data_parallel_hybrid_lb
                or not isinstance(client.reqs_in_flight, dict)
                or any(not isinstance(key, str) or not key or value not in old
                       for key, value in client.reqs_in_flight.items())
                or not isinstance(client.lb_engines, list) or len(client.lb_engines) != 4
                or any(not isinstance(row, list) or len(row) != 2
                       or any(type(value) is not int or value < 0 for value in row)
                       for row in client.lb_engines)):
            raise ModelContextError("idle_tail_requires_closed_original_internal_four_core_frontend")
        return p

    def _validate_observations(self, rows):
        if not isinstance(rows, list) or len(rows) != 4:
            raise ModelContextError("idle_tail_requires_every_old_core_observation")
        sources = {row["dp_rank"]: row for row in self.sources}
        active = {}
        for rank, row in enumerate(rows):
            if (not isinstance(row, dict) or type(row.get("dp_rank")) is not int or row["dp_rank"] != rank
                    or row.get("status") != "idle_tail_source_observed"
                    or row.get("transaction_id") != self.spec.transaction_id
                    or row.get("target_size") != self.spec.target_size
                    or type(row.get("wave")) is not int or row["wave"] != sources[rank]["wave"]
                    or row.get("metadata_digest") != sources[rank]["metadata_digest"]
                    or row.get("source_still_frozen") is not True
                    or type(row.get("deferred_input_count")) is not int or row["deferred_input_count"] < 0
                    or any(row.get(key) is not False for key in (
                        "serving_topology_activated", "kv_recovery_verified", "formal_ready"))):
                raise ModelContextError("idle_tail_source_observation_identity_mismatch")
            requests = sources[rank]["source_snapshot"].get("requests")
            if (not isinstance(requests, list)
                    or any(not isinstance(request, dict) or not isinstance(request.get("request_id"), str)
                           or not request["request_id"] for request in requests)):
                raise ModelContextError("idle_tail_source_request_inventory_invalid")
            ids = [request["request_id"] for request in requests]
            if (row.get("request_ids") != sorted(ids) or len(set(ids)) != len(ids)
                    or row.get("idle") is not (not ids and row["deferred_input_count"] == 0)):
                raise ModelContextError("idle_tail_source_request_or_deferred_inventory_mismatch")
            if rank >= self.spec.target_size and row["idle"] is not True:
                raise ModelContextError("idle_tail_departing_core_has_requests_or_deferred_inputs")
            for request_id in ids:
                if request_id in active:
                    raise ModelContextError("idle_tail_duplicate_request_ownership")
                active[request_id] = rank.to_bytes(2, "little")
        routes = self.client.reqs_in_flight
        if any(routes.get(request_id) != engine for request_id, engine in active.items()):
            raise ModelContextError("idle_tail_frontend_and_source_request_owners_disagree")
        survivors = self.client.core_engines[:self.spec.target_size]
        if any(engine not in survivors for engine in routes.values()):
            raise ModelContextError("idle_tail_departing_frontend_request_still_in_flight")

    async def prepare(self):
        if self.status != "new":
            raise ModelContextError("idle_tail_preparation_is_single_use")
        readiness = validate_prepared_control_groups(self.spec, self.sources, self.control_receipts)
        if self.client.current_wave != readiness["source_wave"]:
            raise ModelContextError("idle_tail_frontend_wave_changed")
        self._closed_source()
        self.loop = asyncio.get_running_loop()
        # The same source adapter cannot resume during these awaited reads.
        # Its legacy source-resume API rejects this non-frozen adapter status.
        self.status = self.fence.status = self.fence.fence.phase = "inspecting_idle_tail"
        try:
            sources = {row["dp_rank"]: row for row in self.sources}
            rows = await asyncio.wait_for(asyncio.gather(*(
                self.client._call_utility_async("frozen_context_weight_stage", self.spec.transaction_id,
                    sources[rank]["metadata_digest"], "inspect_idle_tail",
                    {"target_size": self.spec.target_size}, engine=engine)
                for rank, engine in enumerate(self.client.core_engines)
            )), self.timeout_s)
            if (self.fence.status != "inspecting_idle_tail"
                    or self.fence.fence.phase != "inspecting_idle_tail"
                    or self.fence.fence.transaction != self.spec.transaction_id or self.fence.fence.gate.is_set()):
                raise ModelContextError("idle_tail_exclusive_source_ownership_changed")
            self.fence.status = self.fence.fence.phase = "frozen"
            self._closed_source()
            self._validate_observations(rows)
            self.observations = rows
            size = self.spec.target_size
            self.routing_view = SimpleNamespace(
                core_engines=list(self.client.core_engines[:size]), engine_ranks_managed=list(range(size)),
                core_engine=self.client.core_engine, eng_start_index=0, client_count=1,
                lb_engines=[list(row) for row in self.client.lb_engines[:size]],
                reqs_in_flight=dict(self.client.reqs_in_flight))
        except BaseException:
            self.status = self.fence.status = "reconciliation_required"
            if self.fence.fence.transaction == self.spec.transaction_id:
                self.fence.fence.phase = "reconciliation_required"
                self.fence.fence.gate.clear()
            raise
        self.status = "frontend_shadow_prepared"
        return self.report()

    def probe_routing_binding(self):
        """Synchronous, no-await binding of frontend metadata, then rollback.

        Only the pinned native *selection* function runs, never add/send/abort,
        coordinator publish, worker RPC or target decode. Event-loop stats and
        output tasks cannot interleave this synchronous probe.
        """
        if self.status != "frontend_shadow_prepared":
            raise ModelContextError("idle_tail_binding_requires_new_preparation")
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise ModelContextError("idle_tail_binding_requires_original_frontend_event_loop") from exc
        if loop is not self.loop:
            raise ModelContextError("idle_tail_binding_requires_original_frontend_event_loop")
        config = self._closed_source()
        saved = {key: getattr(self.client, key) for key in self.FIELDS}
        old_counts = [list(row) for row in saved["lb_engines"]]
        old_requests = dict(saved["reqs_in_flight"])
        target = {key: getattr(self.routing_view, key) for key in self.FIELDS}
        if self.routing_view.reqs_in_flight != old_requests:
            raise ModelContextError("idle_tail_source_routes_changed_since_preparation")
        size = self.spec.target_size
        if (target["core_engines"] != saved["core_engines"][:size]
                or target["engine_ranks_managed"] != list(range(size))
                or target["core_engine"] != saved["core_engine"] or target["eng_start_index"] != 0
                or not isinstance(target["lb_engines"], list) or len(target["lb_engines"]) != size
                or any(not isinstance(row, list) or len(row) != 2
                       or any(type(value) is not int or value < 0 for value in row)
                       for row in target["lb_engines"])
                or any(target[key] is saved[key] for key in (
                    "core_engines", "engine_ranks_managed", "lb_engines", "reqs_in_flight"))
                or any(row is original for row in target["lb_engines"] for original in saved["lb_engines"])):
            raise ModelContextError("idle_tail_candidate_must_be_detached_and_match_target_membership")
        self.status = self.fence.status = self.fence.fence.phase = "frontend_binding_probe"
        assigned = False
        error = None
        try:
            assigned = True
            for key, value in target.items():
                setattr(self.client, key, value)
            config.data_parallel_size = self.spec.target_size
            for _ in range(self.spec.target_size * 2):
                request = SimpleNamespace(data_parallel_rank=None, request_id="topology-probe-" + uuid.uuid4().hex)
                engine = self.client.get_core_engine_for_request(request)
                if engine not in target["core_engines"]:
                    raise ModelContextError("idle_tail_native_routing_selected_removed_core")
        except BaseException as exc:
            error = exc
        try:
            if (not assigned or any(getattr(self.client, key) is not value for key, value in target.items())
                    or config is not self.client.vllm_config.parallel_config
                    or config.data_parallel_size != self.spec.target_size
                    or saved["lb_engines"] != old_counts or saved["reqs_in_flight"] != old_requests
                    or self.fence.status != "frontend_binding_probe"
                    or self.fence.fence.phase != "frontend_binding_probe"
                    or self.fence.fence.transaction != self.spec.transaction_id
                    or self.fence.fence.gate.is_set()):
                raise ModelContextError("idle_tail_unknown_binding_ownership_keep_admission_closed")
            for key, value in saved.items():
                setattr(self.client, key, value)
            config.data_parallel_size = 4
            self.fence.status = self.fence.fence.phase = "frozen"
            self._closed_source()
        except BaseException:
            self.status = self.fence.status = "reconciliation_required"
            if self.fence.fence.transaction == self.spec.transaction_id:
                self.fence.fence.phase = "reconciliation_required"
                self.fence.fence.gate.clear()
            raise
        self.status = "frontend_binding_rolled_back" if error is None else "routing_failed_source_restored"
        if error is not None:
            raise error
        return self.report()

    def report(self):
        return {"status": self.status, "transaction_id": self.spec.transaction_id,
                "descriptor_id": self.spec.identity, "target_size": self.spec.target_size,
                "scope": "idle_tail_frontend_routing_binding_only_not_serving_cutover",
                "source_still_frozen": not self.fence.fence.gate.is_set(),
                "worker_groups_activated": False, "core_groups_activated": False,
                "coordinator_membership_changed": False, "resize_committed": False,
                "kv_recovery_verified": False, "formal_ready": False}
