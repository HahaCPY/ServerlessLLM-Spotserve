"""Prepare an independent EngineCore control group without changing the source.

This is a lifecycle primitive, not a serving-topology commit. Preparation does
not change core.dp_group. The explicit synchronous binding probe temporarily
binds the candidate on the owning Core thread, then restores it before return.
It never changes frontend/coordinator membership, worker groups, requests or KV.
The explicit frozen utility actions expose its diagnostic lifecycle only.
Activation requires a separate, verified joint
worker/Core/frontend/coordinator transaction and actual target KV ownership.
"""

import copy
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import ipaddress
import json
import math
import threading

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _request_snapshot, _transaction
from sllm.vllm_frozen_weight_stage import _frozen


@dataclass(frozen=True)
class ControlGroupSpec:
    transaction_id: str
    target_size: int
    host: str
    port: int
    timeout_s: float = 30.0

    def __post_init__(self):
        _transaction(self.transaction_id)
        if (type(self.target_size) is not int or self.target_size not in (2, 3)
                or not isinstance(self.host, str)
                or type(self.port) is not int or not 0 < self.port < 65536
                or type(self.timeout_s) not in (int, float)
                or not math.isfinite(self.timeout_s) or not 0 < self.timeout_s <= 120):
            raise ModelContextError("candidate_control_group_spec_invalid")
        try:
            address = ipaddress.ip_address(self.host)
        except ValueError as exc:
            raise ModelContextError("candidate_control_group_requires_explicit_ipv4") from exc
        if address.version != 4 or str(address) != self.host:
            raise ModelContextError("candidate_control_group_requires_explicit_ipv4")

    @property
    def identity(self):
        # All participating cores must use the same immutable descriptor.
        body = (self.transaction_id, self.target_size, self.host, self.port, float(self.timeout_s))
        return hashlib.sha256(json.dumps(body, separators=(",", ":")).encode()).hexdigest()


def _create_group(spec, rank):
    """One fixed endpoint, explicit timeout, no automatic port/retry loop."""
    import torch.distributed as dist
    from vllm.distributed.utils import init_gloo_process_group

    timeout = timedelta(seconds=spec.timeout_s)
    store = dist.TCPStore(spec.host, spec.port, spec.target_size, rank == 0, timeout)
    store.set_timeout(timeout)
    prefix = dist.PrefixStore("spotserve-control-" + spec.identity, store)
    return init_gloo_process_group(prefix, rank, spec.target_size, timeout)


def _destroy_group(group):
    # The explicit group is not registered as the default process group.
    # This is the Torch >= 2.7 shutdown used by the pinned native helper.
    group.shutdown()


def guard_source_resume_with_candidate(core):
    """Resume must not strand a candidate that still owns resources/state.

    Called at the native utility dispatch boundary before prepare-resume. A
    standby rank still owes a verified discard, even without a local group.
    This guard is not an activation/commit or request/KV ownership receipt.
    """
    ledger = getattr(core, "_spotserve_candidate_control_groups", None)
    if ledger is None:
        return
    active = ledger.get("active") if isinstance(ledger, dict) else None
    if (not isinstance(active, CandidateCoreControlGroup) or active.core is not core
            or active.spec.transaction_id != ledger.get("transaction_id")
            or active.status != "discarded" or active.group is not None):
        raise ModelContextError("source_resume_requires_candidate_discard_on_every_core")


class CandidateCoreControlGroup:
    def __init__(self, core, spec, source_digest, *, create_group=None, destroy_group=None):
        if not isinstance(spec, ControlGroupSpec):
            raise ModelContextError("candidate_control_group_spec_required")
        self.core, self.spec, self.source_digest = core, spec, source_digest
        self.create_group = _create_group if create_group is None else create_group
        self.destroy_group = _destroy_group if destroy_group is None else destroy_group
        if not callable(self.create_group) or not callable(self.destroy_group):
            raise ModelContextError("candidate_control_group_lifecycle_required")
        self.status, self.group = "new", None
        self.owner_thread = threading.get_ident()
        self.old_group = core.dp_group
        self.old_config = core.vllm_config.parallel_config
        self.rank = core.dp_rank
        self.source_ports = (self.old_config.data_parallel_master_ip,
                             self.old_config.data_parallel_master_port,
                             tuple(self.old_config._data_parallel_master_port_list))

    @property
    def member(self):
        return self.rank < self.spec.target_size

    def _source(self):
        row = _frozen(self.core, self.spec.transaction_id, self.source_digest)
        config = self.core.vllm_config.parallel_config
        if (self.core.dp_group is not self.old_group or config is not self.old_config
                or type(self.rank) is not int or self.core.dp_rank != self.rank
                or self.rank not in range(4)
                or (config.data_parallel_size, config.tensor_parallel_size,
                    config.pipeline_parallel_size, config.data_parallel_rank) != (4, 1, 1, self.rank)
                or config.enable_eplb
                or self.old_group.size() != 4 or self.old_group.rank() != self.rank
                or (config.data_parallel_master_ip, config.data_parallel_master_port,
                    tuple(config._data_parallel_master_port_list)) != self.source_ports
                or self.spec.host != config.data_parallel_master_ip
                or self.spec.port in (config.data_parallel_master_port,
                                      *config._data_parallel_master_port_list)):
            raise ModelContextError("candidate_control_group_source_identity_or_endpoint_changed")
        return row

    def prepare(self):
        if self.status != "new":
            raise ModelContextError("candidate_control_group_cannot_replay_prepare")
        self._source()
        ledger = getattr(self.core, "_spotserve_candidate_control_groups", None)
        if ledger is not None:
            if ledger["active"].status != "discarded":
                raise ModelContextError("candidate_control_group_previous_outcome_requires_reconciliation")
            if ledger["transaction_id"] != self.spec.transaction_id:
                ledger = None
        if ledger is None:
            ledger = {"transaction_id": self.spec.transaction_id, "used": set()}
        if self.spec.identity in ledger["used"] or len(ledger["used"]) >= 64:
            raise ModelContextError("candidate_control_group_descriptor_replayed_or_limit_reached")
        ledger["used"].add(self.spec.identity)
        ledger["active"] = self
        self.core._spotserve_candidate_control_groups = ledger
        self.status = "creating"
        try:
            if self.member:
                self.group = self.create_group(self.spec, self.rank)
                if (self.group is self.old_group or self.group is None
                        or self.group.size() != self.spec.target_size
                        or self.group.rank() != self.rank):
                    raise ModelContextError("candidate_control_group_geometry_invalid")
            self._source()
        except BaseException:
            self.status = "reconciliation_required"
            raise
        self.status = "prepared"
        return self.receipt()

    def probe(self):
        if self.status != "prepared":
            raise ModelContextError("candidate_control_group_probe_requires_prepared")
        self.status = "probe_entered"
        try:
            self._source()
            if self.member:
                import torch

                token = torch.tensor([self.rank, *bytes.fromhex(self.spec.identity)], dtype=torch.int64)
                outputs = [torch.empty_like(token) for _ in range(self.spec.target_size)]
                # Direct ProcessGroup methods also work for unregistered groups;
                # global distributed collectives must not be used here.
                self.group.allgather([outputs], [token]).wait()
                expected = [[rank, *bytes.fromhex(self.spec.identity)]
                            for rank in range(self.spec.target_size)]
                if [value.tolist() for value in outputs] != expected:
                    raise ModelContextError("candidate_control_group_peer_identity_mismatch")
            self._source()
        except BaseException:
            self.status = "reconciliation_required"
            raise
        self.status = "probe_verified"
        return self.receipt()

    def discard(self):
        if self.status not in ("prepared", "probe_verified", "binding_rolled_back",
                               "binding_failed_source_restored"):
            raise ModelContextError("candidate_control_group_discard_requires_known_outcome")
        self.status = "discarding"
        try:
            self._source()
            if self.group is not None:
                self.destroy_group(self.group)
            self._source()
        except BaseException:
            self.status = "reconciliation_required"
            raise
        self.group = None
        self.status = "discarded"
        return self.receipt()

    def probe_binding(self):
        """Bind actual Core metadata, exercise its idle reduction, then restore.

        Must run synchronously on the creating Core thread, as one utility
        invocation. No input dispatch, state polling, await, worker RPC, token
        execution or shutdown is allowed inside this transient geometry. The
        legacy frozen snapshot includes geometry and is rechecked only AFTER
        restoring the original configuration. Integrity errors are never cleared.

        Standby Cores remain on the original group and must be completely idle.
        All old groups stay alive; this does not authorize their release.
        """
        if self.status != "probe_verified":
            raise ModelContextError("candidate_binding_requires_single_verified_probe")
        if threading.get_ident() != self.owner_thread:
            raise ModelContextError("candidate_binding_requires_original_core_thread")
        source = self._source()
        core = self.core
        ledger = getattr(core, "_spotserve_candidate_control_groups", None)
        deferred = getattr(core, "_spotserve_context_deferred", None)
        if (not isinstance(ledger, dict) or ledger.get("active") is not self
                or ledger.get("transaction_id") != self.spec.transaction_id
                or not isinstance(deferred, list)
                or (not self.member and (source["source_snapshot"]["requests"] or deferred))
                or type(getattr(core, "step_counter", None)) is not int or core.step_counter < 0
                or not callable(getattr(core, "_has_global_unfinished_reqs", None))
                or (self.member and (self.group is None or self.group is self.old_group
                    or self.group.size() != self.spec.target_size or self.group.rank() != self.rank))):
            raise ModelContextError("candidate_binding_requires_owned_group_native_core_and_idle_tail")
        snapshot_ref = core._spotserve_context_snapshot
        snapshot_copy = copy.deepcopy(snapshot_ref)
        deferred_copy, wave, step = list(deferred), core.current_wave, core.step_counter
        config = copy.copy(self.old_config) if self.member else self.old_config
        group = self.group if self.member else self.old_group
        if self.member:
            if config is self.old_config:
                raise ModelContextError("candidate_binding_configuration_must_be_detached")
            config.data_parallel_size = self.spec.target_size
            config.data_parallel_master_port = self.spec.port
        expected_snapshot = copy.deepcopy(source["source_snapshot"])
        if self.member:
            expected_snapshot["geometry"][0] = self.spec.target_size
        self.status = "binding_entered"
        core._spotserve_context_phase = "core_control_binding_probe"
        core.vllm_config.parallel_config, core.dp_group = config, group
        error = None
        native_completed = not self.member
        try:
            if self.member:
                # Exercise the exact native Core method, not a substitute
                # standalone collective that bypasses core.dp_group lookup.
                for busy, expected in ((False, False), (self.rank == 0, True)):
                    core.step_counter = 31
                    if core._has_global_unfinished_reqs(busy) is not expected:
                        raise ModelContextError("candidate_binding_native_idle_reduction_mismatch")
                native_completed = True
            current, _ = _request_snapshot(core)
            if current != expected_snapshot:
                raise ModelContextError("candidate_binding_request_or_kv_metadata_changed")
        except BaseException as exc:
            error = exc
        try:
            # Do not overwrite foreign bindings or hide a poisoned source.
            if (core.dp_group is not group or core.vllm_config.parallel_config is not config
                    or config.data_parallel_size != (self.spec.target_size if self.member else 4)
                    or config.data_parallel_master_port != (self.spec.port if self.member else self.source_ports[1])
                    or not core._spotserve_context_frozen or core.engines_running
                    or core._spotserve_context_txn != self.spec.transaction_id
                    or core._spotserve_context_phase != "core_control_binding_probe"
                    or core._spotserve_context_error is not None
                    or core._spotserve_context_snapshot is not snapshot_ref
                    or snapshot_ref != snapshot_copy or core.current_wave != wave
                    or core._spotserve_context_deferred is not deferred or deferred != deferred_copy
                    or core._spotserve_candidate_control_groups is not ledger or ledger.get("active") is not self):
                raise ModelContextError("candidate_binding_unknown_ownership_keep_source_frozen")
            core.dp_group = self.old_group
            core.vllm_config.parallel_config = self.old_config
            core.step_counter = step
            core._spotserve_context_phase = "frozen"
            self._source()
        except BaseException:
            self.status = "reconciliation_required"
            if getattr(core, "_spotserve_context_txn", None) == self.spec.transaction_id:
                core._spotserve_context_phase = "reconciliation_required"
            raise
        # A local pointer rollback cannot acknowledge a timed-out or partly
        # completed collective. Keep the candidate ledger blocked in that case.
        self.status = ("reconciliation_required" if not native_completed else
                       "binding_rolled_back" if error is None else "binding_failed_source_restored")
        if not native_completed:
            core._spotserve_context_phase = "reconciliation_required"
        if error is not None:
            raise error
        result = self.receipt()
        result.update(core_binding_exercised=self.member, native_idle_reduction_verified=self.member,
                      source_snapshot_restored=True, source_step_counter_restored=True,
                      standby_kept_original_group=not self.member, worker_groups_activated=False,
                      coordinator_membership_changed=False, resize_committed=False)
        return result

    def receipt(self):
        if self.status not in ("prepared", "probe_verified", "discarded", "binding_rolled_back"):
            raise ModelContextError("candidate_control_group_not_acknowledged")
        self._source()
        return {"status": self.status, "transaction_id": self.spec.transaction_id,
                "descriptor_id": self.spec.identity, "source_metadata_digest": self.source_digest,
                "rank": self.rank, "candidate_size": self.spec.target_size,
                "candidate_member": self.member, "candidate_group_present": self.group is not None,
                "source_control_group_unchanged": True, "source_configuration_unchanged": True,
                "source_request_metadata_unchanged": True, "source_still_frozen": True,
                "serving_topology_activated": False, "kv_recovery_verified": False,
                "formal_ready": False}
