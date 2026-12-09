"""Prepared EP1->EP2 transaction callbacks bound to the real router pools.

This is an opt-in integration boundary, not a planner capability or GPU pass.
The caller still supplies actual backend clients, request-result ownership and
an acknowledged physical source-release callback. Legacy stop_workers, which
swallows cleanup errors and returns None, cannot supply that acknowledgement.
No model or connector support is inferred from this router-side contract.
"""

import copy
import asyncio
import math
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_request_result import ResidentRequestError, ResidentRequestResult
from sllm.vllm_nixl_handoff import digest


class ResidentRouterTransaction:
    def __init__(self, router, source, target, handoff):
        self.router, self.handoff = router, handoff
        # Freeze deployment containers, not physical handle identities/locks.
        self.source, self.target = copy.copy(source), copy.copy(target)
        self.source.instances, self.target.instances = dict(source.instances), dict(target.instances)
        self.transaction_id = handoff.transaction_id
        self.phase, self.epoch, self.source_state = "new", None, None
        self.request_result = None
        self._http_request_id = None
        self._target_slot_reserved = False

    def _geometry(self):
        old, new = self.source.plan, self.target.plan
        if (self.router.backend != "vllm" or self.router.model_name != old.model_name
                or new.model_name != old.model_name or old.backend != "vllm" or new.backend != "vllm"
                or len(self.source.instances) != 1 or len(self.target.instances) != 1
                or (old.tensor_parallel_size, old.pipeline_parallel_size, old.data_parallel_size,
                    old.replica_count, old.num_gpus) != (1, 1, 1, 1, 1)
                or (new.tensor_parallel_size, new.pipeline_parallel_size, new.data_parallel_size,
                    new.replica_count, new.num_gpus) != (1, 1, 2, 1, 2)
                or not old.enable_expert_parallel or not new.enable_expert_parallel
                or self.target.backend_config.get("load_format") != "spotserve_resident_peer"
                or set(self.source.instances) & set(self.target.instances)):
            raise ModelContextError("resident_router_requires_explicit_prepared_single_EP1_to_EP2")
        source = next(iter(self.source.instances.values()))
        target = next(iter(self.target.instances.values()))
        if (source.backend_instance is None or target.backend_instance is None
                or source.backend_instance is target.backend_instance
                or source.num_gpu != 1 or target.num_gpu != 2
                or not source.worker_node_ids() or len(target.worker_node_ids()) != 2
                or set(source.worker_node_ids()) & set(target.worker_node_ids())
                or set(old.target_nodes) != set(source.worker_node_ids())
                or set(new.target_nodes) != set(target.worker_node_ids())
                or target.state.value not in ("ready", "busy") or not target.ready):
            raise ModelContextError("resident_router_backend_worker_or_target_identity_invalid")
        return source, target

    def _source_matches(self):
        current = self.router.ready_inference_instances
        return (getattr(self.router, "_resident_route_epoch", 0) == self.epoch
                and set(current) == set(self.source.instances)
                and all(current[key] is handle for key, handle in self.source.instances.items()))

    async def _begin(self, notice_deadline=None):
        if self.phase != "new" or self.handoff.status != "new":
            raise ModelContextError("resident_router_transaction_cannot_be_replayed")
        source, target = self._geometry()
        async with self.router.instance_management_lock:
            if (getattr(self.router, "_resident_route_owner", None) is not None
                    or self.router._reparallelization_execution_active):
                raise ModelContextError("resident_router_another_transition_owns_admission")
            self.epoch = getattr(self.router, "_resident_route_epoch", 0)
            pools = (self.router.starting_inference_instances, self.router.deleting_inference_instances,
                     self.router.failed_inference_instances, self.router.ready_inference_instances)
            if (not self._source_matches()
                    or any(key in pool for key in self.target.instances for pool in pools)
                    or any(key in pool for key in self.source.instances for pool in pools[:3])):
                raise ModelContextError("resident_router_expected_source_or_unrouted_target_missing")
            async with source.lock:
                if notice_deadline is not None and time.monotonic() >= notice_deadline:
                    raise ModelContextError("resident_router_deadline_expired_acquiring_source_lock")
                if source.state.value not in ("ready", "busy", "preempting", "draining"):
                    raise ModelContextError("resident_router_source_no_longer_live")
                if self._http_request_id is not None:
                    # Claim before closing admission or freezing the source.
                    # A completed/untracked/foreign request cannot be stolen.
                    self.request_result = await ResidentRequestResult.claim(
                        self.router, source, target, self.transaction_id, self._http_request_id)
                    if not await target.add_requests(1):
                        self.request_result.resolve("source")
                        raise ResidentRequestError("resident_request_target_capacity_unavailable")
                    self._target_slot_reserved = True
                self.source_state = source.state, source.ready
                source.ready = False
                if source.state.value in ("ready", "busy"):
                    source.state = type(source.state)("draining")
            self.router._resident_route_owner = self
            self.router._reparallelization_execution_active = True
            self.phase = "source_admission_closed"

    def _proof(self, transaction, target_owner):
        handoff = self.handoff
        identities, receipt = handoff.target_weight_identities, handoff.receipt
        if (transaction != self.transaction_id or not handoff.receipt_verified
                or not handoff.commit_sent or handoff.commit_ack != {
                    "status": "target_committed", "transaction_id": transaction}
                or handoff.transaction is None or handoff.transaction.status != "committing"
                or not isinstance(identities, list) or len(identities) != 2
                or {row.get("parallel", {}).get("ep_rank") for row in identities} != {0, 1}
                or len({row.get("gpu_uuid") for row in identities}) != 2
                or not isinstance(receipt, dict)
                or receipt.get("transaction_id") != transaction
                or receipt.get("status") != "target_owned_received_held"
                or receipt.get("native_receive_success") is not True
                or receipt.get("target_owned") is not True
                or receipt.get("source_dependent_lease") is not False
                or receipt.get("resumed_output_tokens") != 0
                or receipt.get("target_identity") != identities[handoff.rank]
                or identities[handoff.rank].get("resident_weights", {}).get("target_owner") != target_owner
                or handoff.authorization is None
                or handoff.authorization.get("transaction_id") != transaction
                or handoff.authorization.get("status") != "source_release_authorized"
                or handoff.authorization.get("receipt_digest") != digest(receipt)):
            raise ModelContextError("resident_router_same_transaction_weight_KV_commit_proofs_required")

    async def _publish(self, transaction, target_owner):
        if self.phase != "source_admission_closed" or self.router._resident_route_owner is not self:
            raise ModelContextError("resident_router_publication_not_owned")
        self._proof(transaction, target_owner)
        source, target = self._geometry()
        if (source.state.value not in ("draining", "preempting") or source.ready
                or target.state.value not in ("ready", "busy") or not target.ready):
            raise ModelContextError("resident_router_admission_changed_before_publication")
        result = await self.router._switch_vllm_deployment(self.target, self.target.plan,
            expected_source=self.source.instances, expected_route_epoch=self.epoch)
        if (result.get("status") != "switched" or result.get("route_epoch") != self.epoch + 1
                or result.get("instance_ids") != sorted(self.target.instances)):
            raise ModelContextError("resident_router_publication_outcome_requires_reconciliation")
        self.phase = "target_published_source_held"
        return {"status": "target_active", "transaction_id": transaction, "target_owner": target_owner}

    async def _release(self, transaction, physical_release):
        if (transaction != self.transaction_id or self.phase != "target_published_source_held"
                or self.router._resident_route_owner is not self):
            raise ModelContextError("resident_router_source_release_not_owned")
        async with self.router.instance_management_lock:
            self._target_matches()
        self.phase = "physical_release_entered"
        reply = await physical_release(transaction)
        if reply != {"status": "source_released", "transaction_id": transaction}:
            raise ModelContextError("resident_router_physical_source_release_not_acknowledged")
        async with self.router.instance_management_lock:
            self._target_matches()
            for key, handle in self.source.instances.items():
                if self.router.deleting_inference_instances.get(key) is not handle:
                    raise ModelContextError("resident_router_source_cleanup_owner_changed")
                await handle.mark_dead()
                del self.router.deleting_inference_instances[key]
            self.phase = "released"
        return reply

    def _target_matches(self):
        current = self.router.ready_inference_instances
        if (getattr(self.router, "_resident_route_epoch", 0) != self.epoch + 1
                or set(current) != set(self.target.instances)
                or any(current[key] is not handle or not handle.ready
                       or handle.state.value not in ("ready", "busy")
                       for key, handle in self.target.instances.items())):
            raise ModelContextError("resident_router_target_route_changed_keep_source")

    async def _known_abort(self):
        if self.phase != "source_admission_closed" or self.handoff.status not in (
                "aborted", "preflight_failed_source_unchanged"):
            return False
        async with self.router.instance_management_lock:
            if self.router._resident_route_owner is not self or not self._source_matches():
                return False
            source = next(iter(self.source.instances.values()))
            async with source.lock:
                if ((self.request_result is not None and self.request_result.client_detached)
                        or source.state.value not in ("draining", "preempting")
                        or (source.preemption_deadline_time_s is not None
                            and time.time() >= source.preemption_deadline_time_s)):
                    return False
                old_state, old_ready = self.source_state
                # An external preemption after begin must not be undone.
                if source.state.value == "preempting" and old_state.value != "preempting":
                    return False
                source.state, source.ready = old_state, old_ready
            self.phase = "aborted_source_route_restored"
            return True

    async def run(self, *, notice_deadline, admit_target, physical_release, audit_KV_content=None):
        if not callable(physical_release) or not callable(admit_target):
            raise ModelContextError("resident_router_native_admission_and_physical_release_required")
        if (type(notice_deadline) not in (int, float) or not math.isfinite(notice_deadline)
                or notice_deadline <= time.monotonic()
                or (audit_KV_content is not None and not callable(audit_KV_content))):
            raise ModelContextError("resident_router_finite_live_deadline_and_valid_audit_required")
        # Own the ordinary planner lock throughout; no replacement shape or
        # generic autoscale may race this opt-in prepared transaction.
        async with self.router._reparallelization_lock:
            if time.monotonic() >= notice_deadline:
                raise ModelContextError("resident_router_deadline_expired_waiting_for_planner_lock")
            await self._begin(notice_deadline)
            try:
                result = await self.handoff.execute(notice_deadline=notice_deadline,
                    admit_target=admit_target, publish_target=self._publish,
                    release_source=lambda tx: self._release(tx, physical_release),
                    audit_KV_content=audit_KV_content)
                return {**result, "router_phase": self.phase, "route_epoch": self.epoch + 1,
                        "scope": "prepared_single_EP1_to_EP2_router_callbacks_native_GPU_unverified",
                        "formal_ready": False}
            except BaseException:
                if not await self._known_abort():
                    self.phase = "reconciliation_required"
                raise
            finally:
                if self.phase in ("released", "aborted_source_route_restored"):
                    self.router._resident_route_owner = None
                    self.router._reparallelization_execution_active = False

    async def run_for_request(self, *, request_id, result_timeout_s, notice_deadline,
                              admit_target, physical_release, audit_KV_content=None):
        """Opt-in HTTP continuation; admit_target(request_dict, rank) -> Task.

        The Task must return the backend's completed response, including private
        full token IDs requested by admission_request(). It is not a suffix-only
        diagnostic collect task. This does not bind Ray actors to native clients.
        """
        if (not isinstance(request_id, str) or not request_id or self.phase != "new"
                or type(result_timeout_s) not in (int, float)
                or not math.isfinite(result_timeout_s) or result_timeout_s <= 0
                or not callable(admit_target)):
            raise ResidentRequestError("resident_request_live_id_timeout_and_admission_required")
        self._http_request_id = request_id

        def admit(export, rank):
            request = self.request_result.admission_request(export)
            return admit_target(request, rank)

        try:
            result = await self.run(notice_deadline=notice_deadline, admit_target=admit,
                physical_release=physical_release, audit_KV_content=audit_KV_content)
            # The timeout starts at target commit/release, not at cold setup;
            # it bounds response waiting, never claimed recovery performance.
            response = await asyncio.wait_for(asyncio.shield(self.handoff.target_task), result_timeout_s)
            response = self.request_result.completed_response(response)
            self.request_result.resolve("target", response)
            return {**result, "request_result": "target_completed_original_HTTP_owned",
                    "request_id": request_id}
        except BaseException:
            if self.request_result is not None:
                if self.phase in ("new", "aborted_source_route_restored"):
                    self.request_result.resolve("source")
                else:
                    self.request_result.resolve("failed", "resident_request_handoff_failed_no_replay")
            raise
        finally:
            if self._target_slot_reserved:
                target = next(iter(self.target.instances.values()))
                if self.phase in ("new", "aborted_source_route_restored"):
                    await target.add_requests(-1)
                    self._target_slot_reserved = False
                elif self.phase == "released":
                    task = self.handoff.target_task
                    if task is not None and task.done():
                        await target.add_requests(-1)
                        self._target_slot_reserved = False
                    elif task is not None:
                        # A client timeout must not free a still-running target
                        # slot or cancel a committed native decode.
                        async def release_when_finished():
                            await asyncio.gather(task, return_exceptions=True)
                            await target.add_requests(-1)
                            self._target_slot_reserved = False
                        self._slot_cleanup_task = asyncio.create_task(release_when_finished())
