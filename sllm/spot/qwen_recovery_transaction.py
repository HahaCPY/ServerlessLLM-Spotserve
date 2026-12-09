"""Prepared EP2 -> EP4 held ACK/commit/local route/source retirement flow.

Explicit controller boundary, NOT automatic planner eligibility or GPU evidence.
Source/target actor-bound clients, owned-resource inventories and target tasks
must already be prepared. The original notice deadline includes preparation.
No timeout-driven retry, replay, rollback or inferred source deallocation.
"""

import asyncio
import copy
import inspect
import math
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_kv_release import validate_receipts
from sllm.spot.qwen_source_retirement import actor_id
from sllm.vllm_nixl_handoff import digest


class QwenRecoveryTransaction:
    def __init__(self, router, batch, target_client, retirement, *, authorize_source, save,
                 release_reservation=None):
        if (batch.router is not router or batch.phase != "prepared"
                or target_client.transaction_id != batch.transaction_id or target_client.size != 4
                or target_client.phase != "new" or target_client.commit_dispatched
                or retirement.source_actor is not batch.source.backend_instance
                or not callable(authorize_source) or not callable(save)):
            raise ModelContextError("qwen_recovery_prepared_owned_EP2_EP4_transaction_required")
        self.router, self.batch, self.target, self.retirement = router, batch, target_client, retirement
        self.transaction_id = batch.transaction_id
        self.authorize_source, self.save = authorize_source, save
        self.release_reservation = release_reservation
        self.phase, self.commit_verified, self.result_task = "new", False, None
        self.expected_ready = dict(router.ready_inference_instances)
        self.bindings = [(handle, handle.backend_instance, tuple(handle.worker_node_ids()), handle.num_gpu)
                         for handle in [*self.expected_ready.values(), batch.target]]
        active_workers = [node for handle in self.expected_ready.values()
                          for node in handle.worker_node_ids()]
        target_workers = batch.target.worker_node_ids()
        protected_frontends = {actor_id(batch.target.backend_instance)} | {
            actor_id(handle.backend_instance) for handle in self.expected_ready.values()
            if handle is not batch.source}
        if (len(self.expected_ready) != 2 or len(active_workers) != 4
                or len(set(active_workers)) != 4 or len(set(target_workers)) != 4
                or set(active_workers) & set(target_workers)
                or any(handle.num_gpu != 2 for handle in self.expected_ready.values())
                or not protected_frontends.issubset(retirement.protected_actor_ids)):
            raise ModelContextError("qwen_recovery_eight_disjoint_workers_and_protected_frontends_required")
        self.epoch = getattr(router, "_resident_route_epoch", 0)
        self.reserved_slots = 0

    async def _phase(self, phase, **evidence):
        self.phase = phase
        result = self.save(dict(phase=phase, transaction_id=self.transaction_id,
            formal_ready=False, **evidence))
        if inspect.isawaitable(result):
            await result

    def _left(self, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("qwen_recovery_original_notice_deadline_expired")
        return remaining

    def _scope(self, *, published=False):
        r, source, target = self.router, self.batch.source, self.batch.target
        expected = dict(self.expected_ready)
        if published:
            del expected[source.instance_id]
            expected[target.instance_id] = target
        if (not r._reparallelization_lock.locked()
                or any(handle.backend_instance is not actor or tuple(handle.worker_node_ids()) != nodes
                       or handle.num_gpu != count for handle, actor, nodes, count in self.bindings)
                or set(r.ready_inference_instances) != set(expected)
                or any(r.ready_inference_instances[key] is not handle for key, handle in expected.items())
                or getattr(r, "_resident_route_epoch", 0) != self.epoch + int(published)
                or source.ready or any(not handle.ready for key, handle in self.expected_ready.items()
                                       if key != source.instance_id)):
            raise ModelContextError("qwen_recovery_route_membership_or_epoch_changed")

    def _held(self, payload, tasks):
        proof = validate_receipts(payload["source_reports"], payload["target_identities"],
            payload["receipts_by_rank"], self.transaction_id, payload["model_fingerprint"])
        expected = {owner.target_request_id: owner.export_digest for owner in self.batch.owners.values()}
        actual = {rid: receipt["descriptor_digest"] for rows in payload["receipts_by_rank"]
                  for rid, receipt in rows.items()}
        if (self.batch.phase != "prepared" or any(owner.outcome.done() for owner in self.batch.owners.values())
                or actual != expected or set(tasks) != set(self.batch.owners)
                or any(not isinstance(task, asyncio.Task) or task.done() for task in tasks.values())
                or len({id(task) for task in tasks.values()}) != len(tasks)):
            raise ModelContextError("qwen_recovery_exact_held_HTTP_task_coverage_required")
        return proof

    async def _deliver(self, tasks):
        async def one(rid, task):
            try:
                response = await asyncio.shield(task)
                self.batch.complete(rid, response)
                return dict(request_id=rid, success=True)
            except BaseException as exc:
                self.batch.owners[rid].resolve("failed", "qwen_recovery_target_failed_no_replay")
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return dict(request_id=rid, success=False, error=type(exc).__name__)
            finally:
                if task.done():
                    await self.batch.target.add_requests(-1)
                    self.reserved_slots -= 1
        return await asyncio.gather(*(one(rid, task) for rid, task in tasks.items()))

    async def run(self, payload, target_tasks, *, notice_deadline):
        if (self.phase != "new" or type(notice_deadline) not in (int, float)
                or not math.isfinite(notice_deadline) or notice_deadline <= time.monotonic()
                or notice_deadline - time.monotonic() > 30):
            raise ModelContextError("qwen_recovery_single_use_original_30s_deadline_required")
        payload, tasks = copy.deepcopy(payload), dict(target_tasks)
        proof = self._held(payload, tasks)
        self._scope()
        if (getattr(self.router, "_resident_route_owner", None) is not None
                or self.expected_ready.get(self.batch.source.instance_id) is not self.batch.source
                or len(self.expected_ready) != 2):
            raise ModelContextError("qwen_recovery_two_instance_route_ownership_required")
        self.router._resident_route_owner = self
        self.router._reparallelization_execution_active = True
        try:
            await self._phase("held_KV_verified", receipt_set_digest=proof)
            if not await self.batch.target.add_requests(len(tasks)):
                raise ModelContextError("qwen_recovery_target_capacity_unavailable")
            self.reserved_slots = len(tasks)
            await self._phase("source_permit_unknown")
            remaining = self._left(notice_deadline)
            permits = await asyncio.wait_for(self.authorize_source(copy.deepcopy(payload)),
                                              timeout=remaining)
            if (not isinstance(permits, list) or len(permits) != 2
                    or any(row.get("status") != "source_retirement_permitted"
                           or row.get("transaction_id") != self.transaction_id
                           or type(row.get("dp_rank")) is not int or row["dp_rank"] != rank
                           or row.get("receipt_set_digest") != proof
                           or row.get("source_snapshot_digest") != payload["source_reports"][rank]["snapshot_digest"]
                           or row.get("actor_death_verified") is not False
                           for rank, row in enumerate(permits))):
                raise ModelContextError("qwen_recovery_both_native_source_permits_required")
            await self._phase("target_commit_unknown", source_permits=permits)
            if any(task.done() for task in tasks.values()):
                raise ModelContextError("qwen_recovery_target_completed_before_native_commit")
            expected_hashes = [{rid: digest(receipt) for rid, receipt in row.items()}
                               for row in payload["receipts_by_rank"]]
            remaining = self._left(notice_deadline)
            committed = await asyncio.wait_for(self.target.commit_and_observe(
                copy.deepcopy(payload["receipts_by_rank"]), timeout_s=remaining), timeout=remaining)
            acks = committed.get("commit_acks")
            if (committed.get("status") != "target_progress_observed"
                    or committed.get("transaction_id") != self.transaction_id
                    or not self.target.commit_dispatched or self.target.phase != "target_progress_observed"
                    or not isinstance(acks, list) or len(acks) != 4
                    or any(ack.get("transaction_id") != self.transaction_id
                           or type(ack.get("dp_rank")) is not int or ack["dp_rank"] != rank
                           or ack.get("status") != "target_committed"
                           or ack.get("receipt_digests") != expected_hashes[rank]
                           for rank, ack in enumerate(acks))):
                raise ModelContextError("qwen_recovery_all_native_commit_ACKs_required")
            self.commit_verified = True
            self._scope()
            await self._phase("router_publication_unknown", commit_acks=acks)
            remaining = self._left(notice_deadline)
            published = await asyncio.wait_for(self.router._publish_qwen_recovery_target(
                self.batch.source, self.batch.target, expected_ready=self.expected_ready,
                expected_epoch=self.epoch, transaction_id=self.transaction_id),
                timeout=remaining)
            self._scope(published=True)
            if published != dict(status="qwen_target_published", transaction_id=self.transaction_id,
                                route_epoch=self.epoch + 1,
                                instance_ids=sorted(self.router.ready_inference_instances)):
                raise ModelContextError("qwen_recovery_router_publication_not_acknowledged")
            self.result_task = asyncio.create_task(self._deliver(tasks))
            await self._phase("source_retirement_unknown", publication=published)
            self._scope(published=True)
            remaining = self._left(notice_deadline)
            retired = await asyncio.wait_for(self.retirement.run(self.transaction_id,
                deadline=notice_deadline, receipt_set_digest=proof), timeout=remaining)
            if (retired.get("status") != "source_ray_resources_retired"
                    or retired.get("transaction_id") != self.transaction_id
                    or retired.get("receipt_set_digest") != proof or retired.get("confirmed") is not True
                    or retired.get("source_actor_id") != actor_id(self.batch.source.backend_instance)
                    or sorted(retired.get("dead_actor_ids", [])) != sorted(self.retirement.actor_ids)
                    or sorted(retired.get("removed_pg_ids", [])) != sorted(self.retirement.pg_ids)
                    or sorted(retired.get("gpu_actor_death_observed", [])) != sorted(self.retirement.gpu_actor_ids)
                    or sorted(retired.get("core_actor_death_observed", [])) != sorted(self.retirement.core_actor_ids)):
                raise ModelContextError("qwen_recovery_exact_source_actor_PG_death_proof_required")
            reservation = None
            if self.release_reservation is not None:
                await self._phase("scheduler_release_unknown", retirement=retired)
                remaining = self._left(notice_deadline)
                reservation = await asyncio.wait_for(self.release_reservation(retired), remaining)
                if (reservation.get("status") != "qwen_source_reservation_released"
                        or reservation.get("transaction_id") != self.transaction_id
                        or reservation.get("source_instance_id") != self.batch.source.instance_id
                        or reservation.get("target_instance_id") != self.batch.target.instance_id
                        or reservation.get("receipt_set_digest") != proof
                        or reservation.get("released_node_allocations") != self.batch.source.node_allocations
                        or reservation.get("unaffected_reservations_preserved") is not True):
                    raise ModelContextError("qwen_recovery_scheduler_release_not_acknowledged")
            async with self.router.instance_management_lock:
                self._scope(published=True)
                if self.router.deleting_inference_instances.get(self.batch.source.instance_id) is not self.batch.source:
                    raise ModelContextError("qwen_recovery_deleting_source_ownership_changed")
                await self.batch.source.mark_dead()
                del self.router.deleting_inference_instances[self.batch.source.instance_id]
            await self._phase("source_retired", retirement=retired, reservation=reservation)
            self.router._resident_route_owner = None
            self.router._reparallelization_execution_active = False
            return dict(status=self.phase, transaction_id=self.transaction_id,
                        route_epoch=self.epoch + 1, retirement=retired,
                        scheduler_reservation_release_verified=reservation is not None,
                        reservation=reservation, formal_ready=False)
        except BaseException:
            self.batch.fail("transaction_outcome_requires_reconciliation")
            try:
                await self._phase("reconciliation_required_no_retry_keep_ownership")
            except Exception:
                pass  # Keep the original failure if the durable recorder also fails.
            # No target cancellation, automatic retry or optimistic slot/free-
            # GPU release. A controller must reconcile the actual native state.
            raise

    async def wait_results(self, *, timeout_s):
        if self.result_task is None or self.phase != "source_retired":
            raise ModelContextError("qwen_recovery_source_retirement_not_confirmed")
        return await asyncio.wait_for(asyncio.shield(self.result_task), timeout=timeout_s)
