"""One affected serving instance: planner -> native endpoints -> retirement.

Opt-in integration, not a GPU correctness certificate. No smoke driver imports,
foreign monotonic deadlines, automatic retries or whole-deployment replacement.
"""

import asyncio
import copy
import json
import os
from pathlib import Path
import time

from sllm.inference_instance import start_instance
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_recovery_transaction import QwenRecoveryTransaction
from sllm.spot.qwen_source_retirement import QwenRaySourceRetirement, actor_id, group_id
from sllm.spot.reparallelization import plan_dynamic_reparallelization
from sllm.utils import InstanceHandle, worker_placement_options


def require(ok, reason):
    if not ok:
        raise ModelContextError("qwen_runtime_" + reason)


class Endpoint:
    def __init__(self, actor, binding):
        require(binding.get("actor_id") == actor_id(actor), "frontend_actor_binding_mismatch")
        self.actor, self.binding = actor, copy.deepcopy(binding)
        self.transaction_id, self.size = binding["transaction_id"], binding["size"]
        self.phase, self.commit_dispatched = "new", False

    async def command(self, action, payload, duration):
        return await self.actor.qwen_recovery_command.remote(self.binding, action, payload, duration)

    def admit(self, request):
        async def run():
            return await self.actor.qwen_recovery_admit.remote(self.binding, request)
        return asyncio.create_task(run())

    async def commit_and_observe(self, receipts, *, timeout_s):
        require(self.phase == "new" and not self.commit_dispatched, "single_use_target_commit_required")
        self.phase, self.commit_dispatched = "commit_unknown", True
        result = await self.command("commit", dict(receipts_by_rank=receipts), timeout_s)
        self.phase = result["status"]
        return result


class QwenRecoveryRuntime:
    def __init__(self, router, source, policy, transaction, deadline):
        self.router, self.source, self.policy = router, source, dict(policy)
        self.transaction, self.deadline = transaction, deadline
        self.phase = "new"
        self.directory = Path(policy["evidence_dir"]) / transaction
        self.directory.mkdir(parents=True, exist_ok=False)
        self.record = dict(transaction_id=transaction, formal_ready=False,
                           source_instance_id=source.instance_id, stages=[])
        self.target = self.batch = self.tx = None
        self.target_tasks = {}

    def left(self):
        left = self.deadline - time.monotonic()
        require(0 < left <= 30, "original_notice_deadline_expired")
        return left

    def write(self, filename, data):
        path = self.directory / filename
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("x") as output:
            json.dump(data, output, allow_nan=False, sort_keys=True)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        return str(path)

    def save(self, row):
        self.phase = row["phase"]
        self.record.update(row)
        self.record["stages"].append(dict(phase=row["phase"], elapsed_s=time.monotonic() - self.started))
        self.write("transaction.json", self.record)

    async def bounded(self, function, *args, **kwargs):
        left = self.left()
        return await asyncio.wait_for(function(*args, **kwargs), left)

    async def open(self, handle, role):
        binding = await self.bounded(handle.backend_instance.qwen_recovery_open.remote, self.transaction, role)
        require(binding.get("model_name") == self.router.model_name and binding.get("role") == role
                and binding.get("transaction_id") == self.transaction, "native_frontend_owner_changed")
        endpoint = Endpoint(handle.backend_instance, binding)
        inventory = await self.bounded(endpoint.command, "inventory", {}, self.left())
        nodes = {self.workers[node].get("ray_node_id", node) for node in handle.worker_node_ids()}
        require(inventory["binding"] == binding
                and {row["ray_node_id"] for row in inventory["workers"]} == nodes,
                "actual_worker_placement_does_not_match_reservation")
        return endpoint, inventory

    def assess(self, source, target, workers):
        free = sorted(node for node, row in workers.items()
                      if row.get("state") == "ready" and row.get("free_gpu") == 1
                      and node not in self.occupied)
        valid = (self.phase == "native_source_bound" and len(free) == 4
                 and target.get("tensor_parallel_size") == target.get("pipeline_parallel_size") == 1
                 and target.get("data_parallel_size") == target.get("num_gpus") == 4
                 and target.get("replica_count") == 1 and target.get("enable_expert_parallel") is True
                 and not target.get("expert_placement_plan"))
        return dict(eligible=valid, kind="Qwen_EP2_peer_EP4" if valid else "unsupported",
            reason="actor_bound_Qwen_native_transaction" if valid else "native_transition_not_supported",
            target_nodes=free, gpu_runtime_verified=False, checkpoint_reload_authorized=False)

    async def start_target(self, plan, manifests):
        r = self.router
        nodes = list(plan["target_nodes"])
        target_id = "qwen-recovery-" + self.transaction
        self.save(dict(phase="target_reservation_unknown", target_instance_id=target_id))
        allocation = await self.bounded(r._call_backend_method, r.model_loading_scheduler,
            "allocate_distributed_resource", r.model_name, target_id, {"num_gpus": 4}, nodes, True)
        require(allocation.get("node_allocations") == {node: 1 for node in nodes}, "target_exact_reservation_required")
        self.target = InstanceHandle(instance_id=target_id, max_queue_length=self.source.max_queue_length,
            num_gpu=4, node_id=allocation["node_id"], member_node_ids=nodes,
            node_allocations=allocation["node_allocations"])
        manifest_path = self.write("source-manifests.json", manifests)
        config = dict(r.backend_config, data_parallel_size=4, vllm_data_parallel_size=4,
            replica_count=1, sllm_replica_count=1, tensor_parallel_size=1, pipeline_parallel_size=1,
            spotserve_reserved_worker_nodes=nodes,
            spotserve_distributed_node_allocations=allocation["node_allocations"],
            spotserve_qwen_recovery=dict(self.policy, role="target", transaction_id=self.transaction,
                                         manifest_path=manifest_path))
        if plan.get("batch_size", 0) > 0:
            config["max_num_seqs"] = plan["batch_size"]
        placement = worker_placement_options(allocation["node_id"])
        self.save(dict(phase="target_actor_start_unknown", target_reservation=allocation))
        actor = await self.bounded(start_instance.options(**placement).remote, target_id, "vllm",
            r.model_name, config, dict(placement, num_cpus=0, num_gpus=0))
        self.target.backend_instance = actor
        self.save(dict(phase="target_native_load_unknown", target_actor_id=actor_id(actor)))
        await self.bounded(actor.init_backend.remote)
        await self.target.mark_ready(node_id=allocation["node_id"])
        self.target._qwen_parallel_plan = copy.deepcopy(plan)
        return await self.open(self.target, "target")

    async def run(self, workers, planner_config, model_config, event_id):
        self.started = time.monotonic()
        self.workers = copy.deepcopy(workers)
        r, source = self.router, self.source
        try:
            require(r._reparallelization_lock.locked() and source.ready is False
                    and len(r.ready_inference_instances) == 2
                    and all(handle.num_gpu == 2 for handle in r.ready_inference_instances.values()),
                    "owned_dual_EP2_preemption_required")
            require(getattr(r, "_qwen_recovery_owner", None) is None, "previous_recovery_requires_reconciliation")
            r._qwen_recovery_owner = self
            r._reparallelization_execution_active = True
            self.occupied = {node for handle in r.ready_inference_instances.values() for node in handle.worker_node_ids()}
            source_port, source_resources = await self.open(source, "source")
            healthy = next(handle for handle in r.ready_inference_instances.values() if handle is not source)
            # Healthy session is inventory-only: no publish/freeze/admission change.
            healthy_port, healthy_resources = await self.open(healthy, "source")
            closed = await self.bounded(healthy_port.command, "close_unmutated", {}, self.left())
            require(closed.get("status") == "unmutated_binding_closed", "healthy_inventory_session_close_unknown")
            self.save(dict(phase="native_source_bound"))
            model_config = dict(model_config, current_parallel_plan=dict(model_name=r.model_name,
                backend="vllm", tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=2,
                replica_count=1, num_gpus=2, enable_expert_parallel=True,
                batch_size=source_port.binding["batch_size"], target_nodes=source.worker_node_ids()))
            decision = plan_dynamic_reparallelization(r.model_name, self.workers, model_config,
                dict(planner_config, require_model_context_reuse=True), event="preempt",
                instance_id=source.instance_id, backend="vllm", resident_transition=self.assess)
            self.save(dict(phase="planner_selected", decision=decision, spot_event_id=event_id))
            require(decision.get("action") == "reparallelize" and decision.get("parallel_plan"), "planner_did_not_select_supported_transition")
            self.save(dict(phase="source_pause_unknown"))
            await self.bounded(source_port.command, "pause", {}, self.left())
            self.save(dict(phase="source_publication_unknown"))
            published = await self.bounded(source_port.command, "publish", self.policy, self.left())
            target_port, target_resources = await self.start_target(decision["parallel_plan"], published["manifests"])
            all_resources = [source_resources, healthy_resources, target_resources]
            all_actors = [actor_id(handle.backend_instance) for handle in (source, healthy, self.target)]
            all_actors += [actor_id(actor) for report in all_resources for actor in report["cores"]]
            all_actors += [row["actor_id"] for report in all_resources for row in report["workers"]]
            all_groups = [group_id(group) for report in all_resources for group in report["groups"]]
            all_GPUs = [row["identity"]["gpu_uuid"] for report in all_resources for row in report["workers"]]
            require(len(set(all_actors)) == len(all_actors) == 19 and len(set(all_groups)) == 8
                    and len(set(all_GPUs)) == 8, "source_healthy_target_resources_overlap")
            protected = [healthy_resources, target_resources]
            retirement = QwenRaySourceRetirement(__import__("ray"), source.backend_instance,
                [source.backend_instance, *source_resources["cores"], *[row["actor"] for row in source_resources["workers"]]],
                source_resources["groups"], gpu_actor_ids=[row["actor_id"] for row in source_resources["workers"]],
                core_actor_ids=[actor_id(actor) for actor in source_resources["cores"]],
                protected_actor_ids=[actor_id(healthy.backend_instance), actor_id(self.target.backend_instance),
                    *[actor_id(actor) for report in protected for actor in report["cores"]],
                    *[row["actor_id"] for report in protected for row in report["workers"]]],
                protected_pg_ids=[group_id(group) for report in protected for group in report["groups"]])
            inventory = dict(source_actor_id=actor_id(source.backend_instance),
                dead_actor_ids=sorted(retirement.actor_ids), removed_pg_ids=sorted(retirement.pg_ids))
            reservation = await self.bounded(r._call_backend_method, r.model_loading_scheduler,
                "prepare_qwen_recovery_reservation", r.model_name, self.transaction, source.instance_id,
                self.target.instance_id, inventory)
            require(reservation.get("status") == "qwen_reservations_prepared"
                    and reservation.get("transaction_id") == self.transaction, "scheduler_prepare_ACK_missing")
            async with r.inflight_requests_lock:
                request_ids = [rid for rid, row in r.inflight_requests.items() if row["instance"] is source]
            self.batch = await r._claim_qwen_recovery_requests(source, self.target, self.transaction, request_ids)
            self.save(dict(phase="source_freeze_unknown"))
            reports = await self.bounded(source_port.command, "freeze", {}, self.left())
            manifest_digests = [row["manifest_digest"] for row in published["manifests"]]
            admissions = self.batch.prepare_admissions(reports, source_identities=published["identities"],
                source_manifest_digests=manifest_digests, model_fingerprint=self.policy["fingerprint"])
            identities = await self.bounded(target_port.command, "register", dict(source_reports=reports,
                source_manifest_digests=manifest_digests), self.left())
            self.target_tasks = {rid: target_port.admit(request) for rid, request in admissions.items()}
            self.save(dict(phase="native_receive_unknown"))
            while True:
                require(all(not task.done() for task in self.target_tasks.values()), "target_finished_before_commit")
                rows = await self.bounded(target_port.command, "receipts", {}, self.left())
                require(all(row.get("status") != "failed" for row in rows), "native_KV_receive_failed")
                if all(row.get("status") == "received_held" for row in rows):
                    break
                await asyncio.sleep(min(.02, self.left()))
            payload = dict(source_reports=reports, target_identities=identities,
                receipts_by_rank=[row["receipts"] for row in rows], model_fingerprint=self.policy["fingerprint"])
            async def authorize(payload):
                return await source_port.command("authorize", payload, self.left())
            async def release(proof):
                return await r._call_backend_method(r.model_loading_scheduler,
                    "release_qwen_recovery_reservation", self.transaction, reservation["reservation_digest"], proof)
            self.tx = QwenRecoveryTransaction(r, self.batch, target_port, retirement,
                authorize_source=authorize, save=self.save, release_reservation=release)
            result = await self.tx.run(payload, self.target_tasks, notice_deadline=self.deadline)
            r._qwen_recovery_owner = None
            decision["execution"] = result
            return decision
        except BaseException as exc:
            if self.batch is not None:
                self.batch.fail("native_recovery_requires_reconciliation")
            try:
                self.save(dict(phase="reconciliation_required_no_retry_keep_ownership", error=repr(exc)))
            except Exception:
                pass
            # Retain handles, reservations and target tasks for reconciliation.
            # Never call generic adapter.stop_workers on an uncertain receiver.
            raise
