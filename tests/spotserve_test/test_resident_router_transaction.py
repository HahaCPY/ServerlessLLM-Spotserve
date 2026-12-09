"""Actual router switch/InstanceHandle methods with CPU transport doubles."""

import ast
import asyncio
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from types import MethodType, SimpleNamespace as NS
import unittest
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.reparallelization import ParallelPlan
from sllm.spot.resident_router_transaction import ResidentRouterTransaction
import test_resident_handoff_adapter as existing

ROOT = Path(__file__).resolve().parents[2]


def actual_definitions(relative, names, namespace):
    tree = ast.parse((ROOT / relative).read_text())
    selected = [row for row in tree.body if isinstance(row, ast.ClassDef) and row.name in names]
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                            *selected], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), relative, "exec"), namespace)


ns = {"__name__": __name__, "asyncio": asyncio, "Enum": Enum, "dataclass": dataclass, "field": field}
actual_definitions("sllm/utils.py", {"InstanceState", "InstanceStatus", "InstanceHandle"}, ns)
Handle, State = ns["InstanceHandle"], ns["InstanceState"]
actual_definitions("sllm/spot/vllm_deployment_adapter.py", {"VllmDeployment"}, ns)
Deployment = ns["VllmDeployment"]
router_tree = ast.parse((ROOT / "sllm/routers/roundrobin_router.py").read_text())
router_class = next(row for row in router_tree.body if isinstance(row, ast.ClassDef) and row.name == "RoundRobinRouter")
switch = next(row for row in router_class.body if isinstance(row, ast.AsyncFunctionDef)
              and row.name == "_switch_vllm_deployment")
ns.update(READY="ready", InstanceState=State)
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",
    names=[ast.alias(name="annotations")], level=0), switch], type_ignores=[])), "real-router-switch", "exec"), ns)


class ResidentRouterTests(unittest.IsolatedAsyncioTestCase):
    async def fixture(self, failure=None):
        helper = existing.ResidentHandoffAdapterTests()
        helper.addAsyncCleanup = self.addAsyncCleanup
        handoff, source_client, events, kwargs = await helper.build(failure)
        source = Handle("source", 4, 1, node_id="node-0", backend_instance=object(),
                        ready=True, state=State.READY, concurrency=1)
        target = Handle("target", 4, 2, node_id="node-2", member_node_ids=["node-2", "node-3"],
                        backend_instance=object(), ready=True, state=State.READY)
        old = ParallelPlan("m", "vllm", 1, data_parallel_size=1, replica_count=1,
                           num_gpus=1, enable_expert_parallel=True, target_nodes=["node-0"])
        new = ParallelPlan("m", "vllm", 1, data_parallel_size=2, replica_count=1,
                           num_gpus=2, enable_expert_parallel=True, target_nodes=["node-2", "node-3"])
        a = Deployment(old, {"source": source}, {"load_format": "auto"}, {"num_gpus": 1})
        b = Deployment(new, {"target": target}, {"load_format": "spotserve_resident_peer"}, {"num_gpus": 2})
        router = NS(backend="vllm", model_name="m", ready_inference_instances=dict(a.instances),
            starting_inference_instances={}, failed_inference_instances={}, deleting_inference_instances={},
            instance_management_lock=asyncio.Lock(), _reparallelization_lock=asyncio.Lock(),
            _reparallelization_execution_active=False, auto_scaling_config={},
            vllm_deployment_adapter=NS(), model_loading_scheduler=NS(_get_worker_nodes=True))
        async def workers(*args):
            return {node: {"state": "ready"} for node in new.target_nodes}
        router._call_backend_method = workers
        router._switch_vllm_deployment = MethodType(ns["_switch_vllm_deployment"], router)
        route = ResidentRouterTransaction(router, a, b, handoff)
        return route, router, source, target, events, {
            "notice_deadline": kwargs["notice_deadline"], "admit_target": kwargs["admit_target"],
            "physical_release": kwargs["release_source"]}

    async def test_actual_router_pool_switch_after_verified_commit_before_release(self):
        route, router, source, target, events, kwargs = await self.fixture()
        async def audit(_handoff):
            self.assertFalse(await source.can_accept_request())
            self.assertEqual(list(router.ready_inference_instances), ["source"])
            self.assertTrue(router._reparallelization_execution_active)
            self.assertIs(router._resident_route_owner, route)
        kwargs["audit_KV_content"] = audit
        result = await route.run(**kwargs)
        self.assertEqual(result["router_phase"], "released")
        self.assertFalse(result["formal_ready"])
        self.assertEqual(router.ready_inference_instances, {"target": target})
        self.assertEqual(router.deleting_inference_instances, {})
        self.assertEqual(source.state, State.DEAD)
        self.assertTrue(await target.can_accept_request())
        self.assertEqual(router.backend_config, route.target.backend_config)
        self.assertEqual(router._resident_route_epoch, 1)
        self.assertIsNone(router._resident_route_owner)
        self.assertFalse(router._reparallelization_execution_active)
        self.assertLess(events.index("commit_target"), events.index("release_source"))
        with self.assertRaisesRegex(ModelContextError, "replayed"):
            await route.run(**kwargs)

    async def test_commit_timeout_does_not_publish_release_or_reopen_source(self):
        route, router, source, target, events, kwargs = await self.fixture("commit_timeout")
        with self.assertRaises(TimeoutError):
            await route.run(**kwargs)
        self.assertEqual(route.phase, "reconciliation_required")
        self.assertEqual(router.ready_inference_instances, {"source": source})
        self.assertFalse(await source.can_accept_request())
        self.assertTrue(router._reparallelization_execution_active)
        self.assertNotIn("release_source", events)

    async def test_source_replacement_during_scheduler_await_rejected_atomically(self):
        route, router, source, target, events, kwargs = await self.fixture()
        replacement = Handle("replacement", 4, 1, ready=True, state=State.READY)
        async def workers(*args):
            router.ready_inference_instances = {"replacement": replacement}
            return {node: {"state": "ready"} for node in target.worker_node_ids()}
        router._call_backend_method = workers
        with self.assertRaisesRegex(RuntimeError, "source_or_epoch_changed"):
            await route.run(**kwargs)
        self.assertEqual(router.ready_inference_instances, {"replacement": replacement})
        self.assertEqual(router.deleting_inference_instances, {})
        self.assertNotIn("release_source", events)
        self.assertEqual(route.handoff.status, "commit_in_doubt")

    async def test_dead_target_or_changed_epoch_during_scheduler_await_cannot_publish(self):
        for fault in ("target_dead", "epoch"):
            route, router, source, target, events, kwargs = await self.fixture()
            async def workers(*args):
                if fault == "target_dead":
                    await target.mark_dead()
                else:
                    router._resident_route_epoch = 7
                return {node: {"state": "ready"} for node in target.worker_node_ids()}
            router._call_backend_method = workers
            with self.assertRaisesRegex(RuntimeError, "source_or_epoch_changed"):
                await route.run(**kwargs)
            self.assertEqual(router.ready_inference_instances, {"source": source})
            self.assertNotIn("release_source", events)

    async def test_silent_or_foreign_physical_release_is_not_success(self):
        for reply in (None, {"status": "source_released", "transaction_id": "foreign"}):
            route, router, source, target, events, kwargs = await self.fixture()
            async def release(tx):
                return reply
            kwargs["physical_release"] = release
            with self.assertRaisesRegex(ModelContextError, "physical_source_release_not_acknowledged"):
                await route.run(**kwargs)
            self.assertEqual(route.handoff.status, "committed_cleanup_pending")
            self.assertEqual(router.deleting_inference_instances, {"source": source})
            self.assertNotEqual(source.state, State.DEAD)
            self.assertTrue(router._reparallelization_execution_active)

    async def test_known_preflight_failure_restores_router_source_admission(self):
        route, router, source, target, events, kwargs = await self.fixture()
        original = route.handoff.target._call_utility_async
        async def rpc(method, *args, engine):
            result = await original(method, *args, engine=engine)
            return {**result, "abi": 999} if args[0] == "capabilities" else result
        route.handoff.target._call_utility_async = rpc
        with self.assertRaisesRegex(ModelContextError, "capability_transaction"):
            await route.run(**kwargs)
        self.assertEqual(route.phase, "aborted_source_route_restored")
        self.assertTrue(await source.can_accept_request())
        self.assertIsNone(router._resident_route_owner)
        self.assertFalse(router._reparallelization_execution_active)
        self.assertEqual(events, [])

    async def test_unrelated_replica_or_already_routed_target_is_not_replaced(self):
        for fault in ("extra_source", "target_in_starting", "checkpoint_loader"):
            route, router, source, target, events, kwargs = await self.fixture()
            if fault == "extra_source":
                router.ready_inference_instances["unrelated"] = object()
            elif fault == "target_in_starting":
                router.starting_inference_instances["target"] = target
            else:
                route.target.backend_config = {"load_format": "auto"}
            with self.assertRaises(ModelContextError):
                await route.run(**kwargs)
            self.assertTrue(await source.can_accept_request())
            self.assertEqual(events, [])
            self.assertFalse(router._reparallelization_execution_active)

    async def test_rejected_subset_preserves_other_instance_and_global_shape(self):
        """Diagnose the missing subset integration, not a multi-instance pass.

        Removing just the pool-equality guard would expose the unrelated
        instance to a whole-pool switch and global shape replacement.
        """
        route, router, source, target, events, kwargs = await self.fixture()
        other = Handle("unaffected", 4, 1, node_id="node-1", backend_instance=object(),
                       ready=True, state=State.READY)
        router.ready_inference_instances["unaffected"] = other
        backend = {"data_parallel_size": 1}
        resources = {"num_gpus": 1}
        scaling = {"min_instances": 2, "max_instances": 2}
        router.backend_config, router.resource_requirements = backend, resources
        router.auto_scaling_config = scaling
        router.vllm_deployment_adapter = NS(backend_config=backend,
                                            resource_requirements=resources)
        with self.assertRaisesRegex(ModelContextError, "expected_source_or_unrouted_target_missing"):
            await route.run(**kwargs)
        self.assertEqual(events, [])
        self.assertEqual(router.ready_inference_instances,
                         {"source": source, "unaffected": other})
        self.assertEqual(router.deleting_inference_instances, {})
        self.assertTrue(await source.can_accept_request())
        self.assertTrue(await other.add_requests(1))
        self.assertTrue(await other.add_requests(-1))
        self.assertEqual(other.concurrency, 0)
        self.assertIs(router.backend_config, backend)
        self.assertIs(router.resource_requirements, resources)
        self.assertIs(router.auto_scaling_config, scaling)
        self.assertIs(router.vllm_deployment_adapter.backend_config, backend)
        self.assertIs(router.vllm_deployment_adapter.resource_requirements, resources)
        self.assertEqual(getattr(router, "_resident_route_epoch", 0), 0)
        self.assertIsNone(getattr(router, "_resident_route_owner", None))
        self.assertFalse(router._reparallelization_execution_active)

    async def test_two_source_instances_are_not_accepted_as_one_prepared_source(self):
        """Whole-deployment migration also remains outside the pilot scope."""
        route, router, source, target, events, kwargs = await self.fixture()
        other = Handle("second-source", 4, 1, node_id="node-1", backend_instance=object(),
                       ready=True, state=State.READY)
        route.source.instances["second-source"] = other
        route.source.plan = replace(route.source.plan, replica_count=2, num_gpus=2,
                                    target_nodes=["node-0", "node-1"])
        router.ready_inference_instances = dict(route.source.instances)
        with self.assertRaisesRegex(ModelContextError, "prepared_single_EP1_to_EP2"):
            await route.run(**kwargs)
        self.assertEqual(events, [])
        self.assertEqual(router.ready_inference_instances, route.source.instances)
        self.assertTrue(await source.can_accept_request())
        self.assertTrue(await other.can_accept_request())
        self.assertFalse(router._reparallelization_execution_active)

    async def test_owner_proof_is_required_before_router_callback_can_publish(self):
        route, router, source, target, events, kwargs = await self.fixture()
        await route._begin()
        with self.assertRaisesRegex(ModelContextError, "proofs_required"):
            await route._publish("txn", "target-0")
        self.assertEqual(router.ready_inference_instances, {"source": source})
        self.assertFalse(await source.can_accept_request())

    async def test_invalid_or_expired_input_cannot_change_source_or_router(self):
        for deadline in (0, time.monotonic() - 1, float("inf"), float("nan"), True, "tomorrow"):
            route, router, source, target, events, kwargs = await self.fixture()
            kwargs["notice_deadline"] = deadline
            with self.assertRaisesRegex(ModelContextError, "finite_live_deadline"):
                await route.run(**kwargs)
            self.assertTrue(await source.can_accept_request())
            self.assertFalse(router._reparallelization_execution_active)
            self.assertFalse(hasattr(router, "_resident_route_owner"))
            self.assertEqual(events, [])

    async def test_certain_native_abort_restores_router_but_never_undoes_external_preemption(self):
        for preempt in (False, True):
            route, router, source, target, events, kwargs = await self.fixture()
            h = route.handoff
            original_source, original_target = h.source.call_utility_async, h.target._call_utility_async
            from sllm.vllm_nixl_handoff import digest
            async def srpc(method, action, transaction, payload):
                if action == "resume_source_after_received_abort":
                    events.append(action)
                    return {"status": "source_resumed_after_certain_abort", "transaction_id": transaction}
                return await original_source(method, action, transaction, payload)
            async def trpc(method, *args, engine):
                if args[0] == "abort_target":
                    return {"status": "target_aborted_after_native_receive", "transaction_id": "txn",
                            "descriptor_digest": digest(h.export["descriptor"]), "native_receive_success": True,
                            "target_request_freed": True, "target_committed": False}
                return await original_target(method, *args, engine=engine)
            async def audit(_handoff):
                if preempt:
                    await source.mark_preempting()
                raise ValueError("precommit_audit_failure")
            h.source.call_utility_async, h.target._call_utility_async = srpc, trpc
            kwargs["audit_KV_content"] = audit
            with self.assertRaisesRegex(ValueError, "precommit_audit_failure"):
                await route.run(**kwargs)
            self.assertEqual(h.status, "aborted")
            self.assertNotIn("release_source", events)
            if preempt:
                self.assertEqual(source.state, State.PREEMPTING)
                self.assertFalse(await source.can_accept_request())
                self.assertEqual(route.phase, "reconciliation_required")
            else:
                self.assertTrue(await source.can_accept_request())
                self.assertEqual(route.phase, "aborted_source_route_restored")

    async def test_expiry_while_waiting_for_source_lock_never_closes_admission(self):
        route, router, source, target, events, kwargs = await self.fixture()
        await source.lock.acquire()
        kwargs["notice_deadline"] = time.monotonic() + .01
        task = asyncio.create_task(route.run(**kwargs))
        try:
            await asyncio.sleep(.02)
        finally:
            source.lock.release()
        with self.assertRaises(ModelContextError):
            await task
        self.assertTrue(await source.can_accept_request())
        self.assertEqual(events, [])
        self.assertFalse(router._reparallelization_execution_active)
        self.assertFalse(hasattr(router, "_resident_route_owner"))

    async def test_cancellation_before_commit_retains_owned_source_and_router_hold(self):
        route, router, source, target, events, kwargs = await self.fixture()
        entered, pending = asyncio.Event(), asyncio.Event()
        original = route.handoff.target._call_utility_async
        async def rpc(method, *args, engine):
            if args[0] == "target_receipt":
                entered.set()
                await pending.wait()
            return await original(method, *args, engine=engine)
        route.handoff.target._call_utility_async = rpc
        task = asyncio.create_task(route.run(**kwargs))
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with self.assertRaises((asyncio.CancelledError, ModelContextError)):
            await task
        self.assertEqual(route.phase, "reconciliation_required")
        self.assertFalse(await source.can_accept_request())
        self.assertTrue(router._reparallelization_execution_active)
        self.assertNotIn("release_source", events)
