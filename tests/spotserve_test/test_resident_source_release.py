"""Owned native process-release boundary using CPU liveness doubles only."""

import asyncio
from types import SimpleNamespace as NS
import unittest

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_source_release import NativeResidentSourceRelease
from sllm.vllm_nixl_handoff import digest
import test_resident_router_transaction as router_tests


def fixture(*, survives=False, bad=None):
    events, process = [], NS(pid=1234, alive=True)
    process.is_alive = lambda: process.alive
    core = NS(resources=NS(engine_manager=NS(processes=[process])))
    receipt = {"transaction_id": "txn", "status": "target_owned_received_held"}
    auth = {"status": "source_release_authorized", "transaction_id": "txn", "receipt_digest": digest(receipt)}
    async def control(action, payload):
        events.append("reauthorize")
        if bad == "authorization_timeout":
            raise TimeoutError("unknown")
        return {**auth, **({"transaction_id": "foreign"} if bad == "foreign_authorization" else {})}
    handoff = NS(transaction_id="txn", source=core, receipt_verified=True, commit_sent=True,
                 transaction=NS(status="committed"), receipt=receipt, authorization=auth,
                 target_weight_identities=[{}, {}], source_control=control,
                 commit_ack={"status": "target_committed", "transaction_id": "txn"})
    def shutdown():
        events.append("native_shutdown")
        if bad == "shutdown":
            raise RuntimeError("owned_shutdown_failed")
        if not survives:
            process.alive = False
    engine = NS(engine_core=core, shutdown=shutdown, vllm_config=NS(parallel_config=NS(
        data_parallel_size=1, data_parallel_rank=0, tensor_parallel_size=1,
        pipeline_parallel_size=1, distributed_executor_backend="uni")))
    return NativeResidentSourceRelease(engine, handoff), events, process


class SourceReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_shutdown_then_observed_exit_precede_release_ACK(self):
        release, events, process = fixture()
        self.assertEqual(await release.release("txn"), {"status": "source_released", "transaction_id": "txn"})
        self.assertEqual(events, ["reauthorize", "native_shutdown"])
        self.assertFalse(process.alive)
        self.assertEqual(release.phase, "released")
        with self.assertRaisesRegex(ModelContextError, "not_new"):
            await release.release("txn")

    async def test_uncommitted_foreign_or_unsupported_owners_cannot_shutdown(self):
        for bad in ("transaction", "uncommitted", "engine_owner", "no_process", "ray", "EP4"):
            release, events, process = fixture()
            tx = "txn"
            if bad == "transaction":
                tx = "foreign"
            elif bad == "uncommitted":
                release.handoff.transaction.status = "committing"
            elif bad == "engine_owner":
                release.handoff.source = object()
            elif bad == "no_process":
                release.engine.engine_core.resources.engine_manager.processes = []
            elif bad == "ray":
                release.engine.vllm_config.parallel_config.distributed_executor_backend = "ray"
            else:
                release.engine.vllm_config.parallel_config.data_parallel_size = 4
            with self.assertRaises(ModelContextError):
                await release.release(tx)
            self.assertEqual(events, [])
            self.assertTrue(process.alive)

    async def test_unknown_authorization_shutdown_or_surviving_process_never_ACKs_or_retries(self):
        for bad in ("authorization_timeout", "foreign_authorization", "shutdown", "survives"):
            release, events, process = fixture(survives=bad == "survives", bad=bad)
            with self.assertRaises((ModelContextError, RuntimeError, TimeoutError)):
                await release.release("txn")
            self.assertIsNone(release.receipt)
            self.assertEqual(release.phase, "release_requires_reconciliation")
            before = list(events)
            with self.assertRaisesRegex(ModelContextError, "not_new"):
                await release.release("txn")
            self.assertEqual(events, before)
            if bad in ("authorization_timeout", "foreign_authorization"):
                self.assertNotIn("native_shutdown", events)

    async def test_cancelled_authorization_never_shuts_source_or_retries(self):
        release, events, process = fixture()
        async def control(*args):
            events.append("pending_authorization")
            raise asyncio.CancelledError()
        release.handoff.source_control = control
        with self.assertRaises(asyncio.CancelledError):
            await release.release("txn")
        self.assertEqual(events, ["pending_authorization"])
        self.assertTrue(process.alive)
        self.assertIsNone(release.receipt)


class JoinedRouterReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_router_transaction_with_checked_native_shutdown_callback(self):
        helper = router_tests.ResidentRouterTests()
        helper.addAsyncCleanup = self.addAsyncCleanup
        route, router, source, target, events, kwargs = await helper.fixture()
        owned, release_events, process = fixture()
        owned.handoff = route.handoff
        owned.engine.engine_core = route.handoff.source
        route.handoff.source.resources = NS(engine_manager=NS(processes=[process]))
        kwargs["physical_release"] = owned.release
        result = await route.run(**kwargs)
        self.assertEqual(result["router_phase"], "released")
        self.assertEqual(release_events, ["native_shutdown"])
        self.assertEqual(events.count("authorize_source_release"), 2)
        self.assertFalse(process.alive)
        self.assertEqual(router.ready_inference_instances, {"target": target})
        self.assertEqual(router.deleting_inference_instances, {})
        self.assertFalse(result["formal_ready"])
