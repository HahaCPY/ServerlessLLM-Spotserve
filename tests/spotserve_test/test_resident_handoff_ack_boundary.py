"""CPU fault injection of real transaction code, not native GPU evidence."""

import copy
import asyncio
import unittest

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest
import test_resident_handoff_adapter as existing


class HandoffAcknowledgementTests(unittest.IsolatedAsyncioTestCase):
    async def fixture(self):
        helper = existing.ResidentHandoffAdapterTests()
        helper.addAsyncCleanup = self.addAsyncCleanup
        return await helper.build()

    async def test_foreign_or_missing_commit_transaction_cannot_publish_or_release(self):
        for reply in ({"status": "target_committed", "transaction_id": "foreign"},
                      {"status": "target_committed"}):
            adapter, source, events, kwargs = await self.fixture()
            original = adapter.target._call_utility_async
            async def rpc(method, *args, engine):
                result = await original(method, *args, engine=engine)
                return copy.deepcopy(reply) if args[0] == "commit_target" else result
            adapter.target._call_utility_async = rpc
            with self.assertRaisesRegex(ModelContextError, "commit_not_acknowledged"):
                await adapter.execute(**kwargs)
            self.assertEqual(adapter.status, "commit_in_doubt")
            self.assertIsNone(adapter.commit_ack)
            self.assertNotIn("publish_target", events)
            self.assertNotIn("release_source", events)
            self.assertFalse(admission_fence(source).gate.is_set())

    async def test_capabilities_require_this_transaction_and_ABI_before_source_freeze(self):
        for changed in ({"transaction_id": "foreign"}, {"abi": 999}):
            adapter, source, events, kwargs = await self.fixture()
            original = adapter.target._call_utility_async
            async def rpc(method, *args, engine):
                result = await original(method, *args, engine=engine)
                return {**result, **changed} if args[0] == "capabilities" else result
            adapter.target._call_utility_async = rpc
            with self.assertRaisesRegex(ModelContextError, "capability_transaction_or_ABI"):
                await adapter.execute(**kwargs)
            self.assertEqual(adapter.status, "preflight_failed_source_unchanged")
            self.assertEqual(events, [])
            self.assertTrue(admission_fence(source).gate.is_set())

    async def test_legacy_source_ABI_rejected_before_freeze(self):
        adapter, source, events, kwargs = await self.fixture()
        original = source.call_utility_async
        async def rpc(method, action, transaction, payload):
            row = await original(method, action, transaction, payload)
            return {**row, "abi": 1} if action == "capabilities" else row
        source.call_utility_async = rpc
        with self.assertRaisesRegex(ModelContextError, "source_ABI_or_duration"):
            await adapter.execute(**kwargs)
        self.assertEqual(events, [])
        self.assertFalse(adapter.freeze_sent)
        self.assertTrue(admission_fence(source).gate.is_set())

    async def test_delayed_export_reply_cannot_restart_controller_lease(self):
        adapter, source, events, kwargs = await self.fixture()
        original = source.call_utility_async
        async def rpc(method, action, transaction, payload):
            row = await original(method, action, transaction, payload)
            if action == "freeze_export":
                row["descriptor"]["lease_duration_s"] = .005
                await asyncio.sleep(.02)
            return row
        source.call_utility_async = rpc
        with self.assertRaisesRegex(ModelContextError, "deadline_expired"):
            await adapter.execute(**kwargs)
        self.assertEqual(events, ["freeze_export"])
        self.assertFalse(admission_fence(source).gate.is_set())
        self.assertNotIn("release_source", events)

    async def test_foreign_source_export_keeps_admission_closed_without_admitting_target(self):
        adapter, source, events, kwargs = await self.fixture()
        original = source.call_utility_async
        async def rpc(method, action, transaction, payload):
            result = await original(method, action, transaction, payload)
            return {**result, "transaction_id": "foreign"} if action == "freeze_export" else result
        source.call_utility_async = rpc
        with self.assertRaisesRegex(ModelContextError, "source_weight_export_mismatch"):
            await adapter.execute(**kwargs)
        self.assertEqual(events, ["freeze_export"])
        self.assertEqual(adapter.status, "reconciliation_required")
        self.assertFalse(admission_fence(source).gate.is_set())

    async def test_unverified_KV_proof_never_authorizes_commit_abort_or_release(self):
        for changed in ({"transaction_id": "foreign"}, {"native_receive_success": False},
                        {"target_owned": False}, {"source_dependent_lease": True}):
            adapter, source, events, kwargs = await self.fixture()
            original = adapter.target._call_utility_async
            async def rpc(method, *args, engine):
                result = await original(method, *args, engine=engine)
                if args[0] == "target_receipt":
                    result.update(changed)
                return result
            adapter.target._call_utility_async = rpc
            with self.assertRaises(ModelContextError):
                await adapter.execute(**kwargs)
            self.assertFalse(adapter.receipt_verified)
            self.assertFalse(adapter.commit_sent)
            self.assertNotIn("authorize_source_release", events)
            self.assertNotIn("release_source", events)
            self.assertFalse(admission_fence(source).gate.is_set())

    async def run_abort(self, bad=None):
        adapter, source, events, kwargs = await self.fixture()
        source_rpc, target_rpc = source.call_utility_async, adapter.target._call_utility_async
        async def srpc(method, action, transaction, payload):
            if action == "resume_source_after_received_abort":
                events.append(action)
                return {"status": "source_resumed_after_certain_abort",
                        "transaction_id": "foreign" if bad == "source_transaction" else transaction}
            return await source_rpc(method, action, transaction, payload)
        async def trpc(method, *args, engine):
            if args[0] == "abort_target":
                events.append("abort_target")
                result = {"status": "target_aborted_after_native_receive", "transaction_id": "txn",
                          "descriptor_digest": digest(adapter.export["descriptor"]),
                          "native_receive_success": True, "target_request_freed": True,
                          "target_committed": False}
                if bad == "target_transaction":
                    result["transaction_id"] = "foreign"
                elif bad == "descriptor":
                    result["descriptor_digest"] = "foreign"
                elif bad == "free":
                    result["target_request_freed"] = False
                return result
            return await target_rpc(method, *args, engine=engine)
        async def failed_content_check(_adapter):
            raise ValueError("injected_precommit_content_failure")
        source.call_utility_async, adapter.target._call_utility_async = srpc, trpc
        kwargs["audit_KV_content"] = failed_content_check
        with self.assertRaises(ModelContextError if bad else ValueError):
            await adapter.execute(**kwargs)
        self.assertNotIn("commit_target", events)
        self.assertNotIn("publish_target", events)
        self.assertNotIn("release_source", events)
        if bad:
            self.assertEqual(adapter.status, "abort_failed")
            self.assertFalse(admission_fence(source).gate.is_set())
            if bad != "source_transaction":
                self.assertNotIn("resume_source_after_received_abort", events)
        else:
            self.assertEqual(adapter.status, "aborted")
            self.assertTrue(admission_fence(source).gate.is_set())

    async def test_certain_matching_abort_reopens_source_without_commit_or_release(self):
        await self.run_abort()

    async def test_foreign_partial_abort_or_source_resume_ACK_keeps_source_fenced(self):
        for bad in ("target_transaction", "descriptor", "free", "source_transaction"):
            await self.run_abort(bad)
