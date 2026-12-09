"""Critical transaction ordering only; these CPU doubles are not GPU evidence."""

import asyncio
import copy
import time
from types import SimpleNamespace as NS
import unittest

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.resident_handoff_adapter import ResidentHandoffAdapter
from sllm.spot.resident_lease import LEASE_PROTOCOL
from sllm.vllm_nixl_handoff import ABI, digest
from test_resident_peer_plan import fixtures


class ResidentHandoffAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def build(self, failure=None):
        manifest, _ = fixtures()
        manifest["manifest_digest"] = "manifest"
        reports, identities = [], []
        for rank in (0, 1):
            _, target = fixtures(rank)
            owner, gpu = f"target-{rank}", f"gpu-{rank+2}"
            rows = []
            for row in target["shards"]:
                name = row["shard"]["name"]
                rows.append({"name": name, "digest": "a" * 64, "nbytes": 8,
                             "source_allocation": name, "target_allocation": owner + ":" + name})
            report = {"status": "verified_peer_model_weights", "ep_rank": rank, "ep_size": 2,
                      "target_owner": owner, "target_GPU": gpu, "source_owner": "source", "source_GPU": "gpu0",
                      "transaction_id": "txn", "model_fingerprint": "fingerprint", "manifest_digest": "manifest",
                      "receipts": rows, "logical_shard_count": len(rows), "checkpoint_fallback_allowed": False}
            reports.append(report)
            summary = {key: value for key, value in report.items() if key not in ("receipts", "checkpoint_fallback_allowed")}
            identities.append({"engine_id": f"engine-{rank}", "gpu_uuid": gpu,
                               "KV_allocation_digest": f"cache-{rank}",
                               "parallel": {"ep_rank": rank, "ep_size": 2, "tp_size": 1, "pp_size": 1},
                               "resident_weights": summary})
        descriptor = {"transaction_id": "txn", "source_request_id": "source-request", "computed_tokens": 3,
                      "all_tokens_digest": "all-tokens", "computed_prefix_digest": "computed-prefix",
                      "lease_protocol": LEASE_PROTOCOL, "lease_duration_s": 30.0, "weight_manifest_digest": "manifest"}
        receipt = {"status": "target_owned_received_held", "transaction_id": "txn",
                   "native_receive_success": True, "target_identity": identities[0],
                   "descriptor_digest": digest(descriptor), "computed_tokens": 3,
                   "resumed_output_tokens": 0, "target_owned": True, "source_dependent_lease": False}
        events, ready, tasks = [], asyncio.Event(), []

        async def source_rpc(method, action, transaction, payload):
            self.assertEqual(method, "nixl_handoff_control")
            if action == "capabilities":
                return {"transaction_id": "txn", "abi": ABI, "lease_protocol": LEASE_PROTOCOL}
            events.append(action)
            if action == "freeze_export":
                descriptor["lease_duration_s"] = payload.get("lease_duration_s", 30.0)
                receipt["descriptor_digest"] = digest(descriptor)
                return {"status": "source_held_exported", "transaction_id": transaction, "descriptor": descriptor}
            if action == "authorize_source_release":
                self.assertEqual(len(payload["target_weight_identities"]), 2)
                return {"status": "source_release_authorized", "transaction_id": transaction,
                        "receipt_digest": digest(receipt)}
            if action == "resume_source_after_received_abort":
                self.assertTrue(payload["abort_receipt"]["target_request_freed"])
                return {"status": "source_resumed_after_certain_abort", "transaction_id": transaction}
            raise AssertionError(action)

        async def target_rpc(method, *args, engine):
            rank = int(engine)
            if method == "collective_rpc":
                return [reports[rank]]
            action = args[0]
            if action == "capabilities":
                return {"transaction_id": "txn", "abi": ABI, "lease_protocol": LEASE_PROTOCOL,
                        "identity": copy.deepcopy(identities[rank])}
            if action == "target_receipt":
                return copy.deepcopy(receipt)
            if action == "commit_target":
                events.append("commit_target")
                if failure == "commit_timeout":
                    raise TimeoutError("sent_but_reply_unknown")
                ready.set()
                return {"status": "target_committed", "transaction_id": "txn"}
            if action == "abort_target":
                self.assertEqual(args[2]["receipt_digest"], digest(receipt))
                events.append("abort_target")
                return {"status": "target_aborted_after_native_receive", "transaction_id": "txn",
                        "descriptor_digest": digest(descriptor), "native_receive_success": True,
                        "target_request_freed": True, "target_committed": False}
            raise AssertionError(action)

        source = NS(call_utility_async=source_rpc)
        target = NS(engine_ranks_managed=[0, 1], core_engines=["0", "1"], client_count=1,
                    _call_utility_async=target_rpc)
        adapter = ResidentHandoffAdapter(source, target, manifest)

        def admit(export, rank):
            events.append("admit_target")
            task = asyncio.create_task(ready.wait())
            tasks.append(task)
            return task

        async def publish(transaction, owner):
            events.append("publish_target")
            if failure == "router_timeout":
                raise TimeoutError("router_outcome_unknown")
            return {"status": "target_active", "transaction_id": transaction, "target_owner": owner}

        async def release(transaction):
            events.append("release_source")
            return {"status": "source_released", "transaction_id": transaction}

        async def cleanup():
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        self.addAsyncCleanup(cleanup)
        return adapter, source, events, {"notice_deadline": time.monotonic() + 10,
                                        "admit_target": admit, "publish_target": publish, "release_source": release}

    async def test_verified_weights_then_KV_commit_then_router_then_source_release(self):
        adapter, source, events, kwargs = await self.build()
        result = await adapter.execute(**kwargs)
        self.assertEqual(result["status"], "released")
        self.assertEqual(events, ["freeze_export", "admit_target", "authorize_source_release",
                                  "commit_target", "publish_target", "release_source"])
        self.assertEqual(adapter.transaction.events, ["prepare", "weights_verified", "kv_verified", "commit", "release"])

    async def test_ambiguous_target_commit_does_not_release_or_reopen_source(self):
        adapter, source, events, kwargs = await self.build("commit_timeout")
        with self.assertRaises(TimeoutError):
            await adapter.execute(**kwargs)
        self.assertEqual(adapter.status, "commit_in_doubt")
        self.assertNotIn("release_source", events)
        self.assertNotIn("publish_target", events)
        self.assertFalse(admission_fence(source).gate.is_set())

    async def test_router_switch_timeout_preserves_source_after_target_commit(self):
        adapter, source, events, kwargs = await self.build("router_timeout")
        with self.assertRaises(TimeoutError):
            await adapter.execute(**kwargs)
        self.assertEqual(adapter.status, "commit_in_doubt")
        self.assertIn("commit_target", events)
        self.assertNotIn("release_source", events)
        self.assertFalse(admission_fence(source).gate.is_set())

    async def test_verified_receive_failure_aborts_target_before_reopening_source(self):
        adapter, source, events, kwargs = await self.build()
        async def audit(_adapter):
            raise RuntimeError("injected_after_verified_receive")
        with self.assertRaisesRegex(RuntimeError, "injected_after_verified_receive"):
            await adapter.execute(**kwargs, audit_KV_content=audit)
        self.assertEqual(adapter.transaction.status, "aborted")
        self.assertEqual(events, ["freeze_export", "admit_target", "abort_target",
                                  "resume_source_after_received_abort"])
        self.assertTrue(admission_fence(source).gate.is_set())
        self.assertEqual(admission_fence(source).phase, "open")
        self.assertTrue(adapter.target_task.cancelled())
        self.assertFalse(adapter.commit_sent)


if __name__ == "__main__":
    unittest.main()
