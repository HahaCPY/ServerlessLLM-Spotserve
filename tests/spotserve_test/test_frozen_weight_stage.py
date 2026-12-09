"""Frozen-source ownership/ordering tests; not native GPU resize evidence."""

import asyncio
import copy
from dataclasses import asdict
from datetime import timedelta
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.context_fence_adapter import SourceContextFence
from sllm.spot.frozen_weight_stage_adapter import FrozenSourceWeightStaging
from sllm.vllm_context_fence import (
    core_fence_control, core_fence_state, core_frozen, guard_core_utility,
    prepare_core_resume,
)
from sllm.vllm_frozen_weight_stage import (
    discard_frozen_worker_weights, frozen_context_weight_stage,
    pin_frozen_worker_weights,
)
from sllm.vllm_retained_ep_core import begin_core_weight_stage
from test_context_fence import make_core

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    torch = dist = mp = None


class FrozenCoreTests(unittest.TestCase):
    def frozen(self, fault=None):
        core = make_core()
        calls = []

        def rpc(method, *, args):
            calls.append((method, args))
            if fault == method:
                raise TimeoutError("injected_uncertain_worker_rpc")
            if method == "pin_frozen_context_weights":
                return [{"owner": "owner-0", "pinned": True, "snapshot_id": args[2],
                         "data_parallel_rank": 0, "data_parallel_size": 4,
                         "content_digests_available": True}]
            if method == "prepare_retained_ep_weights":
                return [{"owner": "owner-0", "status": "prepared", "transaction_id": "tx",
                         "active_model_rebound": False}]
            if method == "stage_retained_ep_weights":
                return [{"owner": "owner-0", "status": "staged", "transaction_id": "tx",
                         "active_model_rebound": False}]
            if method == "discard_frozen_context_weights":
                return [{"owner": "owner-0", "status": "discarded", "transaction_id": "tx",
                         "snapshot_id": args[1], "source_weights_unchanged": True,
                         "active_model_rebound": False}]
            self.fail(method)

        core.model_executor = NS(collective_rpc=rpc)
        core_fence_control(core, ("freeze", "tx"))
        core.engines_running = False
        digest = core_fence_state(core, "tx")["metadata_digest"]
        return core, calls, digest

    def call(self, core, digest, action, payload=None, tx="tx"):
        return frozen_context_weight_stage(core, tx, digest, action, payload or {})

    def pin(self, core, digest):
        return self.call(core, digest, "pin", {"revision": "rev", "snapshot_id": "weights-tx"})

    def prepare(self, core, digest):
        return self.call(core, digest, "prepare", {
            "plan": {"transaction_id": "tx"},
            "rank_owners": [f"owner-{rank}" for rank in range(4)],
            "snapshot_id": "weights-tx", "reserve_bytes": 128,
        })

    def test_live_requests_can_stage_only_under_matching_verified_fence(self):
        core, calls, digest = self.frozen()
        request = core.scheduler.requests["request"]
        self.pin(core, digest)
        with self.assertRaisesRegex(ModelContextError, "resume_not_safe"):
            prepare_core_resume(core, "tx")
        self.prepare(core, digest)
        self.call(core, digest, "stage")
        result = self.call(core, digest, "discard")
        self.assertEqual(result["status"], "aborted")
        self.assertTrue(result["owned_pin_released"])
        self.assertTrue(core_frozen(core))
        self.assertIs(core.scheduler.requests["request"], request)
        self.assertEqual(core.delivered, [])
        self.assertEqual(core_fence_state(core, "tx")["metadata_digest"], digest)
        prepare_core_resume(core, "tx")
        core_fence_control(core, ("resume", "tx"))
        self.assertFalse(core_frozen(core))
        self.assertEqual([name for name, _ in calls], [
            "pin_frozen_context_weights", "prepare_retained_ep_weights",
            "stage_retained_ep_weights", "discard_frozen_context_weights",
        ])

    def test_legacy_barrier_and_generic_mutations_remain_blocked(self):
        core, calls, _ = self.frozen()
        core.scheduler.has_requests = lambda: True
        with self.assertRaisesRegex(ModelContextError, "requires_idle"):
            begin_core_weight_stage(core, "tx")
        for method in ("collective_rpc", "begin_retained_ep_weight_stage",
                       "reinitialize_distributed", "restore_inference_state"):
            with self.assertRaisesRegex(ModelContextError, "mutating_utility_blocked"):
                guard_core_utility(core, method)
        guard_core_utility(core, "frozen_context_weight_stage")
        self.assertEqual(calls, [])

    def test_wrong_transaction_digest_or_unfinished_idle_reduction_does_no_worker_rpc(self):
        for change in ("transaction", "digest", "running", "prefix", "resume_prepared"):
            core, calls, digest = self.frozen()
            tx = "other" if change == "transaction" else "tx"
            if change == "digest":
                digest = "bad"
            elif change == "running":
                core.engines_running = True
            elif change == "prefix":
                core.scheduler.requests["request"].all_token_ids[-1] = 999
            elif change == "resume_prepared":
                prepare_core_resume(core, "tx")
            with self.assertRaises(ModelContextError):
                self.call(core, digest, "pin", {"revision": "r", "snapshot_id": "s"}, tx)
            self.assertEqual(calls, [])

    def test_ordering_and_replay_do_not_enter_duplicate_collectives(self):
        core, calls, digest = self.frozen()
        with self.assertRaises(ModelContextError):
            self.call(core, digest, "stage")
        self.pin(core, digest)
        with self.assertRaises(ModelContextError):
            self.pin(core, digest)
        with self.assertRaises(ModelContextError):
            self.call(core, digest, "stage")
        self.prepare(core, digest)
        self.call(core, digest, "stage")
        with self.assertRaises(ModelContextError):
            self.call(core, digest, "stage")
        self.call(core, digest, "discard")
        self.call(core, digest, "discard")
        self.assertEqual(len(calls), 4)

    def test_uncertain_worker_rpc_keeps_source_and_pins_closed(self):
        for failing in ("pin_frozen_context_weights", "prepare_retained_ep_weights",
                        "stage_retained_ep_weights", "discard_frozen_context_weights"):
            core, calls, digest = self.frozen(fault=failing)
            with self.assertRaises(TimeoutError):
                self.pin(core, digest)
                self.prepare(core, digest)
                self.call(core, digest, "stage")
                self.call(core, digest, "discard")
            before = list(calls)
            with self.assertRaises(ModelContextError):
                self.call(core, digest, "discard")
            with self.assertRaises(ModelContextError):
                prepare_core_resume(core, "tx")
            self.assertTrue(core_frozen(core))
            self.assertEqual(core._spotserve_weight_stage_txn, "tx")
            self.assertEqual(calls, before)

    def test_foreign_plan_snapshot_or_owner_is_rejected_before_worker_prepare(self):
        for field, value in (("plan", {"transaction_id": "other"}),
                             ("snapshot_id", "foreign"),
                             ("rank_owners", ["foreign", "owner-1", "owner-2", "owner-3"]),
                             ("reserve_bytes", True)):
            core, calls, digest = self.frozen()
            self.pin(core, digest)
            payload = {"plan": {"transaction_id": "tx"}, "snapshot_id": "weights-tx",
                       "rank_owners": [f"owner-{rank}" for rank in range(4)], "reserve_bytes": 0}
            payload[field] = value
            with self.assertRaises(ModelContextError):
                self.call(core, digest, "prepare", payload)
            self.assertEqual(len(calls), 1)


@unittest.skipUnless(torch is not None, "CPU torch required")
class FrozenWorkerTests(unittest.TestCase):
    def worker(self):
        from sllm.vllm_model_context import WorkerModelContext
        model = torch.nn.Linear(4, 4)
        worker = NS(_spotserve_model_context=WorkerModelContext("CPU-test"), get_model=lambda: model)
        return worker, model

    def cpu_inventory(self, worker, revision, digests, pin, snapshot):
        row = worker._spotserve_model_context.inventory(
            worker.get_model(), revision, include_digests=digests, pin=pin, snapshot_id=snapshot)
        row.update(data_parallel_rank=0, data_parallel_size=4)
        return row

    def pin(self, worker):
        with patch("sllm.vllm_frozen_weight_stage.worker_inventory", self.cpu_inventory):
            return pin_frozen_worker_weights(worker, "tx", "rev", "snapshot")

    def test_only_owned_pin_is_discarded_and_original_allocations_stay(self):
        worker, model = self.worker()
        foreign = worker._spotserve_model_context.inventory(
            model, "rev", include_digests=True, pin=True, snapshot_id="foreign")
        before = [(parameter.data_ptr(), parameter.clone()) for parameter in model.parameters()]
        self.pin(worker)
        result = discard_frozen_worker_weights(worker, "tx", "snapshot")
        self.assertTrue(result["source_weights_unchanged"])
        self.assertEqual(set(worker._spotserve_model_context.pins), {foreign["snapshot_id"]})
        self.assertEqual(result, discard_frozen_worker_weights(worker, "tx", "snapshot"))
        for parameter, (pointer, value) in zip(model.parameters(), before):
            self.assertEqual(parameter.data_ptr(), pointer)
            self.assertTrue(torch.equal(parameter, value))

    def test_pin_collision_never_claims_or_releases_someone_elses_snapshot(self):
        worker, model = self.worker()
        worker._spotserve_model_context.inventory(
            model, "rev", include_digests=True, pin=True, snapshot_id="snapshot")
        with self.assertRaisesRegex(ModelContextError, "collision_not_owned"):
            self.pin(worker)
        with self.assertRaisesRegex(ModelContextError, "cleanup_not_owned"):
            discard_frozen_worker_weights(worker, "tx", "snapshot")
        self.assertIn("snapshot", worker._spotserve_model_context.pins)

    def test_changed_source_content_or_allocation_keeps_pin(self):
        for change in ("content", "allocation"):
            worker, model = self.worker()
            self.pin(worker)
            with torch.no_grad():
                if change == "content":
                    model.weight.add_(1)
                else:
                    model.weight.data = model.weight.detach().clone()
            with self.assertRaisesRegex(ModelContextError, "source_changed_keep_pin"):
                discard_frozen_worker_weights(worker, "tx", "snapshot")
            self.assertIn("snapshot", worker._spotserve_model_context.pins)

    def test_unknown_or_bound_transport_prevents_pin_release(self):
        worker, _ = self.worker()
        self.pin(worker)
        stage = NS(plan=NS(transaction_id="tx"), abort=lambda: (_ for _ in ()).throw(
            ModelContextError("broken_transport_requires_worker_reconciliation")))
        worker._spotserve_retained_ep_stage = stage
        with self.assertRaisesRegex(ModelContextError, "broken_transport"):
            discard_frozen_worker_weights(worker, "tx", "snapshot")
        self.assertIn("snapshot", worker._spotserve_model_context.pins)


@unittest.skipUnless(torch is not None, "CPU torch required for real inventory fixture")
class FrozenAdapterTests(unittest.IsolatedAsyncioTestCase):
    def adapter(self, failure=None):
        from test_retained_ep_staging import fixtures
        from sllm.spot.model_context import WeightReceipt, model_context_plan_from_wire
        _, pairs, _, _, _ = fixtures()
        calls, prepared, discarded = [], {}, set()
        tx = "frozen-adapter-test"

        async def call(method, *args, engine):
            if method == "get_context_fence_state":
                return {"status": "frozen", "transaction_id": tx, "dp_rank": engine,
                        "metadata_digest": f"source-digest-{engine}"}
            self.assertEqual(method, "frozen_context_weight_stage")
            txn, digest, action, payload = args
            self.assertEqual((txn, digest), (tx, f"source-digest-{engine}"))
            calls.append((action, engine))
            if action == "pin":
                row = copy.deepcopy(pairs[engine][1])
                row["snapshot_id"] = payload["snapshot_id"]
                return {"status": "pinned", "transaction_id": tx, "workers": [row]}
            owner = pairs[engine][1]["owner"]
            if action == "prepare":
                if failure == "prepare" and engine == 1:
                    raise RuntimeError("injected_prepare_failure")
                prepared[engine] = model_context_plan_from_wire(payload["plan"])
                return [{"status": "prepared", "transaction_id": tx, "owner": owner}]
            if action == "stage":
                self.assertEqual(set(prepared), set(range(4)))
                plan = prepared[engine]
                if failure == "transport" and engine == 1:
                    return [{"status": "transport_failed", "transaction_id": tx, "owner": owner}]
                moves = [move for move in plan.moves if move.target.owner == owner]
                receipts = [asdict(WeightReceipt(
                    tx, move.target, move.mode, move.source.owner, move.source.allocation,
                    move.source.allocation if move.mode == "retain" else "staged-" + move.target.shard.name,
                    move.target.digest, 0, True)) for move in moves]
                return [{"status": "staged", "transaction_id": tx, "owner": owner,
                         "local_receipts": receipts,
                         "sent_bytes": sum(move.target.shard.nbytes for move in plan.moves
                                           if move.mode == "peer" and move.source.owner == owner),
                         "received_bytes": sum(move.target.shard.nbytes for move in moves
                                               if move.mode == "peer"),
                         "local_repack_bytes": sum(move.target.shard.nbytes for move in moves
                                                   if move.mode == "local_repack")}]
            if action == "discard":
                if failure == "discard" and engine == 1:
                    raise RuntimeError("injected_discard_failure")
                discarded.add(engine)
                return {"status": "aborted", "transaction_id": tx,
                        "source_still_frozen": True, "owned_pin_released": True}
            self.fail(action)

        client = NS(core_engines=list(range(4)), engine_ranks_managed=list(range(4)),
                    client_count=1, _call_utility_async=call)
        fence = SourceContextFence(client, tx)
        fence.status = "frozen"
        fence.fence.transaction = tx
        fence.fence.gate.clear()
        adapter = FrozenSourceWeightStaging(fence, revision="CPU-fixture-revision",
                                           reserve_bytes=128, timeout_s=1)
        return adapter, calls, discarded

    async def test_real_inventory_plan_receipts_use_only_bound_entrypoint_and_keep_source_closed(self):
        adapter, calls, discarded = self.adapter()
        result = await adapter.run()
        self.assertTrue(result["source_still_frozen"])
        self.assertTrue(result["source_metadata_unchanged"])
        self.assertFalse(result["resize_committed"])
        self.assertFalse(result["target_owned_kv_ack"])
        self.assertFalse(result["formal_ready"])
        self.assertEqual(discarded, set(range(4)))
        self.assertFalse(adapter.fence.fence.gate.is_set())
        self.assertEqual([action for action, _ in calls],
                         ["pin"] * 4 + ["prepare"] * 4 + ["stage"] * 4 + ["discard"] * 4)
        with self.assertRaisesRegex(ModelContextError, "single_use"):
            await adapter.run()

    async def test_uncertain_transport_does_not_discard_or_resume_source(self):
        adapter, calls, discarded = self.adapter("transport")
        with self.assertRaisesRegex(ModelContextError, "weight_stage_rejected"):
            await adapter.run()
        self.assertEqual(discarded, set())
        self.assertFalse(any(action == "discard" for action, _ in calls))
        self.assertFalse(adapter.fence.fence.gate.is_set())
        self.assertEqual(adapter.status, "reconciliation_required")

    async def test_failed_discard_is_not_a_success_or_automatic_resume(self):
        adapter, _, discarded = self.adapter("discard")
        with self.assertRaisesRegex(ModelContextError, "cleanup_failed"):
            await adapter.run()
        self.assertNotIn(1, discarded)
        self.assertFalse(adapter.fence.fence.gate.is_set())

    async def test_unverified_or_open_fence_cannot_start_any_worker_operation(self):
        adapter, calls, _ = self.adapter()
        adapter.fence.fence.gate.set()
        with self.assertRaisesRegex(ModelContextError, "verified_closed_source"):
            await adapter.run()
        self.assertEqual(calls, [])


def frozen_distributed_worker(rank, rendezvous, queue):
    """Actual CPU tensors/transport; the token scheduler is a test double."""
    from test_retained_ep_staging import tiny_model
    from sllm.spot.model_context import model_context_plan_from_wire, model_context_plan_to_wire
    from sllm.vllm_model_context import WorkerModelContext, tensor_digest
    from sllm.vllm_retained_ep import (
        RetainedEPWeightStager, build_ep4_to_ep3_weight_plan, stage_worker_weights,
    )

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=20))
    try:
        model = tiny_model(rank)
        worker = NS(_spotserve_model_context=WorkerModelContext(f"CPU-frozen-{rank}"),
                    get_model=lambda: model)
        original = {name: (parameter.data_ptr(), tensor_digest(parameter))
                    for name, parameter in model.named_parameters()}

        def inventory(w, revision, digests, pin, snapshot):
            row = w._spotserve_model_context.inventory(
                model, revision, include_digests=digests, pin=pin, snapshot_id=snapshot)
            row.update(data_parallel_rank=rank, data_parallel_size=4)
            return row

        def rpc(method, *, args):
            if method == "pin_frozen_context_weights":
                with patch("sllm.vllm_frozen_weight_stage.worker_inventory", inventory):
                    return [pin_frozen_worker_weights(worker, *args)]
            if method == "prepare_retained_ep_weights":
                payload, owners, snapshot, reserve = args
                # Only the CUDA-specific worker preparer is replaced; the
                # staging implementation, inventories, hashes and Gloo are real.
                stager = RetainedEPWeightStager(
                    model=model, owner=worker._spotserve_model_context,
                    snapshot_id=snapshot, plan=model_context_plan_from_wire(payload),
                    rank_owners=owners, group=dist.group.WORLD, stage_budget_bytes=1_000_000)
                worker._spotserve_retained_ep_stage = stager
                return [{"status": "prepared", "transaction_id": payload["transaction_id"],
                         "owner": worker._spotserve_model_context.owner_id,
                         "active_model_rebound": False}]
            if method == "stage_retained_ep_weights":
                return [stage_worker_weights(worker, *args)]
            if method == "discard_frozen_context_weights":
                return [discard_frozen_worker_weights(worker, *args)]
            raise AssertionError(method)

        core = make_core(rank)
        core.model_executor = NS(collective_rpc=rpc)
        request = core.scheduler.requests["request"]
        core_fence_control(core, ("freeze", "frozen-real"))
        core.engines_running = False
        digest = core_fence_state(core, "frozen-real")["metadata_digest"]

        def operation(action, payload=None):
            return frozen_context_weight_stage(core, "frozen-real", digest, action, payload or {})

        row = operation("pin", {"revision": "CPU-frozen-revision", "snapshot_id": "frozen-real"})
        workers = [None] * 4
        dist.all_gather_object(workers, row["workers"][0])
        plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
            {"workers": workers, "worker_count": 4}, "frozen-real")
        operation("prepare", {"plan": model_context_plan_to_wire(plan), "rank_owners": owners,
                              "snapshot_id": snapshot, "reserve_bytes": 0})
        dist.barrier()
        staged = operation("stage")[0]
        assert core_fence_state(core, "frozen-real")["metadata_digest"] == digest
        assert core.scheduler.requests["request"] is request
        assert core_frozen(core) and not core.delivered
        try:
            prepare_core_resume(core, "frozen-real")
        except ModelContextError:
            pass
        else:
            raise AssertionError("cannot resume before owned scratch/pin discard")
        operation("discard")
        assert not worker._spotserve_model_context.pins
        assert not hasattr(worker, "_spotserve_retained_ep_stage")
        for name, parameter in model.named_parameters():
            assert (parameter.data_ptr(), tensor_digest(parameter)) == original[name]
        prepare_core_resume(core, "frozen-real")
        core_fence_control(core, ("resume", "frozen-real"))
        assert not core_frozen(core)
        assert core.scheduler.requests["request"] is request
        queue.put({"rank": rank, "sent_bytes": staged["sent_bytes"],
                   "received_bytes": staged["received_bytes"],
                   "expected_peer_bytes": plan.peer_bytes, "source_unchanged": True,
                   "owned_pins_released": True, "source_resumed": True})
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(torch is not None, "CPU torch/Gloo required")
class FrozenDistributedTests(unittest.TestCase):
    def test_four_process_frozen_source_real_transfer_discard_and_resume(self):
        with tempfile.TemporaryDirectory(prefix="frozen-stage-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(frozen_distributed_worker,
                     args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            rows = [queue.get() for _ in range(4)]
        self.assertEqual({row["rank"] for row in rows}, set(range(4)))
        self.assertEqual(sum(row["sent_bytes"] for row in rows), rows[0]["expected_peer_bytes"])
        self.assertEqual(sum(row["received_bytes"] for row in rows), rows[0]["expected_peer_bytes"])
        self.assertTrue(all(row["source_unchanged"] and row["owned_pins_released"]
                            and row["source_resumed"] for row in rows))


if __name__ == "__main__":
    unittest.main()
