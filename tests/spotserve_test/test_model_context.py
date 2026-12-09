"""CPU contracts only; fake transport receipts are never GPU evidence."""

import asyncio
import time
import unittest
from dataclasses import replace

from sllm.spot.model_context import (
    KVReceipt, KVRequirement, ModelContextError, ModelContextPlan,
    ModelContextTransaction, Movement, RequiredShard, ResidentShard, Shard,
    WeightReceipt, formal_model_context_readiness, plan_model_context,
    map_context_devices,
)
from sllm.spot.reparallelization import ParallelPlan
from sllm.spot.reparallelization_executor import ReparallelizationExecutor


def shard(name="layers.0.expert.0.w13"):
    return Shard("revision-abc", name, (2, 2), "bf16", "contiguous", 8)


def resident(name="layers.0.expert.0.w13", owner="worker-a"):
    return ResidentShard(shard(name), owner, "GPU-" + owner, name + "-allocation", "hash-" + name)


def required(row, owner=None):
    owner = owner or row.owner
    return RequiredShard(row.shard, owner, "GPU-" + owner, row.digest)


def receipt(plan, move):
    source = move.source
    return WeightReceipt(
        plan.transaction_id, move.target, move.mode,
        source.owner if source else None, source.allocation if source else None,
        source.allocation if move.mode == "retain" else "new-" + move.target.shard.name,
        move.target.digest,
        move.target.shard.nbytes if move.mode == "checkpoint" else 0, True,
    )


class ModelContextPlanningTests(unittest.TestCase):
    def test_survivors_retain_and_missing_target_uses_live_peer(self):
        a, b = resident(), resident("layers.0.expert.1.w2", "worker-b")
        plan = plan_model_context("tx", [a, b], [required(a), required(b, "worker-a")],
                                  [a.owner, b.owner])
        self.assertEqual([m.mode for m in plan.moves], ["retain", "peer"])
        self.assertEqual((plan.retained_bytes, plan.peer_bytes, plan.checkpoint_bytes), (8, 8, 0))
        self.assertEqual(plan.releases, (b,))

    def test_ep4_to_ep3_accounts_for_non_routed_weights(self):
        # Small CPU fixture: 12 routed shards plus four replicated dense kinds.
        rows = [resident(f"expert.{i}", f"worker-{i // 3}") for i in range(12)]
        dense_names = ("attention.qkv", "shared_expert.w13", "embedding", "lm_head")
        rows += [resident(name, f"worker-{rank}") for rank in range(4) for name in dense_names]
        targets = [required(rows[i], f"worker-{i // 4}") for i in range(12)]
        targets += [required(row) for row in rows[12:] if row.owner != "worker-3"]
        plan = plan_model_context("tx-ep4-ep3", rows, targets,
                                  [f"worker-{rank}" for rank in range(4)])
        self.assertEqual(len(plan.moves), 24)
        self.assertEqual(plan.checkpoint_bytes, 0)
        self.assertTrue(all(m.mode == "retain" for m in plan.moves[12:]))
        self.assertTrue(all(r.owner == "worker-3" or r.shard.name.startswith("expert.")
                            for r in plan.releases))

    def test_existing_local_replica_beats_a_peer(self):
        a, b = resident(), resident(owner="worker-b")
        plan = plan_model_context("tx", [a, b], [required(b)], [a.owner, b.owner])
        self.assertEqual(plan.moves[0].source, b)
        self.assertEqual(plan.moves[0].mode, "retain")

    def test_lost_copy_requires_explicit_fallback(self):
        a = resident()
        with self.assertRaisesRegex(ModelContextError, "no_live_copy"):
            plan_model_context("tx", [a], [required(a, "worker-b")], [])
        plan = plan_model_context("tx", [a], [required(a, "worker-b")], [],
                                  allow_checkpoint_fallback=True)
        self.assertEqual(plan.moves[0].mode, "checkpoint")
        self.assertEqual(plan.checkpoint_bytes, 8)

    def test_never_checkpoint_load_when_a_live_peer_exists(self):
        a = resident()
        plan = plan_model_context("tx", [a], [required(a, "worker-b")], [a.owner],
                                  allow_checkpoint_fallback=True)
        self.assertEqual(plan.moves[0].mode, "peer")

    def test_revision_or_layout_mismatch_is_not_reuse(self):
        a = resident()
        for changed in (replace(a.shard, revision="other"), replace(a.shard, layout="other")):
            with self.subTest(changed=changed), self.assertRaisesRegex(ModelContextError, "no_live_copy"):
                plan_model_context("tx", [a], [replace(required(a), shard=changed)], [a.owner])

    def test_digest_conflict_is_not_hidden_by_checkpoint_fallback(self):
        a = resident()
        with self.assertRaisesRegex(ModelContextError, "digest_conflict"):
            plan_model_context("tx", [a], [replace(required(a), digest="other")], [a.owner],
                               allow_checkpoint_fallback=True)

    def test_duplicate_or_empty_targets_are_rejected(self):
        a = resident()
        for targets in ([], [required(a), required(a)]):
            with self.subTest(targets=targets), self.assertRaises(ModelContextError):
                plan_model_context("tx", [a], targets, [a.owner])

    def test_same_owner_cannot_silently_move_to_another_gpu(self):
        a = resident()
        with self.assertRaisesRegex(ModelContextError, "device_identity_changed"):
            plan_model_context("tx", [a], [replace(required(a), device="GPU-other")], [a.owner])

    def test_alias_of_retained_allocation_cannot_be_released(self):
        a = resident()
        alias = replace(a, shard=shard("tied_alias"), digest="hash-tied_alias")
        plan = plan_model_context("tx", [a, alias], [required(a)], [a.owner])
        self.assertEqual(plan.releases, ())

    def test_unrelated_revision_is_not_released(self):
        a = resident()
        other = replace(a, shard=replace(a.shard, revision="another-model"))
        plan = plan_model_context("tx", [a, other], [required(a)], [a.owner])
        self.assertEqual(plan.releases, ())

    def test_invalid_plan_cannot_release_a_retained_allocation(self):
        a = resident()
        with self.assertRaisesRegex(ValueError, "cannot_be_released"):
            ModelContextPlan("tx", (Movement(required(a), "retain", a),), (a,))

    def test_formal_readiness_does_not_claim_runtime_implementation(self):
        readiness = formal_model_context_readiness()
        self.assertTrue(readiness["control_plane_contract_available"])
        self.assertFalse(readiness["formal_ready"])
        self.assertFalse(readiness["worker_weight_transport_connected"])

    def test_local_repack_is_not_peer_traffic_or_unchanged_allocation(self):
        a = resident()
        plan = plan_model_context("tx", [a], [required(a)], [a.owner],
                                  repack_shards=[(a.owner, a.shard)])
        self.assertEqual(plan.moves[0].mode, "local_repack")
        self.assertEqual(plan.peer_bytes, 0)
        self.assertEqual(plan.retained_bytes, 0)
        self.assertEqual(plan.local_repack_bytes, a.shard.nbytes)
        self.assertEqual(plan.checkpoint_bytes, 0)
        self.assertEqual(plan.releases, (a,))


class ContextDeviceMappingTests(unittest.TestCase):
    def setUp(self):
        self.a = resident("weight-a", "worker-a")
        self.b = resident("weight-b", "worker-a")
        self.c = resident("weight-a", "worker-b")
        self.rows = [self.a, self.b, self.c]
        self.devices = {r.owner:r.device for r in self.rows}
        self.positions = {"position-0":((self.a.shard, self.a.digest),),
                          "position-1":((self.b.shard, self.b.digest),)}

    def test_global_overlap_not_greedy_node_order(self):
        requirements, audit = map_context_devices(self.positions, self.rows,
                                                  self.devices, {k:100 for k in self.devices})
        self.assertEqual(audit["assignment"], {"position-0":"worker-b", "position-1":"worker-a"})
        self.assertEqual(audit["reused_model_bytes"], 16)
        self.assertFalse(audit["kv_overlap_observed"])
        plan = plan_model_context("tx", self.rows, requirements, self.devices)
        self.assertEqual([m.mode for m in plan.moves], ["retain", "retain"])

    def test_actual_kv_overlap_can_change_mapping(self):
        _, audit = map_context_devices(self.positions, self.rows, self.devices,
                                        {k:100 for k in self.devices},
                                        kv_overlap_bytes={("worker-a", "position-0"):100})
        self.assertEqual(audit["assignment"]["position-0"], "worker-a")
        self.assertEqual(audit["reused_kv_bytes"], 100)

    def test_staging_capacity_can_reject_an_assignment(self):
        needs = {"p":((self.a.shard, self.a.digest), (self.b.shard, self.b.digest))}
        _, audit = map_context_devices(needs, self.rows, self.devices,
                                        {"worker-a":0, "worker-b":0})
        self.assertEqual(audit["assignment"], {"p":"worker-a"})

    def test_unknown_memory_budget_is_not_assumed_free(self):
        with self.assertRaisesRegex(ModelContextError, "observed_staging_budget"):
            map_context_devices(self.positions, self.rows, self.devices, {})

    def test_local_repack_requires_full_new_storage_not_only_missing_rows(self):
        needs = {"p": ((self.a.shard, self.a.digest), (self.b.shard, self.b.digest))}
        with self.assertRaisesRegex(ModelContextError, "no_memory_feasible"):
            map_context_devices(needs, self.rows, {"worker-a": self.a.device},
                                {"worker-a": 8}, repack_shards=[self.a.shard, self.b.shard])
        _, audit = map_context_devices(
            needs, self.rows, {"worker-a": self.a.device}, {"worker-a": 16},
            repack_shards=[self.a.shard, self.b.shard])
        self.assertEqual(audit["stage_bytes_by_owner"], {"worker-a": 16})
        self.assertEqual(audit["locally_repacked_model_bytes"], 16)
        self.assertEqual(audit["retained_allocation_bytes"], 0)

    def test_staging_overhead_is_reserved_in_addition_to_repacked_weights(self):
        needs = {"p": ((self.a.shard, self.a.digest),)}
        with self.assertRaisesRegex(ModelContextError, "no_memory_feasible"):
            map_context_devices(needs, self.rows, {"worker-a": self.a.device},
                                {"worker-a": 8}, repack_shards=[self.a.shard],
                                stage_overhead_bytes={"p": 4})
        _, audit = map_context_devices(
            needs, self.rows, {"worker-a": self.a.device}, {"worker-a": 12},
            repack_shards=[self.a.shard], stage_overhead_bytes={"p": 4})
        self.assertEqual(audit["stage_bytes_by_owner"], {"worker-a": 12})

    def test_unknown_repack_shard_or_invalid_overhead_is_rejected(self):
        for options in ({"repack_shards": [shard("not-needed")]},
                        {"stage_overhead_bytes": {"position-0": -1}},
                        {"stage_overhead_bytes": {"not-a-position": 0}}):
            with self.subTest(options=options), self.assertRaises(ModelContextError):
                map_context_devices(self.positions, self.rows, self.devices,
                                    {key: 100 for key in self.devices}, **options)

    def test_duplicate_gpu_owners_are_not_independent_devices(self):
        with self.assertRaisesRegex(ModelContextError, "one_physical_gpu"):
            map_context_devices(self.positions, self.rows,
                                {"a":"same-GPU", "b":"same-GPU"}, {"a":100, "b":100})

    def test_infeasible_mapping_does_not_select_overcommitted_gpu(self):
        positions = {"p":((shard("missing"), "hash-missing"),)}
        with self.assertRaisesRegex(ModelContextError, "no_memory_feasible"):
            map_context_devices(positions, self.rows, self.devices,
                                {k:0 for k in self.devices})


class ModelContextTransactionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        a = resident()
        self.plan = plan_model_context("tx", [a], [required(a)], [a.owner])
        self.kv = KVRequirement("request", "old-source", a.owner, 512, "committed-prefix")
        self.calls = []
        self.stage_override = None
        self.kv_override = None
        self.fail = None

    def transaction(self):
        async def prepare(plan):
            self.calls.append("prepare")
            if self.fail == "prepare":
                raise RuntimeError("prepare_failed")

        async def stage(plan, move):
            self.calls.append("stage")
            return self.stage_override or receipt(plan, move)

        async def handoff(plan, requirements):
            self.calls.append("kv")
            if self.kv_override is not None:
                return self.kv_override
            return [KVReceipt(plan.transaction_id, r, "kv-allocation", True, False)
                    for r in requirements]

        async def commit(plan):
            self.calls.append("commit")
            if self.fail == "commit":
                raise RuntimeError("commit_timeout")

        async def release(plan):
            self.calls.append("release")
            if self.fail == "release":
                raise RuntimeError("cleanup_failed")

        async def abort(plan):
            self.calls.append("abort")
            if self.fail == "abort":
                raise RuntimeError("abort_failed")

        return ModelContextTransaction(prepare=prepare, stage=stage, handoff_kv=handoff,
                                       commit=commit, release=release, abort=abort,
                                       clock=lambda: 10)

    async def test_commit_only_after_weights_and_target_owned_kv(self):
        tx = self.transaction()
        result = await tx.run(self.plan, required_kv=[self.kv], deadline=20)
        self.assertEqual(self.calls, ["prepare", "stage", "kv", "commit", "release"])
        self.assertEqual(tx.status, "released")
        self.assertFalse(result["gpu_transfer_verified"])

    async def test_missing_or_source_dependent_kv_cannot_release_source(self):
        for rows in ([], [KVReceipt("tx", self.kv, "kv", True, True)],
                     [KVReceipt("stale-tx", self.kv, "kv", True, False)],
                     [KVReceipt("tx", replace(self.kv, prefix_digest="wrong"), "kv", True, False)]):
            self.calls.clear()
            self.kv_override = rows
            tx = self.transaction()
            with self.subTest(rows=rows), self.assertRaises(ModelContextError):
                await tx.run(self.plan, required_kv=[self.kv], deadline=20)
            self.assertEqual(tx.status, "aborted")
            self.assertNotIn("commit", self.calls)
            self.assertNotIn("release", self.calls)

    async def test_bad_weight_receipts_abort_without_commit(self):
        valid = receipt(self.plan, self.plan.moves[0])
        for changes in ({"transaction_id":"stale"}, {"digest":"wrong"},
                        {"checkpoint_bytes":8}, {"target_allocation":"new"},
                        {"receiver_owned":False}):
            self.calls.clear()
            self.stage_override = replace(valid, **changes)
            tx = self.transaction()
            with self.subTest(changes=changes), self.assertRaises(ModelContextError):
                await tx.run(self.plan, deadline=20)
            self.assertEqual(self.calls, ["prepare", "stage", "abort"])

    async def test_prepare_failure_also_aborts_partial_preparation(self):
        self.fail = "prepare"
        tx = self.transaction()
        with self.assertRaisesRegex(RuntimeError, "prepare_failed"):
            await tx.run(self.plan, deadline=20)
        self.assertEqual(self.calls, ["prepare", "abort"])

    async def test_commit_timeout_is_in_doubt_not_a_safe_rollback(self):
        self.fail = "commit"
        tx = self.transaction()
        with self.assertRaisesRegex(RuntimeError, "commit_timeout"):
            await tx.run(self.plan, deadline=20)
        self.assertEqual(tx.status, "commit_in_doubt")
        self.assertNotIn("abort", self.calls)
        self.assertNotIn("release", self.calls)

    async def test_cleanup_failure_does_not_roll_back_committed_traffic(self):
        self.fail = "release"
        tx = self.transaction()
        with self.assertRaisesRegex(RuntimeError, "cleanup_failed"):
            await tx.run(self.plan, deadline=20)
        self.assertEqual(tx.status, "committed_cleanup_pending")
        self.assertNotIn("abort", self.calls)

    async def test_expired_or_nonfinite_deadline_mutates_nothing(self):
        for deadline in (9, float("nan"), float("inf")):
            tx = self.transaction()
            with self.subTest(deadline=deadline), self.assertRaises((ModelContextError, ValueError)):
                await tx.run(self.plan, deadline=deadline)
            self.assertEqual(self.calls, [])

    async def test_transaction_cannot_be_replayed(self):
        tx = self.transaction()
        await tx.run(self.plan, deadline=20)
        before = list(self.calls)
        with self.assertRaisesRegex(ModelContextError, "cannot_be_replayed"):
            await tx.run(self.plan, deadline=20)
        self.assertEqual(self.calls, before)

    async def test_hung_stage_is_bounded_and_aborts(self):
        tx = self.transaction()

        async def hang(*args):
            await asyncio.Event().wait()

        tx.stage = hang
        tx.clock = time.monotonic
        with self.assertRaises(asyncio.TimeoutError):
            await tx.run(self.plan, deadline=time.monotonic() + 0.02)
        self.assertEqual(tx.status, "aborted")
        self.assertEqual(self.calls, ["prepare", "abort"])

    async def test_abort_failure_is_not_claimed_recovered(self):
        self.fail = "abort"
        self.kv_override = []
        tx = self.transaction()
        with self.assertRaisesRegex(ModelContextError, "abort_failed"):
            await tx.run(self.plan, required_kv=[self.kv], deadline=20)
        self.assertEqual(tx.status, "abort_failed")
        self.assertNotIn("release", self.calls)

    async def test_cancellation_before_commit_aborts_and_preserves_source(self):
        tx = self.transaction()

        async def cancelled(*args):
            raise asyncio.CancelledError()

        tx.stage = cancelled
        with self.assertRaises(asyncio.CancelledError):
            await tx.run(self.plan, deadline=20)
        self.assertEqual(tx.status, "aborted")
        self.assertNotIn("release", self.calls)

    async def test_required_reuse_blocks_legacy_create_before_drain(self):
        executor = ReparallelizationExecutor(
            lambda *args: self.calls.append("create"), lambda *args: True,
            lambda *args: self.calls.append("switch"),
            lambda *args: self.calls.append("drain"),
            lambda *args: self.calls.append("stop"), current="old",
            migrate_before_create=True, require_model_context_reuse=True,
        )
        with self.assertRaisesRegex(ModelContextError, "transport_not_connected"):
            await executor.apply(ParallelPlan("test", "vllm", 1))
        self.assertEqual(self.calls, [])
        self.assertEqual(executor.current, "old")


if __name__ == "__main__":
    unittest.main()
