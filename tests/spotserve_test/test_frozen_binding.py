"""Frozen binding transaction tests; CPU fixtures are not native GPU evidence."""

import asyncio
from datetime import timedelta
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import core_frozen, prepare_core_resume
from sllm.vllm_frozen_binding import probe_frozen_worker_binding
from sllm.vllm_retained_install import RetainedExpertBinding, VllmEPGroupCandidate
import test_frozen_weight_stage as frozen_tests
from test_retained_ep_staging import torch, dist, mp, inventory


def proof(rank=0, tx="tx", snapshot="weights-tx", owner=None):
    return {"status": "binding_probe_rolled_back", "transaction_id": tx,
            "snapshot_id": snapshot, "owner": owner or f"owner-{rank}", "rank": rank,
            "weight_bindings_exercised": rank < 3,
            **dict.fromkeys(("source_weights_unchanged", "source_metadata_restored",
                            "source_worker_groups_unchanged", "all_ranks_rollback_verified",
                            "owned_pin_retained"), True),
            **dict.fromkeys(("active_model_rebound", "candidate_worker_groups_activated",
                            "resize_committed", "kv_recovery_verified", "formal_ready"), False)}


class FrozenBindingCoreTests(unittest.TestCase):
    def fixture(self, reply=None, failure=False):
        helper = frozen_tests.FrozenCoreTests()
        core, calls, digest = helper.frozen()
        original = core.model_executor.collective_rpc

        def rpc(method, *, args):
            if method != "probe_frozen_context_binding":
                return original(method, args=args)
            calls.append((method, args))
            if failure:
                raise TimeoutError("probe_reply_unknown")
            return [proof() if reply is None else reply]

        core.model_executor.collective_rpc = rpc
        return helper, core, calls, digest

    def test_probe_then_discard_still_requires_explicit_resume(self):
        h, core, calls, digest = self.fixture()
        h.pin(core, digest)
        h.prepare(core, digest)
        h.call(core, digest, "stage")
        self.assertEqual(h.call(core, digest, "probe_binding"), [proof()])
        self.assertTrue(core_frozen(core))
        with self.assertRaises(ModelContextError):
            prepare_core_resume(core, "tx")
        with self.assertRaises(ModelContextError):
            h.call(core, digest, "probe_binding")
        h.call(core, digest, "discard")
        self.assertTrue(core_frozen(core))
        prepare_core_resume(core, "tx")
        self.assertEqual(len(calls), 5)

    def test_probe_cannot_skip_stage_or_change_scope(self):
        h, core, calls, digest = self.fixture()
        for action in (lambda: h.call(core, digest, "probe_binding"),
                       lambda: h.call(core, digest, "probe_binding", tx="foreign")):
            with self.assertRaises(ModelContextError):
                action()
        h.pin(core, digest)
        h.prepare(core, digest)
        with self.assertRaises(ModelContextError):
            h.call(core, digest, "probe_binding")
        h.call(core, digest, "stage")
        for candidate_digest, payload in (("foreign", {}), (digest, {"commit": True})):
            with self.assertRaises(ModelContextError):
                h.call(core, candidate_digest, "probe_binding", payload)
        self.assertEqual(len(calls), 3)

    def test_missing_or_forged_proof_keeps_barrier_and_pin(self):
        for key in proof():
            h, core, calls, digest = self.fixture(reply={k: v for k, v in proof().items() if k != key})
            h.pin(core, digest)
            h.prepare(core, digest)
            h.call(core, digest, "stage")
            with self.assertRaises(ModelContextError, msg=key):
                h.call(core, digest, "probe_binding")
            with self.assertRaises(ModelContextError):
                h.call(core, digest, "discard")
            with self.assertRaises(ModelContextError):
                prepare_core_resume(core, "tx")
            self.assertEqual(core._spotserve_frozen_weight_stage["phase"], "reconciliation_required")
            self.assertEqual(len(calls), 4)

    def test_timeout_does_not_allow_cleanup_or_retry(self):
        h, core, calls, digest = self.fixture(failure=True)
        h.pin(core, digest)
        h.prepare(core, digest)
        h.call(core, digest, "stage")
        with self.assertRaises(TimeoutError):
            h.call(core, digest, "probe_binding")
        for action in ("probe_binding", "discard"):
            with self.assertRaises(ModelContextError):
                h.call(core, digest, action)
        self.assertEqual(len(calls), 4)
        self.assertTrue(core_frozen(core))


@unittest.skipIf(torch is None, "CPU torch fixture required")
class FrozenBindingAdapterTests(unittest.IsolatedAsyncioTestCase):
    def fixture(self, failure=None):
        h = frozen_tests.FrozenAdapterTests()
        adapter, calls, discarded = h.adapter()
        adapter.probe_binding = True
        original = adapter.client._call_utility_async

        async def rpc(method, *args, engine):
            if method != "frozen_context_weight_stage" or args[2] != "probe_binding":
                return await original(method, *args, engine=engine)
            self.assertEqual([a for a, _ in calls][:12],
                             ["pin"] * 4 + ["prepare"] * 4 + ["stage"] * 4)
            self.assertFalse(discarded)
            calls.append(("probe_binding", engine))
            if engine == 1 and failure == "exception":
                raise TimeoutError("injected_unknown_binding_result")
            if engine == 1 and failure == "cancel":
                raise asyncio.CancelledError()
            row = proof(engine, adapter.transaction_id, adapter.snapshot_id)
            if engine == 1 and failure == "malformed":
                row["source_metadata_restored"] = False
            return [row]

        adapter.client._call_utility_async = rpc
        return adapter, calls, discarded

    async def test_complete_proofs_precede_discard_and_never_resume(self):
        adapter, calls, discarded = self.fixture()
        report = await adapter.run()
        self.assertEqual(report["binding_probe"]["status"], "four_rank_bindings_rolled_back")
        self.assertEqual([a for a, _ in calls], ["pin"] * 4 + ["prepare"] * 4 +
                         ["stage"] * 4 + ["probe_binding"] * 4 + ["discard"] * 4)
        self.assertEqual(discarded, set(range(4)))
        self.assertFalse(adapter.fence.fence.gate.is_set())
        self.assertFalse(report["resize_committed"])

    async def test_uncertain_probe_cannot_discard_unpin_or_resume(self):
        for failure in ("exception", "cancel", "malformed"):
            adapter, calls, discarded = self.fixture(failure)
            with self.assertRaises(ModelContextError):
                await adapter.run()
            self.assertFalse(discarded)
            self.assertFalse(any(a == "discard" for a, _ in calls))
            self.assertFalse(adapter.fence.fence.gate.is_set())
            self.assertEqual(adapter.status, "reconciliation_required")


def binding_worker(rank, rendezvous, queue):
    from test_retained_ep_installation import configured_model, metadata, pinned_group_state
    from sllm.vllm_model_context import tensor_digest
    from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        for dtype in (torch.float32, torch.bfloat16):
            for failure in (None, "metadata", "install"):
                model = configured_model(rank, dtype)
                owner, row = inventory(model, rank)
                workers = [None] * 4
                dist.all_gather_object(workers, row)
                tx = f"binding-{str(dtype)}-{failure}"
                plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
                    {"workers": workers, "worker_count": 4}, tx)
                stage = RetainedEPWeightStager(
                    model=model, owner=owner, snapshot_id=snapshot, plan=plan,
                    rank_owners=owners, group=dist.group.WORLD, stage_budget_bytes=1_000_000)
                assert stage.stage()["status"] == "staged"
                state = pinned_group_state(rank)
                config = NS(data_parallel_size=4, data_parallel_rank=rank,
                            tensor_parallel_size=1, pipeline_parallel_size=1,
                            enable_eplb=False, all2all_backend="allgather_reducescatter")
                worker = NS(device=NS(type="cuda"), get_model=lambda: model,
                            vllm_config=NS(parallel_config=config),
                            _spotserve_model_context=owner, _spotserve_retained_ep_stage=stage,
                            _spotserve_frozen_weight_pin={"transaction_id": tx,
                                "snapshot_id": snapshot, "phase": "pinned", "inventory": row,
                                "revision": row["shards"][0]["shard"]["revision"]})
                before = {name: (id(p), p.data_ptr(), tensor_digest(p))
                          for name, p in model.named_parameters()}

                def factory(module, *args):
                    if failure == "metadata" and rank == 1:
                        raise ModelContextError("injected_metadata_failure")
                    return metadata(module, *args)

                def bind(*args, **kwargs):
                    value = RetainedExpertBinding(*args, **kwargs)
                    if failure == "install" and rank == 1:
                        value.verify_local_weights = lambda: (_ for _ in ()).throw(
                            ModelContextError("injected_install_failure"))
                    return value

                with patch("sllm.vllm_frozen_binding.VllmEPGroupCandidate",
                           lambda s, c: VllmEPGroupCandidate(s, c, parallel_state=state)), \
                     patch("sllm.vllm_frozen_binding.make_vllm_unquantized_metadata", factory), \
                     patch("sllm.vllm_frozen_binding.RetainedExpertBinding", bind):
                    if failure is None:
                        report = probe_frozen_worker_binding(worker, tx, snapshot)
                        assert report == proof(rank, tx, snapshot, owner.owner_id)
                        assert stage.status == "staged"
                        assert worker._spotserve_frozen_binding_probe["candidate"].status == "disposed"
                        try:
                            probe_frozen_worker_binding(worker, tx, snapshot)
                        except ModelContextError:
                            pass
                        else:
                            raise AssertionError("probe replay accepted")
                    else:
                        try:
                            probe_frozen_worker_binding(worker, tx, snapshot)
                        except ModelContextError:
                            pass
                        else:
                            raise AssertionError("injected failure was hidden")
                        assert stage.status == "runtime_reconciliation_required"
                        assert worker._spotserve_frozen_binding_probe["phase"] == "reconciliation_required"
                        # Only this isolated test owns process teardown; do not
                        # authorize production discard/resume after failure.
                        candidate = worker._spotserve_frozen_binding_probe["candidate"]
                        stage.status = "staged"
                        candidate.dispose()
                assert {name: (id(p), p.data_ptr(), tensor_digest(p))
                        for name, p in model.named_parameters()} == before
                assert config.data_parallel_size == 4
                assert state._DP.world_size == state._EP.world_size == 4
                assert snapshot in owner.pins
                stage.abort()
                owner.unpin(snapshot)
        queue.put({"rank": rank, "success_and_two_faults": True})
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(torch is not None and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                     "requires CPU torch and pinned vLLM coordinator fixture")
class FrozenBindingDistributedTests(unittest.TestCase):
    def test_four_rank_real_bindings_rollback_and_faults_without_group_activation(self):
        with tempfile.TemporaryDirectory(prefix="frozen-binding-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(binding_worker, args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            self.assertEqual({queue.get()["rank"] for _ in range(4)}, set(range(4)))


if __name__ == "__main__":
    unittest.main()
