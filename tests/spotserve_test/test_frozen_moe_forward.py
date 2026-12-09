"""Frozen MoE-only forward contracts. CPU fixtures are not native CUDA proof."""

import asyncio
from contextlib import contextmanager
from datetime import timedelta
import os
from pathlib import Path
import tempfile
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.frozen_moe_forward_adapter import FrozenSourceMoeForwardStaging
from sllm.vllm_context_fence import prepare_core_resume
from sllm.vllm_frozen_moe_forward import (
    ATOL, RTOL, SCOPE, TOKENS, _blocks, _compare, _native_outputs,
    probe_frozen_worker_moe_forward, validate_forward_receipt,
)
from test_frozen_weight_stage import FrozenCoreTests, FrozenAdapterTests, torch, dist, mp


def proof(rank=0, tx="tx", snapshot="weights-tx", owner=None):
    return {"status": "moe_forward_rolled_back", "transaction_id": tx, "snapshot_id": snapshot,
            "rank": rank, "owner": owner or f"owner-{rank}", "scope": SCOPE,
            "source_ep_size": 4, "candidate_ep_size": 3, "tokens_per_rank": TOKENS,
            "rtol": RTOL, "atol": ATOL, "candidate_moe_blocks_forwarded": rank < 3,
            "candidate_worker_groups_exercised": rank < 3, "compared_tensors": 6 if rank < 3 else 0,
            "maximum_candidate_absolute_difference": 0. if rank < 3 else None,
            **dict.fromkeys(("restored_moe_outputs_exact", "source_weights_unchanged",
                "source_metadata_restored", "source_worker_groups_restored",
                "all_ranks_rollback_verified", "owned_pin_retained"), True),
            **dict.fromkeys(("candidate_worker_groups_active", "active_model_rebound",
                "model_runner_executed", "full_model_forward_tested", "kv_recovery_verified",
                "resize_committed", "formal_ready"), False)}


class FrozenMoeCoreTests(unittest.TestCase):
    def fixture(self, bad=None):
        h = FrozenCoreTests()
        core, calls, digest = h.frozen()
        original = core.model_executor.collective_rpc
        def rpc(method, *, args):
            if method != "probe_frozen_context_moe_forward":
                return original(method, args=args)
            calls.append((method, args))
            if bad == "timeout":
                raise TimeoutError("outcome_unknown")
            row = proof()
            if bad:
                row.pop(bad)
            return [row]
        core.model_executor.collective_rpc = rpc
        return h, core, calls, digest

    def test_requires_pin_stage_matching_digest_and_empty_payload_before_rpc(self):
        h, core, calls, digest = self.fixture()
        for action in (lambda: h.call(core, digest, "probe_moe_forward"),
                       lambda: h.call(core, digest, "probe_moe_forward", {"callback": "unsafe"})):
            with self.assertRaises(ModelContextError):
                action()
        self.assertFalse(calls)
        h.pin(core, digest)
        h.prepare(core, digest)
        h.call(core, digest, "stage")
        for tx, d in (("foreign", digest), ("tx", "bad")):
            with self.assertRaises(ModelContextError):
                h.call(core, d, "probe_moe_forward", tx=tx)
        self.assertEqual(len(calls), 3)

    def test_success_requires_explicit_discard_then_explicit_same_source_resume(self):
        h, core, calls, digest = self.fixture()
        h.pin(core, digest)
        h.prepare(core, digest)
        h.call(core, digest, "stage")
        self.assertEqual(h.call(core, digest, "probe_moe_forward"), [proof()])
        for action in ("probe_moe_forward", "probe_binding"):
            with self.assertRaises(ModelContextError):
                h.call(core, digest, action)
        with self.assertRaises(ModelContextError):
            prepare_core_resume(core, "tx")
        h.call(core, digest, "discard")
        prepare_core_resume(core, "tx")

    def test_missing_proof_or_timeout_keeps_fence_pin_and_prohibits_retry_or_discard(self):
        for missing in (*proof(), "timeout"):
            h, core, calls, digest = self.fixture(missing)
            h.pin(core, digest)
            h.prepare(core, digest)
            h.call(core, digest, "stage")
            with self.assertRaises((ModelContextError, TimeoutError), msg=missing):
                h.call(core, digest, "probe_moe_forward")
            for action in ("probe_moe_forward", "discard", "probe_binding"):
                with self.assertRaises(ModelContextError):
                    h.call(core, digest, action)
            with self.assertRaises(ModelContextError):
                prepare_core_resume(core, "tx")
            self.assertEqual(len(calls), 4)

    def test_receipt_rejects_foreign_owner_rank_relaxed_tolerance_or_new_serving_claim(self):
        for key, value in (("owner", "foreign"), ("rank", True), ("rtol", .2),
                           ("atol", .02), ("formal_ready", True),
                           ("maximum_candidate_absolute_difference", float("nan"))):
            row = {**proof(), key: value}
            with self.assertRaises(ModelContextError):
                validate_forward_receipt(row, "tx", "weights-tx", 0, "owner-0")


@unittest.skipUnless(torch is not None, "CPU torch required")
class FrozenMoeAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, bad=None):
        base, calls, discarded = FrozenAdapterTests().adapter()
        adapter = FrozenSourceMoeForwardStaging(base.fence, revision=base.revision,
                                               reserve_bytes=128, timeout_s=1)
        original = adapter.client._call_utility_async
        async def rpc(method, *args, engine):
            if method != "frozen_context_weight_stage" or args[2] != "probe_moe_forward":
                return await original(method, *args, engine=engine)
            self.assertEqual([a for a, _ in calls][:12], ["pin"] * 4 + ["prepare"] * 4 + ["stage"] * 4)
            self.assertFalse(discarded)
            calls.append(("probe_moe_forward", engine))
            row = proof(engine, adapter.transaction_id, adapter.snapshot_id, adapter._moe_owners[engine])
            if engine == 1 and bad == "timeout":
                raise TimeoutError("unknown")
            if engine == 1 and bad == "cancel":
                raise asyncio.CancelledError()
            if engine == 1 and bad == "owner":
                row["owner"] = "forged-unique-owner"
            return [row]
        adapter.client._call_utility_async = rpc
        if bad:
            with self.assertRaises(ModelContextError):
                await adapter.run()
            self.assertFalse(discarded)
            self.assertFalse(adapter.fence.fence.gate.is_set())
        else:
            result = await adapter.run()
            self.assertEqual(result["binding_probe"]["status"], "four_rank_moe_forward_rolled_back")
            self.assertEqual(discarded, set(range(4)))
            self.assertFalse(result["full_model_forward_tested"])
            self.assertFalse(adapter.fence.fence.gate.is_set())
        self.assertFalse(any(action == "resume" for action, _ in calls))

    async def test_complete_four_owner_proofs_before_discard_not_resume(self):
        await self.run_case()

    async def test_partial_cancelled_or_foreign_owner_proof_never_discards_or_resumes(self):
        for bad in ("timeout", "cancel", "owner"):
            await self.run_case(bad)

    def test_fixed_tolerance_does_not_accept_nonfinite_or_large_errors(self):
        x = {"x": torch.ones(2, 4)}
        self.assertEqual(_compare(x, x, exact=True), 0)
        for value in (float("nan"), float("inf"), 100.):
            with self.assertRaises((ModelContextError, AssertionError)):
                _compare({"x": torch.full((2, 4), value)}, x, exact=False)


@unittest.skipUnless(torch is not None, "CPU torch required")
class MoeForwardBodyTests(unittest.TestCase):
    """Exercise the real helper body on CPU; no native vLLM kernel claim."""

    def fixture(self, size=4, rank=0):
        events = []

        class Experts:
            global_num_experts = 12
            w13_weight = NS(dtype=torch.bfloat16)

            def __call__(self, *, hidden_states, router_logits):
                events.append((hidden_states.clone(), router_logits.clone()))
                # Native expert kernels may mutate their input. The helper must
                # give each call a separate input, not poison later cases.
                hidden_states.add_(1)
                return hidden_states * .1, hidden_states * .2

        class Block:
            tp_size = 1
            shared_expert = object()

            def __init__(self):
                self.experts = Experts()

            def __call__(self, hidden_states):
                shared, routed = self.experts(hidden_states=hidden_states,
                                              router_logits=torch.zeros(TOKENS, 12))
                return shared + routed

        blocks = [(f"model.layers.{i}.mlp", Block()) for i in range(2)]
        config = NS(parallel_config=NS(data_parallel_size=size, data_parallel_rank=rank),
                    model_config=NS(hf_config=NS(hidden_size=256, num_hidden_layers=2,
                                                num_experts=12, num_experts_per_tok=2)))
        worker = NS(device=torch.device("cpu"), vllm_config=config,
                    get_model=lambda: NS(named_modules=lambda: blocks))
        return worker, blocks, Block, events

    def test_real_body_uses_explicit_dp_context_all_experts_and_independent_inputs(self):
        for size in (4, 3):
            worker, blocks, _, events = self.fixture(size, 1)
            contexts = []

            @contextmanager
            def context(attention, config, *, num_tokens, num_tokens_across_dp):
                self.assertIsNone(attention)
                self.assertIs(config, worker.vllm_config)
                self.assertEqual(num_tokens, TOKENS)
                self.assertEqual(num_tokens_across_dp.device.type, "cpu")
                self.assertEqual(num_tokens_across_dp.tolist(), [TOKENS] * size)
                contexts.append(size)
                yield

            module = ModuleType("vllm.forward_context")
            module.set_forward_context = context
            with patch.dict(sys.modules, {"vllm.forward_context": module}), \
                    patch("sllm.vllm_frozen_moe_forward._sync") as sync:
                outputs = _native_outputs(worker, blocks)
            sync.assert_called_once_with()
            self.assertEqual(contexts, [size])
            self.assertEqual(len(outputs), 6)
            self.assertEqual(len(events), 4)
            for value in outputs.values():
                self.assertEqual(tuple(value.shape), (TOKENS, 256))
                self.assertEqual(value.dtype, torch.bfloat16)
                self.assertFalse(value.requires_grad)
                self.assertTrue(torch.isfinite(value).all())
            for inputs, logits in events[::2]:
                self.assertEqual(set(logits.topk(2).indices[:, 0].tolist()), set(range(12)))
                self.assertTrue(torch.equal(inputs, events[1][0]))
            self.assertEqual(len({value.data_ptr() for value in outputs.values()}), 6)

    def test_real_body_rejects_wrong_geometry_and_nonfinite_output(self):
        module = ModuleType("vllm.forward_context")
        @contextmanager
        def context(*args, **kwargs):
            yield
        module.set_forward_context = context
        with patch.dict(sys.modules, {"vllm.forward_context": module}), \
                patch("sllm.vllm_frozen_moe_forward._sync"):
            for size, rank in ((2, 0), (3, 3)):
                worker, blocks, _, events = self.fixture(size, rank)
                with self.assertRaisesRegex(ModelContextError, "geometry"):
                    _native_outputs(worker, blocks)
                self.assertEqual(events, [])
            worker, blocks, _, _ = self.fixture()
            blocks[0][1].experts = lambda **kwargs: (torch.full((TOKENS, 256), float("nan")),
                                                    torch.zeros(TOKENS, 256))
            with self.assertRaisesRegex(ModelContextError, "nonfinite"):
                _native_outputs(worker, blocks)

    def test_block_guard_requires_exact_tiny_type_shared_experts_and_stage_coverage(self):
        worker, blocks, cls, _ = self.fixture()
        module = ModuleType("vllm.model_executor.models.qwen2_moe")
        module.Qwen2MoeSparseMoeBlock = cls
        stage = NS(torch=torch, rank=0, buffers={name + ".experts": {} for name, _ in blocks})
        with patch.dict(sys.modules, {"vllm.model_executor.models.qwen2_moe": module}):
            self.assertEqual(_blocks(worker, stage), blocks)
            stage.buffers.pop(next(iter(stage.buffers)))
            with self.assertRaisesRegex(ModelContextError, "coverage"):
                _blocks(worker, stage)
            stage.rank, stage.buffers = 3, {}
            self.assertEqual(_blocks(worker, stage), blocks)
            blocks[0][1].shared_expert = None
            with self.assertRaisesRegex(ModelContextError, "native_Qwen"):
                _blocks(worker, stage)
            worker.vllm_config.model_config.hf_config.num_experts = 60
            with self.assertRaisesRegex(ModelContextError, "tiny_Qwen12"):
                _blocks(worker, stage)


def forward_worker(rank, rendezvous, queue):
    import sllm.vllm_frozen_moe_forward as forward
    from test_retained_ep_installation import configured_model, metadata, pinned_group_state, routed_forward
    from test_retained_ep_staging import inventory
    from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan
    from sllm.vllm_retained_install import VllmEPGroupCandidate
    from sllm.vllm_model_context import tensor_digest
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        for failure in (None, "comparison", "activation"):
            model = configured_model(rank, torch.float32)
            owner, row = inventory(model, rank)
            rows = [None] * 4
            dist.all_gather_object(rows, row)
            tx = "moe-" + str(failure)
            plan, owners, snapshot = build_ep4_to_ep3_weight_plan({"workers": rows, "worker_count": 4}, tx)
            stage = RetainedEPWeightStager(model=model, owner=owner, snapshot_id=snapshot,
                plan=plan, rank_owners=owners, group=dist.group.WORLD, stage_budget_bytes=1_000_000)
            stage.stage()
            state = pinned_group_state(rank)
            config = NS(data_parallel_size=4, data_parallel_rank=rank, tensor_parallel_size=1,
                        pipeline_parallel_size=1, enable_eplb=False, all2all_backend="allgather_reducescatter")
            worker = NS(device=NS(type="cuda"), get_model=lambda: model,
                vllm_config=NS(parallel_config=config), _spotserve_model_context=owner,
                _spotserve_retained_ep_stage=stage, _spotserve_frozen_weight_pin={"transaction_id": tx,
                    "snapshot_id": snapshot, "phase": "pinned", "inventory": row, "revision": row["shards"][0]["shard"]["revision"]})
            before = {n: (id(p), p.data_ptr(), tensor_digest(p)) for n, p in model.named_parameters()}
            def native_outputs(worker, blocks):
                x = torch.arange(8).reshape(2, 4).float() * .1 + rank
                value = routed_forward(model, x, state._EP.device_group)
                if failure == "comparison" and rank == 1 and config.data_parallel_size == 3:
                    value = value + 1000
                return {str(index): value.clone() for index in range(6)}
            def candidate(s, c):
                result = VllmEPGroupCandidate(s, c, parallel_state=state)
                if failure == "activation" and rank == 1:
                    result.activate_local = lambda: (_ for _ in ()).throw(ModelContextError("injected_activation"))
                return result
            with patch.object(forward, "_blocks", return_value=[]), \
                    patch.object(forward, "_native_outputs", native_outputs), \
                    patch.object(forward, "_sync", lambda: None), \
                    patch.object(forward, "VllmEPGroupCandidate", candidate), \
                    patch.object(forward, "make_vllm_unquantized_metadata", metadata):
                if failure:
                    try:
                        probe_frozen_worker_moe_forward(worker, tx, snapshot)
                    except ModelContextError:
                        pass
                    else:
                        raise AssertionError("injected failure hidden")
                    assert stage.status == "runtime_reconciliation_required"
                    with unittest.TestCase().assertRaises(ModelContextError):
                        probe_frozen_worker_moe_forward(worker, tx, snapshot)
                    # Explicit isolated test-owner teardown, NOT runtime recovery.
                    record = worker._spotserve_frozen_moe_forward
                    group = record["candidate"]
                    if group.status == "worker_groups_active":
                        group.restore_local()
                    record["binding"].rollback_local()
                    group.dispose()
                else:
                    result = probe_frozen_worker_moe_forward(worker, tx, snapshot)
                    validate_forward_receipt(result, tx, snapshot, rank, owner.owner_id)
                    assert result["candidate_moe_blocks_forwarded"] is (rank < 3)
                    assert worker._spotserve_frozen_moe_forward["candidate"].status == "disposed"
            assert {n: (id(p), p.data_ptr(), tensor_digest(p)) for n, p in model.named_parameters()} == before
            assert state._DP.world_size == state._EP.world_size == config.data_parallel_size == 4
            assert snapshot in owner.pins
            stage.abort()
            owner.unpin(snapshot)
        queue.put({"rank": rank, "CPU_success_and_two_faults": True})
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(torch is not None and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                     "CPU torch and pinned Gloo coordinators required")
class FrozenMoeDistributedTests(unittest.TestCase):
    def test_actual_four_process_subgroup_forward_restore_and_failure_lifecycle(self):
        with tempfile.TemporaryDirectory(prefix="frozen-moe-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(forward_worker, args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            self.assertEqual({queue.get()["rank"] for _ in range(4)}, set(range(4)))
