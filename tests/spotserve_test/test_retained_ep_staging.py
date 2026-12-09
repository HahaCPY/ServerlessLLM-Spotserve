"""Actual small CPU tensors/Gloo, not a Qwen or CUDA resize benchmark."""

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    torch = dist = mp = None

from sllm.spot.model_context import (
    ModelContextError, model_context_plan_from_wire, model_context_plan_to_wire,
)
from sllm.vllm_model_context import WorkerModelContext, tensor_digest
from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan


def tiny_model(rank):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    experts = torch.nn.Module()
    experts.global_num_experts = 12
    experts.local_num_experts = 3
    experts.enable_eplb = False
    mapping = torch.full((12,), -1, dtype=torch.int32)
    mapping[rank * 3:rank * 3 + 3] = torch.arange(3, dtype=torch.int32)
    experts.register_buffer("expert_map", mapping)
    w13, w2 = [], []
    for expert in range(rank * 3, rank * 3 + 3):
        w13.append(torch.arange(32, dtype=torch.float32).reshape(8, 4) * .001 + expert * .01)
        w2.append(torch.arange(16, dtype=torch.float32).reshape(4, 4) * .002 + expert * .02)
    experts.w13_weight = torch.nn.Parameter(torch.stack(w13), requires_grad=False)
    experts.w2_weight = torch.nn.Parameter(torch.stack(w2), requires_grad=False)
    model.layers[0].experts = experts
    model.attention = torch.nn.Linear(4, 4, bias=False)
    model.shared_expert = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        model.attention.weight.fill_(.1)
        model.shared_expert.weight.fill_(.2)
    model.register_buffer("rope_cache", torch.ones(4), persistent=False)
    return model


def inventory(model, rank):
    owner = WorkerModelContext(f"CPU-fixture-rank-{rank}")
    report = owner.inventory(model, "CPU-fixture-revision", include_digests=True,
                             pin=True, snapshot_id="cpu-stage-snapshot")
    report.update(data_parallel_rank=rank, data_parallel_size=4)
    return owner, report


def fixtures():
    models = [tiny_model(rank) for rank in range(4)]
    pairs = [inventory(model, rank) for rank, model in enumerate(models)]
    report = {"workers":[row for _, row in pairs], "worker_count":4}
    plan, owners, snapshot = build_ep4_to_ep3_weight_plan(report, "cpu-weight-stage")
    return models, pairs, plan, owners, snapshot


def expert_output(x, w13, w2):
    gate, up = torch.nn.functional.linear(x, w13).chunk(2, dim=-1)
    return torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, w2)


def distributed_stage_worker(rank, rendezvous, queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=20))
    try:
        model = tiny_model(rank)
        owner, row = inventory(model, rank)
        workers = [None] * 4
        dist.all_gather_object(workers, row)
        plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
            {"workers":workers, "worker_count":4}, "cpu-weight-stage")
        old_parameters = {name:(param.data_ptr(), tensor_digest(param))
                          for name, param in model.named_parameters()}
        stager = RetainedEPWeightStager(model=model, owner=owner, snapshot_id=snapshot,
                                        plan=plan, rank_owners=owners, group=dist.group.WORLD,
                                        stage_budget_bytes=1_000_000)
        result = stager.stage()
        if rank < 3:
            buffers = stager.buffers["layers.0.experts"]
            assert buffers["w13_weight"].shape[0] == 4
            assert buffers["w2_weight"].shape[0] == 4
            assert buffers["expert_map"].tolist().count(-1) == 8
        # Numerical check of the tiny expert MLPs using staged tensors; this
        # is not a vLLM kernel, router, KV, or post-communicator inference test.
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4) * .1
        actual = torch.zeros_like(x)
        if rank < 3:
            for slot in range(4):
                actual += expert_output(x, buffers["w13_weight"][slot], buffers["w2_weight"][slot])
        dist.all_reduce(actual)
        reference = torch.zeros_like(x)
        for original_rank in range(4):
            original = tiny_model(original_rank).layers[0].experts
            for slot in range(3):
                reference += expert_output(x, original.w13_weight[slot], original.w2_weight[slot])
        torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-6)
        for name, param in model.named_parameters():
            assert (param.data_ptr(), tensor_digest(param)) == old_parameters[name]
        stager.abort()
        assert not stager.buffers and not stager.targets

        # Different plan on one rank: reject collectively BEFORE point-to-point.
        mismatch = replace(plan, moves=tuple(reversed(plan.moves))) if rank == 2 else plan
        rejected = RetainedEPWeightStager(model=model, owner=owner, snapshot_id=snapshot,
                                          plan=mismatch, rank_owners=owners, group=dist.group.WORLD,
                                          stage_budget_bytes=1_000_000)
        try:
            rejected.stage()
        except ModelContextError as exc:
            assert "disagree" in str(exc)
        else:
            raise AssertionError("mismatched plan must be rejected")
        assert rejected.sent_bytes == rejected.received_bytes == 0
        rejected.abort()

        # A corrupt sender is detected by all ranks, without stranding peers
        # in receipt collection. Source corruption is deliberate test input.
        corrupt = RetainedEPWeightStager(model=model, owner=owner, snapshot_id=snapshot,
                                         plan=plan, rank_owners=owners, group=dist.group.WORLD,
                                         stage_budget_bytes=1_000_000)
        if rank == 3:
            with torch.no_grad():
                model.layers[0].experts.w13_weight[0].add_(1)
        try:
            corrupt.stage()
        except ModelContextError as exc:
            assert "verification_failed" in str(exc)
        else:
            raise AssertionError("corrupt staged weight must be rejected")
        assert corrupt.status == "verification_failed"
        corrupt.abort()
        owner.unpin(snapshot)
        queue.put({"rank":rank, "sent_bytes":result["sent_bytes"],
                   "received_bytes":result["received_bytes"],
                   "local_repack_bytes":result["local_repack_bytes"],
                   "receipt_count":len(result["local_receipts"]),
                   "expected_peer_bytes":plan.peer_bytes,
                   "expected_local_repack_bytes":plan.local_repack_bytes,
                   "mismatch_rejected":True, "corruption_rejected":True})
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, "requires a separate CPU PyTorch test environment")
class RetainedEPStagingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_real_inventory_excludes_topology_maps(self):
        _, pairs, _, _, _ = fixtures()
        self.assertFalse(any("expert_map" in row["shard"]["name"]
                             for _, report in pairs for row in report["shards"]))

    def test_wire_roundtrip_preserves_local_repack_and_identity(self):
        _, _, plan, _, _ = fixtures()
        restored = model_context_plan_from_wire(json.loads(json.dumps(model_context_plan_to_wire(plan))))
        self.assertEqual(plan, restored)
        self.assertGreater(plan.local_repack_bytes, 0)
        self.assertGreater(plan.peer_bytes, 0)
        self.assertEqual(plan.checkpoint_bytes, 0)

    def test_memory_failure_does_not_rebind_active_weights(self):
        models, pairs, plan, owners, snapshot = fixtures()
        before = models[0].layers[0].experts.w13_weight
        with patch.object(dist, "get_rank", return_value=0), \
             patch.object(dist, "get_world_size", return_value=4):
            with self.assertRaisesRegex(ModelContextError, "peak_memory_budget"):
                RetainedEPWeightStager(model=models[0], owner=pairs[0][0], snapshot_id=snapshot,
                                        plan=plan, rank_owners=owners, group=None, stage_budget_bytes=0)
        self.assertIs(models[0].layers[0].experts.w13_weight, before)

    def test_four_process_real_transfer_and_failure_cases(self):
        with tempfile.TemporaryDirectory(prefix="retained-ep-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(distributed_stage_worker,
                     args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            rows = [queue.get() for _ in range(4)]
            self.assertEqual({r["rank"] for r in rows}, {0, 1, 2, 3})
            self.assertEqual(sum(r["sent_bytes"] for r in rows), rows[0]["expected_peer_bytes"])
            self.assertEqual(sum(r["received_bytes"] for r in rows), rows[0]["expected_peer_bytes"])
            self.assertEqual(sum(r["local_repack_bytes"] for r in rows),
                             rows[0]["expected_local_repack_bytes"])
            self.assertEqual(sum(r["receipt_count"] for r in rows), 30)


if __name__ == "__main__":
    unittest.main()
