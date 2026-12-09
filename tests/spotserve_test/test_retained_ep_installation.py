"""Real CPU groups/bindings; not installed vLLM, CUDA, KV or a serving commit."""

import ast
import os
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_retained_ep_staging import (
    torch, dist, mp, tiny_model, inventory, expert_output,
)
from sllm.spot.model_context import ModelContextError
from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan
from sllm.vllm_retained_install import (
    RetainedExpertBinding, TorchEPGroupCandidate, VllmEPGroupCandidate,
    make_vllm_unquantized_metadata,
)
from sllm.vllm_model_context import tensor_digest


@dataclass
class Parallel:
    tp_size: int = 1
    dp_size: int = 4
    ep_size: int = 4
    tp_rank: int = 0
    dp_rank: int = 0
    ep_rank: int = 0
    use_ep: bool = True
    all2all_backend: str = "allgather_reducescatter"


@dataclass
class Config:
    num_experts: int
    num_local_experts: int
    moe_parallel_config: Parallel
    has_bias: bool = False
    is_lora_enabled: bool = False


def configured_model(rank, dtype):
    model = tiny_model(rank).to(dtype=dtype)
    model.num_local_physical_experts = 3
    module = model.layers[0].experts
    module.moe_parallel_config = Parallel(dp_rank=rank, ep_rank=rank)
    module.moe_config = Config(12, 3, module.moe_parallel_config)
    module.quant_method = SimpleNamespace(moe=module.moe_config)
    module.batched_hidden_states = module.batched_router_logits = None
    return model


def metadata(module, rank, size, count):
    parallel = replace(module.moe_parallel_config,
                       dp_size=size, ep_size=size, dp_rank=rank, ep_rank=rank)
    config = replace(module.moe_config, num_local_experts=count, moe_parallel_config=parallel)
    return {"moe_parallel_config": parallel, "moe_config": config,
            "quant_method": SimpleNamespace(moe=config),
            "batched_hidden_states": None, "batched_router_logits": None}


def routed_forward(model, x, group):
    # Tiny AG/RS-equivalent arithmetic, NOT the vLLM kernel. Inputs vary by
    # rank; routing uses two experts and the installed runtime expert map.
    inputs = [None] * dist.get_world_size(group)
    dist.all_gather_object(inputs, x, group=group)
    full = torch.cat(inputs)
    output = torch.zeros_like(full)
    module = model.layers[0].experts
    for token, hidden in enumerate(full):
        expert = int(hidden[0].float().item() * 10) % 12
        for expert_id, weight in ((expert, .6), ((expert + 5) % 12, .4)):
            slot = int(module.expert_map[expert_id])
            if slot >= 0:
                output[token] += weight * expert_output(
                    hidden, module.w13_weight[slot], module.w2_weight[slot])
    dist.all_reduce(output, group=group)
    local_rank = dist.get_rank(group)
    start = sum(len(row) for row in inputs[:local_rank])
    result = output[start:start + len(x)]
    return result + model.attention(x) + model.shared_expert(x)


def reference_forward(x, dtype):
    originals = [configured_model(rank, dtype) for rank in range(4)]
    output = torch.zeros_like(x)
    for token, hidden in enumerate(x):
        expert = int(hidden[0].float().item() * 10) % 12
        for expert_id, weight in ((expert, .6), ((expert + 5) % 12, .4)):
            module = originals[expert_id // 3].layers[0].experts
            slot = expert_id % 3
            output[token] += weight * expert_output(
                hidden, module.w13_weight[slot], module.w2_weight[slot])
    return output + originals[0].attention(x) + originals[0].shared_expert(x)


def pinned_group_state(rank):
    """Actual pinned coordinator/manager CPU methods, not CUDA communicators."""
    root = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"])
    tree = ast.parse((root / "parallel_state.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "GroupCoordinator")
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name in {"__init__", "destroy"}]
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {"init_model_parallel_group", "_get_unique_name", "_register_group"}]
    ns = {"torch": torch, "_group_name_counter": {}, "_groups": {},
          "weakref": __import__("weakref")}
    prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix, *functions, cls], type_ignores=[])),
                 "<pinned coordinator CPU methods>", "exec"), ns)
    manager_tree = ast.parse((root / "base_device_communicator.py").read_text())
    manager_cls = next(node for node in manager_tree.body if isinstance(node, ast.ClassDef)
                       and node.name == "All2AllManagerBase")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix, manager_cls], type_ignores=[])),
                 "<pinned manager CPU methods>", "exec"), {**ns, "dist": dist}, ns)
    old = SimpleNamespace(world_size=4, rank_in_group=rank, device_group=dist.group.WORLD,
                          cpu_group=dist.group.WORLD, ranks=list(range(4)), local_rank=0)
    state = SimpleNamespace(_DP=old, _EP=old, get_world_group=lambda: old)
    fake_platforms = types.ModuleType("vllm.platforms")
    fake_platforms.current_platform = SimpleNamespace(
        is_cuda_alike=lambda: False, is_xpu=lambda: False, is_out_of_tree=lambda: False,
        is_tpu=lambda: False, is_cpu=lambda: True)
    fake_mq = types.ModuleType("vllm.distributed.device_communicators.shm_broadcast")
    fake_mq.MessageQueue = object
    fake_state = types.ModuleType("vllm.distributed.parallel_state")
    fake_state.get_dp_group = lambda: state._DP
    fake_state.get_tp_group = lambda: SimpleNamespace(world_size=1)
    fake_state.in_the_same_node_as = lambda group, source_rank: [True] * dist.get_world_size(group)

    def create(*args, **kwargs):
        with patch.dict(sys.modules, {fake_platforms.__name__: fake_platforms,
                                     fake_mq.__name__: fake_mq, fake_state.__name__: fake_state}):
            coordinator = ns["init_model_parallel_group"](*args, **kwargs, use_device_communicator=False)
            if kwargs["group_name"] == "ep" and rank < 3:
                manager = ns["All2AllManagerBase"](coordinator.cpu_group)
                coordinator.device_communicator = SimpleNamespace(all2all_manager=manager, destroy=lambda: None)
        return coordinator

    state.init_model_parallel_group = create
    return state


def install_worker(rank, rendezvous, queue, use_pinned_groups=False):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        for dtype in (torch.float32, torch.bfloat16):
            model = configured_model(rank, dtype)
            owner, row = inventory(model, rank)
            workers = [None] * 4
            dist.all_gather_object(workers, row)
            plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
                {"workers": workers, "worker_count": 4}, "cpu-install")
            old_params = {name: (id(param), param.data_ptr(), tensor_digest(param))
                          for name, param in model.named_parameters()}
            old_config = model.layers[0].experts.moe_config
            old_map = model.layers[0].experts.expert_map
            for inject_failure in (False, True):
                stage = RetainedEPWeightStager(
                    model=model, owner=owner, snapshot_id=snapshot, plan=plan,
                    rank_owners=owners, group=dist.group.WORLD, stage_budget_bytes=1_000_000)
                stage.stage()
                state = pinned_group_state(rank) if use_pinned_groups else None
                parallel_config = SimpleNamespace(
                    data_parallel_size=4, data_parallel_rank=rank, tensor_parallel_size=1,
                    pipeline_parallel_size=1, enable_eplb=False,
                    all2all_backend="allgather_reducescatter")
                candidate = (VllmEPGroupCandidate(stage, parallel_config, parallel_state=state)
                             if use_pinned_groups else TorchEPGroupCandidate(stage))
                binding = RetainedExpertBinding(stage, candidate, model=model,
                                                 metadata_factory=metadata)
                if inject_failure and rank == 1:
                    binding.verify_local_weights = lambda: (_ for _ in ()).throw(
                        ModelContextError("injected_after_parameter_rebind"))
                if inject_failure:
                    try:
                        binding.install_collective()
                    except ModelContextError as exc:
                        assert "all_ranks_reverted" in str(exc)
                    else:
                        raise AssertionError("one failed rank must revert all bindings")
                else:
                    report = binding.install_collective()
                    assert report["inference_ready_resize"] is False
                    if use_pinned_groups:
                        assert state._DP.world_size == 4
                        candidate.activate_local()
                        if rank < 3:
                            assert state._DP.world_size == state._EP.world_size == 3
                            assert parallel_config.data_parallel_size == 3
                            assert candidate.ep.device_communicator.all2all_manager.dp_group is candidate.dp
                    if rank < 3:
                        assert dist.get_world_size(candidate.group) == 3
                        assert model.layers[0].experts.local_num_experts == 4
                        assert model.num_local_physical_experts == 4
                        # The old pinned views remain usable after Parameter.data changes.
                        for move in plan.moves:
                            if move.source.owner == owner.owner_id:
                                assert tensor_digest(owner.pins[snapshot][move.source.shard.name]) == move.source.digest
                        x = (torch.arange((rank + 1) * 4).reshape(rank + 1, 4).float() * .1 + rank).to(dtype)
                        actual = routed_forward(model, x, candidate.group)
                        expected = reference_forward(x, dtype)
                        torch.testing.assert_close(actual, expected,
                                                   rtol=1e-5 if dtype == torch.float32 else .02,
                                                   atol=1e-6 if dtype == torch.float32 else .005)
                        for name, param in model.named_parameters():
                            assert id(param) == old_params[name][0]
                            if ".experts." not in name:
                                assert (param.data_ptr(), tensor_digest(param)) == old_params[name][1:]
                    for action in (stage.abort, candidate.dispose):
                        try:
                            action()
                        except ModelContextError:
                            pass
                        else:
                            raise AssertionError("cannot free live binding storage/group")
                    binding.rollback_local()
                    if use_pinned_groups:
                        candidate.restore_local()
                        assert state._DP.world_size == state._EP.world_size == 4
                        assert parallel_config.data_parallel_size == 4
                dist.barrier()
                assert model.layers[0].experts.moe_config is old_config
                assert model.layers[0].experts.expert_map is old_map
                assert model.num_local_physical_experts == 3
                for name, param in model.named_parameters():
                    assert (id(param), param.data_ptr(), tensor_digest(param)) == old_params[name]
                candidate.dispose()
                stage.abort()
                # Old four-rank inference remains functional after rollback.
                x = (torch.arange(4).reshape(1, 4).float() * .1 + rank).to(dtype)
                torch.testing.assert_close(routed_forward(model, x, dist.group.WORLD),
                                           reference_forward(x, dtype),
                                           rtol=1e-5 if dtype == torch.float32 else .02,
                                           atol=1e-6 if dtype == torch.float32 else .005)
            owner.unpin(snapshot)
        queue.put({"rank": rank, "new_ep_group": 3, "rollback_group": 4,
                   "dtypes": ["float32", "bfloat16"], "failure_reverted": True})
    finally:
        dist.destroy_process_group()


@unittest.skipIf(torch is None, "requires isolated CPU PyTorch")
class InstallationTests(unittest.TestCase):
    def test_rollback_failure_is_acknowledged_and_does_not_free_sources(self):
        from sllm.vllm_retained_ep import RetainedEPWeightStager

        gathers = []

        def gather(rows, local, *, group):
            gathers.append(local)
            rows[:] = [{"rank": rank, "error": local["error"] if rank == 1 else None}
                       for rank in range(4)]

        binding = object.__new__(RetainedExpertBinding)
        binding.status = "prepared"
        binding.stager = SimpleNamespace(rank=1, group="old", status="staged",
                                         dist=SimpleNamespace(all_gather_object=gather))
        binding.install_local = lambda: (_ for _ in ()).throw(ModelContextError("injected_install_failure"))
        binding.rollback_local = lambda: (_ for _ in ()).throw(ModelContextError("injected_rollback_failure"))
        with self.assertRaisesRegex(ModelContextError, "rollback_failed_keep_sources"):
            binding.install_collective()
        self.assertEqual(len(gathers), 2)
        self.assertEqual(binding.status, "rollback_in_doubt")
        self.assertEqual(binding.stager.status, "runtime_reconciliation_required")
        with self.assertRaisesRegex(ModelContextError, "reconciliation"):
            RetainedEPWeightStager.abort(binding.stager)

    def test_real_ep3_group_binding_routed_output_and_all_rank_rollback(self):
        with tempfile.TemporaryDirectory(prefix="retained-install-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(install_worker, args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            rows = [queue.get() for _ in range(4)]
            self.assertEqual({row["rank"] for row in rows}, {0, 1, 2, 3})
            self.assertTrue(all(row["failure_reverted"] for row in rows))

    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires explicit pinned source fixture")
    def test_pinned_group_coordinators_and_cached_dp_manager_switch_then_restore(self):
        with tempfile.TemporaryDirectory(prefix="retained-pinned-groups-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(install_worker, args=(str(Path(tmp) / "rendezvous"), queue, True), nprocs=4, join=True)
            self.assertEqual({queue.get()["rank"] for _ in range(4)}, {0, 1, 2, 3})

    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires explicit pinned source fixture")
    def test_factory_uses_actual_pinned_moe_dataclass_geometry(self):
        path = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"]) / "moe_config.py"
        tree = ast.parse(path.read_text())
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name in {"FusedMoEParallelConfig", "FusedMoEConfig"}]
        namespace = {"dataclass": dataclass, "torch": torch,
                     "envs": SimpleNamespace(VLLM_MOE_DP_CHUNK_SIZE=8),
                     "logger": SimpleNamespace(debug_once=lambda *args: None)}
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                                 *classes], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        parallel = namespace["FusedMoEParallelConfig"](1, 4, 4, 0, 1, 1, True, "allgather_reducescatter")
        config = namespace["FusedMoEConfig"](60, 4, 8, 15, parallel, torch.bfloat16)

        class Method:
            def __init__(self, config):
                self.moe = config

        fake = types.ModuleType("vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method")
        fake.UnquantizedFusedMoEMethod = Method
        layer = SimpleNamespace(quant_method=Method(config), moe_parallel_config=parallel,
                                moe_config=config, num_fused_shared_experts=0)
        with patch.dict(sys.modules, {fake.__name__: fake}):
            changed = make_vllm_unquantized_metadata(layer, 1, 3, 20)
            self.assertEqual(changed["moe_config"].num_experts, 60)
            self.assertEqual(changed["moe_config"].num_local_experts, 20)
            self.assertEqual(changed["moe_config"].ep_size, 3)
            self.assertEqual(config.num_local_experts, 15)
            self.assertEqual(config.ep_size, 4)
            layer.moe_parallel_config = replace(parallel, all2all_backend="deepep_high_throughput")
            with self.assertRaisesRegex(ModelContextError, "plain_unquantized"):
                make_vllm_unquantized_metadata(layer, 1, 3, 20)


if __name__ == "__main__":
    unittest.main()
