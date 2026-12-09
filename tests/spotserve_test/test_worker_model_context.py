"""Loaded-tensor inventory tests using CPU doubles, not GPU transfer evidence."""

import ast
import asyncio
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

from sllm.vllm_model_context import WorkerModelContext
from sllm.spot.model_context import ModelContextError, residents_from_runtime_inventory


class Tensor:
    def __init__(self, shape=(2, 2), pointer=100, values=None):
        self.shape = shape
        self.pointer = pointer
        self.dtype = "torch.bfloat16"
        self.values = values

    def __getitem__(self, index):
        return Tensor(self.shape[1:], self.pointer + index * 8)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values

    def numel(self):
        count = 1
        for dim in self.shape:
            count *= dim
        return count

    def element_size(self):
        return 2

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return self.pointer

    def storage_offset(self):
        return 0


class Model:
    def __init__(self):
        self.experts = SimpleNamespace(
            expert_map=Tensor(values=[0, -1, 1, -1]),
            local_num_experts=2, w13_weight=Tensor((2, 2, 2), 100),
            w2_weight=Tensor((2, 2, 2), 200), enable_eplb=False,
            named_buffers=lambda **kwargs: [],
        )
        self.dense = Tensor(pointer=300)
        self.shared = Tensor(pointer=400)

    def named_modules(self):
        return [("", self), ("layers.0.experts", self.experts)]

    def named_parameters(self, **kwargs):
        return [("layers.0.experts.w13_weight", self.experts.w13_weight),
                ("layers.0.experts.w2_weight", self.experts.w2_weight),
                ("layers.0.attention.qkv", self.dense),
                ("layers.0.shared_expert.w13", self.shared)]

    def named_buffers(self, **kwargs):
        return [("persistent", Tensor(pointer=500)), ("rotary_cache", Tensor(pointer=600))]

    _non_persistent_buffers_set = {"rotary_cache"}


class WorkerInventoryTests(unittest.TestCase):
    def setUp(self):
        self.model = Model()
        self.owner = WorkerModelContext("GPU-physical-uuid")

    def test_actual_expert_map_and_non_routed_parameters(self):
        result = self.owner.inventory(self.model, "revision")
        names = [row["shard"]["name"] for row in result["shards"]]
        self.assertEqual(result["shard_count"], 7)
        self.assertIn("layers.0.experts.w13_weight/logical-expert:2", names)
        self.assertNotIn("layers.0.experts.w13_weight/logical-expert:1", names)
        self.assertIn("layers.0.attention.qkv", names)
        self.assertIn("layers.0.shared_expert.w13", names)
        self.assertIn("persistent", names)
        self.assertNotIn("rotary_cache", names)
        self.assertTrue(all(row["digest"] is None for row in result["shards"]))
        self.assertFalse(result["gpu_migration_verified"])

    def test_pinning_uses_references_and_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "verified_inventory"):
            self.owner.inventory(self.model, "revision", pin=True)
        result = self.owner.inventory(self.model, "revision", pin=True,
                                       include_digests=True, snapshot_id="test-snapshot",
                                       digest_fn=lambda _: "CPU-fixture-hash")
        pins = self.owner.pins[result["snapshot_id"]]
        self.assertIs(pins["layers.0.attention.qkv"], self.model.dense)
        self.assertEqual(result["owner_lifetime"], "worker_process")
        self.owner.unpin(result["snapshot_id"])
        self.assertEqual(self.owner.pins, {})

    def test_allocation_identity_survives_repeated_inventory(self):
        first = self.owner.inventory(self.model, "revision")
        second = self.owner.inventory(self.model, "revision")
        self.assertEqual([r["allocation"] for r in first["shards"]],
                         [r["allocation"] for r in second["shards"]])
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])

    def test_owner_identity_is_process_owner_not_only_cuda_index(self):
        another = WorkerModelContext("GPU-physical-uuid")
        self.assertNotEqual(another.owner_id, self.owner.owner_id)

    def test_eplb_layout_is_not_guessed(self):
        self.model.experts.enable_eplb = True
        with self.assertRaisesRegex(ValueError, "physical_to_logical_map"):
            self.owner.inventory(self.model, "revision")

    def test_incomplete_expert_map_is_rejected(self):
        self.model.experts.expert_map.values = [0, -1, -1, -1]
        with self.assertRaisesRegex(ValueError, "coverage_invalid"):
            self.owner.inventory(self.model, "revision")

    def test_explicit_ep1_without_map_inventories_every_logical_expert_without_mutation(self):
        layer = self.model.experts
        layer.expert_map = None
        layer.global_num_experts = layer.local_num_experts
        layer.moe_parallel_config = SimpleNamespace(ep_size=1, ep_rank=0, tp_size=1)
        result = self.owner.inventory(self.model, "revision", include_digests=True,
                                      pin=True, snapshot_id="ep1",
                                      digest_fn=lambda _: "CPU-fixture-hash")
        names = [row["shard"]["name"] for row in result["shards"]]
        self.assertIn("layers.0.experts.w13_weight/logical-expert:0", names)
        self.assertIn("layers.0.experts.w13_weight/logical-expert:1", names)
        self.assertNotIn("layers.0.experts.w13_weight/logical-expert:2", names)
        self.assertIsNone(layer.expert_map)
        self.assertIs(self.owner.pins["ep1"]["layers.0.attention.qkv"], self.model.dense)

    def test_missing_distributed_or_inconsistent_ep1_map_is_not_guessed(self):
        for fault in ("no_config", "distributed", "rank", "tp", "partial", "boolean_size", "eplb"):
            model = Model()
            layer = model.experts
            layer.expert_map = None
            layer.global_num_experts = layer.local_num_experts
            layer.moe_parallel_config = SimpleNamespace(ep_size=1, ep_rank=0, tp_size=1)
            if fault == "no_config":
                del layer.moe_parallel_config
            elif fault == "distributed":
                layer.moe_parallel_config.ep_size = 2
            elif fault == "rank":
                layer.moe_parallel_config.ep_rank = 1
            elif fault == "tp":
                layer.moe_parallel_config.tp_size = 2
            elif fault == "partial":
                layer.global_num_experts += 1
            elif fault == "boolean_size":
                layer.moe_parallel_config.ep_size = True
            else:
                layer.enable_eplb = True
            with self.assertRaises(ValueError, msg=fault):
                self.owner.inventory(model, "revision")

    def test_inventory_decodes_to_strict_resident_shards(self):
        row = self.owner.inventory(self.model, "revision", include_digests=True,
                                   digest_fn=lambda _: "CPU-fixture-hash")
        residents = residents_from_runtime_inventory({"workers":[row], "worker_count":1}, 1)
        self.assertEqual(len(residents), 7)
        self.assertTrue(all(r.shard.revision == "revision" for r in residents))
        metadata_only = self.owner.inventory(self.model, "revision")
        with self.assertRaisesRegex(ModelContextError, "verified_loaded_model_inventory"):
            residents_from_runtime_inventory({"workers":[metadata_only], "worker_count":1}, 1)
        with self.assertRaisesRegex(ModelContextError, "worker_coverage"):
            residents_from_runtime_inventory({"workers":[row], "worker_count":1}, 4)

    def test_partial_rpc_cleanup_uses_caller_snapshot_id_and_is_idempotent(self):
        with self.assertRaisesRegex(ValueError, "caller_snapshot_id"):
            self.owner.inventory(self.model, "revision", pin=True,
                                 include_digests=True, digest_fn=lambda _: "hash")
        self.owner.inventory(self.model, "revision", pin=True, snapshot_id="tx-known",
                             include_digests=True, digest_fn=lambda _: "hash")
        self.assertTrue(self.owner.unpin("tx-known"))
        self.assertFalse(self.owner.unpin("tx-known"))

    def test_worker_patch_applies_and_compiles_on_pinned_interface(self):
        patch = Path(__file__).resolve().parents[2] / "sllm_store/vllm_patch/runtime_model_context_inventory.patch"
        # v0.11.2 interface context, after the other patches. Not a full wheel.
        source = ('class WorkerBase:\n'
                  '    def get_model(self) -> nn.Module:\n'
                  '        raise NotImplementedError\n\n'
                  '    def apply_model(self, fn: Callable[[nn.Module], _R]) -> _R:\n'
                  '        """Apply a function on the model inside this worker."""\n'
                  '        return fn(self.get_model())\n')
        with tempfile.TemporaryDirectory(prefix="model-context-patch-") as tmp:
            path = Path(tmp) / "vllm/v1/worker/worker_base.py"
            path.parent.mkdir(parents=True)
            path.write_text(source)
            process = subprocess.run(["git", "apply", str(patch)], cwd=tmp,
                                     capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            tree = ast.parse(path.read_text())
            methods = {node.name for node in tree.body[0].body if isinstance(node, ast.FunctionDef)}
            self.assertIn("get_model_context_inventory", methods)
            self.assertIn("unpin_model_context_inventory", methods)


class BackendInventoryRPCTests(unittest.IsolatedAsyncioTestCase):
    def backend(self, ranks):
        # Execute the actual two RPC methods without importing torch/Ray/vLLM.
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root / "sllm/backends/vllm_backend.py").read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "VllmBackend")
        methods = [node for node in cls.body if isinstance(node, ast.AsyncFunctionDef)
                   and node.name in {"get_model_context_inventory", "unpin_model_context_inventory"}]
        namespace = {"asyncio":asyncio, "Dict":Dict, "Any":Any,
                     "Optional":__import__("typing").Optional,
                     "BackendStatus":SimpleNamespace(RUNNING="running")}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "<actual backend RPCs>", "exec"), namespace)
        calls = []

        class Core:
            core_engines = ranks

            async def _call_utility_async(self, *args, engine):
                calls.append((args, engine))
                return [{"owner":"worker-" + str(engine)}]

            async def call_utility_async(self, *args):
                calls.append((args, "single"))
                return [{"owner":"worker-single"}]

        backend = SimpleNamespace(status="running", status_lock=asyncio.Lock(),
                                  backend_config={"data_parallel_size":len(ranks) or 1},
                                  engine=SimpleNamespace(engine_core=Core()))
        return backend, namespace, calls

    async def test_inventory_visits_all_dp_engines(self):
        backend, methods, calls = self.backend([0, 1, 2, 3])
        result = await methods["get_model_context_inventory"](backend, "revision")
        self.assertEqual(result["worker_count"], 4)
        self.assertEqual({engine for _, engine in calls}, {0, 1, 2, 3})
        self.assertTrue(all(args[0:2] == ("collective_rpc", "get_model_context_inventory")
                            for args, _ in calls))

    async def test_partial_rank_inventory_does_not_pass_coverage(self):
        backend, methods, _ = self.backend([0, 1])
        backend.backend_config["data_parallel_size"] = 4
        with self.assertRaisesRegex(RuntimeError, "owner_coverage_invalid"):
            await methods["get_model_context_inventory"](backend, "revision")

    async def test_unpin_visits_all_dp_engines_with_known_id(self):
        backend, methods, calls = self.backend([0, 1])
        await methods["unpin_model_context_inventory"](backend, "tx-known")
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(args[3] == ("tx-known",) for args, _ in calls))

    async def test_pin_requires_caller_id_before_rpc(self):
        backend, methods, calls = self.backend([0, 1])
        with self.assertRaisesRegex(ValueError, "caller_snapshot_id_required"):
            await methods["get_model_context_inventory"](backend, "revision", True, True)
        self.assertEqual(calls, [])

    async def test_single_engine_uses_public_utility_rpc(self):
        backend, methods, calls = self.backend([])
        result = await methods["get_model_context_inventory"](backend, "revision")
        self.assertEqual(result["worker_count"], 1)
        self.assertEqual(calls[0][1], "single")


if __name__ == "__main__":
    unittest.main()
