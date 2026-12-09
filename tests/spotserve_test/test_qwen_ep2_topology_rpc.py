"""Read-only named RPC and pinned vLLM 0.11.2 codec regression, CPU only."""

import ast
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
sys.path.insert(0, str(ROOT / "scripts"))
import qwen_ep2_topology_rpc as rpc
import run_qwen_ep2_baseline as baseline
from run_qwen_fixed_history_logits import engine_arguments

try:
    import msgspec
except ImportError:
    msgspec = None


class NamedRPCTests(unittest.IsolatedAsyncioTestCase):
    async def test_two_core_routes_receive_only_named_primitive_RPC_arguments(self):
        calls = []
        async def call(*args, engine):
            json.dumps(args)  # Rejects the r1 Python callable regression.
            calls.append((args, engine))
            return [dict(rank=engine, actor_id=f"GPU-worker-{engine}")]
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
        rows = await rpc.engine_evidence(client, "epoch")
        self.assertEqual([r["rank"] for r in rows], [0, 1])
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(args[0:2] == ("collective_rpc", rpc.METHOD) for args, engine in calls))

    async def test_missing_duplicate_or_extra_core_is_not_partial_success(self):
        for engines in ([0], [0, 0], [0, 1, 2]):
            with self.subTest(engines=engines), self.assertRaisesRegex(RuntimeError, "core_routes"):
                await rpc.engine_evidence(NS(core_engines=engines, engine_ranks_managed=[0, 1]), "epoch")

    async def test_worker_exception_propagates_without_fallback_or_retry(self):
        calls = []
        async def call(*args, engine):
            calls.append(engine)
            raise RuntimeError("named_worker_method_not_installed")
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
        with self.assertRaisesRegex(RuntimeError, "not_installed"):
            await rpc.engine_evidence(client, "epoch")
        self.assertEqual(len(calls), 2)

    async def test_mismatched_rank_and_empty_response_are_rejected(self):
        for bad in ([], [dict(rank=99)], [dict(rank=0), dict(rank=1)]):
            async def call(*args, engine):
                return bad
            client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
            with self.subTest(bad=bad), self.assertRaisesRegex(RuntimeError, "actual_GPU_worker"):
                await rpc.engine_evidence(client, "epoch")

    async def test_named_query_timeout_is_bounded(self):
        import asyncio
        async def call(*args, engine):
            await asyncio.sleep(5)
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
        with self.assertRaises(TimeoutError):
            await rpc.engine_evidence(client, "epoch", timeout_s=.01)

    async def test_export_install_and_status_use_named_primitives_on_both_ranks(self):
        calls = []
        async def call(*args, engine):
            json.dumps(args)
            calls.append((args, engine))
            return [dict(rank=engine, installed=True, vllm_version="0.11.2",
                         model_dtype_changed=False, score_values_recomputed=False)]
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
        for mode in ("install", "status"):
            rows = await rpc.export_evidence(client, mode)
            self.assertEqual(len(rows), 2)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(a[:2] == ("collective_rpc", rpc.EXPORT_METHOD) for a, _ in calls))
        self.assertEqual([a[3] for a, _ in calls], [("install",)] * 2 + [("status",)] * 2)

    async def test_unconfirmed_export_guard_is_not_partial_success(self):
        async def call(*args, engine):
            return [dict(rank=engine, installed=engine == 0, vllm_version="0.11.2",
                         model_dtype_changed=False, score_values_recomputed=False)]
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=call)
        with self.assertRaisesRegex(RuntimeError, "guards_must_be_confirmed"):
            await rpc.export_evidence(client, "install")


class WorkerExtensionTests(unittest.TestCase):
    def test_export_RPC_explicitly_selects_install_or_read_only_status(self):
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=2,
            data_parallel_rank=1, tensor_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=True)))
        outputs, fake_torch = NS(), NS()
        with patch.dict(sys.modules, {"torch": fake_torch, "vllm": NS(),
                "vllm.v1": NS(outputs=outputs)}), \
                patch("importlib.metadata.version", side_effect=lambda name: {
                    "vllm": "0.11.2", "torch": "2.9.0"}[name]), \
                patch("qwen_ep2_bf16_export.configure", return_value={"installed": True}) as configure:
            for mode in ("install", "status"):
                row = rpc.BaselineWorkerExtension.spotserve_ep2_baseline_numpy_export(worker, mode)
                self.assertEqual(row["rank"], 1)
                self.assertEqual(row["torch_version"], "2.9.0")
                configure.assert_called_with(outputs, fake_torch, "0.11.2", install=mode == "install")

    def test_export_RPC_rejects_unknown_mode_and_non_EP2_before_imports(self):
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=4,
            tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=True)))
        with self.assertRaises(ValueError):
            rpc.BaselineWorkerExtension.spotserve_ep2_baseline_numpy_export(worker, "retry")
        with self.assertRaisesRegex(RuntimeError, "TP1_PP1_EP2"):
            rpc.BaselineWorkerExtension.spotserve_ep2_baseline_numpy_export(worker, "install")

    def test_extension_reuses_actual_GPU_worker_identity_no_probe_inference(self):
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=2,
            tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=True)))
        expected = dict(rank=1, actor_id="actual-worker", gpu_uuid="actual-UUID",
                        ray_node_id="actual-node", placement_group_id="actual-PG")
        with patch("topology_evidence.engine_rank_identity", return_value=expected) as query:
            self.assertEqual(rpc.BaselineWorkerExtension.spotserve_ep2_baseline_identity(worker, "epoch"), expected)
        query.assert_called_once_with(worker, "epoch")

    def test_extension_rejects_other_geometry_and_unbounded_epoch(self):
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=4,
            tensor_parallel_size=1, pipeline_parallel_size=1, enable_expert_parallel=True)))
        with self.assertRaisesRegex(RuntimeError, "TP1_PP1_EP2"):
            rpc.BaselineWorkerExtension.spotserve_ep2_baseline_identity(worker, "epoch")
        with self.assertRaises(ValueError):
            rpc.BaselineWorkerExtension.spotserve_ep2_baseline_identity(worker, lambda: None)

    def test_engine_configuration_only_adds_opt_in_extension(self):
        frontend = baseline.Frontend("/not-read", "namespace")
        current = frontend.engine_args("model", ["ip0", "ip1"], 151936)
        self.assertEqual(current.pop("worker_extension_cls"), rpc.EXTENSION)
        self.assertEqual(current, engine_arguments("model", ["ip0", "ip1"], 151936))


@unittest.skipUnless(msgspec is not None, "requires installed msgspec; no GPU required")
class PinnedCodecTests(unittest.TestCase):
    def encoder(self):
        repo = ROOT.parent / "vllm"
        result = subprocess.run(["git", "-C", str(repo), "show",
            "v0.11.2:vllm/v1/serial_utils.py"], capture_output=True, text=True)
        if result.returncode:
            self.skipTest("local vLLM v0.11.2 source tag unavailable")
        tree = ast.parse(result.stdout)
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MsgpackEncoder")
        prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        code = ast.fix_missing_locations(ast.Module(body=[prefix, cls], type_ignores=[]))
        # Only non-tensor primitive/function cases are exercised. Type guards
        # stand in for optional torch/numpy/multimodal types, never GPU behavior.
        namespace = dict(msgpack=msgspec.msgpack,
            envs=NS(VLLM_ALLOW_INSECURE_SERIALIZATION=False, VLLM_MSGPACK_ZERO_COPY_THRESHOLD=256),
            torch=NS(Tensor=type("Tensor", (), {})), np=NS(ndarray=type("NDArray", (), {})))
        for name in ("MultiModalKwargsItem", "MultiModalKwargsItems", "MultiModalKwargs", "UtilityResult"):
            namespace[name] = type(name, (), {})
        exec(compile(code, "vllm-v0.11.2-serial_utils.py", "exec"), namespace)
        return namespace["MsgpackEncoder"]()

    def test_pinned_codec_reproduces_r1_callable_failure_with_insecure_mode_off(self):
        encoder = self.encoder()
        with self.assertRaisesRegex(TypeError, "VLLM_ALLOW_INSECURE_SERIALIZATION"):
            encoder.encode((0, 123, "collective_rpc", (lambda worker: None, 30, ("epoch",), {})))

    def test_pinned_codec_roundtrips_r2_named_request_and_identity_without_pickle(self):
        encoder = self.encoder()
        request = (0, 123, "collective_rpc", (rpc.METHOD, 30, ("epoch",), {}))
        buffers = encoder.encode(request)
        self.assertEqual(len(buffers), 1)
        decoded = msgspec.msgpack.decode(buffers[0])
        self.assertEqual(decoded[3][0], rpc.METHOD)
        self.assertEqual(decoded[3][2], ["epoch"])
        response = dict(rank=0, gpu_uuid="uuid", actor_id="actor", placement_group_id="pg",
                        ray_node_id="node", gpu_resource_request=1.0)
        self.assertEqual(msgspec.msgpack.decode(encoder.encode(response)[0]), response)
