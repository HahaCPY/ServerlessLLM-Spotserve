"""CPU tensor helpers, named-RPC fakes and Fake Ray, NOT GPU/model evidence."""

import asyncio
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
sys.path.insert(0, str(ROOT / "scripts"))
import qwen_checkpoint_tensor_plan as selection
import qwen_ep2_baseline_runtime as runtime
import qwen_ep2_layout_rpc as rpc
import run_qwen_ep2_layout_probe as runner
from inspect_qwen_numerics_model import inspect_model
from package_qwen_ep2_layout_probe import package
import test_qwen_ep2_baseline as baseline

try:
    import torch
except ImportError:
    torch = None


def fixture(root, *, real_geometry=False):
    model = root / "model"
    model.mkdir()
    h, m = (2048, 1408) if real_geometry else (4, 2)
    config = dict(model_type="qwen2_moe", architectures=["Qwen2MoeForCausalLM"],
        vocab_size=32, hidden_size=h, num_hidden_layers=24, num_attention_heads=2,
        num_key_value_heads=2, num_experts=60, num_experts_per_tok=4,
        moe_intermediate_size=m, shared_expert_intermediate_size=8, torch_dtype="bfloat16")
    header, payload, cursor = {}, b"", 0
    for expert in (0, 30):
        for i, projection in enumerate(selection.PROJECTIONS):
            name = f"model.layers.0.mlp.experts.{expert}.{projection}.weight"
            raw = (struct.pack("<H", 0x3F80 + expert + i * 7) * (h * m) if real_geometry else
                   struct.pack("<8H", *[0x3F80 + expert + i * 7 + j for j in range(8)]))
            header[name] = dict(dtype="BF16", shape=[h, m] if i == 2 else [m, h],
                                data_offsets=[cursor, cursor + len(raw)])
            cursor += len(raw)
            payload += raw
    # Small auxiliary fixtures establish metadata categories, not full coverage.
    for name in ("model.layers.0.mlp.shared_expert.up_proj.weight",
                 "model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight"):
        header[name] = dict(dtype="BF16", shape=[1], data_offsets=[cursor, cursor + 2])
        payload += b"\x80\x3f"
        cursor += 2
    raw = json.dumps(header).encode()
    (model / "config.json").write_text(json.dumps(config))
    (model / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    (model / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=cursor), weight_map={name: "weights.safetensors" for name in header})))
    saved = root / "metadata.json"
    saved.write_text(json.dumps(inspect_model(model)))
    return model, saved


def source_report(profile=runner.sources.PATCHED_PROFILE):
    # Explicit fake installed-source report, not evidence of an installed image.
    return dict(status="passed_pinned_loader_source_only", matched_source_profile=profile,
        source_origin="installed_distribution_files", versions={"vllm": "0.11.2"},
        loader_sources={name: dict(sha256=value, expected_sha256=value, pinned_source_match=True)
                        for name, value in runner.sources.SOURCE_PROFILES[profile].items()})


def metadata_payload(root, epoch="epoch"):
    model, saved = fixture(root)
    payload = runner.payload_for(str(model), saved, 0, epoch)
    payload["loader_source_profile"] = runner.sources.PATCHED_PROFILE
    return model, saved, payload


def valid_rows(payload, identities):
    rows = []
    for rank in range(2):
        plan = payload["plans"][rank]
        h, m = plan["hidden_size"], plan["moe_intermediate_size"]
        allocations = {}
        for i, (name, shape, stride, dtype) in enumerate((
            ("w13_weight", [30, 2 * m, h], [2 * m * h, h, 1], "torch.bfloat16"),
            ("w2_weight", [30, h, m], [h * m, m, 1], "torch.bfloat16"),
            ("expert_map", [60], [1], "torch.int32"),
        )):
            allocations[name] = dict(storage_ptr=1000 + rank * 100 + i,
                data_ptr=1000 + rank * 100 + i, storage_bytes=100000, offset=0,
                shape=shape, stride=stride, dtype=dtype, device="cuda:0")
        mapping = [-1] * 60
        mapping[rank * 30:(rank + 1) * 30] = range(30)
        module, imported = BackendGuardTests().module(rank)
        with patch.dict(sys.modules, {imported.__name__: imported}), \
                patch.object(rpc, "_platform_observation", return_value=cuda_platform()):
            backend = rpc._backend(module, rank)
        rows.append(dict(identities[rank], revision=rpc.REVISION,
            topology_epoch=payload["epoch"], evidence_stage="engine", gpu_resource_request=1,
            global_expert_id=rank * 30, local_slot=0, expert_map=mapping,
            plan_digest=plan["plan_digest"], selected_bytes=plan["selected_bytes"],
            projection_digests=payload["expected"][rank], allocations_before=allocations,
            allocations_after=copy.deepcopy(allocations), tensor_device_type="cuda",
            projection_bytes_match_checkpoint=True, allocations_and_map_unchanged=True,
            module_name=f"model.layers.{plan['layer']}.mlp.experts", active_model_rebound=False,
            formal_ready=False, loader_source_report=source_report(), backend=backend))
    return rows


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        _, _, self.payload = metadata_payload(Path(self.temp.name))
        self.ids = [dict(rank=i, actor_id=f"actor{i}", ray_node_id=f"node{i}",
                         gpu_uuid=f"gpu{i}", placement_group_id=f"pg{i}") for i in range(2)]
        self.rows = valid_rows(self.payload, self.ids)

    def test_exact_two_model_owned_samples_have_limited_scope(self):
        result = rpc.evaluate(self.rows, self.payload, self.ids)
        self.assertEqual(result["selected_loaded_experts_verified"], 2)
        self.assertEqual(result["selected_loaded_projection_bytes"], 96)
        self.assertFalse(result["runtime_rebinding_verified"])
        self.assertFalse(result["formal_ready"])

    def test_missing_or_unknown_Head_profile_cannot_be_inferred_from_worker_status(self):
        for value in (None, "unknown", []):
            payload = dict(self.payload, loader_source_profile=value)
            with self.subTest(profile=value), self.assertRaisesRegex(RuntimeError, "Head_loader_profile"):
                rpc.evaluate(self.rows, payload, self.ids)

    def test_missing_duplicate_foreign_actor_node_GPU_or_epoch_is_rejected(self):
        mutations = [lambda r: r.pop(), lambda r: r[1].update(rank=0),
            lambda r: r[1].update(actor_id="different"), lambda r: r[1].update(ray_node_id="node0"),
            lambda r: r[1].update(gpu_uuid="gpu0"), lambda r: r[0].update(topology_epoch="old"),
            lambda r: r[0].update(placement_group_id="foreign")]
        for mutation in mutations:
            rows = copy.deepcopy(self.rows)
            mutation(rows)
            with self.subTest(), self.assertRaises(RuntimeError):
                rpc.evaluate(rows, self.payload, self.ids)

    def test_map_backend_hash_and_claim_changes_are_rejected(self):
        mutations = [lambda r: r[0]["expert_map"].__setitem__(0, 1),
            lambda r: r[0]["backend"].update(flashinfer_cutlass_moe_enabled=True),
            lambda r: r[0]["backend"].update(all2all_backend="different"),
            lambda r: r[0]["projection_digests"].update(foreign="a" * 64),
            lambda r: r[0].update(active_model_rebound=True),
            lambda r: r[0].update(formal_ready=True),
            lambda r: r[0].update(loader_source_report={"status": "blocked"}),
            lambda r: r[0].update(loader_source_report=source_report(runner.sources.UPSTREAM_PROFILE)),
            lambda r: r[0]["loader_source_report"]["loader_sources"][next(iter(runner.sources.EXPECTED))].update(sha256="0" * 64)]
        for mutation in mutations:
            rows = copy.deepcopy(self.rows)
            mutation(rows)
            with self.subTest(), self.assertRaises(RuntimeError):
                rpc.evaluate(rows, self.payload, self.ids)

    def test_changed_pointer_wrong_stride_and_CPU_evidence_are_not_GPU_success(self):
        mutations = [lambda r: r[0]["allocations_after"]["w13_weight"].update(data_ptr=99),
            lambda r: r[0]["allocations_before"]["w2_weight"].update(stride=[1, 1, 1]),
            lambda r: r[0].update(tensor_device_type="cpu")]
        for mutation in mutations:
            rows = copy.deepcopy(self.rows)
            mutation(rows)
            with self.subTest(), self.assertRaises(RuntimeError):
                rpc.evaluate(rows, self.payload, self.ids)


@unittest.skipIf(torch is None, "requires CPU tensors")
class BufferTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        _, _, self.payload = metadata_payload(Path(self.temp.name))

    def module(self, rank=0):
        plan = self.payload["plans"][rank]
        raw = selection.read_selected_payloads(plan)
        module = torch.nn.Module()
        module.local_num_experts = 30
        mapping = torch.full((60,), -1, dtype=torch.int32)
        mapping[rank * 30:(rank + 1) * 30] = torch.arange(30, dtype=torch.int32)
        module.register_buffer("expert_map", mapping)
        module.w13_weight = torch.nn.Parameter(torch.zeros((30, 4, 4), dtype=torch.bfloat16), requires_grad=False)
        module.w2_weight = torch.nn.Parameter(torch.zeros((30, 4, 2), dtype=torch.bfloat16), requires_grad=False)
        views = [torch.frombuffer(bytearray(raw[r["name"]]), dtype=torch.bfloat16).reshape(r["shape"])
                 for r in plan["tensors"]]
        module.w13_weight.data[0, :2].copy_(views[0])
        module.w13_weight.data[0, 2:].copy_(views[1])
        module.w2_weight.data[0].copy_(views[2])
        return module

    def inspect(self, module, rank=0):
        return rpc.inspect_buffers(module, self.payload["plans"][rank], self.payload["expected"][rank])

    def test_actual_CPU_BF16_projection_digests_and_allocations_are_unchanged(self):
        for rank in range(2):
            module = self.module(rank)
            result = self.inspect(module, rank)
            self.assertTrue(result["projection_bytes_match_checkpoint"])
            self.assertEqual(result["tensor_device_type"], "cpu")
            self.assertEqual(result["allocations_before"], result["allocations_after"])
            self.assertEqual(result["projection_digests"], self.payload["expected"][rank])

    def test_swapped_halves_and_changed_down_weight_are_rejected(self):
        for swapped in (True, False):
            module = self.module()
            if swapped:
                module.w13_weight.data = torch.cat([
                    module.w13_weight.data[:, 2:], module.w13_weight.data[:, :2]], dim=1)
            else:
                module.w2_weight.data[0, 0, 0] = 7
            with self.subTest(), self.assertRaisesRegex(RuntimeError, "differs_from_checkpoint"):
                self.inspect(module)

    def test_wrong_map_or_shape_is_rejected(self):
        module = self.module()
        module.expert_map[0] = -1
        with self.assertRaisesRegex(RuntimeError, "not_local"):
            self.inspect(module)
        module = self.module()
        module.w2_weight.data = module.w2_weight.data.transpose(1, 2).contiguous()
        with self.assertRaisesRegex(RuntimeError, "shape_or_stride"):
            self.inspect(module)

    def test_bad_digest_coverage_is_rejected_before_tensor_reads(self):
        with self.assertRaisesRegex(ValueError, "three_checkpoint"):
            rpc.inspect_buffers(None, self.payload["plans"][0], {})

    def test_content_failure_still_exposes_observed_hashes_for_persistent_diagnostics(self):
        observed = []
        module = self.module()
        module.w2_weight.data[0, 0, 0] = 9
        with self.assertRaisesRegex(RuntimeError, "differs_from_checkpoint"):
            rpc.inspect_buffers(module, self.payload["plans"][0], self.payload["expected"][0],
                                on_observation=observed.append)
        self.assertEqual(len(observed), 1)
        self.assertNotEqual(observed[0]["projection_digests"], observed[0]["expected_checkpoint_digests"])

    def test_production_worker_RPC_never_treats_CPU_fixture_as_GPU_worker(self):
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=2,
            data_parallel_rank=0, tensor_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=True, enable_eplb=False), model_config=NS(quantization=None)),
            device=torch.device("cpu"))
        with self.assertRaisesRegex(RuntimeError, "EP2_CUDA"):
            rpc.LayoutWorkerExtension.spotserve_ep2_loaded_expert_layout(worker, self.payload)

    def test_mocked_worker_backend_failure_persists_raw_evidence_before_raising(self):
        # CUDA identity and model are explicitly fake; only failure persistence
        # executes here, never a GPU operation or a successful native capture.
        out = Path(self.temp.name) / "worker-result"
        out.mkdir()
        payload = dict(self.payload, output_dir=str(out))
        device = NS(type="cuda")
        buffers, imported = BackendGuardTests().module()
        buffers.w13_weight, buffers.w2_weight = NS(device=device), NS(device=device)
        buffers.expert_map = NS(device=device, detach=lambda: NS(cpu=lambda: NS(tolist=lambda: [0] * 60)))
        buffers.quant_method.flashinfer_cutlass_moe_enabled = True
        model_cls = type("Qwen2MoeForCausalLM", (), {
            "named_modules": lambda self: [("model.layers.0.mlp.experts", buffers)]})
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=2,
            data_parallel_rank=0, tensor_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=True, enable_eplb=False), model_config=NS(quantization=None)),
            device=device, get_model=lambda: model_cls())
        with patch.object(torch.cuda, "device_count", return_value=1), \
                patch("inspect_qwen_runtime_contract.inspect", return_value=source_report()), \
                patch.object(rpc, "PERSONAL_RESULTS", Path(self.temp.name)), \
                patch.object(rpc, "_allocation", return_value={"explicit_mock": True}), \
                patch.dict(sys.modules, {imported.__name__: imported}), \
                patch.object(rpc, "_platform_observation", return_value=cuda_platform()), \
                patch.object(torch.cuda, "synchronize", side_effect=AssertionError("no GPU work")):
            with self.assertRaisesRegex(RuntimeError, "flashinfer_cutlass_moe_enabled"):
                rpc.LayoutWorkerExtension.spotserve_ep2_loaded_expert_layout(worker, payload)
        record = json.loads((out / "loaded-layout-worker-0.json").read_text())
        self.assertIn("flashinfer_cutlass_moe_enabled", record["error"])
        self.assertTrue(record["backend_observed"]["flashinfer_cutlass_moe_enabled"])
        self.assertEqual(record["backend_guard"]["failed_checks"], ["flashinfer_cutlass_moe_enabled"])
        self.assertEqual(record["backend_guard"]["observed"]["rocm_aiter_moe_enabled"],
                         dict(present=True, python_type="NoneType", value=None))
        self.assertIn("allocations", record)

    def test_mocked_worker_profile_change_stops_before_model_access_and_persists_source(self):
        out = Path(self.temp.name) / "changed-profile"
        out.mkdir()
        payload = dict(self.payload, output_dir=str(out))
        def forbidden():
            raise AssertionError("model access before source approval")
        worker = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=2,
            data_parallel_rank=0, tensor_parallel_size=1, pipeline_parallel_size=1,
            enable_expert_parallel=True, enable_eplb=False), model_config=NS(quantization=None)),
            device=NS(type="cuda"), get_model=forbidden)
        with patch.object(torch.cuda, "device_count", return_value=1), \
                patch("inspect_qwen_runtime_contract.inspect", return_value=source_report(
                    runner.sources.UPSTREAM_PROFILE)) as inspect, \
                patch.object(rpc, "PERSONAL_RESULTS", Path(self.temp.name)):
            with self.assertRaisesRegex(RuntimeError, "GPU_worker_loader_source_not_pinned"):
                rpc.LayoutWorkerExtension.spotserve_ep2_loaded_expert_layout(worker, payload)
        inspect.assert_called_once_with(allowed_profiles=(runner.sources.PATCHED_PROFILE,))
        record = json.loads((out / "loaded-layout-worker-0.json").read_text())
        self.assertEqual(record["capture_phase"], "loader_source")
        self.assertEqual(record["loader_source_report"]["matched_source_profile"],
                         runner.sources.UPSTREAM_PROFILE)
        self.assertIn("GPU_worker_loader_source_not_pinned", record["error"])


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_named_JSON_RPC_routes_both_real_core_slots(self):
        calls = []
        async def call(utility, method, timeout, args, kwargs, *, engine):
            calls.append((utility, method, args, engine))
            return [{"rank": (0 if engine == b"core0" else 1)}]
        client = NS(core_engines=[b"core0", b"core1"], engine_ranks_managed=[0, 1],
                    _call_utility_async=call)
        payload = dict(revision=rpc.REVISION, epoch="epoch")
        rows = await rpc.engine_layout(client, payload)
        self.assertEqual([r["rank"] for r in rows], [0, 1])
        self.assertEqual({c[3] for c in calls}, {b"core0", b"core1"})
        self.assertTrue(all(c[1] == rpc.METHOD and c[2] == (payload,) for c in calls))

    async def test_oversized_or_non_JSON_payload_never_calls_GPU_RPC(self):
        for payload in ({"data": "x" * 131073}, {"data": object()}):
            with self.subTest(), self.assertRaises((ValueError, TypeError)):
                await rpc.engine_layout(None, payload)


def cuda_platform():
    # Explicit fake CUDA/platform facts for CPU guard tests, not GPU evidence.
    return dict(platform_is_cuda=True, platform_is_rocm=False, torch_cuda_version="12.8",
                torch_hip_version=None, buffer_device_type="cuda")


class BackendGuardTests(unittest.TestCase):
    def module(self, rank=0):
        class ExplicitMockUnquantizedMethod:
            rocm_aiter_moe_enabled = None
            rocm_aiter_fused_experts = None
            flashinfer_cutlass_moe_enabled = False
        import_name = "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"
        imported = ModuleType(import_name)
        imported.UnquantizedFusedMoEMethod = ExplicitMockUnquantizedMethod
        module = NS(quant_method=ExplicitMockUnquantizedMethod(), quant_config=None,
            global_num_experts=60, enable_eplb=False, num_fused_shared_experts=0,
            moe_parallel_config=NS(tp_size=1, ep_size=2, dp_size=2, tp_rank=0, ep_rank=rank,
                dp_rank=rank, use_ep=True, all2all_backend="allgather_reducescatter"),
            moe_config=NS(has_bias=False, is_lora_enabled=False, is_act_and_mul=True,
                num_experts=60, num_local_experts=30))
        return module, imported

    def test_plain_config_guard_records_flags_not_kernel_execution_proof(self):
        module, imported = self.module()
        with patch.dict(sys.modules, {imported.__name__: imported}), \
                patch.object(rpc, "_platform_observation", return_value=cuda_platform()):
            row = rpc._backend(module, 0)
        self.assertFalse(row["flashinfer_cutlass_moe_enabled"])
        self.assertIn("not_a_kernel_execution", row["note"])

    def test_unknown_reordered_quantized_or_wrong_parallel_state_is_rejected(self):
        mutations = [lambda m: setattr(m.quant_method, "flashinfer_cutlass_moe_enabled", True),
            lambda m: setattr(m.quant_method, "rocm_aiter_moe_enabled", True),
            lambda m: setattr(m, "quant_config", "quantized"),
            lambda m: setattr(m, "enable_eplb", True),
            lambda m: setattr(m.moe_parallel_config, "dp_size", 1),
            lambda m: setattr(m.moe_parallel_config, "ep_rank", 1),
            lambda m: setattr(m.moe_config, "is_lora_enabled", True)]
        for mutation in mutations:
            module, imported = self.module()
            mutation(module)
            with self.subTest(), patch.dict(sys.modules, {imported.__name__: imported}), \
                    patch.object(rpc, "_platform_observation", return_value=cuda_platform()):
                with self.assertRaisesRegex(RuntimeError, "unsupported_active"):
                    rpc._backend(module, 0)


class FakeRay(baseline.FakeRay):
    __version__ = "2.58.0"

    def remote(self, *args, **options):
        def wrap(cls):
            return Remote(self, cls.__name__, options)
        return wrap(args[0]) if args else wrap

    def nodes(self):
        rows = super().nodes()
        if self.fault == "worker_after_layout" and "layout_capture" in self.events:
            rows = [n for n in rows if n["NodeID"] != "node1"]
        return rows

    def kill(self, actor, **kwargs):
        if self.fault == "cleanup_loss":
            raise ConnectionError("fake_Ray_connection_lost")
        return super().kill(actor, **kwargs)


class Remote(baseline.Remote):
    def options(self, **kwargs):
        return Remote(self.ray, self.label, {**self.settings, **kwargs})

    def remote(self, *args):
        actor = super().remote(*args)
        if self.label == "Probe":
            old = actor.inspect_worker
            actor.inspect_worker = lambda *a: dict(old(*a), loader_source_report=(
                {"status": "blocked"} if self.ray.fault == "worker_source" else source_report(
                    runner.sources.UPSTREAM_PROFILE if self.ray.fault == "worker_profile_changed"
                    else runner.sources.PATCHED_PROFILE)))
        if self.label == "Frontend":
            actor.layout_records = NS(remote=lambda p: baseline.Ref(lambda: self.capture(actor, p)))
        return actor

    def capture(self, actor, payload):
        self.ray.events.append("layout_capture")
        if self.ray.fault in ("SIGTERM", "SIGINT"):
            signal.getsignal(getattr(signal, self.ray.fault))(getattr(signal, self.ray.fault), None)
        if self.ray.fault == "layout_RPC_failure":
            raise RuntimeError("injected_layout_RPC_failure")
        rows = valid_rows(payload, actor.engine_topology(payload["epoch"])["ranks"])
        if self.ray.fault == "projection_mismatch":
            rows[0]["projection_digests"] = {}
        if self.ray.fault == "loaded_profile_changed":
            rows[0]["loader_source_report"] = source_report(runner.sources.UPSTREAM_PROFILE)
        return rows


class LifecycleTests(unittest.TestCase):
    def run_job(self, fault=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, saved, reference = metadata_payload(root)
            ray = FakeRay(fault)
            scheduling = NS(NodeAffinitySchedulingStrategy=lambda **kw: kw,
                            PlacementGroupSchedulingStrategy=lambda **kw: kw)
            metadata = json.loads(saved.read_text())
            # Driver's real-geometry gate is explicitly mocked. Payloads and
            # tensor helpers remain tiny CPU fixtures, not real checkpoint data.
            metadata["geometry"].update(hidden_size=2048, moe_intermediate_size=1408)
            def payload_for(model, saved, layer, epoch):
                result = copy.deepcopy(reference)
                result["epoch"] = epoch
                if fault == "checkpoint_changed" and "layout_capture" in ray.events:
                    result["expected"][0][next(iter(result["expected"][0]))] = "0" * 64
                return result
            def terminate_fast(ray, actors):
                return old_terminate(ray, actors, timeout_s=.01, pause=lambda _: None)
            old_terminate = runtime.terminate_actors
            def sources(on_report=None):
                report = {"status": "blocked"} if fault == "head_source" else source_report()
                if on_report is not None:
                    on_report(report)
                if fault == "head_source":
                    raise RuntimeError("installed_loader_source_gate_blocked_before_model_load")
                return source_report()
            with patch.dict(sys.modules, {"ray": ray, "ray.util.scheduling_strategies": scheduling}), \
                    patch.object(runner, "PERSONAL_RESULTS", root), \
                    patch.object(runner, "verify_payload", return_value={}), \
                    patch.object(runner, "source_check", side_effect=sources), \
                    patch.object(runner, "load_metadata", return_value=metadata), \
                    patch.object(runner, "payload_for", side_effect=payload_for), \
                    patch.object(runner, "terminate_actors", side_effect=terminate_fast), \
                    patch.object(runtime, "terminate_actors", side_effect=terminate_fast), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--model", str(model), "--metadata-report", str(saved),
                    "--output-dir", str(root / "result"), "--expected-head-node-id", "head", *extra])
            state = json.loads((root / "result/qwen-ep2-layout-state.json").read_text())
            return code, state, ray

    def test_single_load_source_gates_no_generation_no_NIXL_no_rebinding_and_cleanup(self):
        code, state, ray = self.run_job()
        self.assertEqual(code, 0, state.get("traceback"))
        self.assertEqual(state["status"], runner.PASS)
        self.assertEqual(ray.events.count("create_initial_PG"), 1)
        self.assertEqual(ray.events.count("start_EP2"), 1)
        self.assertEqual(ray.events.count("layout_capture"), 1)
        self.assertLess(ray.events.index("remove_PG"), ray.events.index("start_EP2"))
        self.assertNotIn("measure", ray.events)
        self.assertNotIn("export_install", ray.events)
        self.assertTrue(state["cleanup_confirmed"])
        self.assertTrue(state["native_cleanup"]["confirmed"])
        self.assertEqual(state["native_cleanup"]["actors"]["actor_death_observed"], 2)
        for key in ("formal_ready", "active_model_rebound", "runtime_rebinding_verified",
                    "native_inference_verified", "weight_migration_verified", "gpu_transition_verified"):
            self.assertFalse(state[key])

    def test_head_source_mismatch_stops_before_Ray_GPU_reservation_or_model_load(self):
        code, state, ray = self.run_job("head_source")
        self.assertEqual(code, 2)
        self.assertNotIn("init_auto", ray.events)
        self.assertNotIn("create_initial_PG", ray.events)
        self.assertFalse(state["native_model_load_verified"])

    def test_wrong_head_or_GPU_conflict_stops_before_PG(self):
        for fault, extra in ((None, ("--expected-head-node-id", "wrong")), ("conflict", ())):
            code, state, ray = self.run_job(fault, extra)
            self.assertEqual(code, 2)
            self.assertNotIn("create_initial_PG", ray.events)

    def test_worker_source_or_storage_gate_stops_before_model_load(self):
        for fault in ("worker_source", "worker_profile_changed", "storage_mismatch"):
            code, state, ray = self.run_job(fault)
            self.assertEqual(code, 2)
            self.assertNotIn("start_EP2", ray.events)
            self.assertTrue(state["cleanup_confirmed"])

    def test_startup_failure_has_no_reload_and_reconciles_owned_native_resources(self):
        code, state, ray = self.run_job("startup_failure")
        self.assertEqual(code, 2)
        self.assertEqual(ray.events.count("start_EP2"), 1)
        self.assertTrue(state["native_cleanup"]["confirmed"])

    def test_bad_layout_RPC_hash_checkpoint_or_lost_worker_never_passes(self):
        for fault in ("layout_RPC_failure", "projection_mismatch", "checkpoint_changed", "worker_after_layout",
                      "loaded_profile_changed"):
            code, state, ray = self.run_job(fault)
            self.assertEqual(code, 2, fault)
            self.assertFalse(state["selected_loaded_layout_verified"])
            self.assertEqual(ray.events.count("start_EP2"), 1)
            self.assertTrue(state["cleanup_confirmed"])

    def test_SIGTERM_SIGINT_save_reason_without_retry(self):
        for fault in ("SIGTERM", "SIGINT"):
            code, state, ray = self.run_job(fault)
            self.assertEqual(code, 2)
            self.assertIn(fault, state["stop_reason"])
            self.assertTrue(state["cleanup_confirmed"])
            self.assertEqual(ray.events.count("start_EP2"), 1)

    def test_Ray_cleanup_loss_is_not_reported_as_confirmed_or_successful(self):
        code, state, _ = self.run_job("cleanup_loss")
        self.assertEqual(code, 2)
        self.assertTrue(state["cleanup_unconfirmed"])
        self.assertTrue(state["cleanup_errors"])


class PackagingTests(unittest.TestCase):
    def test_r3_revision_profiles_and_payload_gate_reject_prior_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "layout.tar.gz"
            package(output)
            root = Path(tmp) / "payload"
            root.mkdir()
            with tarfile.open(output) as tf:
                tf.extractall(root, filter="data")
            manifest_path = root / "payload-manifest.json"
            manifest = json.loads(manifest_path.read_text())
            self.assertEqual(manifest["revision"], "qwen_EP2_loaded_expert_layout_probe_r3")
            self.assertEqual(manifest["backend_guard_revision"], rpc.BACKEND_GUARD_REVISION)
            self.assertEqual(manifest["loader_source_profiles"], list(rpc.SOURCE_PROFILES))
            with patch.object(runner, "__file__", str(root / "run_qwen_ep2_layout_probe.py")):
                self.assertEqual(runner.verify_payload(), manifest["sha256"])
                for revision in ("qwen_EP2_loaded_expert_layout_probe_r1", "qwen_EP2_loaded_expert_layout_probe_r2"):
                    manifest["revision"] = revision
                    manifest_path.write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(RuntimeError, "wrong_layout_probe_payload_revision"):
                        runner.verify_payload()

    def test_archive_hashes_imports_and_no_site_dry_run_without_model_or_GPU(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "layout.tar.gz"
            report = package(output)
            self.assertEqual(report["sha256"], hashlib.sha256(output.read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                package(output)
            extracted = Path(tmp) / "payload"
            extracted.mkdir()
            with tarfile.open(output) as tf:
                self.assertTrue(all(m.isfile() and Path(m.name).name == m.name for m in tf.getmembers()))
                tf.extractall(extracted, filter="data")
            manifest = json.loads((extracted / "payload-manifest.json").read_text())
            self.assertEqual(manifest["revision"], rpc.REVISION)
            for name, expected in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((extracted / name).read_bytes()).hexdigest(), expected)
            command = [sys.executable, "-S", str(extracted / "run_qwen_ep2_layout_probe.py"),
                "--metadata-report", "/not-read", "--output-dir", "/not-created", "--dry-run"]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            protocol = json.loads(result.stdout)
            self.assertEqual(protocol["maximum_GPU_demand"], 2)
            self.assertEqual(protocol["maximum_engine_loads"], 1)
            self.assertFalse(protocol["formal_ready"])
            self.assertFalse(protocol["automatic_retry"])

    def test_packaged_CPU_inspection_reads_both_experts_without_GPU_imports_or_Image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, saved = fixture(root, real_geometry=True)
            output = root / "layout.tar.gz"
            package(output)
            extracted = root / "payload"
            extracted.mkdir()
            with tarfile.open(output) as tf:
                tf.extractall(extracted, filter="data")
            command = (
                "import builtins,sys; from pathlib import Path; "
                "old=builtins.__import__; blocked={'torch','vllm','ray','nixl'}; "
                "builtins.__import__=lambda name,*a,**k: "
                "(_ for _ in ()).throw(AssertionError('unexpected GPU import:'+name)) "
                "if name.split('.')[0] in blocked else old(name,*a,**k); "
                "sys.path.insert(0,sys.argv[1]); "
                "import run_qwen_ep2_layout_probe as r; "
                "r.PERSONAL_RESULTS=Path(sys.argv[4]); "
                "sys.exit(r.main(['--model',sys.argv[2],'--metadata-report',sys.argv[3],"
                "'--output-dir',sys.argv[4]+'/cpu','--inspect-only']))"
            )
            result = subprocess.run([sys.executable, "-S", "-c", command, str(extracted),
                str(model), str(saved), str(root / "results")], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            state = json.loads((root / "results/cpu/qwen-ep2-layout-state.json").read_text())
            self.assertEqual(state["status"], runner.CPU_PASS)
            self.assertEqual(state["maximum_GPU_demand"], 0)
            self.assertEqual(state["maximum_engine_loads"], 0)
            self.assertFalse(state["GPU_requests_added"])
            self.assertIsNone(state["failure_phase"])
            self.assertNotIn("head_loader_source_report", state)
            self.assertNotIn("ray_head_node_id", state)
            self.assertFalse(state["selected_loaded_layout_verified"])
            self.assertFalse(state["formal_ready"])
            self.assertEqual([p["expert"] for p in state["selection_payload"]["plans"]], [0, 30])
            self.assertEqual(sum(p["selected_bytes"] for p in state["selection_payload"]["plans"]), 34603008)


if __name__ == "__main__":
    unittest.main()
