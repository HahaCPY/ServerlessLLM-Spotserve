"""Orchestration and tiny-checkpoint tests; NOT native EngineCore GPU evidence."""

import ast
import asyncio
import copy
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_native_context_fence_canary.py"
spec = importlib.util.spec_from_file_location("native_context_canary_test_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)
FIXTURE = Path(os.environ.get("SPOTSERVE_PINNED_SOURCE_FIXTURE", "/nonexistent"))

try:
    import torch
except ImportError:
    torch = None


class FakeEngine:
    def __init__(self, *, fault=None):
        self.engine_core = self
        self.gate, self.live = asyncio.Event(), asyncio.Event()
        self.gate.set()
        self.live.set()
        self.requests, self.fault = {}, fault
        self.resume_count, self.frozen, self.state_calls = 0, False, 0

    async def generate(self, prompt, params, request_id, **kwargs):
        assert kwargs == {"data_parallel_rank": 0}
        if self.fault == "early_error" and request_id.endswith("paused"):
            raise RuntimeError("original_native_generation_error")
        await self.gate.wait()
        request = {"prompt": list(prompt["prompt_token_ids"]), "output": []}
        self.requests[request_id] = request
        try:
            for index in range(params.max_tokens):
                await asyncio.sleep(.001)
                await self.live.wait()
                token = index + 100
                if self.fault == "mismatch" and request_id.endswith("paused") and index == 10:
                    token += 1
                request["output"].append(token)
                yield NS(outputs=[NS(token_ids=list(request["output"]))],
                         finished=index + 1 == params.max_tokens)
        finally:
            self.requests.pop(request_id, None)

    def snapshots(self):
        self.state_calls += 1
        requests = []
        for name, value in self.requests.items():
            tokens = value["prompt"] + value["output"]
            requests.append({
                "request_id": name, "source_object_id": id(value), "status": "RUNNING",
                "all_token_ids": tokens, "output_token_ids": list(value["output"]),
                "num_computed_tokens": len(tokens) - 1, "pending_token_ids": tokens[-1:],
                "kv_block_ids": [] if self.fault == "no_kv" else [[7, 8]],
            })
        if self.fault == "no_live_request":
            requests = []
        rows = []
        for rank in range(4):
            snapshot = {
                "geometry": [4, 1, 1, rank, False],
                "requests": requests if rank == 0 else [],
                "scheduler_object_id": 100 + rank, "kv_manager_object_id": 200 + rank,
                "executor_object_id": 300 + rank,
            }
            digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
            if self.fault == "changed_metadata" and self.state_calls > 1:
                digest = "changed"
            rows.append({"dp_rank": rank, "status": "frozen", "source_snapshot": snapshot,
                         "metadata_digest": digest})
        return rows[:3] if self.fault == "missing_core" else rows


class FakeFence:
    def __init__(self, client, transaction_id, timeout_s):
        self.client = client

    async def pause(self):
        self.client.live.clear()
        if self.client.fault != "admission_not_closed":
            self.client.gate.clear()
        self.client.frozen = True
        return {"status": "source_frozen", "cores": self.client.snapshots()}

    async def _all(self, method, deadline):
        assert method == "get_context_fence_state"
        return self.client.snapshots()

    async def resume_source(self):
        self.client.resume_count += 1
        self.client.frozen = False
        self.client.gate.set()
        self.client.live.set()
        return {"status": "source_resumed"}


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, fault=None):
        self.engine = FakeEngine(fault=fault)
        return await driver.exercise(
            self.engine, lambda count: NS(max_tokens=count), fence_factory=FakeFence,
            token_count=16, pause_after=2, hold_s=.005, timeout_s=2,
        )

    async def test_reference_pause_hold_resume_exact_tokens_and_reopened_admission(self):
        result = await self.run_case()
        self.assertEqual(result["baseline_token_ids"], result["resumed_token_ids"])
        self.assertEqual(result["reference_output_tokens"], 16)
        self.assertEqual(result["admission_reopened_output_tokens"], 8)
        self.assertEqual(self.engine.resume_count, 1)
        self.assertEqual(self.engine.requests, {})
        self.assertTrue(result["native_tiny_pause_resume_passed"])
        self.assertTrue(result["source_kv_metadata_stable"])
        for name in ("native_kv_tensor_bytes_verified", "kv_recovery_verified",
                     "target_owned_kv_ack", "resize_committed", "formal_ready"):
            self.assertFalse(result[name])

    async def test_missing_live_request_is_inconclusive_not_a_pass(self):
        with self.assertRaisesRegex(RuntimeError, "one_live_request"):
            await self.run_case("no_live_request")
        self.assertEqual(self.engine.resume_count, 0)
        self.assertTrue(self.engine.frozen)

    async def test_missing_native_kv_metadata_is_not_a_pass(self):
        with self.assertRaisesRegex(RuntimeError, "kv_metadata_invalid"):
            await self.run_case("no_kv")
        self.assertEqual(self.engine.resume_count, 0)

    async def test_incomplete_rank_coverage_cannot_pass(self):
        with self.assertRaisesRegex(RuntimeError, "incomplete_core_coverage"):
            await self.run_case("missing_core")
        self.assertEqual(self.engine.resume_count, 0)

    async def test_metadata_mutation_fails_closed_without_automatic_resume(self):
        with self.assertRaisesRegex(RuntimeError, "metadata_changed"):
            await self.run_case("changed_metadata")
        self.assertEqual(self.engine.resume_count, 0)
        self.assertEqual(self.engine.requests, {})

    async def test_new_admission_reaching_source_during_hold_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "metadata_changed"):
            await self.run_case("admission_not_closed")
        self.assertEqual(self.engine.resume_count, 0)

    async def test_token_mismatch_is_not_fixed_by_relaxing_an_oracle(self):
        with self.assertRaisesRegex(RuntimeError, "token_mismatch_at_10"):
            await self.run_case("mismatch")
        self.assertEqual(self.engine.resume_count, 1)
        self.assertEqual(self.engine.requests, {})

    async def test_early_generation_error_is_reported_without_masking_it_as_a_timeout(self):
        with self.assertRaisesRegex(RuntimeError, "original_native_generation_error"):
            await self.run_case("early_error")
        self.assertEqual(self.engine.resume_count, 0)

    async def test_invalid_core_snapshot_pending_token_boundary_is_rejected(self):
        engine = FakeEngine()
        prompt = [1, 2]
        engine.requests["one"] = {"prompt": prompt, "output": [3]}
        frozen = {"status": "source_frozen", "cores": engine.snapshots()}
        broken = copy.deepcopy(frozen)
        broken["cores"][0]["source_snapshot"]["requests"][0]["pending_token_ids"] = [999]
        with self.assertRaisesRegex(RuntimeError, "prefix_or_kv"):
            driver.validate_frozen(broken, prompt, 16)


class ScopeTests(unittest.TestCase):
    def test_dry_run_needs_no_ray_vllm_model_or_output_directory(self):
        with tempfile.TemporaryDirectory(prefix="native-context-dry-") as tmp:
            output = Path(tmp) / "must-not-exist"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output-dir", str(output), "--dry-run"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            row = json.loads(result.stdout)
            self.assertEqual(row["status"], "dry_run_not_executed")
            self.assertEqual((row["dp"], row["ep"]), (4, 4))
            self.assertEqual(row["checkpoint_kind"], "synthetic_cpu_generated_qwen2_moe")
            self.assertFalse(row["formal_ready"])
            self.assertFalse(row["kv_recovery_verified"])

    def test_invalid_timeouts_fail_before_creating_any_output(self):
        with tempfile.TemporaryDirectory(prefix="native-context-bad-") as tmp:
            output = Path(tmp) / "must-not-exist"
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--output-dir", str(output),
                 "--startup-timeout-s", "nan", "--dry-run"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(result.returncode, 2)
            self.assertFalse(output.exists())

    def test_source_never_patches_installed_packages_or_enables_formal_gate(self):
        source = SCRIPT.read_text()
        self.assertNotIn("sys.path.insert", source)
        self.assertNotIn('HELPER, "--apply"', source)
        self.assertNotIn("scale_elastic_ep(", source)
        self.assertIn('HELPER, "--check"', source)
        self.assertIn('max_restarts=0', source)
        self.assertIn('max_retries=0', source)
        self.assertFalse(driver.protocol()["formal_ready"])

    @unittest.skipUnless(
        (FIXTURE / "arg_utils.py").is_file(),
        "pinned vLLM source fixture required",
    )
    def test_all_engine_keywords_exist_in_the_pinned_vllm_0112_api(self):
        import ast
        source = ast.parse((FIXTURE / "arg_utils.py").read_text())
        fields = set()
        for node in ast.walk(source):
            if isinstance(node, ast.ClassDef) and node.name in ("EngineArgs", "AsyncEngineArgs"):
                fields.update(row.target.id for row in node.body
                              if isinstance(row, ast.AnnAssign) and isinstance(row.target, ast.Name))
        calls = [row for row in ast.walk(ast.parse(SCRIPT.read_text()))
                 if isinstance(row, ast.Call) and isinstance(row.func, ast.Name)
                 and row.func.id == "AsyncEngineArgs"]
        self.assertEqual(len(calls), 1)
        self.assertFalse({keyword.arg for keyword in calls[0].keywords} - fields)
        values = {keyword.arg: keyword.value for keyword in calls[0].keywords}
        self.assertEqual(values["distributed_executor_backend"].value, "ray")


@unittest.skipUnless(torch is not None, "CPU torch required")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self.old_threads)

    def test_checkpoint_includes_attention_shared_and_all_routed_expert_weights(self):
        tensors = driver.checkpoint_tensors()
        self.assertEqual(len(tensors), 79)
        self.assertTrue(all(t.device.type == "cpu" and t.dtype == torch.bfloat16
                            for t in tensors.values()))
        for layer in range(2):
            prefix = f"model.layers.{layer}."
            self.assertEqual(tuple(tensors[prefix + "self_attn.k_proj.weight"].shape), (128, 256))
            self.assertEqual(tuple(tensors[prefix + "mlp.shared_expert_gate.weight"].shape), (1, 256))
            for expert in range(8):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    self.assertIn(prefix + f"mlp.experts.{expert}.{projection}.weight", tensors)
        self.assertFalse(torch.equal(
            tensors["model.layers.0.mlp.experts.0.gate_proj.weight"],
            tensors["model.layers.0.mlp.experts.1.gate_proj.weight"],
        ))
        again = driver.checkpoint_tensors()
        self.assertTrue(all(torch.equal(value, again[name]) for name, value in tensors.items()))

    def test_checkpoint_roundtrip_is_small_exact_and_does_not_replace_existing_model(self):
        with tempfile.TemporaryDirectory(prefix="native-context-model-") as tmp:
            model = Path(tmp) / "tiny"
            result = driver.make_checkpoint(model)
            self.assertEqual(result["tensor_bytes"], 8402432)
            self.assertLess((model / "pytorch_model.bin").stat().st_size, 16 * 1024**2)
            tensors = torch.load(model / "pytorch_model.bin", weights_only=True, map_location="cpu")
            self.assertEqual(len(tensors), 79)
            self.assertEqual(json.loads((model / "config.json").read_text()), driver.MODEL_CONFIG)
            before = driver.file_hash(model / "pytorch_model.bin")
            with self.assertRaises(FileExistsError):
                driver.make_checkpoint(model)
            self.assertEqual(driver.file_hash(model / "pytorch_model.bin"), before)
            for name, expected in result["files"].items():
                self.assertEqual(driver.file_hash(model / name), expected)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "CPU transformers required")
    def test_real_hf_model_loads_all_named_weights_strictly_and_runs_finite_cpu_forward(self):
        with tempfile.TemporaryDirectory(prefix="native-context-hf-") as tmp:
            model = Path(tmp) / "tiny"
            driver.make_checkpoint(model)
            result = driver.validate_checkpoint_cpu(model)
            self.assertTrue(result["strict_state_dict"])
            self.assertTrue(result["finite_cpu_logits"])
            self.assertEqual(result["logits_shape"], [1, 4, 512])
            self.assertFalse(result["gpu_inference_verified"])


@unittest.skipUnless(
    torch is not None
    and (FIXTURE / "default_loader.py").is_file()
    and (FIXTURE / "weight_utils.py").is_file(),
    "CPU torch and pinned vLLM 0.11.2 loader sources required",
)
class LoaderDiscoveryTests(unittest.TestCase):
    """Execute upstream discovery/filter methods, not a rewritten glob policy."""

    @classmethod
    def setUpClass(cls):
        loader_source = ast.parse((FIXTURE / "default_loader.py").read_text())
        loader_class = next(node for node in loader_source.body
                            if isinstance(node, ast.ClassDef)
                            and node.name == "DefaultModelLoader")
        prepare = next(node for node in loader_class.body
                       if isinstance(node, ast.FunctionDef)
                       and node.name == "_prepare_weights")
        utils_source = ast.parse((FIXTURE / "weight_utils.py").read_text())
        filter_weights = next(node for node in utils_source.body
                              if isinstance(node, ast.FunctionDef)
                              and node.name == "filter_files_not_needed_for_inference")

        def unexpected(*args, **kwargs):
            raise AssertionError("local_bin_discovery_must_not_download_or_use_safetensors")

        namespace = {
            "os": os, "glob": glob,
            "SAFE_WEIGHTS_INDEX_NAME": "model.safetensors.index.json",
            "maybe_download_from_modelscope": lambda *args: None,
            "download_weights_from_hf": unexpected,
            "download_safetensors_index_file_from_hf": unexpected,
            "filter_duplicate_safetensors_files": unexpected,
        }
        extracted = ast.Module(body=[filter_weights, prepare], type_ignores=[])
        exec(compile(extracted, "pinned-vllm-0.11.2-local-discovery", "exec"), namespace)
        cls.prepare_weights = staticmethod(namespace["_prepare_weights"])

    def discover(self, model, load_format):
        loader = NS(load_config=NS(load_format=load_format))
        return self.prepare_weights(loader, str(model), None, True, None)

    def test_pt_mode_reproduces_missing_weights_for_generated_bin_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="native-context-pt-repro-") as tmp:
            model = Path(tmp) / "tiny"
            checkpoint = driver.make_checkpoint(model)
            self.assertTrue((model / "pytorch_model.bin").is_file())
            with self.assertRaisesRegex(RuntimeError, "Cannot find any model weights"):
                self.discover(model, "pt")
            folder, files, safetensors = self.discover(model, "auto")
            self.assertEqual(folder, str(model))
            self.assertEqual(files, [str(model / "pytorch_model.bin")])
            self.assertFalse(safetensors)
            self.assertEqual(driver.file_hash(files[0]),
                             checkpoint["files"]["pytorch_model.bin"])

    def test_actual_canary_engine_format_discovers_and_loads_all_generated_weights(self):
        calls = [node for node in ast.walk(ast.parse(SCRIPT.read_text()))
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                 and node.func.id == "AsyncEngineArgs"]
        self.assertEqual(len(calls), 1)
        load_format = ast.literal_eval(next(keyword.value for keyword in calls[0].keywords
                                           if keyword.arg == "load_format"))
        with tempfile.TemporaryDirectory(prefix="native-context-format-") as tmp:
            model = Path(tmp) / "tiny"
            checkpoint = driver.make_checkpoint(model)
            _, files, safetensors = self.discover(model, load_format)
            self.assertEqual(files, [str(model / "pytorch_model.bin")])
            self.assertFalse(safetensors)
            tensors = torch.load(files[0], map_location="cpu", weights_only=True)
            self.assertEqual(len(tensors), checkpoint["tensor_count"])
            self.assertEqual(sum(t.numel() * t.element_size() for t in tensors.values()),
                             checkpoint["tensor_bytes"])


class OwnershipTests(unittest.TestCase):
    def test_tracker_records_only_native_cores_and_unique_names_then_restores_api(self):
        calls = []

        class Core:
            pass

        class ActorClass:
            def __init__(self, options=None):
                self.settings = options or {}

            def options(self, **kwargs):
                return ActorClass({**self.settings, **kwargs})

            def remote(self, **kwargs):
                calls.append((self.settings, kwargs))
                return "actor-handle"

        def remote(*args, **kwargs):
            return ActorClass() if args else lambda cls: ActorClass()

        def group(*args, **kwargs):
            calls.append(kwargs)
            return "group-handle"

        ray = NS(remote=remote, util=NS(placement_group=group))
        with tempfile.TemporaryDirectory(prefix="native-context-owned-") as tmp:
            owner = driver.OwnedResources("owned-test", tmp)
            restore = owner.install(ray, Core)
            try:
                ray.remote(Core).options(num_gpus=1).remote(dp_rank=2)
                ray.util.placement_group([{"GPU": 1}], name="dp_rank_2_unique")
                self.assertEqual(calls[0][0], {
                    "num_gpus": 1, "name": "owned-test-core-2", "namespace": "owned-test",
                })
                self.assertEqual(calls[1]["name"], "owned-test-dp_rank_2_unique")
                ledger = json.loads((Path(tmp) / "owned-resources.json").read_text())
                self.assertEqual(ledger["actors"], ["owned-test-core-2"])
                self.assertEqual(ledger["placement_groups"], ["owned-test-dp_rank_2_unique"])
                with self.assertRaisesRegex(RuntimeError, "unexpected_native_canary_rank"):
                    ray.remote(Core).remote(dp_rank=9)
                with self.assertRaisesRegex(RuntimeError, "unexpected_native_canary_group"):
                    ray.util.placement_group([], name="unrelated-resource")
            finally:
                restore()
            self.assertIs(ray.remote, remote)
            self.assertIs(ray.util.placement_group, group)

    def test_foreign_namespace_or_resource_names_prevent_all_cleanup_mutations(self):
        def forbidden(*args, **kwargs):
            self.fail("must reject the entire ledger before killing any resource")

        ray = NS(kill=forbidden, get_actor=forbidden)
        with tempfile.TemporaryDirectory(prefix="native-context-foreign-") as tmp:
            path = Path(tmp) / "owned-resources.json"
            driver.write_json(path, {"namespace": "other", "actors": [], "placement_groups": []})
            with self.assertRaisesRegex(RuntimeError, "namespace_mismatch"):
                driver.cleanup_owned(ray, tmp, "ours")
            driver.write_json(path, {
                "namespace": "ours", "actors": ["ours-core-0", "unrelated-actor"],
                "placement_groups": [],
            })
            with self.assertRaisesRegex(RuntimeError, "name_mismatch"):
                driver.cleanup_owned(ray, tmp, "ours")


if __name__ == "__main__":
    unittest.main()
