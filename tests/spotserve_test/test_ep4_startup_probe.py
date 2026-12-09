"""CPU-only protocol/tracing/ownership tests; no actual Ray or vLLM imports."""

import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from sllm.backends import startup_probe_trace as tracing


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StartupProbeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ep4-probe-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.probe = load("ep4_probe_test_runner", REPO / "deploy/cscc-ray/run_ep4_startup_probe.py")
        driver = load("ep4_probe_test_driver", REPO / "scripts/run_k8s_moe_f1_f2.py")
        self.source = self.root / "source"
        generated = self.source / "generated/profiles"
        generated.mkdir(parents=True)
        spec = json.loads((REPO / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json").read_text())
        hardware = {"nodes": [{"ray_node_id": str(i), "gpu_count": 1, "worker_ids": [str(i)]}
                               for i in range(8)]}
        self.deploy = driver.base_deploy_config(
            spec, hardware, spec["candidate_shapes"][2], "profile-" + self.probe.LABEL,
            1, self.source / "router.jsonl",
        )
        self.deploy_path = generated / "deploy.json"
        self.probe.write(self.deploy_path, self.deploy)
        self.probe.write(generated / (self.probe.LABEL + "-matrix.json"), {"runs": [{
            "name": "profile-" + self.probe.LABEL + "-short-r1",
            "deploy_config": str(self.deploy_path), "ready_timeout_s": 1800,
        }]})

    def test_source_protocol_and_timeout_are_preserved(self):
        config, timeout = self.probe.source_plan(self.source)
        before = copy.deepcopy(config)
        changed = self.probe.configure_backend(config, [{"node_id": str(i)} for i in range(4)])
        self.assertEqual(config, before)
        self.assertEqual(timeout, 1800)
        allowed = {"worker_cls", "spotserve_target_worker_nodes", "spotserve_reserved_worker_nodes",
                   "spotserve_distributed_node_allocations"}
        self.assertEqual({key for key in changed if changed[key] != before.get(key)}, allowed)
        self.assertEqual(changed["worker_cls"], self.probe.WORKER_CLASS)

    def test_incompatible_dtype_is_rejected(self):
        self.deploy["backend_config"]["torch_dtype"] = "float16"
        self.probe.write(self.deploy_path, self.deploy)
        with self.assertRaisesRegex(ValueError, "torch_dtype"):
            self.probe.source_plan(self.source)

    def test_duplicate_workers_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.probe.configure_backend({}, [{"node_id": "same"}] * 4)

    def test_dry_run_does_not_need_ray_or_edit_source_evidence(self):
        original = self.deploy_path.read_bytes()
        output = self.root / "dry-run"
        result = subprocess.run([
            sys.executable, str(REPO / "deploy/cscc-ray/run_ep4_startup_probe.py"),
            "--source-output-dir", str(self.source), "--output-dir", str(output), "--dry-run",
        ], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        state = self.probe.read(output / "probe-state.json")
        self.assertEqual(state["status"], "dry_run_passed_no_ray")
        self.assertEqual(state["requests_sent"], 0)
        self.assertEqual(original, self.deploy_path.read_bytes())

    def test_trace_preserves_values_exceptions_and_nested_steps(self):
        with contextlib.redirect_stdout(io.StringIO()):
            trace = tracing.StartupTrace(self.root, "test", stack_interval=0)
            obj = SimpleNamespace(f=lambda value: value + 1)
            trace.wrap(obj, "f", "runner.f")
            with trace.step("outer"):
                self.assertEqual(obj.f(4), 5)
            with self.assertRaisesRegex(RuntimeError, "original error"):
                with trace.step("failure"):
                    raise RuntimeError("original error")
            trace.close()
            trace.close()
        rows = [json.loads(line) for line in trace.events_path.read_text().splitlines()]
        nested = next(row for row in rows if row["step"] == "runner.f" and row["event"] == "begin")
        self.assertEqual(nested["active_steps"], ["outer", "runner.f"])
        self.assertTrue(any(row["event"] == "error" and row["step"] == "failure" for row in rows))

    def test_stack_timer_is_bounded_to_trace_lifetime(self):
        with patch.object(tracing.faulthandler, "dump_traceback_later") as arm, \
                patch.object(tracing.faulthandler, "cancel_dump_traceback_later") as cancel, \
                contextlib.redirect_stdout(io.StringIO()):
            trace = tracing.StartupTrace(self.root, "test", stack_interval=120)
            arm.assert_called_once()
            self.assertEqual(arm.call_args.args, (120,))
            self.assertTrue(arm.call_args.kwargs["repeat"])
            trace.close()
            cancel.assert_called_once()

    def test_probe_environment_is_forwarded_without_other_values(self):
        envs = SimpleNamespace(environment_variables={"existing": lambda: "original"})
        with patch.dict(os.environ, {key: key + "-value" for key in tracing.PROBE_ENV_KEYS}):
            tracing.forward_probe_environment(envs)
            for key in tracing.PROBE_ENV_KEYS:
                self.assertEqual(envs.environment_variables[key](), key + "-value")
            self.assertEqual(envs.environment_variables["existing"](), "original")

    def fake_ray(self):
        calls = []
        class ActorClass:
            def __init__(self, options=None):
                self.settings = options or {}
            def options(self, **kwargs):
                return ActorClass(kwargs)
            def remote(self, *args, **kwargs):
                return {"options": self.settings, "args": args, "kwargs": kwargs}
        ray = SimpleNamespace(
            remote=lambda *args, **kwargs: ActorClass(),
            util=SimpleNamespace(placement_group=lambda *args, **kwargs: calls.append((args, kwargs))),
        )
        return ray, calls

    def test_only_engine_actors_are_named_and_scheduling_is_preserved(self):
        ray, _ = self.fake_ray()
        core, unrelated = type("Core", (), {}), type("Other", (), {})
        original_remote = ray.remote
        owner = self.probe.OwnedResources("ep4-probe-test", self.root / "owned.json")
        restore = owner.install(ray, core)
        row = ray.remote(core).options(scheduling_strategy="original-bundle").remote(dp_rank=2)
        self.assertEqual(row["options"], {
            "scheduling_strategy": "original-bundle", "name": "ep4-probe-test-core-2",
            "namespace": "ep4-probe-test",
        })
        self.assertEqual(ray.remote(unrelated).remote()["options"], {})
        restore()
        self.assertIs(ray.remote, original_remote)
        self.assertEqual(owner.data["actors"], ["ep4-probe-test-core-2"])

    def test_placement_names_are_scoped_without_changing_bundles(self):
        ray, calls = self.fake_ray()
        owner = self.probe.OwnedResources("ep4-probe-test", self.root / "owned.json")
        restore = owner.install(ray, type("Core", (), {}))
        bundles = [{"GPU": 1, "node:10.0.0.1": 0.001}, {"CPU": 1}]
        ray.util.placement_group(bundles, name="dp_rank_0_uuid", strategy="PACK")
        self.assertEqual(calls, [((bundles,), {"name": "ep4-probe-test-dp_rank_0_uuid", "strategy": "PACK"})])
        restore()

    def test_cleanup_refuses_a_foreign_namespace(self):
        self.probe.write(self.root / "owned-resources.json", {
            "namespace": "someone-else", "actors": [], "placement_groups": [],
        })
        util = ModuleType("ray.util")
        util.get_placement_group = lambda name: self.fail("lookup")
        util.remove_placement_group = lambda group: self.fail("remove")
        with patch.dict(sys.modules, {"ray": ModuleType("ray"), "ray.util": util}):
            with self.assertRaisesRegex(RuntimeError, "namespace mismatch"):
                self.probe.cleanup_owned(None, self.root, "ep4-probe-test")

    def test_worker_instrumentation_calls_the_original_methods(self):
        gpu = ModuleType("vllm.v1.worker.gpu_worker")
        gpu.kernel_warmup = lambda worker: "kernel-result"

        class Worker:
            def __init__(self, sentinel):
                self.parallel_config = SimpleNamespace(data_parallel_rank=3, data_parallel_size=4)
                self.sentinel = sentinel
            def init_device(self):
                self.model_runner = SimpleNamespace(_dummy_run=lambda *a, **k: (a, k))
                return "device-result"
            def load_model(self):
                return "load-result"
            def determine_available_memory(self):
                return 123
            def initialize_from_config(self, config):
                return config
            def compile_or_warm_up_model(self):
                gpu.kernel_warmup(self)
                return self.model_runner._dummy_run(num_tokens=16, skip_eplb=True)
            def shutdown(self):
                return "shutdown-result"

        gpu.Worker = Worker
        worker_pkg = ModuleType("vllm.v1.worker")
        worker_pkg.gpu_worker = gpu
        modules = {name: ModuleType(name) for name in ("vllm", "vllm.v1")}
        modules.update({"vllm.v1.worker": worker_pkg, "vllm.v1.worker.gpu_worker": gpu})
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {
            "SLLM_EP4_PROBE_DIR": str(self.root), "SLLM_EP4_PROBE_STACK_INTERVAL_S": "0",
        }), contextlib.redirect_stdout(io.StringIO()):
            module = load("instrumented_worker_test", REPO / "sllm/backends/vllm_startup_probe.py")
            worker = module.InstrumentedWorker("original-argument")
            self.assertEqual(worker.sentinel, "original-argument")
            self.assertEqual(worker.init_device(), "device-result")
            self.assertEqual(worker.load_model(), "load-result")
            self.assertEqual(worker.determine_available_memory(), 123)
            sentinel = object()
            self.assertIs(worker.initialize_from_config(sentinel), sentinel)
            self.assertEqual(worker.compile_or_warm_up_model(), ((), {"num_tokens": 16, "skip_eplb": True}))
            self.assertEqual(worker.shutdown(), "shutdown-result")
        rows = [json.loads(line) for line in worker._startup_trace.events_path.read_text().splitlines()]
        self.assertTrue(any(row["step"] == "worker.kernel_warmup" for row in rows))
        self.assertTrue(any(row["step"] == "runner._dummy_run" and row["dp_rank"] == 3 for row in rows))


if __name__ == "__main__":
    unittest.main()
