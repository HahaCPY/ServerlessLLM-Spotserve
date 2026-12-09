"""Composition/dry-run tests; no GPU canary has run for this new code."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_native_joint_topology_probe.py"
spec = importlib.util.spec_from_file_location("native_joint_test_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(driver)


class JointNativeStaticTests(unittest.TestCase):
    def test_dry_run_no_write_explicit_port_and_no_global_harness_leak(self):
        with tempfile.TemporaryDirectory(prefix="native-joint-dry-") as tmp:
            output = Path(tmp) / "not-created"
            result = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output),
                                     "--control-port", "29682", "--dry-run"],
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            protocol = json.loads(result.stdout)
            self.assertEqual(protocol["active_engine_ep_size"], 4)
            self.assertEqual(protocol["probe_target_size"], 3)
            self.assertEqual(protocol["control_port"], 29682)
            self.assertFalse(protocol["candidate_forward_tested"])
            self.assertFalse(protocol["formal_ready"])
        before = {key: getattr(driver.native, key) for key in (
            "MODEL_CONFIG", "protocol", "installed_support", "NativeFrontend", "PASS")}
        with redirect_stdout(io.StringIO()):
            driver.main(["--output-dir", "/tmp/unused-joint-dry-run", "--dry-run"])
        for key, value in before.items():
            self.assertIs(getattr(driver.native, key), value)
        self.assertEqual(driver.CONTROL_PORT, 29681)

    def test_invalid_control_port_is_rejected_without_running_native_main(self):
        with patch.object(driver.native, "main") as native:
            with self.assertRaises(SystemExit):
                driver.main(["--control-port", "0", "--output-dir", "/tmp/not-created", "--dry-run"])
        native.assert_not_called()


class JointNativeSourceReportTests(unittest.TestCase):
    def test_worker_compares_joint_scope_not_inherited_base_scope(self):
        base = {"status": "source_support_present_runtime_unverified"}
        joint = {"status": "joint_probe_source_present_runtime_unverified", "digest": "expected"}
        original = {"node_id": "fake-node", "gpu_uuid": "fake-gpu", "support": base}
        with patch.object(driver.stage, "_BASE_INSPECT", return_value=original), \
                patch.object(driver, "installed_support", return_value=joint), \
                patch.object(Path, "read_text", return_value=json.dumps({"source_support": joint})):
            report = driver.inspect_worker("/unused/tiny-model", {})
        self.assertEqual(report["support"], joint)
        self.assertEqual(report["base_context_support"], base)
        self.assertEqual(original["support"], base)

    def test_worker_still_rejects_different_joint_sources(self):
        expected = {"status": "joint_probe_source_present_runtime_unverified", "digest": "expected"}
        other = {**expected, "digest": "different"}
        with patch.object(driver.stage, "_BASE_INSPECT", return_value={"support": {}}), \
                patch.object(driver, "installed_support", return_value=other), \
                patch.object(Path, "read_text", return_value=json.dumps({"source_support": expected})):
            with self.assertRaisesRegex(RuntimeError, "joint_probe_worker_source_differs_from_head"):
                driver.inspect_worker("/unused/tiny-model", {})

    @unittest.skipUnless(importlib.util.find_spec("cloudpickle"), "requires cloudpickle for fresh-process serialization")
    def test_fresh_process_worker_does_not_inherit_driver_checker_override(self):
        import cloudpickle

        # Serialize by value as the entrypoint's __main__ function, with imported
        # harness modules still referenced by name. No Ray cluster or GPU starts.
        with patch.object(driver.native, "installed_support", driver.installed_support):
            payload = cloudpickle.dumps(driver.inspect_worker)
        child = r'''
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
import cloudpickle
sys.path.insert(0, sys.argv[1])
inspect = cloudpickle.loads(sys.stdin.buffer.read())
import run_native_context_fence_canary as native
def fake_run(args, **kwargs):
    status = ("joint_probe_source_present_runtime_unverified"
              if Path(args[1]).name == "joint_topology_probe_image.py"
              else "source_support_present_runtime_unverified")
    return NS(returncode=0, stderr="", stdout=json.dumps({
        "status": status, "all_source_checks_passed": True, "formal_ready": False}))
native.subprocess.run = fake_run
ray = ModuleType("ray")
ray.get_runtime_context = lambda: NS(get_node_id=lambda: "fake-node")
ray.util = NS(get_node_ip_address=lambda: "127.0.0.1")
torch = ModuleType("torch")
torch.cuda = NS(is_available=lambda: True, device_count=lambda: 1,
                get_device_properties=lambda index: NS(uuid="fake-gpu", name="fake"))
sys.modules["ray"], sys.modules["torch"] = ray, torch
Path.read_text = lambda self, **kwargs: json.dumps({"source_support": {
    "status": "joint_probe_source_present_runtime_unverified",
    "all_source_checks_passed": True, "formal_ready": False}})
print(json.dumps(inspect("/unused/tiny-model", {})))
'''
        process = subprocess.run([sys.executable, "-c", child, str(SCRIPT.parent)],
                                 input=payload, capture_output=True, timeout=20)
        self.assertEqual(process.returncode, 0, process.stderr.decode())
        report = json.loads(process.stdout)
        self.assertEqual(report["support"]["status"], "joint_probe_source_present_runtime_unverified")
        self.assertEqual(report["base_context_support"]["status"], "source_support_present_runtime_unverified")


class JointNativeFrontendSourceTests(unittest.IsolatedAsyncioTestCase):
    async def test_frontend_reports_joint_support_and_preserves_base_support(self):
        base = {"status": "source_support_present_runtime_unverified"}
        joint = {"status": "joint_probe_source_present_runtime_unverified", "digest": "expected"}
        manifest = {"source_support": joint, "checkpoint_revision": "revision", "control_port": 29681}
        frontend = driver.JointFrontend("/unused", "test-only")
        start = AsyncMock(return_value={"support": base, "engine_ranks_managed": [0, 1, 2, 3]})
        with patch.object(driver.stage._BASE_FRONTEND, "start", start), \
                patch.object(driver, "installed_support", return_value=joint), \
                patch.object(Path, "read_text", return_value=json.dumps(manifest)):
            report = await frontend.start("/unused/tiny-model", ["127.0.0.1"])
        self.assertEqual(report["support"], joint)
        self.assertEqual(report["base_context_support"], base)
        self.assertEqual(frontend.revision, "revision")
        self.assertEqual(report["engine_ranks_managed"], [0, 1, 2, 3])

    async def test_frontend_mismatched_joint_source_never_starts_engine(self):
        expected = {"digest": "expected"}
        start = AsyncMock()
        frontend = driver.JointFrontend("/unused", "test-only")
        with patch.object(driver.stage._BASE_FRONTEND, "start", start), \
                patch.object(driver, "installed_support", return_value={"digest": "different"}), \
                patch.object(Path, "read_text", return_value=json.dumps({"source_support": expected})):
            with self.assertRaisesRegex(RuntimeError, "joint_probe_frontend_source_differs_from_head"):
                await frontend.start("/unused/tiny-model", ["127.0.0.1"])
        start.assert_not_awaited()


class JointNativeOrderTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, fail=False):
        from test_native_context_canary import FakeEngine, FakeFence
        engine, events = FakeEngine(), []
        engine.engine_core.vllm_config = NS(parallel_config=NS(data_parallel_master_ip="127.0.0.1"))
        class Fence(FakeFence):
            def __init__(inner, client, transaction_id, timeout_s=30):
                super().__init__(client, transaction_id, timeout_s=timeout_s)
                inner.transaction_id = transaction_id
            async def pause(inner):
                result = await super().pause()
                events.append("pause")
                return result
            async def resume_source(inner):
                events.append("resume")
                return await super().resume_source()
        class Joint:
            def __init__(inner, fence, spec, **kw):
                self.assertTrue(fence.client.frozen)
                self.assertEqual(spec.target_size, 3)
                self.assertEqual(spec.port, 29681)
            async def run(inner):
                events.append("joined-rollback")
                if fail:
                    raise TimeoutError("joint outcome unknown")
                return {"status": "joint_binding_rollback_verified_source_still_frozen"}
        sampler = ModuleType("vllm.sampling_params")
        sampler.SamplingParams = lambda **kw: NS(**kw)
        with tempfile.TemporaryDirectory(prefix="native-joint-order-") as tmp:
            frontend = driver.JointFrontend(tmp, "test-only")
            frontend.engine, frontend.revision, frontend.control_port = engine, "test-revision", 29681
            with patch.dict(sys.modules, {"vllm": ModuleType("vllm"), "vllm.sampling_params": sampler}), \
                    patch("sllm.spot.context_fence_adapter.SourceContextFence", Fence), \
                    patch("sllm.spot.joint_topology_probe.JointTopologyRollbackProbe", Joint), \
                    redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaises(TimeoutError):
                        await frontend.execute(5)
                    self.assertEqual(events, ["pause", "joined-rollback"])
                    self.assertEqual(engine.resume_count, 0)
                else:
                    result = await frontend.execute(5)
                    self.assertEqual(events, ["pause", "joined-rollback", "resume"])
                    self.assertTrue(result["exact_token_match"])
                    self.assertFalse(result["candidate_forward_tested"])
                    self.assertFalse(result["resize_committed"])
                    self.assertFalse(result["formal_ready"])

    async def test_joint_success_precedes_explicit_same_source_resume(self):
        await self.run_case()

    async def test_joint_failure_never_resumes_source(self):
        await self.run_case(True)
