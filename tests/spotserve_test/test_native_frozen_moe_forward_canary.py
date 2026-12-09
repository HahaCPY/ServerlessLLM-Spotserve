"""Tiny canary composition tests; no native GPU execution is claimed."""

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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_native_frozen_moe_forward_canary.py"
spec = importlib.util.spec_from_file_location("native_moe_forward_test_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(driver)


class MoeCanaryStaticTests(unittest.TestCase):
    def test_dry_run_has_explicit_scope_no_write_and_no_harness_override_leak(self):
        before = {key: getattr(driver.native, key) for key in ("MODEL_CONFIG", "PASS", "NativeFrontend", "installed_support")}
        with tempfile.TemporaryDirectory(prefix="native-moe-dry-") as tmp:
            output = Path(tmp) / "not-created"
            with redirect_stdout(io.StringIO()) as result:
                self.assertEqual(driver.main(["--output-dir", str(output), "--dry-run"]), 0)
            self.assertFalse(output.exists())
            report = json.loads(result.getvalue())
            self.assertEqual(report["active_engine_ep_size"], 4)
            self.assertEqual(report["probe_target_size"], 3)
            self.assertFalse(report["full_model_forward_tested"])
            self.assertFalse(report["formal_ready"])
        for key, old in before.items():
            self.assertIs(getattr(driver.native, key), old)

    def test_worker_uses_own_checker_not_a_driver_only_base_override(self):
        base, current = {"status": "base"}, {"status": "r13"}
        with patch.object(driver.stage, "_BASE_INSPECT", return_value={"support": base}), \
                patch.object(driver, "installed_support", return_value=current), \
                patch.object(Path, "read_text", return_value=json.dumps({"source_support": current})):
            row = driver.inspect_worker("/unused/tiny-model", {})
        self.assertEqual(row["support"], current)
        self.assertEqual(row["base_context_support"], base)

    @unittest.skipUnless(importlib.util.find_spec("cloudpickle"), "cloudpickle required")
    def test_fresh_process_serialization_keeps_r13_checker_explicit(self):
        import cloudpickle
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
    status = ("frozen_moe_forward_source_present_runtime_unverified"
              if Path(args[1]).name == "frozen_moe_forward_image.py"
              else "source_support_present_runtime_unverified")
    return NS(returncode=0, stderr="", stdout=json.dumps({
        "status": status, "all_source_checks_passed": True, "formal_ready": False}))
native.subprocess.run = fake_run
ray, torch = ModuleType("ray"), ModuleType("torch")
ray.get_runtime_context = lambda: NS(get_node_id=lambda: "fake-node")
ray.util = NS(get_node_ip_address=lambda: "127.0.0.1")
torch.cuda = NS(is_available=lambda: True, device_count=lambda: 1,
    get_device_properties=lambda index: NS(uuid="fake-gpu", name="fake"))
sys.modules["ray"], sys.modules["torch"] = ray, torch
Path.read_text = lambda self, **kwargs: json.dumps({"source_support": {
    "status": "frozen_moe_forward_source_present_runtime_unverified",
    "all_source_checks_passed": True, "formal_ready": False}})
print(json.dumps(inspect("/unused/tiny-model", {})))
'''
        result = subprocess.run([sys.executable, "-c", child, str(SCRIPT.parent)],
                                input=payload, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        report = json.loads(result.stdout)
        self.assertEqual(report["support"]["status"], "frozen_moe_forward_source_present_runtime_unverified")
        self.assertEqual(report["base_context_support"]["status"], "source_support_present_runtime_unverified")


class MoeCanaryOrderTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, failure=False):
        from test_native_context_canary import FakeEngine, FakeFence
        engine, events = FakeEngine(), []
        class Fence(FakeFence):
            async def pause(self):
                result = await super().pause()
                events.append("pause")
                return result
            async def resume_source(self):
                events.append("resume")
                return await super().resume_source()
        class Probe:
            def __init__(self, fence, **kwargs):
                self.fence = fence
                self.assert_frozen = engine.frozen
            async def run(self):
                events.append("MoE-forward-rollback")
                if failure:
                    raise TimeoutError("uncertain forward outcome")
                return {"source_still_frozen": True, "binding_probe": {"status": "four_rank_moe_forward_rolled_back"}}
        sampling = ModuleType("vllm.sampling_params")
        sampling.SamplingParams = lambda **kw: NS(**kw)
        with tempfile.TemporaryDirectory(prefix="native-moe-order-") as tmp:
            frontend = driver.MoeForwardFrontend(tmp, "test-only")
            frontend.engine, frontend.revision = engine, "revision"
            with patch.dict(sys.modules, {"vllm": ModuleType("vllm"), "vllm.sampling_params": sampling}), \
                    patch("sllm.spot.context_fence_adapter.SourceContextFence", Fence), \
                    patch("sllm.spot.frozen_moe_forward_adapter.FrozenSourceMoeForwardStaging", Probe), \
                    redirect_stdout(io.StringIO()):
                if failure:
                    with self.assertRaises(TimeoutError):
                        await frontend.execute(5)
                    self.assertEqual(events, ["pause", "MoE-forward-rollback"])
                    self.assertEqual(engine.resume_count, 0)
                else:
                    report = await frontend.execute(5)
                    self.assertEqual(events, ["pause", "MoE-forward-rollback", "resume"])
                    self.assertTrue(report["exact_token_match"])
                    self.assertFalse(report["full_model_forward_tested"])
                    self.assertFalse(report["formal_ready"])

    async def test_moe_rollback_precedes_explicit_source_resume_and_exact_tokens(self):
        await self.run_case()

    async def test_uncertain_forward_cannot_resume_original_source(self):
        await self.run_case(True)
