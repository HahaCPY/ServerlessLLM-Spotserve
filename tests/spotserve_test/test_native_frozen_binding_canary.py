"""Composition tests only; the native GPU binding probe has not run here."""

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
SCRIPT = ROOT / "deploy/cscc-ray/run_native_frozen_binding_canary.py"
spec = importlib.util.spec_from_file_location("native_binding_test_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(driver)


class BindingCompositionTests(unittest.TestCase):
    def test_dry_run_preserves_old_harness_and_does_not_write(self):
        with tempfile.TemporaryDirectory(prefix="native-binding-dry-") as tmp:
            output = Path(tmp) / "not-created"
            result = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output), "--dry-run"],
                                    text=True, capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            report = json.loads(result.stdout)
            self.assertEqual(report["active_engine_ep_size"], 4)
            self.assertEqual(report["staged_target_ep_size"], 3)
            self.assertTrue(report["weight_installation_tested"])
            self.assertFalse(report["candidate_forward_tested"])
            self.assertFalse(report["formal_ready"])
        before = {key: getattr(driver.native, key) for key in
                  ("MODEL_CONFIG", "protocol", "NativeFrontend", "PASS", "inspect_worker")}
        with redirect_stdout(io.StringIO()):
            driver.main(["--output-dir", "/tmp/unused-binding-dry", "--dry-run"])
        for key, value in before.items():
            self.assertIs(getattr(driver.native, key), value)


class BindingCompositionOrderTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, fail=False):
        from test_native_context_canary import FakeEngine, FakeFence
        engine, events = FakeEngine(), []

        class Fence(FakeFence):
            async def pause(inner):
                result = await super().pause()
                events.append("pause")
                return result

            async def resume_source(inner):
                events.append("resume")
                return await super().resume_source()

        class Binding:
            def __init__(inner, fence, **kwargs):
                self.assertTrue(fence.client.frozen)
                self.assertTrue(kwargs["probe_binding"])

            async def run(inner):
                events.append("stage-bind-rollback-discard")
                if fail:
                    raise RuntimeError("binding_result_uncertain")
                return {"source_still_frozen": True, "resize_committed": False,
                        "binding_probe": {"status": "four_rank_bindings_rolled_back"}}

        sampler = ModuleType("vllm.sampling_params")
        sampler.SamplingParams = lambda **kwargs: NS(**kwargs)
        with tempfile.TemporaryDirectory(prefix="native-binding-order-") as tmp:
            frontend = driver.BindingFrontend(tmp, "test-only")
            frontend.engine, frontend.revision = engine, "revision"
            with patch.dict(sys.modules, {"vllm": ModuleType("vllm"), "vllm.sampling_params": sampler}), \
                    patch("sllm.spot.context_fence_adapter.SourceContextFence", Fence), \
                    patch("sllm.spot.frozen_weight_stage_adapter.FrozenSourceWeightStaging", Binding), \
                    redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "binding_result_uncertain"):
                        await frontend.execute(5)
                    self.assertEqual(events, ["pause", "stage-bind-rollback-discard"])
                    self.assertEqual(engine.resume_count, 0)
                    return
                result = await frontend.execute(5)
        self.assertEqual(events, ["pause", "stage-bind-rollback-discard", "resume"])
        self.assertTrue(result["exact_token_match"])
        self.assertTrue(result["weight_installation_tested"])
        self.assertFalse(result["candidate_forward_tested"])
        self.assertFalse(result["resize_committed"])
        self.assertFalse(result["formal_ready"])

    async def test_binding_rollback_precedes_explicit_same_source_resume(self):
        await self.run_case()

    async def test_binding_failure_never_resumes_source(self):
        await self.run_case(True)


if __name__ == "__main__":
    unittest.main()
