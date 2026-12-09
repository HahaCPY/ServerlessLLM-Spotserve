"""Composition harness/CPU fixture tests, not native frozen-staging GPU proof."""

import asyncio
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
SCRIPT = ROOT / "deploy/cscc-ray/run_native_frozen_weight_stage_canary.py"
spec = importlib.util.spec_from_file_location("native_frozen_stage_test_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(driver)

try:
    import torch
except ImportError:
    torch = None


class CompositionScopeTests(unittest.TestCase):
    def test_dry_run_uses_twelve_experts_but_keeps_active_ep4_and_all_formal_flags_false(self):
        with tempfile.TemporaryDirectory(prefix="native-frozen-dry-") as tmp:
            output = Path(tmp) / "must-not-exist"
            result = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output), "--dry-run"],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse(output.exists())
            report = json.loads(result.stdout)
            self.assertEqual(report["model_config"]["num_experts"], 12)
            self.assertEqual(report["active_engine_ep_size"], 4)
            self.assertEqual(report["staged_target_ep_size"], 3)
            self.assertFalse(report["weight_installation_tested"])
            self.assertFalse(report["formal_ready"])
            self.assertFalse(report["kv_recovery_verified"])

    def test_import_and_dry_run_do_not_permanently_modify_source_only_canary(self):
        previous = {key: getattr(driver.native, key) for key in (
            "MODEL_CONFIG", "checkpoint_tensors", "make_checkpoint", "NativeFrontend", "protocol", "PASS")}
        with redirect_stdout(io.StringIO()):
            self.assertEqual(driver.main(["--output-dir", "/tmp/unused-frozen-test", "--dry-run"]), 0)
        for key, value in previous.items():
            self.assertIs(getattr(driver.native, key), value)
        self.assertEqual(driver.native.MODEL_CONFIG["num_experts"], 8)


@unittest.skipUnless(torch is not None, "CPU torch required")
class CompositionCheckpointTests(unittest.TestCase):
    def test_twelve_expert_fixture_is_deterministic_and_includes_all_nonrouted_weights(self):
        first, second = driver.checkpoint_tensors(), driver.checkpoint_tensors()
        self.assertEqual(len(first), 103)
        self.assertLess(sum(t.numel() * t.element_size() for t in first.values()), 16 * 1024**2)
        self.assertTrue(all(torch.equal(value, second[key]) for key, value in first.items()))
        original = driver._BASE_TENSORS()
        for key, value in original.items():
            if not key.endswith("mlp.gate.weight"):
                self.assertTrue(torch.equal(first[key], value))
        for layer in range(2):
            self.assertEqual(tuple(first[f"model.layers.{layer}.mlp.gate.weight"].shape), (12, 256))
            for expert in range(12):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    self.assertIn(f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight", first)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "CPU transformers required")
    def test_real_hf_cpu_strict_load_and_forward_with_twelve_experts(self):
        with tempfile.TemporaryDirectory(prefix="native-frozen-hf-") as tmp:
            with patch.object(driver.native, "MODEL_CONFIG", {**driver.native.MODEL_CONFIG, "num_experts": 12}), \
                    patch.object(driver.native, "checkpoint_tensors", driver.checkpoint_tensors):
                model = Path(tmp) / "tiny"
                driver._BASE_CHECKPOINT(model)
                self.assertTrue(driver.native.validate_checkpoint_cpu(model)["finite_cpu_logits"])


class CompositionOrderTests(unittest.IsolatedAsyncioTestCase):
    async def run_case(self, fail=False):
        from test_native_context_canary import FakeEngine, FakeFence
        engine = FakeEngine()
        events = []

        class Fence(FakeFence):
            async def pause(self):
                result = await super().pause()
                events.append("paused")
                return result

            async def resume_source(self):
                events.append("resume")
                return await super().resume_source()

        class Staging:
            def __init__(inner, fence, **kwargs):
                self.assertTrue(fence.client.frozen)
                self.assertEqual(kwargs["revision"], "revision")

            async def run(inner):
                events.append("stage-and-discard")
                if fail:
                    raise RuntimeError("injected_stage_failure")
                return {"source_still_frozen": True, "resize_committed": False}

        sampler = ModuleType("vllm.sampling_params")
        sampler.SamplingParams = lambda **kwargs: NS(**kwargs)
        with tempfile.TemporaryDirectory(prefix="native-frozen-order-") as tmp:
            frontend = driver.FrozenFrontend(tmp, "test-only")
            frontend.engine, frontend.revision = engine, "revision"
            with patch.dict(sys.modules, {"vllm": ModuleType("vllm"), "vllm.sampling_params": sampler}), \
                    patch("sllm.spot.context_fence_adapter.SourceContextFence", Fence), \
                    patch("sllm.spot.frozen_weight_stage_adapter.FrozenSourceWeightStaging", Staging), \
                    redirect_stdout(io.StringIO()):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "injected_stage_failure"):
                        await frontend.execute(5)
                    self.assertEqual(events, ["paused", "stage-and-discard"])
                    self.assertTrue(engine.frozen)
                    self.assertEqual(engine.resume_count, 0)
                    return
                result = await frontend.execute(5)
        self.assertEqual(events, ["paused", "stage-and-discard", "resume"])
        self.assertTrue(result["exact_token_match"])
        self.assertFalse(result["weight_installation_tested"])
        self.assertFalse(result["formal_ready"])

    async def test_staging_occurs_inside_pause_before_source_resume_and_exact_continuation(self):
        await self.run_case()

    async def test_staging_failure_does_not_automatically_resume(self):
        await self.run_case(fail=True)


if __name__ == "__main__":
    unittest.main()
