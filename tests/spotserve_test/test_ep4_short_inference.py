"""CPU-only short-inference protocol, evidence, and default-mode regressions."""

import asyncio
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "deploy/cscc-ray"))
import run_ep4_startup_probe as startup
import submit_ep4_short_inference as client
from sllm.backends import ep4_short_inference as smoke
from sllm.backends import startup_probe_trace as tracing


class FakeTokenizer:
    def encode(self, text, add_special_tokens):
        assert add_special_tokens is False
        return [ord(text[0]), 5, 6]

    def __len__(self):
        return 1024


def response(inputs):
    return {
        "choices": [{"message": {"content": "Synthetic test output."}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 512, "completion_tokens": 64, "total_tokens": 576},
        "_spotserve_prompt_token_ids": list(inputs),
        "_spotserve_token_ids": [10] * 64,
    }


class ProtocolTests(unittest.TestCase):
    def test_prompts_have_exact_length_and_different_variants(self):
        a = smoke.prompt_ids(FakeTokenizer(), "A")
        b = smoke.prompt_ids(FakeTokenizer(), "B")
        self.assertEqual(len(a), 512)
        self.assertEqual(len(b), 512)
        self.assertNotEqual(a, b)

    def test_empty_encoding_is_rejected(self):
        class Empty:
            def encode(self, *args, **kwargs):
                return []
        with self.assertRaisesRegex(ValueError, "empty_tokenizer"):
            smoke.prompt_ids(Empty(), "A")

    def test_valid_response_is_accepted(self):
        inputs = [1] * 512
        self.assertEqual(smoke.validate_response(response(inputs), inputs, 1024)["usage"]["total_tokens"], 576)

    def test_errors_lengths_ids_usage_and_empty_text_are_rejected(self):
        inputs = [1] * 512
        variants = []
        value = response(inputs); value["error"] = "bad"; variants.append(value)
        value = response(inputs); value["choices"] = []; variants.append(value)
        value = response(inputs); value["choices"][0]["message"]["content"] = " "; variants.append(value)
        value = response(inputs); value["_spotserve_token_ids"].pop(); variants.append(value)
        value = response(inputs); value["_spotserve_token_ids"][0] = -1; variants.append(value)
        value = response(inputs); value["_spotserve_token_ids"][0] = 1024; variants.append(value)
        value = response(inputs); value["_spotserve_prompt_token_ids"][0] = 2; variants.append(value)
        value = response(inputs); value["usage"]["prompt_tokens"] = 511; variants.append(value)
        for value in variants:
            with self.subTest(value=value), self.assertRaises(ValueError):
                smoke.validate_response(value, inputs, 1024)


class RunTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ep4-short-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        for name in ("dump_traceback_later", "cancel_dump_traceback_later"):
            mock = patch.object(tracing.faulthandler, name)
            mock.start()
            self.addCleanup(mock.stop)

    def backend(self, fail=False, async_tokenizer=False, drift=False):
        class Engine:
            aborted = []
            def get_tokenizer(self):
                if async_tokenizer:
                    async def obtain():
                        return FakeTokenizer()
                    return obtain()
                return FakeTokenizer()
            async def abort(self, request_id):
                self.aborted.append(request_id)
        class Backend:
            engine = Engine()
            calls = []
            active = 0
            max_active = 0
            async def generate(self, request):
                self.calls.append(copy.deepcopy(request))
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                try:
                    await asyncio.sleep(0)
                    if fail:
                        raise TimeoutError("synthetic request timeout")
                    result = response(request["input_tokens"])
                    if drift:
                        result["_spotserve_token_ids"] = [len(self.calls)] * 64
                    return result
                finally:
                    self.active -= 1
        return Backend()

    async def test_five_sequential_requests_and_complete_artifacts(self):
        backend = self.backend()
        with contextlib.redirect_stdout(io.StringIO()):
            result = await smoke.run_short_inference(backend, self.root, "owned")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["requests_sent"], 5)
        self.assertEqual(result["validation_passed"], 4)
        self.assertEqual(backend.max_active, 1)
        self.assertEqual(len({row["request_id"] for row in backend.calls}), 5)
        for row in backend.calls:
            self.assertEqual(len(row["input_tokens"]), 512)
            self.assertEqual(row["max_tokens"], 64)
            self.assertTrue(row["ignore_eos"])
            self.assertEqual(row["temperature"], 0)
        report = startup.read(self.root / "short-inference-results.json")
        self.assertEqual([row["kind"] for row in report["requests"]], ["warmup"] + ["validation"] * 4)

    async def test_async_tokenizer_is_supported(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = await smoke.run_short_inference(self.backend(async_tokenizer=True), self.root, "owned")
        self.assertEqual(result["status"], "passed")

    async def test_failure_is_recorded_and_no_request_retry(self):
        backend = self.backend(fail=True)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError):
            await smoke.run_short_inference(backend, self.root, "owned")
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(len(backend.engine.aborted), 1)
        report = startup.read(self.root / "short-inference-results.json")
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["requests"][0]["status"], "failed")

    async def test_repeatability_is_observed_not_a_numerical_correctness_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            result = await smoke.run_short_inference(self.backend(drift=True), self.root, "owned")
        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["repeatability_observation"]["A"])
        self.assertFalse(result["repeatability_is_pass_gate"])


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ep4-short-evidence-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        generated = self.source / "generated/profiles"
        generated.mkdir(parents=True)
        self.backend = {
            "tensor_parallel_size": 1, "pipeline_parallel_size": 1,
            "data_parallel_size": 4, "data_parallel_size_local": 1,
            "enable_expert_parallel": True, "enforce_eager": True,
            "enable_prefix_caching": False, "all2all_backend": "allgather_reducescatter",
            "torch_dtype": "bfloat16", "data_parallel_backend": "ray",
            "pretrained_model_name_or_path": "/models/example",
        }
        self.deploy = generated / "deploy.json"
        startup.write(self.deploy, {"backend_config": self.backend})
        startup.write(generated / (startup.LABEL + "-matrix.json"), {"runs": [{
            "name": "profile-" + startup.LABEL + "-short-r1",
            "deploy_config": str(self.deploy), "ready_timeout_s": 1800,
        }]})
        self.evidence = self.root / "evidence"
        self.evidence.mkdir()
        self.state = {
            "status": "engine_initialized", "completed_at": "test", "cleanup_errors": [],
            "result": {"engine_initialized": True, "requests_sent": 0},
            "source_output": str(self.source), "source_backend_config": self.backend,
            "startup_timeout_s": 1800,
        }
        startup.write(self.evidence / "probe-state.json", self.state)

    def test_successful_startup_evidence_is_accepted(self):
        source, backend, timeout = client.validate_evidence(self.evidence)
        self.assertEqual(source, self.source)
        self.assertEqual(backend, self.backend)
        self.assertEqual(timeout, 1800)

    def test_failed_or_unclean_startup_is_rejected(self):
        for update in ({"status": "blocked"}, {"cleanup_errors": ["bad"]}, {"completed_at": None}):
            with self.subTest(update=update):
                startup.write(self.evidence / "probe-state.json", {**self.state, **update})
                with self.assertRaises(ValueError):
                    client.validate_evidence(self.evidence)

    def test_changed_backend_configuration_is_rejected(self):
        startup.write(self.deploy, {"backend_config": {**self.backend, "gpu_memory_utilization": 0.8}})
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            client.validate_evidence(self.evidence)

    def test_opt_in_dry_run_needs_no_ray_and_keeps_source_unchanged(self):
        before = self.deploy.read_bytes()
        output = self.root / "new-output"
        result = subprocess.run([
            sys.executable, str(REPO / "deploy/cscc-ray/run_ep4_startup_probe.py"),
            "--source-output-dir", str(self.source), "--output-dir", str(output),
            "--short-inference", "--dry-run",
        ], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        state = startup.read(output / "probe-state.json")
        self.assertEqual(state["requests_sent"], 0)
        self.assertEqual(state["short_inference_protocol"]["validation_requests"], 4)
        self.assertEqual(state["startup_timeout_s"], 1800)
        self.assertEqual(before, self.deploy.read_bytes())

    def test_report_mode_is_offline(self):
        with patch.object(sys, "argv", ["client", "--report", "--output-dir", str(self.evidence)]), \
                patch.object(client.getpass, "getpass", side_effect=AssertionError("must not prompt")), \
                patch.object(client.http.client, "HTTPSConnection", side_effect=AssertionError("must not connect")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(client.main(), 0)

    def test_existing_receipt_blocks_resubmission_before_authentication(self):
        output = self.root / "results/new"
        output.parent.mkdir()
        startup.write(output.with_name(output.name + ".submission.json"), {"submission_id": "existing"})
        with patch.object(client, "REPO", self.root), \
                patch.object(client, "validate_evidence", return_value=(self.source, self.backend, 1800)), \
                patch.object(sys, "argv", ["client", "--submit", "--output-dir", str(output), "--startup-evidence-dir", str(self.evidence)]), \
                patch.object(client.getpass, "getpass", side_effect=AssertionError("must not prompt")), \
                self.assertRaisesRegex(SystemExit, "OUTPUT_OR_RECEIPT_EXISTS"):
            client.main()


if __name__ == "__main__":
    unittest.main()
