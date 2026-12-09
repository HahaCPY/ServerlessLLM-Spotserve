"""CPU contract tests for the diagnostic only; no CUDA correctness claim."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "scripts/check_granite_gpu_model.py"
spec = importlib.util.spec_from_file_location("granite_gpu_diagnostic_test", SOURCE)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)


class NativeDiagnosticContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.args = NS(ep_size=1, model_dir="/read-only-model")
        self.inventory = {"model_class": "GraniteMoeForCausalLM", "GPU_uuid": "CPU-fixture",
                          "ep_rank": 0, "ep_size": 1, "fused_moe_layers": 32,
                          "local_experts": [40], "global_experts": [40],
                          "weight_dtypes": ["torch.bfloat16"], "weight_devices": ["cuda"]}
        self.calls = []
        self.tokens = [14] * 64
        self.logprob = -0.1
        self.closed = 0
        module = ModuleType("vllm")

        def llm(**kwargs):
            self.calls.append(kwargs)
            return NS(collective_rpc=self.rpc, generate=self.generate,
                      llm_engine=NS(engine_core=NS(shutdown=self.shutdown)))

        module.LLM = llm
        module.SamplingParams = lambda **kwargs: kwargs
        self.module = module

    def rpc(self, method, timeout):
        self.assertEqual(method, "granite_diagnostic_inventory")
        self.assertEqual(timeout, 60)
        return [self.inventory]

    def generate(self, prompts, params, use_tqdm):
        self.assertEqual(prompts, [{"prompt_token_ids": [10, 11, 12, 13]}])
        self.assertEqual(params["temperature"], 0)
        self.assertEqual(params["max_tokens"], 64)
        return [NS(outputs=[NS(token_ids=self.tokens, logprobs=[{14: NS(logprob=self.logprob)}] * 64)])]

    def shutdown(self):
        self.closed += 1

    def run_rank(self):
        with patch.dict(sys.modules, {"vllm": self.module}), patch.dict("os.environ"), \
                patch.object(diagnostic.time, "sleep"):
            diagnostic.inference_rank(0, self.args, 1234, self.directory)

    def test_named_RPC_keeps_safe_serialization_and_scope(self):
        self.run_rank()
        self.assertEqual(self.closed, 1)
        self.assertEqual(self.calls[0]["worker_extension_cls"],
                         "check_granite_gpu_model.GraniteDiagnosticWorker")
        self.assertFalse(self.calls[0]["trust_remote_code"])
        row = json.loads((self.directory / "rank-0.json").read_text())
        self.assertEqual(row["status"], "passed_native_Granite_cold_inference_only")

    def test_wrong_native_EP_geometry_fails_and_closes_engine(self):
        self.inventory["ep_size"] = 2
        with self.assertRaisesRegex(AssertionError, "inventory_mismatch"):
            self.run_rank()
        self.assertEqual(self.closed, 1)
        self.assertFalse((self.directory / "rank-0.json").exists())

    def test_short_output_cannot_pass(self):
        self.tokens = [14]
        with self.assertRaisesRegex(AssertionError, "decode_length"):
            self.run_rank()
        self.assertEqual(self.closed, 1)

    def test_HF_reference_first_token_cannot_be_ignored(self):
        self.tokens = [99] * 64
        with self.assertRaisesRegex(AssertionError, "HF_CPU_first_token"):
            self.run_rank()

    def test_nonfinite_logprobs_fail_and_close_engine(self):
        self.logprob = float("nan")
        with self.assertRaisesRegex(AssertionError, "nonfinite"):
            self.run_rank()
        self.assertEqual(self.closed, 1)

    def test_extension_is_named_method_not_dynamic_code_execution(self):
        worker = diagnostic.GraniteDiagnosticWorker()
        with patch.object(diagnostic, "worker_inventory", return_value=self.inventory) as method:
            self.assertEqual(worker.granite_diagnostic_inventory(), self.inventory)
        method.assert_called_once_with(worker)


if __name__ == "__main__":
    unittest.main()
