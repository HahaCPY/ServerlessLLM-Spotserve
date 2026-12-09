"""r1 full-model guard regression. CPU tests are NOT native GPU evidence."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from sllm.spot.model_context import ModelContextError
import sllm.vllm_qwen_peer_loader as runtime


def model():
    result = torch.nn.Module()
    # Pinned Qwen2MoeSparseMoeBlock uses nn.Linear, not a frozen vLLM Parameter.
    result.shared_expert_gate = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
    result.norm = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    return result.eval()


class ParameterContractTests(unittest.TestCase):
    def test_eval_and_inference_mode_do_not_freeze_native_factory_parameters(self):
        with torch.inference_mode():
            m = model()
            self.assertFalse(m.training)
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(all(t.requires_grad for t in m.parameters()))
            self.assertTrue(all(t.grad is None for t in m.parameters()))

    def test_explicit_inference_context_does_not_mutate_parameter_flags_values_or_allocations(self):
        m = model()
        before = [(t.data_ptr(), t.clone().detach(), t.requires_grad) for t in m.parameters()]
        @runtime.inference_only
        def operation():
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())
            return m.shared_expert_gate(torch.ones(1, 4, dtype=torch.bfloat16))
        with torch.enable_grad():
            output = operation()
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())
        self.assertFalse(output.requires_grad)
        for (address, contents, required), t in zip(before, m.parameters()):
            self.assertEqual(t.data_ptr(), address)
            self.assertTrue(torch.equal(contents, t))
            self.assertEqual(t.requires_grad, required)
            self.assertIsNone(t.grad)

    def test_interruption_restores_callers_autograd_context(self):
        @runtime.inference_only
        def interrupt():
            raise KeyboardInterrupt("CPU fixture")
        with torch.enable_grad():
            with self.assertRaises(KeyboardInterrupt):
                interrupt()
            self.assertTrue(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())

    def test_requires_grad_names_are_informational_not_rejection(self):
        with torch.inference_mode():
            report = runtime.parameter_contract(model())
        self.assertEqual(set(report["requires_grad_parameter_names"]), {"shared_expert_gate.weight", "norm"})
        self.assertNotIn("requires_grad_false", report["checks"])
        self.assertTrue(report["checks"]["all_BF16"])
        self.assertTrue(report["checks"]["all_contiguous"])
        self.assertTrue(report["checks"]["no_accumulated_gradients"])
        self.assertFalse(report["checks"]["single_CUDA_device"])
        self.assertFalse(report["formal_ready"])

    def test_enabled_autograd_context_is_still_rejected(self):
        with torch.enable_grad():
            report = runtime.parameter_contract(model())
        self.assertFalse(report["checks"]["grad_tracking_disabled"])
        self.assertFalse(report["checks"]["inference_mode_enabled"])

    def test_FP32_parameter_is_not_silently_cast_or_accepted(self):
        m = model()
        m.norm = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        with torch.inference_mode():
            report = runtime.parameter_contract(m)
        self.assertFalse(report["checks"]["all_BF16"])
        self.assertEqual(m.norm.dtype, torch.float32)

    def test_noncontiguous_parameter_is_still_rejected_without_copy(self):
        m = model()
        m.norm = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16).T)
        before = m.norm.data_ptr(), m.norm.stride()
        with torch.inference_mode():
            report = runtime.parameter_contract(m)
        self.assertFalse(report["checks"]["all_contiguous"])
        self.assertEqual(before, (m.norm.data_ptr(), m.norm.stride()))

    def test_populated_gradient_is_not_silently_cleared(self):
        m = model()
        m.norm.grad = torch.ones_like(m.norm)
        with torch.inference_mode():
            report = runtime.parameter_contract(m)
        self.assertFalse(report["checks"]["no_accumulated_gradients"])
        self.assertTrue(torch.equal(m.norm.grad, torch.ones_like(m.norm)))

    def test_CPU_metadata_cannot_pass_native_parameter_gate(self):
        config = NS(additional_config=None)
        with torch.inference_mode(), self.assertRaisesRegex(ModelContextError, "single_CUDA_device"):
            runtime.require_parameter_contract(model(), config, 2)

    def test_source_training_mode_is_rejected(self):
        m = model().train()
        with torch.inference_mode(), self.assertRaisesRegex(ModelContextError, "source_eval_mode"):
            runtime.require_parameter_contract(m, NS(additional_config=None), 2)

    def test_named_parameter_diagnostics_are_saved_before_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            config = NS(additional_config=dict(spotserve_qwen_peer_evidence_dir=folder),
                        parallel_config=NS(data_parallel_rank=0))
            with patch.object(runtime, "EVIDENCE_RESULTS_ROOT", Path(folder)), torch.inference_mode():
                with self.assertRaisesRegex(ModelContextError, "single_CUDA_device"):
                    runtime.require_parameter_contract(model(), config, 2)
            report = json.loads((Path(folder) / "source-parameter-contract-0.json").read_text())
            self.assertTrue(report["requires_grad_parameter_names"])
            self.assertEqual(report["parameter_count"], 2)
            self.assertFalse(report["checks"]["single_CUDA_device"])
            self.assertFalse(report["formal_ready"])
            self.assertNotIn("values", report["parameters"][0])

    def test_source_publication_runs_inference_guard_before_agent_creation(self):
        endpoint = NS(model_runner=NS(model=model()), vllm_config=NS())
        def observe(m, config, size):
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(any(t.requires_grad for t in m.parameters()))
            raise ModelContextError("CPU_fixture_stop_before_native_operations")
        with patch.object(runtime, "_plain_qwen", observe), \
                patch.object(runtime, "_agent", side_effect=AssertionError("must not initialize NIXL")):
            with self.assertRaisesRegex(ModelContextError, "CPU_fixture_stop"):
                runtime.QwenPeerWorkerExtension.export_qwen_ep2_peer_weights(endpoint, "txn", "a" * 64, "b" * 64)

    def test_empty_model_does_not_pass(self):
        with torch.inference_mode():
            report = runtime.parameter_contract(torch.nn.Module())
        self.assertFalse(report["checks"]["parameters_present"])
        self.assertFalse(report["checks"]["single_CUDA_device"])

    def test_decorated_import_does_not_initialize_torch_ray_or_CUDA(self):
        code = "import sys; import sllm.vllm_qwen_peer_loader; assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))"
        process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)


if __name__ == "__main__":
    unittest.main()
