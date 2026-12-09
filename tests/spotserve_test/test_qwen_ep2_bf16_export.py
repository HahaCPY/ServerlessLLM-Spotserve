"""Actual CPU torch/NumPy with the pinned vLLM 0.11.2 output classes, no GPU."""

import ast
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import NamedTuple
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_ep2_bf16_export as compat

try:
    import torch
    import numpy as np
except ImportError:
    torch = np = None


@unittest.skipUnless(torch is not None and np is not None, "requires CPU torch and NumPy")
class BF16ExportTests(unittest.TestCase):
    def setUp(self):
        source = subprocess.run(["git", "-C", str(ROOT.parent / "vllm"), "show",
            "v0.11.2:vllm/v1/outputs.py"], capture_output=True, text=True, check=True).stdout
        tree = ast.parse(source)
        # Execute the actual two output classes, not a fake replacement exporter.
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
                   and n.name in ("LogprobsLists", "LogprobsTensors")]
        self.assertEqual(len(classes), 2)
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        code = ast.fix_missing_locations(ast.Module(body=[future, *classes], type_ignores=[]))
        self.outputs = ModuleType("vllm.v1.outputs")
        self.outputs.__dict__.update(torch=torch, np=np, NamedTuple=NamedTuple)
        with patch.dict(sys.modules, {self.outputs.__name__: self.outputs}):
            exec(compile(code, "vllm-v0.11.2-outputs.py", "exec"), self.outputs.__dict__)

    def tensors(self, values):
        self.assertEqual(values.device.type, "cpu")
        return self.outputs.LogprobsTensors(
            torch.arange(values.numel(), dtype=torch.int64).reshape(values.shape),
            values, torch.zeros(values.shape[0], dtype=torch.int32))

    def install(self):
        return compat.configure(self.outputs, torch, "0.11.2", install=True)

    def evidence(self):
        return compat.configure(self.outputs, torch, "0.11.2", install=False)

    def test_original_pinned_method_reproduces_actual_r2_BF16_numpy_error(self):
        row = self.tensors(torch.tensor([[1., -2., 3.5]], dtype=torch.bfloat16))
        with self.assertRaisesRegex(TypeError, "BFloat16"):
            row.tolists()

    def test_guard_exports_full_vocabulary_without_mutating_source_or_ids(self):
        values = torch.arange(151936, dtype=torch.float32).reshape(1, -1).to(torch.bfloat16)
        row = self.tensors(values)
        original_bits, original_ptr = values.view(torch.int16).clone(), values.data_ptr()
        self.install()
        cu = [0, 1]
        exported = row.tolists(cu)
        self.assertEqual(exported.logprobs.dtype, np.dtype("float32"))
        np.testing.assert_array_equal(exported.logprobs, values.float().numpy())
        np.testing.assert_array_equal(exported.logprob_token_ids, row.logprob_token_ids.numpy())
        np.testing.assert_array_equal(exported.sampled_token_ranks, row.selected_token_ranks.numpy())
        self.assertIs(exported.cu_num_generated_tokens, cu)
        self.assertTrue(torch.equal(values.view(torch.int16), original_bits))
        self.assertEqual(values.data_ptr(), original_ptr)
        self.assertEqual(values.dtype, torch.bfloat16)
        self.assertEqual(self.evidence()["bf16_elements"], 151936)

    def test_all_finite_BF16_bit_patterns_are_exactly_preserved_by_widening(self):
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16).reshape(1, -1)
        values = bits.view(torch.bfloat16)
        row = self.tensors(values)
        self.install()
        out = row.tolists().logprobs
        finite = torch.isfinite(values).numpy()
        np.testing.assert_array_equal(out[finite], values.float().numpy()[finite])
        self.assertTrue(torch.equal(values.view(torch.int16), bits))

    def test_NaN_and_infinity_are_not_hidden_or_sanitized(self):
        values = torch.tensor([[float("nan"), float("inf"), -float("inf")]], dtype=torch.bfloat16)
        self.install()
        out = self.tensors(values).tolists().logprobs
        self.assertTrue(np.isnan(out[0, 0]))
        self.assertTrue(np.isposinf(out[0, 1]))
        self.assertTrue(np.isneginf(out[0, 2]))

    def test_FP32_and_FP16_keep_native_dtype_and_do_not_count_BF16_conversion(self):
        self.install()
        for dtype in (torch.float32, torch.float16):
            values = torch.tensor([[1., -2.5]], dtype=dtype)
            out = self.tensors(values).tolists().logprobs
            self.assertEqual(out.dtype, values.numpy().dtype)
            np.testing.assert_array_equal(out, values.numpy())
        self.assertEqual(self.evidence()["successful_exports"], 2)
        self.assertEqual(self.evidence()["bf16_conversion_calls"], 0)

    def test_install_is_idempotent_preserves_counters_and_does_not_double_wrap(self):
        self.install()
        wrapper = self.outputs.LogprobsTensors.tolists
        self.tensors(torch.ones(1, 2, dtype=torch.bfloat16)).tolists()
        evidence = self.install()
        self.assertIs(self.outputs.LogprobsTensors.tolists, wrapper)
        self.assertEqual(evidence["successful_exports"], 1)
        self.assertEqual(evidence["bf16_conversion_calls"], 1)

    def test_status_does_not_install_or_modify_original_class(self):
        original = self.outputs.LogprobsTensors.tolists
        with self.assertRaisesRegex(RuntimeError, "not_installed"):
            self.evidence()
        self.assertIs(original, self.outputs.LogprobsTensors.tolists)

    def test_wrong_version_API_or_foreign_wrapper_fails_closed(self):
        original = self.outputs.LogprobsTensors.tolists
        with self.assertRaisesRegex(RuntimeError, "0_11_2"):
            compat.configure(self.outputs, torch, "0.12.0", install=True)
        self.assertIs(original, self.outputs.LogprobsTensors.tolists)
        self.outputs.LogprobsTensors.tolists = lambda *_: None
        with self.assertRaisesRegex(RuntimeError, "existing"):
            self.install()
        self.outputs.LogprobsTensors._fields = ("unknown",)
        with self.assertRaisesRegex(RuntimeError, "API"):
            self.install()

    def test_other_output_classes_and_torch_numpy_are_not_patched(self):
        original_numpy = torch.Tensor.numpy
        other = type("Unrelated", (), {"tolists": lambda *_: "unchanged"})
        original_other = other.tolists
        self.install()
        self.assertIs(torch.Tensor.numpy, original_numpy)
        self.assertIs(other.tolists, original_other)


if __name__ == "__main__":
    unittest.main()
