"""r3 CPU guard regression; CUDA/platform/model identities are explicit fakes."""

import ast
import copy
import functools
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_ep2_layout_rpc as rpc
import test_qwen_ep2_layout_probe as fixtures
from test_qwen_ep2_layout_probe import cuda_platform, metadata_payload, valid_rows


class NullableAiterGuardTests(unittest.TestCase):
    def run_guard(self, mutate=None, platform=None, callback=None):
        module, imported = fixtures.BackendGuardTests().module()
        if mutate:
            mutate(module)
        with patch.dict(sys.modules, {imported.__name__: imported}), \
                patch.object(rpc, "_platform_observation", return_value=(
                    cuda_platform() if platform is None else platform)):
            return rpc._backend(module, 0, on_observation=callback)

    def test_actual_nullable_AITER_case_preserves_raw_null_and_records_reason(self):
        report = self.run_guard()
        self.assertIsNone(report["rocm_aiter_moe_enabled"])
        self.assertTrue(report["rocm_aiter_none_recognized"])
        self.assertTrue(report["rocm_aiter_disabled"])
        guard = report["backend_guard"]
        self.assertEqual(guard["observed"]["rocm_aiter_moe_enabled"],
                         dict(present=True, python_type="NoneType", value=None))
        self.assertEqual(guard["failed_checks"], [])
        self.assertTrue(all(guard["checks"].values()))
        self.assertIsNone(guard["observed"]["rocm_aiter_fused_experts"]["value"])

    def test_explicit_False_is_still_supported_without_nullable_claim(self):
        row = self.run_guard(lambda m: setattr(m.quant_method, "rocm_aiter_moe_enabled", False))
        self.assertIs(row["rocm_aiter_moe_enabled"], False)
        self.assertFalse(row["rocm_aiter_none_recognized"])
        self.assertTrue(row["rocm_aiter_disabled"])

    def test_pinned_non_ROCm_decorator_reproduces_None_without_GPU_import(self):
        raw = subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"), "show",
            "275de34170654274616082721348b7edd9741d32:vllm/_aiter_ops.py"], text=True)
        fn = next(n for n in ast.parse(raw).body
                  if isinstance(n, ast.FunctionDef) and n.name == "if_aiter_supported")
        ns = dict(Callable=object, functools=functools, IS_AITER_FOUND=False,
                  current_platform=SimpleNamespace(is_rocm=lambda: False))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                     "pinned-AITER-decorator-CPU-only", "exec"), ns)
        def must_not_run():
            raise AssertionError("ROCm body must not run")
        self.assertIsNone(ns["if_aiter_supported"](must_not_run)())

    def test_nullable_flag_never_allows_ROCm_CPU_unknown_platform_or_HIP(self):
        mutations = dict(platform_is_cuda=False, platform_is_rocm=True,
            torch_cuda_version=None, torch_hip_version="6.3", buffer_device_type="cpu")
        for key, value in mutations.items():
            facts = dict(cuda_platform(), **{key: value})
            captured = []
            with self.subTest(field=key), self.assertRaisesRegex(RuntimeError, "unsupported_active"):
                self.run_guard(platform=facts, callback=captured.append)
            self.assertIn(key, captured[0]["failed_checks"])
            self.assertIn("rocm_aiter_disabled", captured[0]["failed_checks"])
        with self.assertRaisesRegex(RuntimeError, "unsupported_active"):
            self.run_guard(platform={})

    def test_unknown_zero_empty_or_true_flags_are_not_coerced_to_disabled(self):
        for value in (True, 0, 1, "", "false", [], object()):
            with self.subTest(value=repr(value)), self.assertRaisesRegex(RuntimeError, "rocm_aiter_disabled"):
                self.run_guard(lambda m: setattr(m.quant_method, "rocm_aiter_moe_enabled", value))

    def test_missing_AITER_attribute_is_not_a_legitimate_None(self):
        captured = []
        with self.assertRaisesRegex(RuntimeError, "rocm_aiter_disabled"):
            self.run_guard(lambda m: delattr(type(m.quant_method), "rocm_aiter_moe_enabled"),
                           callback=captured.append)
        self.assertEqual(captured[0]["observed"]["rocm_aiter_moe_enabled"],
                         dict(present=False, python_type="missing", value=None))

    def test_only_AITER_None_case_is_supported_not_nullable_FlashInfer(self):
        for value in (None, True, 0, "", "false"):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "flashinfer_cutlass_moe_enabled"):
                self.run_guard(lambda m: setattr(m.quant_method, "flashinfer_cutlass_moe_enabled", value))

    def test_present_ROCm_callable_is_rejected_even_with_disabled_flag(self):
        with self.assertRaisesRegex(RuntimeError, "rocm_aiter_fused_experts"):
            self.run_guard(lambda m: setattr(m.quant_method, "rocm_aiter_fused_experts", lambda: None))

    def test_all_required_values_keep_strict_types_and_missing_values_fail(self):
        observed = self.run_guard()["backend_guard"]["observed"]
        for field in observed:
            missing = copy.deepcopy(observed)
            missing.pop(field)
            with self.subTest(missing=field):
                self.assertFalse(all(rpc._backend_checks(missing, 0).values()))
        bad = copy.deepcopy(observed)
        bad["tp_size"] = rpc._typed(True)  # True == 1 must not pass a size check.
        self.assertFalse(rpc._backend_checks(bad, 0)["tp_size"])
        bad = copy.deepcopy(observed)
        bad["tp_rank"] = rpc._typed(False)  # False == 0 must not pass a rank check.
        self.assertFalse(rpc._backend_checks(bad, 0)["tp_rank"])

    def test_multiple_failed_predicates_are_reported_with_actual_types(self):
        def change(m):
            m.moe_parallel_config.ep_size = 4
            m.moe_parallel_config.dp_rank = 1
            m.moe_config.is_lora_enabled = True
        captured = []
        with self.assertRaisesRegex(RuntimeError, "ep_size"):
            self.run_guard(change, callback=captured.append)
        self.assertEqual(set(captured[0]["failed_checks"]), {"ep_size", "dp_rank", "is_lora_enabled"})
        self.assertEqual(captured[0]["observed"]["ep_size"]["value"], 4)
        self.assertEqual(captured[0]["observed"]["ep_size"]["python_type"], "int")
        self.assertEqual(captured[0]["expected"]["ep_size"], 2)
        self.assertFalse(captured[0]["checks"]["ep_size"])

    def test_platform_probe_exception_is_saved_and_cannot_pass(self):
        module, imported = fixtures.BackendGuardTests().module()
        captured = []
        with patch.dict(sys.modules, {imported.__name__: imported}), \
                patch.object(rpc, "_platform_observation", side_effect=RuntimeError("fake platform failure")):
            with self.assertRaisesRegex(RuntimeError, "unsupported_active"):
                rpc._backend(module, 0, on_observation=captured.append)
        self.assertIn("fake platform failure", captured[0]["platform_probe_error"])
        self.assertIn("platform_is_cuda", captured[0]["failed_checks"])


class DriverBackendEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        _, _, self.payload = metadata_payload(Path(temp.name))
        self.ids = [dict(rank=i, actor_id=f"actor{i}", ray_node_id=f"node{i}",
                         gpu_uuid=f"gpu{i}", placement_group_id=f"pg{i}") for i in range(2)]
        self.rows = valid_rows(self.payload, self.ids)

    def test_both_nullable_worker_rows_pass_only_limited_layout_contract(self):
        result = rpc.evaluate(self.rows, self.payload, self.ids)
        self.assertEqual(result["selected_loaded_experts_verified"], 2)
        self.assertFalse(result["runtime_rebinding_verified"])
        self.assertFalse(result["formal_ready"])
        self.assertTrue(all(r["backend"]["rocm_aiter_none_recognized"] for r in self.rows))

    def test_driver_recomputes_predicates_instead_of_trusting_passed_claim(self):
        edits = [lambda b: b["backend_guard"]["observed"].update(platform_is_cuda=rpc._typed(False)),
            lambda b: b["backend_guard"]["observed"].update(dp_size=rpc._typed(1)),
            lambda b: b["backend_guard"].update(checks={}),
            lambda b: b["backend_guard"].update(failed_checks=["ep_size"]),
            lambda b: b["backend_guard"].update(platform_probe_error="unknown"),
            lambda b: b["backend_guard"]["expected"].update(dp_size=1),
            lambda b: b.update(rocm_aiter_moe_enabled=False),
            lambda b: b.update(rocm_aiter_none_recognized=False),
            lambda b: b.pop("backend_guard")]
        for edit in edits:
            rows = copy.deepcopy(self.rows)
            edit(rows[0]["backend"])
            with self.subTest(), self.assertRaisesRegex(RuntimeError, "backend_evidence"):
                rpc.evaluate(rows, self.payload, self.ids)


if __name__ == "__main__":
    unittest.main()
