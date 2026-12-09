"""Formal entrypoints must stop before GPU allocation or output replacement."""

import ast
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]


def load(relative):
    spec = importlib.util.spec_from_file_location("context_gate_" + Path(relative).stem,
                                                  ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FormalContextGateTests(unittest.TestCase):
    def test_ray_wrapper_stops_before_runtime_config_or_gpu_reservation(self):
        wrapper = load("deploy/cscc-ray/run_formal_f1_f2.py")
        with patch.object(wrapper, "parse_args", return_value=SimpleNamespace(dry_run=False)), \
             patch.object(wrapper, "runtime_config", side_effect=AssertionError("must not write config")), \
             patch.object(wrapper, "provision_gpu_workers", create=True,
                          side_effect=AssertionError("must not reserve GPUs")):
            self.assertEqual(wrapper.main(), 2)

    def test_formal_driver_stops_before_creating_output_or_probe(self):
        driver = load("scripts/run_k8s_moe_f1_f2.py")
        with tempfile.TemporaryDirectory(prefix="context-formal-gate-") as tmp:
            output = Path(tmp) / "must-not-exist"
            args = SimpleNamespace(config=str(ROOT / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json"),
                                   repeats=3, experiment_selection="f1", model_path=None,
                                   phase="formal", dry_run=False, output_dir=str(output))
            with patch.object(driver, "parse_args", return_value=args), \
                 patch.object(driver, "probe_cluster", side_effect=AssertionError("must not probe GPUs")):
                self.assertEqual(driver.main(), 2)
            self.assertFalse(output.exists())

    def test_original_and_all_moe_ablations_share_reuse_requirement(self):
        driver = load("scripts/run_k8s_moe_f1_f2.py")
        import json

        spec = json.loads((ROOT / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json").read_text())
        tree = ast.parse((ROOT / "tests/spotserve_test/test_k8s_moe_f1_f2.py").read_text())
        helpers = ast.Module(body=[n for n in tree.body if isinstance(n, ast.FunctionDef)
                                  and n.name in {"fake_hardware", "fake_capability"}], type_ignores=[])
        namespace = {}
        exec(compile(helpers, "<existing CPU fixtures>", "exec"), namespace)
        for family, treatments in (("f1", driver.F1_TREATMENTS), ("f2", driver.F2_TREATMENTS)):
            for treatment in treatments:
                config = driver.formal_deploy_config(spec, namespace["fake_hardware"](),
                                                      namespace["fake_capability"](), family,
                                                      treatment, "cpu-test", Path("not-written.jsonl"))
                router = config["router_config"]
                required = router["recovery_policy"] == "stateful_recovery"
                self.assertEqual(router["reparallelization_config"]["require_model_context_reuse"], required)
                self.assertEqual(router["treatment_audit"]["resident_model_context_required"], required)
                self.assertFalse(router["reparallelization_config"]["require_free_gpu_overlap"])
                self.assertEqual(router["treatment_audit"]["required_overlap_headroom_gpus"], 0)
                self.assertFalse(router["treatment_audit"]["resident_staging_memory_verified"])


if __name__ == "__main__":
    unittest.main()
