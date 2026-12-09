"""Synthetic CPU counterexamples, not proof of any GPU performance ranking."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("local_granite_identifiability", ROOT / "scripts/audit_local_granite_identifiability.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
overlay_spec = importlib.util.spec_from_file_location("single_core_overlay", ROOT / "scripts/prepare_single_core_fence_overlay.py")
overlay = importlib.util.module_from_spec(overlay_spec)
overlay_spec.loader.exec_module(overlay)


class IdentifiabilityTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads((ROOT / "benchmarks/spotserve/formal/local_granite_4gpu_initial.json").read_text())
        self.config = {"model_type": "granitemoe", "num_hidden_layers": 32, "num_local_experts": 40,
                       "num_key_value_heads": 8, "num_attention_heads": 24, "hidden_size": 1536}

    def test_coverage_tie_does_not_claim_rank_traffic_savings(self):
        result = audit.audit(self.spec, self.config)
        left, right = result["F2_migration_counterexample"]
        self.assertTrue(result["current_cost_ties_despite_different_conditional_rank_assignments"])
        self.assertEqual(left["current_coverage_cost"], 0)
        self.assertEqual(right["current_coverage_cost"], 0)
        self.assertFalse(left["rank_locality_available"])
        self.assertLess(left["logical_remote_assignment_ratio_if_ingress_rank0"], .03)
        self.assertGreater(right["logical_remote_assignment_ratio_if_ingress_rank0"], .97)
        self.assertEqual(result["GPU_runs"], 0)
        self.assertFalse(result["formal_ready"])
        self.assertIsNone(result["measured_F2_results"])

    def test_KV_geometry_and_affected_cohort_are_not_measured_results(self):
        result = audit.audit(self.spec, self.config)
        self.assertEqual(result["BF16_KV_bytes_per_computed_token_per_request_per_DP_rank_TP1"], 65536)
        self.assertEqual(result["planned_KV_bytes_at_512_output_tokens"], 288 * 1024**2)
        self.assertEqual(result["whole_run_P95_risk"]["four_directly_affected_requests_fraction"], 4 / 128)
        self.assertFalse(result["whole_run_P95_risk"]["actual_affected_request_count_measured"])

    def test_other_model_geometry_is_not_silently_accepted(self):
        self.config["num_local_experts"] = 60
        with self.assertRaisesRegex(ValueError, "actual_40_expert"):
            audit.audit(self.spec, self.config)

    def test_overlay_rejects_unknown_sources_before_writing_destination(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            (source / "v1/engine").mkdir(parents=True)
            path = source / "v1/engine/core.py"
            path.write_text("# unknown source must not be patched\n")
            with self.assertRaisesRegex(RuntimeError, "unknown_cached_engine_source"):
                overlay.prepare(source, root / "output", ROOT / "sllm_store/vllm_patch/runtime_single_core_source_fence.patch")
            self.assertFalse((root / "output").exists())
            self.assertEqual(path.read_text(), "# unknown source must not be patched\n")


if __name__ == "__main__":
    unittest.main()
