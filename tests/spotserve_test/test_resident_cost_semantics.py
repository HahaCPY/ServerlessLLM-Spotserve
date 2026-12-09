"""Cold-start profiles must not fabricate source-aware resident transfer costs."""

import copy
import importlib.util
from pathlib import Path
import unittest

from sllm.spot.reparallelization import plan_dynamic_reparallelization

ROOT = Path(__file__).resolve().parents[2]


class ResidentCostSemanticsTests(unittest.TestCase):
    def test_missing_expert_movement_is_unknown_not_measured_zero(self):
        for movement in ("absent", None, float("nan"), -1, "bad", True):
            row = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
                   "data_parallel_size": 1, "replica_count": 1, "num_gpus": 1,
                   "enable_expert_parallel": False, "latency_estimate_ms": 10,
                   "throughput_estimate_req_s": 10}
            if movement != "absent":
                row["expert_weight_movement_cost_estimate_ms"] = movement
            result = plan_dynamic_reparallelization(
                "m", {"0": {"state": "ready", "total_gpu": 1}},
                {"backend": "vllm", "backend_capability": {"supported_configs": [row]}},
                {"selection_policy": "weighted_score", "enable_workload_cost_model": True,
                 "disable_logical_expert_placement": True})
            self.assertIsNone(result["selected_expert_weight_movement_cost_estimate_ms"])
            self.assertFalse(result["workload_cost_model"]["expert_movement_scoring_enabled"])
            self.assertEqual(result["selected_config"]["score_components"]["expert_weight_movement_penalty"], 0)

    def test_shape_profiles_do_not_use_initial_ep_as_future_source_ownership(self):
        spec = importlib.util.spec_from_file_location("resident_cost_driver", ROOT / "scripts/run_k8s_moe_f1_f2.py")
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        config = {"num_hidden_layers": 2, "hidden_size": 256, "num_attention_heads": 4,
                  "num_key_value_heads": 2, "num_experts": 12, "moe_intermediate_size": 128}
        hardware = {"hardware_fingerprint": "cpu-fixture", "gpus": [{"model_manifest": {
            "config": config, "total_weight_bytes": 10000000}}]}
        network = {"minimum_throughput_gbps": 10}
        profile = {"shape": {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
                              "data_parallel_size": 3, "replica_count": 1, "num_gpus": 3},
                   "latency_avg_ms": 100, "throughput_req_s": 10,
                   "deployment_ready_latency_ms": 20000,
                   "artifact": "not-read.json", "artifact_sha256": "fixture"}
        original = copy.deepcopy(profile)
        for initial_ep in (2, 4):
            experiment = {"model": {"dtype": "bfloat16"},
                          "workload": {"prompt_tokens": 64},
                          "initial_parallel": {"data_parallel_size": initial_ep}}
            capability = driver.build_capability(experiment, hardware, network, [profile])
            row = capability["supported_configs"][0]
            self.assertEqual(row["load_time_estimate_ms"], 20000)
            self.assertIn("cold_start", row["load_cost_semantics"])
            self.assertIn("tcp_proxy", row["migration_cost_semantics"])
            self.assertIsNone(row["expert_weight_movement_cost_estimate_ms"])
            self.assertIsNone(row["expert_weight_movement_bytes_estimate"])
            self.assertFalse(row["resident_transition_verified"])
            self.assertFalse(capability["resident_transition_verified"])
        self.assertEqual(profile, original)


if __name__ == "__main__":
    unittest.main()
