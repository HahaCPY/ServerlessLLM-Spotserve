"""Granite CPU model geometry; this does not enable a serving transition."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]


def driver():
    spec = importlib.util.spec_from_file_location("granite_initial_driver", ROOT / "scripts/run_k8s_moe_f1_f2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def granite_config():
    return {"model_type": "granitemoe", "architectures": ["GraniteMoeForCausalLM"],
            "num_hidden_layers": 32, "hidden_size": 1536, "num_attention_heads": 24,
            "num_key_value_heads": 8, "num_local_experts": 40, "num_experts_per_tok": 8,
            "intermediate_size": 512}


class GraniteInitialGeometryTests(unittest.TestCase):
    def setUp(self):
        self.driver = driver()

    def test_real_granite_geometry_uses_routed_intermediate_size(self):
        self.assertEqual(self.driver._routed_expert_weight_bytes(granite_config(), 2), 6039797760)

    def test_architecture_identifies_granite_without_model_type(self):
        config = granite_config()
        config.pop("model_type")
        self.assertEqual(self.driver._routed_expert_weight_bytes(config, 2), 6039797760)

    def test_qwen_routed_width_does_not_use_shared_or_dense_width(self):
        config = {"num_hidden_layers": 24, "hidden_size": 2048, "num_experts": 60,
                  "moe_intermediate_size": 1408, "intermediate_size": 5632,
                  "shared_expert_intermediate_size": 5632}
        self.assertEqual(self.driver._routed_expert_weight_bytes(config, 2), 24914165760)

    def test_unrelated_model_does_not_guess_the_dense_width(self):
        config = granite_config()
        config.update(model_type="unknown_moe", architectures=["UnknownMoeForCausalLM"])
        with self.assertRaisesRegex(self.driver.ExperimentError, "routed-expert weight geometry"):
            self.driver._routed_expert_weight_bytes(config, 2)

    def test_granite_kv_geometry_and_even_expert_partition(self):
        config = granite_config()
        self.assertEqual(self.driver._kv_bytes_per_request(config, 4096, 2), 268435456)
        self.assertEqual([size for size in (1, 2, 3, 4) if config["num_local_experts"] % size == 0], [1, 2, 4])

    def test_capability_stays_cold_start_only_and_formal_gate_stays_closed(self):
        config = granite_config()
        spec = {"model": {"dtype": "bfloat16"}, "workload": {"prompt_tokens": 4096}}
        hardware = {"hardware_fingerprint": "CPU-fixture", "gpus": [{"model_manifest": {
            "config": config, "total_weight_bytes": 6597586944}}]}
        profile = {"shape": {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
                              "data_parallel_size": 2, "replica_count": 1, "num_gpus": 2},
                   "latency_avg_ms": 100, "throughput_req_s": 2,
                   "deployment_ready_latency_ms": 1000, "artifact": "not-read.json",
                   "artifact_sha256": "CPU-fixture"}
        result = self.driver.build_capability(spec, hardware, {"minimum_throughput_gbps": 10}, [profile])
        self.assertEqual(result["routed_expert_weight_bytes_estimate"], 6039797760)
        self.assertFalse(result["resident_transition_verified"])
        self.assertIsNone(result["supported_configs"][0]["expert_weight_movement_cost_estimate_ms"])
        from sllm.spot.model_context import formal_model_context_readiness

        self.assertFalse(formal_model_context_readiness()["formal_ready"])


if __name__ == "__main__":
    unittest.main()
