"""Four-card single-host protocol, distinct from runtime correctness evidence."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("local_granite_driver", ROOT / "scripts/run_k8s_moe_f1_f2.py")
DRIVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DRIVER)
CONFIG = ROOT / "benchmarks/spotserve/formal/local_granite_4gpu_initial.json"


def config():
    return json.loads(CONFIG.read_text())


def hardware():
    from test_granite_initial_support import granite_config
    model = {**granite_config(), "max_position_embeddings": 131072}
    nodes = [{"ray_node_id": f"node-{rank}", "gpu_count": 1, "worker_ids": [str(rank)],
              "physical_host_markers": ["spotserve_physical_host_same"]} for rank in range(4)]
    rows = [{"gpu": {"uuid": f"GPU-{rank}", "name": "test-only-5070-Ti", "memory_total_mib": 16303,
                      "memory_used_mib": 0, "driver_version": "fixture-driver"},
             "torch_version": "2.9.0", "torch_cuda_version": "12.8", "vllm_version": "0.11.2",
             "image_digest": "sha256:CPU-fixture", "model_manifest": {
                 "config": model, "manifest_sha256": "CPU-fixture", "total_weight_bytes": 6597586944}}
            for rank in range(4)]
    return {"nodes": nodes, "gpus": rows, "image_digest": "sha256:CPU-fixture"}


class LocalGraniteProtocolTests(unittest.TestCase):
    def test_explicit_four_card_spec_and_trace_validate(self):
        spec = config()
        before = copy.deepcopy(spec)
        DRIVER.validate_spec(spec)
        DRIVER.validate_cluster_profile(spec, hardware())
        self.assertEqual(spec, before)
        trace = DRIVER.load_trace_plan(spec)
        self.assertEqual(trace["expected_capacity_path"], [4, 3, 4])
        self.assertEqual(len(DRIVER.formal_run_order(20261113, 1, False, "f1")), 4)
        self.assertEqual(len(DRIVER.formal_run_order(20261113, 1, False, "f2")), 4)

    def test_old_default_still_requires_eight_and_unknown_protocol_is_not_an_escape(self):
        spec = config()
        spec.pop("protocol")
        with self.assertRaisesRegex(DRIVER.ExperimentError, "exactly 8"):
            DRIVER.validate_spec(spec)
        spec["protocol"] = "any-gpu-count"
        with self.assertRaisesRegex(DRIVER.ExperimentError, "unsupported experiment protocol"):
            DRIVER.validate_spec(spec)

    def test_ep3_and_no_spare_or_oversized_recovery_are_rejected(self):
        for fault in ("ep3", "no_spare", "large_target", "wrong_model"):
            spec = config()
            if fault == "ep3":
                spec["candidate_shapes"][1].update(data_parallel_size=3, num_gpus=3)
            elif fault == "no_spare":
                spec["initial_parallel"].update(data_parallel_size=2, num_gpus=2)
            elif fault == "large_target":
                spec["experiment"]["maximum_recovery_target_gpus"] = 4
            else:
                spec["model"]["architectures"] = ["Qwen2MoeForCausalLM"]
            with self.assertRaises(DRIVER.ExperimentError, msg=fault):
                DRIVER.validate_spec(spec)

    def test_distinct_or_missing_host_identity_cannot_be_reported_as_single_host(self):
        for fault in ("different", "missing"):
            data = hardware()
            data["nodes"][3]["physical_host_markers"] = ["other-host"] if fault == "different" else []
            with self.assertRaisesRegex(DRIVER.ExperimentError, "single-host protocol"):
                DRIVER.validate_cluster_profile(config(), data)

    def test_duplicate_gpu_or_busy_card_cannot_pass_the_four_card_gate(self):
        for fault in ("duplicate", "busy"):
            data = hardware()
            if fault == "duplicate":
                data["gpus"][3]["gpu"]["uuid"] = "GPU-0"
            else:
                data["gpus"][3]["gpu"]["memory_used_mib"] = 4096
            with self.assertRaises(DRIVER.ExperimentError, msg=fault):
                DRIVER.validate_cluster_profile(config(), data)

    def test_recovery_target_protects_healthy_replica_and_pinned_source(self):
        spec = config()
        capability = {"supported_configs": spec["candidate_shapes"]}
        nodes = {"nodes": [{"worker_ids": [str(rank)]} for rank in range(4)]}
        for experiment, treatments in (("f1", DRIVER.F1_TREATMENTS), ("f2", DRIVER.F2_TREATMENTS)):
            for treatment in treatments:
                result = DRIVER.formal_deploy_config(spec, nodes, capability, experiment,
                                                      treatment, "granite-fixture", Path("/unused/metrics"))
                self.assertEqual(result["router_config"]["reparallelization_config"]["max_data_parallel_size"], 2)
                if result["router_config"]["recovery_policy"] == "stateful_recovery":
                    self.assertTrue(result["router_config"]["reparallelization_config"]["require_model_context_reuse"])

    def test_formal_mode_still_stops_before_http_gpu_or_output_creation(self):
        with tempfile.TemporaryDirectory(prefix="local-granite-formal-gate-") as tmp:
            output = Path(tmp) / "must-not-exist"
            args = ["driver", "--config", str(CONFIG), "--output-dir", str(output),
                    "--experiment", "f1", "--repeats", "3", "--phase", "formal"]
            with patch("sys.argv", args), \
                    patch.object(DRIVER, "probe_cluster", side_effect=AssertionError("must not reserve GPUs")), \
                    patch.object(DRIVER, "check_existing_endpoint", side_effect=AssertionError("must not call HTTP")):
                self.assertEqual(DRIVER.main(), 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
