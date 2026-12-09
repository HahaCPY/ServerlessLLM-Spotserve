"""CPU-only formal-config wiring; fixtures are not measured GPU profiles."""

import ast
import copy
import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path

from sllm.spot.reparallelization import (
    ParallelConfig,
    _score_parallel_candidates_for_workload,
)


ROOT = Path(__file__).resolve().parents[2]


class FormalMoePolicyWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        module_spec = importlib.util.spec_from_file_location(
            "formal_moe_wiring_driver", ROOT / "scripts/run_k8s_moe_f1_f2.py"
        )
        cls.driver = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(cls.driver)
        cls.spec = json.loads((ROOT / "benchmarks/spotserve/formal/"
                              "k8s_qwen15_moe_a27b_8gpu.json").read_text())
        # Reuse existing pure CPU fixtures without importing pytest or Ray.
        tree = ast.parse((ROOT / "tests/spotserve_test/test_k8s_moe_f1_f2.py").read_text())
        helpers = ast.Module(body=[node for node in tree.body
                                  if isinstance(node, ast.FunctionDef)
                                  and node.name in {"fake_hardware", "fake_capability"}],
                             type_ignores=[])
        cls.fixtures = {}
        exec(compile(helpers, "<existing CPU fixtures>", "exec"), cls.fixtures)

    def config(self, treatment, family="f2", spec=None):
        return self.driver.formal_deploy_config(
            self.spec if spec is None else spec,
            self.fixtures["fake_hardware"](), self.fixtures["fake_capability"](),
            family, treatment, "cpu-only", Path("not-written.jsonl"),
        )["router_config"]

    @staticmethod
    def candidates():
        return [ParallelConfig(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=ep, replica_count=1, total_gpus=ep,
            unused_gpus=8-ep, score=0.0, reason="synthetic_CPU_fixture",
            enable_expert_parallel=True, latency_estimate_ms=latency,
            throughput_estimate_req_s=throughput,
            expert_weight_movement_cost_estimate_ms=movement,
            expert_placement_movement_observation_available=True,
            expert_placement_movement_source="synthetic_CPU_fixture",
        ) for ep, latency, throughput, movement in (
            (2, 100.0, 10.0, 240.0), (3, 110.0, 8.0, 120.0),
            (4, 105.0, 10.0, 0.0),
        )]

    def test_actual_qwen_config_registers_policy_and_horizon(self):
        self.driver.validate_spec(self.spec)
        for family, treatments in (("f1", self.driver.F1_TREATMENTS),
                                   ("f2", self.driver.F2_TREATMENTS)):
            for treatment in treatments:
                with self.subTest(family=family, treatment=treatment):
                    router = self.config(treatment, family)
                    planner = router["reparallelization_config"]
                    enabled = router["treatment_audit"]["moe_reparallelization"]
                    expected = "spotserve_algorithm1_moe" if enabled else "spotserve_algorithm1"
                    self.assertEqual(planner["selection_policy"], expected)
                    self.assertEqual(router["treatment_audit"]["selection_policy"], expected)
                    self.assertEqual(planner.get("transition_amortization_requests"),
                                     24 if enabled else None)

    def test_actual_f2_configs_change_ranking_on_identical_inputs(self):
        candidates = self.candidates()
        before = list(candidates)
        for arrival in (1.0, 20.0):
            for treatment in self.driver.F2_TREATMENTS:
                with self.subTest(arrival=arrival, treatment=treatment):
                    router = self.config(treatment)
                    planner = {**router["reparallelization_config"],
                               "arrival_rate_req_s": arrival}
                    ranked, audit = _score_parallel_candidates_for_workload(
                        candidates, planner, {})
                    enabled = router["treatment_audit"]["moe_reparallelization"]
                    self.assertEqual([row.data_parallel_size for row in ranked],
                                     [4, 2, 3] if enabled else [2, 4, 3])
                    self.assertEqual(audit["selection_branch"],
                                     "min_latency_meeting_arrival_rate" if arrival == 1.0
                                     else "max_throughput")
        self.assertEqual(candidates, before)

    def test_unknown_cost_is_not_filled_by_formal_wiring(self):
        candidates = [replace(row, expert_weight_movement_cost_estimate_ms=None)
                      for row in self.candidates()]
        for treatment in ("reparallelization_only", "full_moe_spotserve"):
            planner = {**self.config(treatment)["reparallelization_config"],
                       "arrival_rate_req_s": 1.0}
            with self.subTest(treatment=treatment), self.assertRaisesRegex(
                    ValueError, "complete_source_aware_movement_costs"):
                _score_parallel_candidates_for_workload(candidates, planner, {})

    def test_horizon_must_be_registered_positive_integer(self):
        for value in (None, False, 0, -1, 24.0, "24"):
            spec = copy.deepcopy(self.spec)
            spec["experiment"]["transition_amortization_requests"] = value
            with self.subTest(value=value), self.assertRaisesRegex(
                    self.driver.ExperimentError, "transition_amortization_requests"):
                self.driver.validate_spec(spec)

    def test_unregistered_policy_is_rejected(self):
        spec = copy.deepcopy(self.spec)
        spec["experiment"]["moe_selection_policy"] = "not-a-policy"
        with self.assertRaisesRegex(self.driver.ExperimentError, "moe_selection_policy"):
            self.driver.validate_spec(spec)

    def test_other_protocols_do_not_implicitly_opt_in(self):
        spec = copy.deepcopy(self.spec)
        del spec["experiment"]["moe_selection_policy"]
        del spec["experiment"]["transition_amortization_requests"]
        router = self.config("full_moe_spotserve", spec=spec)
        self.assertEqual(router["reparallelization_config"]["selection_policy"],
                         "spotserve_algorithm1")
        self.assertNotIn("transition_amortization_requests", router["reparallelization_config"])

    def test_eight_single_gpu_ray_workers_allow_uneven_physical_host_distribution(self):
        hardware = self.fixtures["fake_hardware"]()
        manifest = {"manifest_sha256": "synthetic-checkpoint", "config": {
            "architectures": ["Qwen2MoeForCausalLM"], "num_experts": 60,
            "max_position_embeddings": 32768,
        }}
        hardware.update(image_digest="sha256:synthetic-image", gpus=[{
            "gpu": {"uuid": f"synthetic-{index}", "name": "synthetic-GPU",
                    "memory_total_mib": 32768, "memory_used_mib": 0,
                    "driver_version": "synthetic-driver"},
            "torch_version": "synthetic-torch", "torch_cuda_version": "synthetic-cuda",
            "vllm_version": "synthetic-vllm", "image_digest": "sha256:synthetic-image",
            "model_manifest": manifest,
        } for index in range(8)])
        spec = copy.deepcopy(self.spec)
        spec["cluster"]["require_physical_host_markers"] = True
        # Physical-host GPU counts need not be equal. Ray still sees eight
        # isolated single-GPU workers, not three multi-GPU Ray nodes.
        for host_counts in ((8,), (4, 4), (3, 3, 2), (4, 3, 1), (6, 1, 1)):
            with self.subTest(physical_host_gpu_counts=host_counts):
                host_ids = [host for host, count in enumerate(host_counts)
                            for _ in range(count)]
                self.assertEqual(len(host_ids), 8)
                for node, host_id in zip(hardware["nodes"], host_ids):
                    node["physical_host_markers"] = [f"spotserve_physical_host_{host_id}"]
                self.driver.validate_cluster_profile(spec, hardware)
                for shape in spec["candidate_shapes"]:
                    self.assertEqual(self.driver.local_dp_size(shape, hardware), 1)
                    self.assertEqual(self.driver.ray_dp_pack_strategy(shape, hardware), "fill")
        # Three multi-GPU Ray workers are a different, unsupported contract;
        # never silently pass it by equating physical hosts with Ray workers.
        hardware["nodes"] = hardware["nodes"][:3]
        with self.assertRaisesRegex(self.driver.ExperimentError, "distinct Ray GPU nodes"):
            self.driver.validate_cluster_profile(spec, hardware)


if __name__ == "__main__":
    unittest.main()
