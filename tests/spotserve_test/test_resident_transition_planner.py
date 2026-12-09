"""CPU planner contracts; a cold-start profile is not a serving resize capability."""

import copy
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

from sllm.spot.reparallelization import ParallelPlan, plan_dynamic_reparallelization
from sllm.spot.metrics import make_replanning_event


def pool(count=4):
    return {str(i): {"total_gpu": 1, "free_gpu": 0, "state": "ready"}
            for i in range(count)}


def profile(size, latency=100):
    return {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
            "data_parallel_size": size, "replica_count": 1,
            "enable_expert_parallel": True, "num_gpus": size,
            "latency_estimate_ms": latency, "throughput_estimate_req_s": 10,
            "load_time_estimate_ms": 100000, "migration_cost_estimate_ms": 999,
            "expert_weight_movement_cost_estimate_ms": 999}


def active(nodes=None, placement=None):
    return ParallelPlan("m", "vllm", 1, data_parallel_size=4,
                        enable_expert_parallel=True, num_gpus=4,
                        target_nodes=nodes or ["3", "1", "2", "0"],
                        expert_placement_plan=placement).to_dict()


def decide(rows, current=None, workers=None, **planner):
    return plan_dynamic_reparallelization(
        "m", workers or pool(), model_config={
            "backend": "vllm", "current_parallel_plan": current,
            "backend_capability": {"supported_configs": rows}},
        planner_config={"selection_policy": "spotserve_algorithm1",
                        "arrival_rate_req_s": 1,
                        "require_model_context_reuse": True,
                        "disable_logical_expert_placement": True, **planner})


class ResidentTransitionPlannerTests(unittest.TestCase):
    def test_profiled_target_is_not_an_executable_resident_transition(self):
        result = decide([profile(3)], active())
        self.assertEqual(result["action"], "transition_blocked")
        self.assertIsNone(result["parallel_plan"])
        rejected = result["transition_feasibility"]["rejected_candidates"]
        self.assertEqual(len(rejected), 1)
        self.assertIn("resident_serving_transition_not_connected", rejected[0]["reason"])

    def test_unchanged_plan_keeps_occupied_survivors_and_rank_order(self):
        source = active()
        for policy in ("spotserve_algorithm1", "weighted_score"):
            with self.subTest(policy=policy):
                result = decide([profile(3, 1), profile(4)], source,
                                selection_policy=policy,
                                enable_workload_cost_model=True,
                                require_free_gpu_overlap=True)
                self.assertEqual(result["action"], "unchanged")
                self.assertEqual(result["selected_data_parallel_size"], 4)
                self.assertEqual(result["parallel_plan"]["target_nodes"], source["target_nodes"])
                self.assertEqual(result["selected_load_time_estimate_ms"], 0)
                self.assertEqual(result["selected_migration_cost_estimate_ms"], 0)
                self.assertEqual(result["selected_expert_weight_movement_cost_estimate_ms"], 0)
                self.assertEqual(result["transition_capacity_mode"], "resident_context_preflight")

    def test_missing_source_identity_never_authorizes_a_recreate(self):
        result = decide([profile(3)])
        self.assertEqual(result["action"], "transition_blocked")
        self.assertIn("source_plan_unavailable", str(result["transition_feasibility"]))

    def test_replacement_worker_is_not_mistaken_for_a_noop(self):
        workers = pool(5)
        workers["0"]["state"] = "dead"
        result = decide([profile(4)], active(), workers)
        self.assertEqual(result["action"], "transition_blocked")
        self.assertIsNone(result["parallel_plan"])

    def test_alive_node_without_its_old_gpu_is_not_a_noop(self):
        workers = pool(5)
        workers["0"]["total_gpu"] = 0
        result = decide([profile(4)], active(), workers)
        self.assertEqual(result["action"], "transition_blocked")

    def test_changed_expert_mapping_is_not_a_noop(self):
        source = active(placement={"placement_fingerprint": "old-mapping"})
        result = decide([profile(4)], source)
        self.assertEqual(result["action"], "transition_blocked")

    def test_configuration_flags_cannot_fabricate_runtime_support(self):
        result = decide([profile(3)], active(),
                        resident_model_context_transport_connected=True,
                        gpu_correctness_gate_passed=True, formal_ready=True)
        self.assertEqual(result["action"], "transition_blocked")

    def test_blocked_reason_survives_metrics_serialization(self):
        result = decide([profile(3)], active())
        event = make_replanning_event(model="m", event="preempt", decision=result,
                                      node_id=None, instance_id=None)
        self.assertEqual(event["action"], "transition_blocked")
        self.assertEqual(event["transition_feasibility"], result["transition_feasibility"])
        self.assertEqual(event["transition_capacity_mode"], "resident_context_preflight")

    def test_noop_does_not_claim_native_gpu_or_kv_validation(self):
        result = decide([profile(4)], active())
        audit = result["selected_config"]["transition_assessment"]
        self.assertEqual(audit["kind"], "unchanged")
        self.assertFalse(audit["gpu_runtime_verified"])
        self.assertFalse(audit["checkpoint_reload_authorized"])

    def test_source_plan_is_not_mutated(self):
        source = active()
        before = copy.deepcopy(source)
        decide([profile(4), profile(3)], source)
        self.assertEqual(source, before)

    def test_noop_does_not_inherit_cold_start_fallback_costs(self):
        result = decide([profile(4)], active(), selection_policy="weighted_score",
                        enable_workload_cost_model=True, model_load_time_ms=10000,
                        load_time_per_gpu_ms=1000, migration_cost_ms=5000,
                        migration_cost_per_gpu_ms=500, migration_cost_per_replica_ms=250)
        self.assertEqual(result["selected_load_time_estimate_ms"], 0)
        self.assertEqual(result["selected_migration_cost_estimate_ms"], 0)

    def test_batch_change_is_not_a_noop(self):
        changed = profile(4)
        changed["batch_size"] = 16
        result = decide([changed], active())
        self.assertEqual(result["action"], "transition_blocked")

    def test_missing_service_profile_is_not_reported_as_a_transition_failure(self):
        invalid_profile = profile(4)
        invalid_profile["throughput_estimate_req_s"] = 0
        result = decide([invalid_profile, profile(3)], active())
        self.assertEqual(result["action"], "no_capacity")
        self.assertEqual(result["transition_feasibility"]["eligible_candidate_count"], 1)
        self.assertEqual(result["workload_cost_model"]["selection_branch"], "no_valid_profile")

    def test_legacy_diagnostic_keeps_its_explicit_recreate_semantics(self):
        result = decide([profile(3, 1), profile(4)], active(),
                        require_model_context_reuse=False)
        self.assertEqual(result["action"], "reparallelize")
        self.assertEqual(result["selected_data_parallel_size"], 3)


class RouterSourceSnapshotTests(unittest.TestCase):
    """Exercise the actual pure router method without importing Ray/vLLM."""

    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "sllm/routers/roundrobin_router.py"
        tree = ast.parse(path.read_text())
        router = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == "RoundRobinRouter")
        method = next(node for node in router.body if isinstance(node, ast.FunctionDef)
                      and node.name == "_resident_source_plan_snapshot")
        namespace = {"InstanceState": SimpleNamespace(READY="ready")}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        self.snapshot = namespace[method.name]

    def test_ready_deployment_supplies_actual_plan(self):
        plan = ParallelPlan.from_dict(active())
        deployment = SimpleNamespace(plan=plan, instances={"live": SimpleNamespace(state="ready")})
        router = SimpleNamespace(reparallelization_config={"require_model_context_reuse": True},
                                 _ensure_vllm_reparallelization_adapter=lambda: True,
                                 _vllm_active_deployment=lambda: deployment)
        self.assertEqual(self.snapshot(router), plan.to_dict())

    def test_unready_or_missing_deployment_does_not_fabricate_source(self):
        for deployment in (None, SimpleNamespace(instances={}),
                           SimpleNamespace(instances={"lost": SimpleNamespace(state="dead")})):
            router = SimpleNamespace(reparallelization_config={"require_model_context_reuse": True},
                                     _ensure_vllm_reparallelization_adapter=lambda: True,
                                     _vllm_active_deployment=lambda: deployment)
            self.assertIsNone(self.snapshot(router))

    def test_legacy_diagnostic_does_not_construct_a_resident_adapter(self):
        def forbidden():
            raise AssertionError("legacy path must not query resident source")
        router = SimpleNamespace(reparallelization_config={},
                                 _ensure_vllm_reparallelization_adapter=forbidden)
        self.assertIsNone(self.snapshot(router))


if __name__ == "__main__":
    unittest.main()
