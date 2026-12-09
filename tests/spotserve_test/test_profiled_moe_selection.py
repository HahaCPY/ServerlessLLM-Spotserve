"""CPU selection contracts; synthetic costs do not establish GPU correctness."""

from dataclasses import replace
import unittest

from sllm.spot.reparallelization import (
    ParallelConfig, _score_parallel_candidates_for_workload, plan_dynamic_reparallelization,
)


def candidate(ep=2, latency=100.0, throughput=10.0, movement=240.0):
    return ParallelConfig(
        tensor_parallel_size=1, pipeline_parallel_size=1,
        data_parallel_size=ep, replica_count=1, total_gpus=ep,
        unused_gpus=8 - ep, score=0.0, reason="CPU_fixture",
        enable_expert_parallel=True, latency_estimate_ms=latency,
        throughput_estimate_req_s=throughput,
        expert_weight_movement_cost_estimate_ms=movement,
        expert_placement_movement_observation_available=True,
        expert_placement_movement_source="synthetic_CPU_fixture",
    )


def select(rows, **overrides):
    config = dict(
        selection_policy="spotserve_algorithm1_moe", queue_model="none",
        enable_workload_cost_model=True, arrival_rate_req_s=1.0,
        transition_amortization_requests=24,
        expert_weight_movement_penalty_weight=1.0,
    )
    config.update(overrides)
    return _score_parallel_candidates_for_workload(rows, config, {})


class ProfiledMoeSelectionTests(unittest.TestCase):
    def test_opt_in_cost_changes_choice_and_preserves_paper_baseline(self):
        rows = [candidate(), candidate(ep=4, latency=105.0, movement=0.0)]
        original = list(rows)
        baseline, _ = select(rows, selection_policy="spotserve_algorithm1")
        ranked, audit = select(rows)
        self.assertEqual(baseline[0].data_parallel_size, 2)
        self.assertEqual(ranked[0].data_parallel_size, 4)
        self.assertEqual(audit["selection_policy"], "spotserve_algorithm1_moe")
        self.assertEqual(ranked[1].score_components["amortized_expert_movement_ms"], 10.0)
        self.assertEqual(ranked[1].score_components["ranking_latency_ms"], 110.0)
        self.assertEqual(ranked[1].latency_estimate_ms, 100.0)
        self.assertEqual(ranked[1].queue_penalty_ms, 0.0)
        self.assertEqual(rows, original)

    def test_explicit_amortization_horizon_changes_tradeoff(self):
        rows = [candidate(), candidate(ep=4, latency=105.0, movement=0.0)]
        ranked, _ = select(rows, transition_amortization_requests=240)
        self.assertEqual(ranked[0].data_parallel_size, 2)
        for value in (None, 0, -1, True, 2.0, "24"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "amortization"):
                select(rows, transition_amortization_requests=value)

    def test_unknown_or_invalid_costs_are_never_assumed_zero(self):
        for value in (None, -1, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "source_aware"):
                select([candidate(movement=value)])
        missing = (
            {"expert_placement_movement_observation_available": False},
            {"expert_placement_movement_source": "unavailable"},
            {"expert_placement_unknown_movement_expert_count": 1},
        )
        for changes in missing:
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "source_aware"):
                select([replace(candidate(), **changes)])

    def test_weight_validation_and_overflow(self):
        for value in (-1, True, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "movement_weight"):
                select([candidate()], expert_weight_movement_penalty_weight=value)
        with self.assertRaisesRegex(ValueError, "not_finite"):
            select([candidate(movement=1e308)], expert_weight_movement_penalty_weight=1e308)

    def test_zero_weight_matches_baseline_order_without_relaxing_coverage(self):
        rows = [candidate(), candidate(ep=4, latency=105.0, movement=0.0)]
        ranked, _ = select(rows, expert_weight_movement_penalty_weight=0.0)
        baseline, _ = select(rows, selection_policy="spotserve_algorithm1")
        self.assertEqual([c.data_parallel_size for c in ranked],
                         [c.data_parallel_size for c in baseline])
        with self.assertRaisesRegex(ValueError, "source_aware"):
            select([candidate(movement=None)], expert_weight_movement_penalty_weight=0.0)

    def test_throughput_feasibility_still_precedes_cost(self):
        rows = [candidate(throughput=2.0, movement=240000.0),
                candidate(ep=4, throughput=0.5, movement=0.0)]
        ranked, audit = select(rows)
        self.assertEqual(ranked[0].data_parallel_size, 2)
        self.assertEqual(audit["selection_branch"], "min_latency_meeting_arrival_rate")
        ranked, audit = select(rows, arrival_rate_req_s=100.0)
        self.assertEqual(ranked[0].data_parallel_size, 2)
        self.assertEqual(audit["selection_branch"], "max_throughput")

    def test_equal_overloaded_throughputs_use_amortized_cost(self):
        rows = [candidate(), candidate(ep=4, latency=105.0, movement=0.0)]
        for queue_model in ("none", "md1_aggregate"):
            with self.subTest(queue_model=queue_model):
                ranked, _ = select(rows, arrival_rate_req_s=100.0, queue_model=queue_model)
                self.assertEqual(ranked[0].data_parallel_size, 4)
                self.assertEqual(ranked[0].score_components["ranking_latency_ms"], 105.0)

    def test_queue_delay_and_movement_are_separate(self):
        ranked, _ = select([candidate()], queue_model="md1_aggregate")
        self.assertAlmostEqual(ranked[0].queue_penalty_ms, 1000 * .1 / (2 * 10 * .9))
        self.assertAlmostEqual(ranked[0].score_components["ranking_latency_ms"],
                               110.0 + ranked[0].queue_penalty_ms)

    def test_invalid_service_profiles_stay_rejected(self):
        rows = [candidate(latency=0.0, movement=None), candidate(ep=4, movement=0.0)]
        ranked, audit = select(rows)
        self.assertEqual(len(ranked), 1)
        self.assertEqual(audit["rejected_unprofiled_candidate_count"], 1)
        self.assertEqual(select([])[0], [])

    def test_verified_noop_can_use_known_zero_movement(self):
        row = replace(candidate(movement=0.0),
            expert_placement_movement_observation_available=False,
            expert_placement_movement_source="unavailable",
            transition_assessment={"eligible": True, "kind": "unchanged"})
        ranked, _ = select([row])
        self.assertEqual(ranked[0].score_components["amortized_expert_movement_ms"], 0.0)

    def test_public_planner_checks_gpu_count_for_new_policy(self):
        with self.assertRaisesRegex(ValueError, "gpu_count_does_not_match"):
            plan_dynamic_reparallelization("CPU_fixture", {
                str(i): {"state": "ready", "total_gpu": 1} for i in range(4)
            }, {"backend": "vllm", "backend_capability": {"supported_configs": [{
                "tensor_parallel_size": 1, "pipeline_parallel_size": 1,
                "data_parallel_size": 2, "replica_count": 1, "num_gpus": 3,
                "enable_expert_parallel": True,
            }]}}, {"selection_policy": "spotserve_algorithm1_moe"})


if __name__ == "__main__":
    unittest.main()
