#!/usr/bin/env python3
"""Offline structural audit of the local protocol; no observed performance data.

The rank-placement counterexample deliberately uses synthetic routing counts.
It proves that current instance-coverage scoring discards rank identity, not
that either placement would be faster with the configured collective backend.
"""

import argparse
import json
from pathlib import Path

from sllm.spot.context_migration import ContextMetadata, MigrationTarget, estimate_expert_dispatch_cost


def audit(spec, config):
    layers, experts = config["num_hidden_layers"], config["num_local_experts"]
    if experts != 40 or config["model_type"] != "granitemoe":
        raise ValueError("this_counterexample_requires_actual_40_expert_Granite_geometry")
    histogram = {f"layer:{layer}/expert:{expert}": (100 if expert < 8 else 1)
                 for layer in range(layers) for expert in range(experts)}
    source = ContextMetadata(request_id="CPU-fixture", instance_id="source", node_id="source-device",
                             metadata={"moe_route_histogram_available": True,
                                       "moe_route_histogram_source": "synthetic_CPU_counterexample_not_observed",
                                       "per_request_expert_route_histogram": {"CPU-fixture": histogram}})
    rows = []
    for reversed_ranks in (False, True):
        placement = {key: {"rank_id": f"ep-rank:{int(key.split('expert:')[1]) // 20 ^ int(reversed_ranks)}"}
                     for key in histogram}
        target = MigrationTarget(instance_id="target-B" if reversed_ranks else "target-A", node_id="same-target",
                                 metadata={"expert_placement_available": True,
                                           "expert_placement_snapshot": placement})
        cost = estimate_expert_dispatch_cost(source, target, {"enable_moe_expert_locality": True,
                                                             "expert_dispatch_weight": 1.0})
        # Conditional count for a hypothetical rank-0 ingress, NOT measured
        # dispatch bytes or a verified target frontend/rank assignment.
        logical_remote = sum(count for key, count in histogram.items()
                             if placement[key]["rank_id"] != "ep-rank:0")
        rows.append({"target": target.instance_id, "current_coverage_cost": cost["cost"],
                     "current_coverage_ratio": cost["locality_ratio"],
                     "rank_locality_available": cost["rank_locality_available"],
                     "logical_remote_assignment_ratio_if_ingress_rank0": logical_remote / sum(histogram.values())})
    dim = config["hidden_size"] // config["num_attention_heads"]
    per_token = 2 * layers * config["num_key_value_heads"] * dim * 2
    w = spec["workload"]
    return {
        "scope": "offline_structural_protocol_audit_and_synthetic_counterexample_not_GPU_measurement",
        "GPU_runs": 0, "formal_ready": False,
        "BF16_KV_bytes_per_computed_token_per_request_per_DP_rank_TP1": per_token,
        "planned_prompt_tokens": w["prompt_tokens"], "planned_output_tokens": w["output_tokens"],
        "planned_KV_bytes_at_512_output_tokens": (w["prompt_tokens"] + 512) * per_token,
        "whole_run_P95_risk": {"total_requests": w["request_count"],
                               "one_directly_affected_request_fraction": 1 / w["request_count"],
                               "four_directly_affected_requests_fraction": 4 / w["request_count"],
                               "actual_affected_request_count_measured": False,
                               "interpretation": "A small directly affected cohort may fall above whole-run P95; downstream queueing can also affect other requests. Report fixed recovery-window and affected-cohort metrics as well."},
        "F2_migration_counterexample": rows,
        "current_cost_ties_despite_different_conditional_rank_assignments": rows[0]["current_coverage_cost"] == rows[1]["current_coverage_cost"],
        "confirmed_limitations": [
            "Current migration scoring uses deployment-level expert coverage, not target ingress rank to expert owner identity.",
            "No executing target-ingress-rank contract or measured all-to-all latency benefit is established by this fixture.",
            "The configured allgather_reducescatter backend may move dense activations independently of top-k locality; count differences are not evidence of physical communication savings.",
            "Longer requests do not fix missing rank-aware execution or guarantee distinct selected shapes.",
        ],
        "next_minimal_experiment": "After source-preserving handoff is connected, record executed ingress ranks, expert ownership and real route counts under one frozen workload. Compare actual decisions and transition costs before running the full F2 matrix.",
        "measured_F1_results": None, "measured_F2_results": None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(json.loads(args.spec.read_text()), json.loads(args.model_config.read_text()))
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))
