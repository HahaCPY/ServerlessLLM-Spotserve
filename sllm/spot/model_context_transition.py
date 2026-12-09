"""Serving-transition preflight, distinct from cold-start shape capabilities.

Only a true no-op is currently executable by the resident-context planner.
The tested EP4/EP3 layer installation and source-only pause are NOT a connected
serving resize. Configuration flags or a measured shape must not advertise one.
"""

from collections.abc import Mapping


def _identity(plan):
    if not isinstance(plan, Mapping):
        return None
    keys = ("tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "replica_count", "num_gpus")
    values = tuple(plan.get(key) for key in keys)
    if any(type(value) is not int or value < 1 for value in values):
        return None
    tp, pp, dp, replicas, gpus = values
    if tp * pp * dp * replicas != gpus:
        return None
    batch = plan.get("batch_size", 0)
    ep = plan.get("enable_expert_parallel")
    nodes = plan.get("target_nodes")
    if (type(ep) is not bool or type(batch) is not int or batch < 0
            or not isinstance(nodes, (list, tuple)) or not nodes
            or any(not isinstance(node, str) or not node for node in nodes)
            or len(set(nodes)) != len(nodes)
            or not plan.get("model_name") or not plan.get("backend")):
        return None
    return (plan["model_name"], plan["backend"], *values, ep, batch, tuple(nodes),
            plan.get("expert_placement_plan") or None)


def same_resident_shape(source, target):
    """Exclude node selection/placement, but include the actual batch setting."""
    left, right = _identity(source), _identity(target)
    return left is not None and right is not None and left[:-2] == right[:-2]


def _source_capacity_is_live(source, worker_nodes):
    capacity = 0
    for node in source["target_nodes"]:
        info = worker_nodes.get(node)
        if not isinstance(info, Mapping) or info.get("state", "ready") != "ready":
            return False
        try:
            count = int(info.get("total_gpu", info.get("GPU", 0)) or 0)
        except (TypeError, ValueError):
            return False
        if count < 1:
            return False
        capacity += count
    return capacity >= source["num_gpus"]


def assess_resident_transition(source, target, worker_nodes):
    report = {
        "scope": "serving_transition_not_cold_start_or_layer_canary",
        "eligible": False, "kind": "unsupported",
        "gpu_runtime_verified": False, "checkpoint_reload_authorized": False,
        "reason": "resident_serving_transition_not_connected",
    }
    old, new = _identity(source), _identity(target)
    if old is None:
        report["reason"] = "source_plan_unavailable_or_invalid"
    elif new is None:
        report["reason"] = "target_plan_identity_invalid"
    elif old == new and _source_capacity_is_live(source, worker_nodes):
        report.update(eligible=True, kind="unchanged", reason="existing_source_plan_retained")
    # No flag-driven escape hatch: connecting a real resize requires its own
    # worker/KV/frontend transaction and hardware gate, not a config assertion.
    return report
