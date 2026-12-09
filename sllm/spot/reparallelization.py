from dataclasses import dataclass, field, replace
import math
from typing import Any, Dict, List, Mapping, Optional

from .moe_placement import build_logical_expert_placement_plan
from .model_context_transition import assess_resident_transition, same_resident_shape


READY = "ready"
PREEMPTING = "preempting"
DEAD = "dead"


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _counts_as_runtime_worker(node_info: Mapping[str, Any]) -> bool:
    return _truthy_flag(
        node_info.get("_spotserve_counts_as_runtime_worker")
        or node_info.get("counts_as_runtime_worker")
        or node_info.get("count_as_runtime_worker")
        or node_info.get("runtime_worker_placeholder")
    )


def _is_synthetic_worker_node(node_info: Mapping[str, Any]) -> bool:
    if _counts_as_runtime_worker(node_info):
        return False
    return (
        _truthy_flag(node_info.get("_spotserve_synthetic", False))
        or str(node_info.get("ray_node_id", "")).startswith("synthetic-")
        or str(node_info.get("address", "")).startswith("synthetic-")
    )


@dataclass(frozen=True)
class GpuAvailability:
    total_gpus: int
    available_gpus: int
    unavailable_gpus: int
    ready_nodes: List[str]
    preempting_nodes: List[str]
    dead_nodes: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_gpus": self.total_gpus,
            "available_gpus": self.available_gpus,
            "unavailable_gpus": self.unavailable_gpus,
            "ready_nodes": list(self.ready_nodes),
            "preempting_nodes": list(self.preempting_nodes),
            "dead_nodes": list(self.dead_nodes),
        }


@dataclass(frozen=True, init=False)
class ParallelPlan:
    model_name: str
    backend: str
    tensor_parallel_size: int
    data_parallel_size: int
    pipeline_parallel_size: int = 1
    replica_count: int = 1
    enable_expert_parallel: bool = False
    num_gpus: int = 1
    target_nodes: List[str] = field(default_factory=list)
    placement_epoch: int = 0
    expert_placement_plan: Optional[Mapping[str, Any]] = None
    reason: str = "replan"
    batch_size: int = 0

    def __init__(
        self,
        model_name: str,
        backend: str,
        tensor_parallel_size: int,
        data_parallel_size: int = 1,
        pipeline_parallel_size: int = 1,
        replica_count: Optional[int] = None,
        enable_expert_parallel: Optional[bool] = None,
        num_gpus: int = 1,
        target_nodes: Optional[List[str]] = None,
        placement_epoch: int = 0,
        expert_placement_plan: Optional[Mapping[str, Any]] = None,
        reason: str = "replan",
        num_replicas: Optional[int] = None,
        expert_parallel_size: Optional[int] = None,
        batch_size: int = 0,
    ) -> None:
        runtime_dp = max(1, int(data_parallel_size or 1))
        replicas = max(
            1,
            int(
                replica_count
                if replica_count is not None
                else num_replicas
                if num_replicas is not None
                else 1
            )
            or 1,
        )
        if enable_expert_parallel is None:
            enable_expert_parallel = bool(
                expert_parallel_size is not None
                and int(expert_parallel_size or 1) > 1
            )
        object.__setattr__(self, "model_name", str(model_name))
        object.__setattr__(self, "backend", str(backend))
        object.__setattr__(
            self, "tensor_parallel_size", max(1, int(tensor_parallel_size))
        )
        object.__setattr__(self, "data_parallel_size", runtime_dp)
        object.__setattr__(
            self, "pipeline_parallel_size", max(1, int(pipeline_parallel_size))
        )
        object.__setattr__(self, "replica_count", replicas)
        object.__setattr__(
            self, "enable_expert_parallel", bool(enable_expert_parallel)
        )
        object.__setattr__(self, "num_gpus", max(1, int(num_gpus or 1)))
        object.__setattr__(
            self,
            "target_nodes",
            [str(node) for node in (target_nodes or [])],
        )
        object.__setattr__(
            self, "placement_epoch", max(0, int(placement_epoch or 0))
        )
        object.__setattr__(
            self,
            "expert_placement_plan",
            dict(expert_placement_plan)
            if isinstance(expert_placement_plan, Mapping)
            else None,
        )
        object.__setattr__(self, "reason", str(reason))
        object.__setattr__(self, "batch_size", max(0, int(batch_size)))

    @property
    def effective_expert_parallel_size(self) -> int:
        if not self.enable_expert_parallel:
            return 1
        return self.tensor_parallel_size * self.data_parallel_size

    @property
    def expert_parallel_size(self) -> int:
        return self.effective_expert_parallel_size

    @property
    def num_replicas(self) -> int:
        return self.replica_count

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParallelPlan":
        """Build a validated plan from a planner/controller response.

        The planner serialises plans before they cross the Ray actor boundary.
        Keeping deserialisation here prevents the deployment adapter from
        depending on the planner's internal dictionary shape.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("parallel plan must be a mapping")
        required = {
            "model_name",
            "backend",
            "tensor_parallel_size",
            "data_parallel_size",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise ValueError(
                "parallel plan is missing required fields: "
                + ", ".join(missing)
            )
        return cls(
            model_name=str(payload["model_name"]),
            backend=str(payload["backend"]),
            tensor_parallel_size=max(1, int(payload["tensor_parallel_size"])),
            data_parallel_size=max(1, int(payload["data_parallel_size"])),
            pipeline_parallel_size=max(
                1, int(payload.get("pipeline_parallel_size", 1) or 1)
            ),
            replica_count=max(
                1,
                int(
                    payload.get(
                        "replica_count",
                        payload.get("num_replicas", 1),
                    )
                    or 1
                ),
            ),
            enable_expert_parallel=bool(
                payload.get(
                    "enable_expert_parallel",
                    int(
                        payload.get(
                            "effective_expert_parallel_size",
                            payload.get("expert_parallel_size", 1),
                        )
                        or 1
                    )
                    > 1,
                )
            ),
            num_gpus=max(1, int(payload.get("num_gpus", 1) or 1)),
            target_nodes=[str(node) for node in payload.get("target_nodes", [])],
            placement_epoch=max(
                0,
                int(
                    payload.get(
                        "placement_epoch",
                        payload.get("expert_placement_epoch", 0),
                    )
                    or 0
                ),
            ),
            expert_placement_plan=(
                payload.get("expert_placement_plan")
                if isinstance(payload.get("expert_placement_plan"), Mapping)
                else None
            ),
            reason=str(payload.get("reason", "replan")),
            batch_size=int(payload.get("batch_size", 0) or 0),
        )

    def to_dict(self) -> Dict[str, Any]:
        expert_placement_plan = (
            dict(self.expert_placement_plan)
            if isinstance(self.expert_placement_plan, Mapping)
            else None
        )
        return {
            "model_name": self.model_name,
            "backend": self.backend,
            "tensor_parallel_size": self.tensor_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "vllm_data_parallel_size": self.data_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "replica_count": self.replica_count,
            "sllm_replica_count": self.replica_count,
            "enable_expert_parallel": self.enable_expert_parallel,
            "effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "runtime_effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "derived_effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "expert_parallel_size": self.effective_expert_parallel_size,
            "expert_parallel_size_source": (
                "derived_from_tp_dp"
                if self.enable_expert_parallel
                else "disabled"
            ),
            "num_replicas": self.num_replicas,
            "num_gpus": self.num_gpus,
            "batch_size": self.batch_size,
            "target_nodes": list(self.target_nodes),
            "placement_epoch": self.placement_epoch,
            "placement_version": self.placement_epoch,
            "expert_placement_epoch": self.placement_epoch,
            "expert_placement_plan_available": bool(
                expert_placement_plan
                and expert_placement_plan.get("expert_placement_available")
            ),
            "expert_placement_fingerprint": (
                str(
                    expert_placement_plan.get("placement_fingerprint", "")
                )
                if expert_placement_plan
                else ""
            ),
            "expert_placement_plan": expert_placement_plan,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ParallelConfig:
    tensor_parallel_size: int
    pipeline_parallel_size: int
    data_parallel_size: int
    replica_count: int
    total_gpus: int
    unused_gpus: int
    score: float
    reason: str
    enable_expert_parallel: bool = False
    base_score: float = 0.0
    workload_score_delta: float = 0.0
    arrival_rate_req_s: float = 0.0
    batch_size: int = 0
    latency_estimate_ms: float = 0.0
    throughput_estimate_req_s: float = 0.0
    load_time_estimate_ms: float = 0.0
    migration_cost_estimate_ms: float = 0.0
    expert_weight_movement_cost_estimate_ms: Optional[float] = None
    expert_placement_movement_observation_available: bool = False
    expert_placement_movement_source: str = "unavailable"
    expert_placement_moved_expert_count: int = 0
    expert_placement_stationary_expert_count: int = 0
    expert_placement_unknown_movement_expert_count: int = 0
    expert_placement_moved_weight_bytes: Optional[int] = 0
    queue_penalty_ms: float = 0.0
    replan_window_cost_ms: float = 0.0
    replan_window_penalty_cost_ms: float = 0.0
    expert_placement_strategy: str = ""
    expert_placement_fingerprint: str = ""
    expert_placement_hotness_snapshot_id: str = ""
    expert_placement_plan: Optional[Mapping[str, Any]] = None
    placement_profile_available: bool = False
    placement_profile_id: str = ""
    placement_profile_match_reason: str = "not_requested"
    placement_profile_workload_bucket_id: str = ""
    score_components: Dict[str, float] = field(default_factory=dict)
    runtime_target_nodes: tuple[str, ...] = ()
    transition_assessment: Optional[Mapping[str, Any]] = None

    @property
    def effective_expert_parallel_size(self) -> int:
        if not self.enable_expert_parallel:
            return 1
        return self.tensor_parallel_size * self.data_parallel_size

    @property
    def expert_parallel_size(self) -> int:
        return self.effective_expert_parallel_size

    def to_dict(self) -> Dict[str, Any]:
        base_score = (
            self.base_score
            if self.base_score
            else self.score - self.workload_score_delta
        )
        return {
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "vllm_data_parallel_size": self.data_parallel_size,
            "replica_count": self.replica_count,
            "sllm_replica_count": self.replica_count,
            "enable_expert_parallel": self.enable_expert_parallel,
            "effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "runtime_effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "derived_effective_expert_parallel_size": (
                self.effective_expert_parallel_size
            ),
            "expert_parallel_size": self.effective_expert_parallel_size,
            "expert_parallel_size_source": (
                "derived_from_tp_dp"
                if self.enable_expert_parallel
                else "disabled"
            ),
            "total_gpus": self.total_gpus,
            "unused_gpus": self.unused_gpus,
            "score": self.score,
            "base_score": base_score,
            "workload_score_delta": self.workload_score_delta,
            "transition_assessment": (
                dict(self.transition_assessment) if self.transition_assessment else None
            ),
            "arrival_rate_req_s": self.arrival_rate_req_s,
            "batch_size": self.batch_size,
            "latency_estimate_ms": self.latency_estimate_ms,
            "throughput_estimate_req_s": self.throughput_estimate_req_s,
            "load_time_estimate_ms": self.load_time_estimate_ms,
            "migration_cost_estimate_ms": (
                self.migration_cost_estimate_ms
            ),
            "expert_weight_movement_cost_estimate_ms": (
                self.expert_weight_movement_cost_estimate_ms
            ),
            "expert_placement_movement_observation_available": (
                self.expert_placement_movement_observation_available
            ),
            "expert_placement_movement_source": (
                self.expert_placement_movement_source
            ),
            "expert_placement_moved_expert_count": (
                self.expert_placement_moved_expert_count
            ),
            "expert_placement_stationary_expert_count": (
                self.expert_placement_stationary_expert_count
            ),
            "expert_placement_unknown_movement_expert_count": (
                self.expert_placement_unknown_movement_expert_count
            ),
            "expert_placement_moved_weight_bytes": (
                self.expert_placement_moved_weight_bytes
            ),
            "queue_penalty_ms": self.queue_penalty_ms,
            "replan_window_cost_ms": self.replan_window_cost_ms,
            "replan_window_penalty_cost_ms": (
                self.replan_window_penalty_cost_ms
            ),
            "expert_placement_strategy": self.expert_placement_strategy,
            "expert_placement_fingerprint": (
                self.expert_placement_fingerprint
            ),
            "expert_placement_hotness_snapshot_id": (
                self.expert_placement_hotness_snapshot_id
            ),
            "placement_profile_available": self.placement_profile_available,
            "placement_profile_id": self.placement_profile_id,
            "placement_profile_match_reason": (
                self.placement_profile_match_reason
            ),
            "placement_profile_workload_bucket_id": (
                self.placement_profile_workload_bucket_id
            ),
            "score_components": dict(self.score_components),
            "reason": self.reason,
        }


def _gpu_count(node_info: Mapping[str, Any]) -> int:
    return int(node_info.get("total_gpu", node_info.get("GPU", 0)) or 0)


def _free_gpu_count(node_info: Mapping[str, Any]) -> int:
    return max(0, int(node_info.get("free_gpu", 0) or 0))


def apply_spot_event_to_worker_nodes(
    worker_nodes: Mapping[str, Mapping[str, Any]],
    event: str,
    node_id: Optional[str] = None,
    node_info: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    nodes = {str(key): dict(value) for key, value in worker_nodes.items()}
    if node_id is None:
        return nodes
    node = nodes.setdefault(
        str(node_id),
        {
            "ray_node_id": None,
            "address": None,
            "free_gpu": 0,
            "total_gpu": 0,
        },
    )
    if node_info:
        # A capacity-add trace may carry the newly discovered GPU count and
        # address.  Preserve those fields while changing only the lifecycle
        # state below.
        node.update(dict(node_info))
    if event == "add":
        node.setdefault("free_gpu", node.get("total_gpu", 0))
        node.setdefault("total_gpu", node.get("free_gpu", 0))
        node["state"] = READY
    elif event == "remove":
        node["state"] = DEAD
        node["free_gpu"] = 0
    elif event == "preempt":
        node["state"] = PREEMPTING
    elif event == "recover":
        node["state"] = READY
    elif event == "dead":
        node["state"] = DEAD
    return nodes


def summarize_gpu_availability(
    worker_nodes: Mapping[str, Mapping[str, Any]]
) -> GpuAvailability:
    total_gpus = 0
    available_gpus = 0
    ready_nodes: List[str] = []
    preempting_nodes: List[str] = []
    dead_nodes: List[str] = []

    for node_id, node_info in sorted(worker_nodes.items()):
        state = node_info.get("state", READY)
        node_gpus = _gpu_count(node_info)
        total_gpus += node_gpus
        if state == READY:
            available_gpus += node_gpus
            ready_nodes.append(str(node_id))
        elif state == PREEMPTING:
            preempting_nodes.append(str(node_id))
        elif state == DEAD:
            dead_nodes.append(str(node_id))

    return GpuAvailability(
        total_gpus=total_gpus,
        available_gpus=available_gpus,
        unavailable_gpus=max(total_gpus - available_gpus, 0),
        ready_nodes=ready_nodes,
        preempting_nodes=preempting_nodes,
        dead_nodes=dead_nodes,
    )


def _positive_int(config: Mapping[str, Any], key: str, default: int) -> int:
    value = int(config.get(key, default) or default)
    return max(value, 1)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return float(default)
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _nonnegative_float(value: Any, default: float = 0.0) -> float:
    return max(0.0, _safe_float(value, default))


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None or value == "":
            return int(default)
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _optional_nonnegative_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _planner_value(
    planner_config: Mapping[str, Any],
    key: str,
    default: Any = None,
    *,
    positive_only: bool = False,
) -> Any:
    sources = [
        planner_config.get("runtime_workload"),
        planner_config.get("workload"),
        planner_config,
    ]
    for source in sources:
        if not isinstance(source, Mapping) or key not in source:
            continue
        value = source.get(key)
        if positive_only and _safe_float(value, 0.0) <= 0.0:
            continue
        return value
    return default


def generate_parallel_candidates(
    available_gpus: int,
    planner_config: Optional[Mapping[str, Any]] = None,
) -> List[ParallelConfig]:
    if available_gpus <= 0:
        return []
    planner_config = planner_config or {}
    max_tensor_parallel_size = min(
        _positive_int(
            planner_config, "max_tensor_parallel_size", available_gpus
        ),
        available_gpus,
    )
    min_tensor_parallel_size = min(
        _positive_int(
            planner_config, "min_tensor_parallel_size", 1
        ),
        max_tensor_parallel_size,
    )
    max_pipeline_parallel_size = min(
        _positive_int(
            planner_config, "max_pipeline_parallel_size", available_gpus
        ),
        available_gpus,
    )
    min_replica_count = _positive_int(
        planner_config,
        "min_replica_count",
        1,
    )
    target_replica_gpus = _positive_int(
        planner_config, "target_replica_gpus", 1
    )

    candidates: List[ParallelConfig] = []
    for tensor_parallel_size in range(
        min_tensor_parallel_size, max_tensor_parallel_size + 1
    ):
        for pipeline_parallel_size in range(1, max_pipeline_parallel_size + 1):
            replica_gpus = tensor_parallel_size * pipeline_parallel_size
            if replica_gpus > available_gpus:
                continue
            replica_count = available_gpus // replica_gpus
            if replica_count < min_replica_count:
                continue
            data_parallel_size = 1
            total_gpus = replica_gpus * replica_count
            unused_gpus = available_gpus - total_gpus
            replica_distance = abs(replica_gpus - target_replica_gpus)
            score = (
                total_gpus * 10000
                + replica_count * 100
                - replica_distance * 1000
                - unused_gpus
            )
            candidates.append(
                ParallelConfig(
                    tensor_parallel_size=tensor_parallel_size,
                    pipeline_parallel_size=pipeline_parallel_size,
                    data_parallel_size=data_parallel_size,
                    replica_count=replica_count,
                    enable_expert_parallel=False,
                    total_gpus=total_gpus,
                    unused_gpus=unused_gpus,
                    score=float(score),
                    reason=(
                        "max_gpu_utilization_then_replica_count_"
                        "then_current_replica_shape"
                    ),
                )
            )

    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.score,
            candidate.replica_count,
            candidate.tensor_parallel_size,
            -candidate.pipeline_parallel_size,
            -candidate.unused_gpus,
        ),
        reverse=True,
    )


def select_target_nodes(
    worker_nodes: Mapping[str, Mapping[str, Any]],
    required_gpus: int,
    *,
    free_only: bool = False,
) -> List[str]:
    if required_gpus <= 0:
        return []

    selected_nodes: List[str] = []
    selected_gpus = 0
    ready_nodes = []
    for node_id, node_info in worker_nodes.items():
        if node_info.get("state", READY) != READY:
            continue
        node_gpus = (
            _free_gpu_count(node_info)
            if free_only
            else _gpu_count(node_info)
        )
        ready_nodes.append((str(node_id), node_gpus))

    ready_nodes.sort(key=lambda item: (-item[1], item[0]))
    for node_id, node_gpus in ready_nodes:
        if node_gpus <= 0:
            continue
        selected_nodes.append(node_id)
        selected_gpus += node_gpus
        if selected_gpus >= required_gpus:
            break

    if selected_gpus < required_gpus:
        return []
    return selected_nodes


def _candidate_score(
    total_gpus: int,
    replica_count: int,
    replica_gpus: int,
    target_replica_gpus: int,
    unused_gpus: int,
) -> float:
    replica_distance = abs(replica_gpus - target_replica_gpus)
    return float(
        total_gpus * 10000
        + replica_count * 100
        - replica_distance * 1000
        - unused_gpus
    )


def _workload_cost_model_enabled(
    planner_config: Mapping[str, Any]
) -> bool:
    return bool(
        planner_config.get(
            "enable_workload_cost_model",
            planner_config.get("workload_cost_model", False),
        )
    )


def _workload_cost_model_snapshot(
    planner_config: Mapping[str, Any],
    model_config: Mapping[str, Any],
) -> Dict[str, Any]:
    backend_config = model_config.get("backend_config", {})
    if not isinstance(backend_config, Mapping):
        backend_config = {}
    batch_size = max(
        1,
        _safe_int(
            _planner_value(
                planner_config,
                "batch_size",
                backend_config.get("max_num_seqs", 1),
            ),
            1,
        ),
    )
    return {
        "enabled": _workload_cost_model_enabled(planner_config),
        "arrival_rate_req_s": max(
            0.0,
            _safe_float(
                _planner_value(planner_config, "arrival_rate_req_s", 0.0),
                0.0,
            ),
        ),
        "batch_size": batch_size,
        "latency_estimate_ms": max(
            0.0,
            _safe_float(
                _planner_value(
                    planner_config,
                    "latency_estimate_ms",
                    _planner_value(
                        planner_config, "default_latency_estimate_ms", 0.0
                    ),
                    positive_only=True,
                ),
                0.0,
            ),
        ),
        "model_load_time_ms": max(
            0.0,
            _safe_float(
                _planner_value(planner_config, "model_load_time_ms", 0.0),
                0.0,
            ),
        ),
        "load_time_per_gpu_ms": max(
            0.0,
            _safe_float(
                _planner_value(planner_config, "load_time_per_gpu_ms", 0.0),
                0.0,
            ),
        ),
        "migration_cost_ms": max(
            0.0,
            _safe_float(
                _planner_value(planner_config, "migration_cost_ms", 0.0),
                0.0,
            ),
        ),
        "migration_cost_per_gpu_ms": max(
            0.0,
            _safe_float(
                _planner_value(
                    planner_config, "migration_cost_per_gpu_ms", 0.0
                ),
                0.0,
            ),
        ),
        "migration_cost_per_replica_ms": max(
            0.0,
            _safe_float(
                _planner_value(
                    planner_config, "migration_cost_per_replica_ms", 0.0
                ),
                0.0,
            ),
        ),
        "queue_penalty_ms_per_req_s": max(
            0.0,
            _safe_float(
                _planner_value(
                    planner_config, "queue_penalty_ms_per_req_s", 1000.0
                ),
                1000.0,
            ),
        ),
        "base_score_weight": _safe_float(
            _planner_value(planner_config, "base_score_weight", 1.0),
            1.0,
        ),
        "throughput_score_weight": _safe_float(
            _planner_value(planner_config, "throughput_score_weight", 100.0),
            100.0,
        ),
        "latency_penalty_weight": _safe_float(
            _planner_value(planner_config, "latency_penalty_weight", 0.0),
            0.0,
        ),
        "load_time_penalty_weight": _safe_float(
            _planner_value(planner_config, "load_time_penalty_weight", 1.0),
            1.0,
        ),
        "migration_cost_penalty_weight": _safe_float(
            _planner_value(
                planner_config, "migration_cost_penalty_weight", 1.0
            ),
            1.0,
        ),
        "expert_weight_movement_penalty_weight": _safe_float(
            _planner_value(
                planner_config,
                "expert_weight_movement_penalty_weight",
                1.0,
            ),
            1.0,
        ),
        "queue_penalty_weight": _safe_float(
            _planner_value(planner_config, "queue_penalty_weight", 1.0),
            1.0,
        ),
        "replan_window_penalty_weight": _safe_float(
            _planner_value(
                planner_config, "replan_window_penalty_weight", 0.0
            ),
            0.0,
        ),
    }


def _select_profiled_candidates(
    candidates: List[ParallelConfig],
    snapshot: Dict[str, Any],
    planner_config: Mapping[str, Any],
) -> tuple[List[ParallelConfig], Dict[str, Any]]:
    """Algorithm 1 and an explicitly selected MoE extension in a bounded pool.

    Profile throughput is for the whole configuration, not per GPU. ``none``
    uses the profiled request latency directly. ``md1_aggregate`` is an explicit
    Poisson/constant-service single-queue approximation, not a vLLM simulator.
    Missing profiles are rejected rather than synthesized from GPU counts.
    ``spotserve_algorithm1_moe`` adds source-aware expert movement cost per
    request over the explicitly configured transition amortization horizon.
    """
    policy = str(planner_config.get("selection_policy", "spotserve_algorithm1"))
    moe_extension = policy == "spotserve_algorithm1_moe"
    queue_model = str(planner_config.get("queue_model", "none"))
    if queue_model not in {"none", "md1_aggregate"}:
        raise ValueError(f"unsupported_paper_queue_model:{queue_model}")
    alpha = float(snapshot["arrival_rate_req_s"])
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("invalid_arrival_rate_for_algorithm1")
    profiled = [c for c in candidates if (
        math.isfinite(c.throughput_estimate_req_s)
        and c.throughput_estimate_req_s > 0
        and math.isfinite(c.latency_estimate_ms)
        and c.latency_estimate_ms > 0
    )]
    feasible = [c for c in profiled if c.throughput_estimate_req_s >= alpha]

    # A transition is paid once; latency is paid per request. The opt-in MoE
    # policy requires an explicit request horizon rather than adding these
    # quantities directly or changing the paper baseline's objective.
    movement_per_request: Dict[int, float] = {}
    extension_audit: Dict[str, Any] = {}
    if moe_extension:
        requests = planner_config.get("transition_amortization_requests")
        if type(requests) is not int or requests <= 0:
            raise ValueError("moe_policy_requires_positive_transition_amortization_requests")
        weight = _optional_nonnegative_float(
            planner_config.get("expert_weight_movement_penalty_weight", 1.0)
        )
        if weight is None:
            raise ValueError("moe_policy_requires_finite_nonnegative_movement_weight")
        for candidate in profiled:
            cost = _optional_nonnegative_float(
                candidate.expert_weight_movement_cost_estimate_ms
            )
            unchanged = bool(
                candidate.transition_assessment
                and candidate.transition_assessment.get("eligible") is True
                and candidate.transition_assessment.get("kind") == "unchanged"
                and cost == 0.0
            )
            if (cost is None or (not unchanged and (
                    not candidate.expert_placement_movement_observation_available
                    or candidate.expert_placement_unknown_movement_expert_count != 0
                    or not candidate.expert_placement_movement_source
                    or candidate.expert_placement_movement_source == "unavailable"))):
                raise ValueError("moe_policy_requires_complete_source_aware_movement_costs")
            penalty = cost * weight / requests
            if not math.isfinite(penalty):
                raise ValueError("moe_policy_amortized_movement_cost_not_finite")
            movement_per_request[id(candidate)] = penalty
        extension_audit = {
            "expert_movement_scoring_enabled": bool(profiled),
            "transition_amortization_requests": requests,
            "expert_weight_movement_penalty_weight": weight,
            "ranking_objective": "profile_latency_plus_queue_delay_plus_amortized_expert_movement_ms",
            "movement_cost_semantics": "source_aware_estimate_not_native_transfer_measurement",
            "unstable_queue_handling": "max_throughput_then_service_plus_amortized_movement",
        }

    def queued_latency(c: ParallelConfig) -> float:
        if queue_model == "none":
            return c.latency_estimate_ms
        rho = alpha / c.throughput_estimate_req_s
        return (c.latency_estimate_ms +
                1000 * rho / (2 * c.throughput_estimate_req_s * (1 - rho))
                if rho < 1 else math.inf)

    def latency(c: ParallelConfig) -> float:
        service_and_queue = queued_latency(c)
        if moe_extension and not math.isfinite(service_and_queue):
            # An unstable M/D/1 queue has no finite mean delay. Preserve the
            # throughput-first fallback and use service/transition cost only
            # to break throughput ties, without serializing an infinite score.
            service_and_queue = c.latency_estimate_ms
        return service_and_queue + movement_per_request.get(id(c), 0.0)

    def stable_shape(c: ParallelConfig) -> tuple:
        return (c.total_gpus, c.replica_count, c.pipeline_parallel_size,
                c.tensor_parallel_size, c.data_parallel_size, c.batch_size)

    if feasible:
        ranked = sorted(feasible, key=lambda c: (latency(c), stable_shape(c)))
        ranked += sorted((c for c in profiled if c not in feasible),
                         key=lambda c: (-c.throughput_estimate_req_s, stable_shape(c)))
        branch = "min_latency_meeting_arrival_rate"
    else:
        ranked = sorted(profiled, key=lambda c: (
            -c.throughput_estimate_req_s,
            (latency(c) if moe_extension else c.latency_estimate_ms), stable_shape(c)))
        branch = "max_throughput" if ranked else "no_valid_profile"
    ranked = [replace(c, arrival_rate_req_s=alpha,
                      queue_penalty_ms=(queued_latency(c) - c.latency_estimate_ms
                                        if math.isfinite(queued_latency(c)) else 0.0),
                      **({"score_components": {
                          **c.score_components,
                          "amortized_expert_movement_ms": movement_per_request[id(c)],
                          "ranking_latency_ms": latency(c),
                      }} if moe_extension else {}))
              for c in ranked]
    return ranked, {
        **snapshot, **extension_audit, "enabled": True, "selection_policy": policy,
        "selection_branch": branch, "queue_model": queue_model,
        "profiled_candidate_count": len(profiled),
        "rejected_unprofiled_candidate_count": len(candidates) - len(profiled),
        "scope": "bounded_gpu_pool_no_cloud_acquisition",
        "queue_stable": bool(ranked and ranked[0].throughput_estimate_req_s > alpha),
    }


def _score_parallel_candidates_for_workload(
    candidates: List[ParallelConfig],
    planner_config: Mapping[str, Any],
    model_config: Mapping[str, Any],
) -> tuple[List[ParallelConfig], Dict[str, Any]]:
    snapshot = _workload_cost_model_snapshot(planner_config, model_config)
    policy = str(planner_config.get("selection_policy", "weighted_score"))
    if policy in {"spotserve_algorithm1", "spotserve_algorithm1_moe"}:
        return _select_profiled_candidates(candidates, snapshot, planner_config)
    if policy != "weighted_score":
        raise ValueError(f"unsupported_parallel_selection_policy:{policy}")
    if not snapshot["enabled"] or not candidates:
        return candidates, snapshot

    scored_candidates: List[ParallelConfig] = []
    placement_profile_mode = planner_config.get(
        "expert_placement_profiles"
    ) is not None
    comparable_placement_profiles = (
        not placement_profile_mode
        or all(candidate.placement_profile_available for candidate in candidates)
    )
    snapshot["placement_profile_scoring_enabled"] = bool(
        placement_profile_mode and comparable_placement_profiles
    )
    snapshot["placement_profile_scoring_reason"] = (
        "all_candidates_exact_match"
        if placement_profile_mode and comparable_placement_profiles
        else "disabled_for_candidate_set_due_to_profile_miss"
        if placement_profile_mode
        else "placement_profiles_not_configured"
    )
    movement_costs_comparable = all(
        candidate.expert_weight_movement_cost_estimate_ms is not None
        for candidate in candidates
    )
    snapshot["expert_movement_scoring_enabled"] = movement_costs_comparable
    snapshot["expert_movement_scoring_reason"] = (
        "all_candidate_costs_available"
        if movement_costs_comparable
        else "disabled_for_candidate_set_due_to_unknown_cost"
    )
    arrival_rate_req_s = float(snapshot["arrival_rate_req_s"])
    batch_size = int(snapshot["batch_size"])
    latency_estimate_ms = float(snapshot["latency_estimate_ms"])
    for candidate in candidates:
        base_score = candidate.base_score or candidate.score
        candidate_latency_estimate_ms = (
            candidate.latency_estimate_ms
            if candidate.latency_estimate_ms > 0.0
            else latency_estimate_ms
        ) if comparable_placement_profiles else 0.0
        candidate_latency_s = candidate_latency_estimate_ms / 1000.0
        throughput_estimate_req_s = (
            candidate.throughput_estimate_req_s
            if comparable_placement_profiles
            else 0.0
        )
        if throughput_estimate_req_s <= 0.0 and candidate_latency_s > 0.0:
            throughput_estimate_req_s = (
                candidate.replica_count * batch_size
            ) / candidate_latency_s
        load_time_estimate_ms = candidate.load_time_estimate_ms
        if load_time_estimate_ms <= 0.0:
            load_time_estimate_ms = (
                float(snapshot["model_load_time_ms"])
                + candidate.total_gpus * float(snapshot["load_time_per_gpu_ms"])
            )
        migration_cost_estimate_ms = candidate.migration_cost_estimate_ms
        if migration_cost_estimate_ms <= 0.0:
            migration_cost_estimate_ms = (
                float(snapshot["migration_cost_ms"])
                + candidate.total_gpus
                * float(snapshot["migration_cost_per_gpu_ms"])
                + candidate.replica_count
                * float(snapshot["migration_cost_per_replica_ms"])
            )
        if (candidate.transition_assessment
                and candidate.transition_assessment.get("kind") == "unchanged"):
            # Zero here is observed no work, not missing cold-start data. Do
            # not replace it with legacy load/migration fallback estimates.
            load_time_estimate_ms = migration_cost_estimate_ms = 0.0
        queue_penalty_ms = (
            max(0.0, arrival_rate_req_s - throughput_estimate_req_s)
            * float(snapshot["queue_penalty_ms_per_req_s"])
        ) if comparable_placement_profiles else 0.0
        raw_expert_weight_movement_cost_estimate_ms = (
            candidate.expert_weight_movement_cost_estimate_ms
        )
        expert_weight_movement_cost_estimate_ms = (
            (raw_expert_weight_movement_cost_estimate_ms or 0.0)
            if movement_costs_comparable
            else 0.0
        )
        replan_window_cost_ms = (
            load_time_estimate_ms
            + migration_cost_estimate_ms
            + expert_weight_movement_cost_estimate_ms
            + queue_penalty_ms
        )
        # The complete window estimate remains observable, while the
        # aggregate score only owns costs not already scored by a dedicated
        # component.  Expert movement always belongs to its dedicated
        # component and is therefore never included here.
        replan_window_penalty_cost_ms = (
            load_time_estimate_ms
            if float(snapshot["load_time_penalty_weight"]) == 0.0
            else 0.0
        ) + (
            migration_cost_estimate_ms
            if float(snapshot["migration_cost_penalty_weight"]) == 0.0
            else 0.0
        ) + (
            queue_penalty_ms
            if float(snapshot["queue_penalty_weight"]) == 0.0
            else 0.0
        )
        score_components = {
            "base": base_score * float(snapshot["base_score_weight"]),
            "throughput_bonus": (
                throughput_estimate_req_s
                * float(snapshot["throughput_score_weight"])
            ),
            "latency_penalty": (
                candidate_latency_estimate_ms
                * float(snapshot["latency_penalty_weight"])
            ),
            "load_time_penalty": (
                load_time_estimate_ms
                * float(snapshot["load_time_penalty_weight"])
            ),
            "migration_cost_penalty": (
                migration_cost_estimate_ms
                * float(snapshot["migration_cost_penalty_weight"])
            ),
            "expert_weight_movement_penalty": (
                expert_weight_movement_cost_estimate_ms
                * float(snapshot["expert_weight_movement_penalty_weight"])
            ),
            "queue_penalty": (
                queue_penalty_ms * float(snapshot["queue_penalty_weight"])
            ),
            "replan_window_penalty": (
                replan_window_penalty_cost_ms
                * float(snapshot["replan_window_penalty_weight"])
            ),
        }
        score = (
            score_components["base"]
            + score_components["throughput_bonus"]
            - score_components["latency_penalty"]
            - score_components["load_time_penalty"]
            - score_components["migration_cost_penalty"]
            - score_components["expert_weight_movement_penalty"]
            - score_components["queue_penalty"]
            - score_components["replan_window_penalty"]
        )
        scored_candidates.append(
            replace(
                candidate,
                score=float(score),
                base_score=float(base_score),
                workload_score_delta=float(score - base_score),
                arrival_rate_req_s=arrival_rate_req_s,
                batch_size=batch_size,
                latency_estimate_ms=candidate_latency_estimate_ms,
                throughput_estimate_req_s=(
                    float(throughput_estimate_req_s)
                ),
                load_time_estimate_ms=float(load_time_estimate_ms),
                migration_cost_estimate_ms=(
                    float(migration_cost_estimate_ms)
                ),
                expert_weight_movement_cost_estimate_ms=(
                    raw_expert_weight_movement_cost_estimate_ms
                ),
                queue_penalty_ms=float(queue_penalty_ms),
                replan_window_cost_ms=float(replan_window_cost_ms),
                replan_window_penalty_cost_ms=float(
                    replan_window_penalty_cost_ms
                ),
                score_components=score_components,
            )
        )

    return (
        sorted(
            scored_candidates,
            key=lambda candidate: (
                candidate.score,
                candidate.replica_count,
                candidate.tensor_parallel_size,
                candidate.effective_expert_parallel_size,
                -candidate.pipeline_parallel_size,
                -candidate.unused_gpus,
            ),
            reverse=True,
        ),
        snapshot,
    )


def _supported_config_candidates(
    backend_capability: Any,
    available_gpus: int,
    worker_nodes: Mapping[str, Mapping[str, Any]],
    planner_config: Mapping[str, Any],
) -> List[ParallelConfig]:
    supported_configs = getattr(
        backend_capability,
        "supported_configs",
        None,
    )
    if supported_configs is None and isinstance(backend_capability, Mapping):
        supported_configs = backend_capability.get("supported_configs")
    if not supported_configs:
        return []

    target_replica_gpus = _positive_int(
        planner_config, "target_replica_gpus", 1
    )
    min_tensor_parallel_size = _positive_int(
        planner_config, "min_tensor_parallel_size", 1
    )
    max_tensor_parallel_size = _positive_int(
        planner_config, "max_tensor_parallel_size", available_gpus
    )
    min_data_parallel_size = _positive_int(
        planner_config, "min_data_parallel_size", 1
    )
    max_data_parallel_size = _positive_int(
        planner_config, "max_data_parallel_size", available_gpus
    )
    min_pipeline_parallel_size = _positive_int(
        planner_config, "min_pipeline_parallel_size", 1
    )
    max_pipeline_parallel_size = _positive_int(
        planner_config, "max_pipeline_parallel_size", available_gpus
    )
    min_replica_count = _positive_int(
        planner_config,
        "min_replica_count",
        1,
    )
    max_replica_count = _positive_int(
        planner_config, "max_replica_count", available_gpus
    )
    require_free_gpu_overlap = bool(
        planner_config.get("require_free_gpu_overlap", False)
    )
    candidates: List[ParallelConfig] = []
    for plan in supported_configs:
        if isinstance(plan, Mapping):
            tensor_parallel_size = int(
                plan.get("tensor_parallel_size", 1) or 1
            )
            pipeline_parallel_size = int(
                plan.get("pipeline_parallel_size", 1) or 1
            )
            data_parallel_size = int(plan.get("data_parallel_size", 1) or 1)
            replica_count = int(
                plan.get("replica_count", plan.get("num_replicas", 1)) or 1
            )
            enable_expert_parallel = bool(
                plan.get(
                    "enable_expert_parallel",
                    int(
                        plan.get(
                            "effective_expert_parallel_size",
                            plan.get("expert_parallel_size", 1),
                        )
                        or 1
                    )
                    > 1,
                )
            )
            total_gpus = int(plan.get("num_gpus", 1) or 1)
            reason = str(plan.get("reason", "backend_capability"))
            latency_estimate_ms = _nonnegative_float(
                plan.get("latency_estimate_ms", 0.0)
            )
            throughput_estimate_req_s = _nonnegative_float(
                plan.get(
                    "throughput_estimate_req_s",
                    plan.get("throughput_req_s", 0.0),
                )
            )
            load_time_estimate_ms = _nonnegative_float(
                plan.get("load_time_estimate_ms", 0.0)
            )
            migration_cost_estimate_ms = _nonnegative_float(
                plan.get("migration_cost_estimate_ms", 0.0)
            )
            raw_movement = plan.get("expert_weight_movement_cost_estimate_ms")
            expert_weight_movement_cost_estimate_ms = _optional_nonnegative_float(raw_movement)
        else:
            tensor_parallel_size = int(plan.tensor_parallel_size)
            pipeline_parallel_size = int(plan.pipeline_parallel_size)
            data_parallel_size = int(plan.data_parallel_size)
            replica_count = int(plan.replica_count)
            enable_expert_parallel = bool(plan.enable_expert_parallel)
            total_gpus = int(plan.num_gpus)
            reason = str(plan.reason)
            latency_estimate_ms = _nonnegative_float(
                getattr(plan, "latency_estimate_ms", 0.0)
            )
            throughput_estimate_req_s = _nonnegative_float(
                getattr(
                    plan,
                    "throughput_estimate_req_s",
                    getattr(plan, "throughput_req_s", 0.0),
                )
            )
            load_time_estimate_ms = _nonnegative_float(
                getattr(plan, "load_time_estimate_ms", 0.0)
            )
            migration_cost_estimate_ms = _nonnegative_float(
                getattr(plan, "migration_cost_estimate_ms", 0.0)
            )
            raw_movement = getattr(plan, "expert_weight_movement_cost_estimate_ms", None)
            expert_weight_movement_cost_estimate_ms = _optional_nonnegative_float(raw_movement)

        if not (
            min_tensor_parallel_size
            <= tensor_parallel_size
            <= max_tensor_parallel_size
        ):
            continue
        if not (
            min_data_parallel_size
            <= data_parallel_size
            <= max_data_parallel_size
        ):
            continue
        if not min_replica_count <= replica_count <= max_replica_count:
            continue
        if not (
            min_pipeline_parallel_size
            <= pipeline_parallel_size
            <= max_pipeline_parallel_size
        ):
            continue

        if total_gpus > available_gpus:
            continue
        if (planner_config.get("selection_policy") in {
                "spotserve_algorithm1", "spotserve_algorithm1_moe"}
                and total_gpus != (tensor_parallel_size * pipeline_parallel_size
                                  * data_parallel_size * replica_count)):
            raise ValueError("profile_gpu_count_does_not_match_parallel_shape")
        if not select_target_nodes(
            worker_nodes,
            total_gpus,
            free_only=require_free_gpu_overlap,
        ):
            continue
        replica_gpus = (
            tensor_parallel_size * pipeline_parallel_size * data_parallel_size
        )
        unused_gpus = available_gpus - total_gpus
        candidates.append(
            ParallelConfig(
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                data_parallel_size=data_parallel_size,
                replica_count=replica_count,
                enable_expert_parallel=enable_expert_parallel,
                total_gpus=total_gpus,
                unused_gpus=unused_gpus,
                score=_candidate_score( #!! score
                    total_gpus=total_gpus,
                    replica_count=replica_count,
                    replica_gpus=replica_gpus,
                    target_replica_gpus=target_replica_gpus,
                    unused_gpus=unused_gpus,
                ),
                latency_estimate_ms=latency_estimate_ms,
                batch_size=max(0, _safe_int(
                    plan.get("batch_size", 0) if isinstance(plan, Mapping)
                    else getattr(plan, "batch_size", 0))),
                throughput_estimate_req_s=throughput_estimate_req_s,
                load_time_estimate_ms=load_time_estimate_ms,
                migration_cost_estimate_ms=migration_cost_estimate_ms,
                expert_weight_movement_cost_estimate_ms=(
                    expert_weight_movement_cost_estimate_ms
                ),
                reason=reason,
            )
        )

    return sorted(
        candidates,
        key=lambda candidate: (
            candidate.score,
            candidate.replica_count,
            candidate.tensor_parallel_size,
            candidate.effective_expert_parallel_size,
            -candidate.pipeline_parallel_size,
            -candidate.unused_gpus,
        ),
        reverse=True,
    )


def _has_supported_configs(backend_capability: Any) -> bool:
    supported_configs = getattr(
        backend_capability,
        "supported_configs",
        None,
    )
    if supported_configs is None and isinstance(backend_capability, Mapping):
        supported_configs = backend_capability.get("supported_configs")
    return bool(supported_configs)


def _get_backend_capability(model_config: Mapping[str, Any]):
    configured_capability = model_config.get("backend_capability")
    if configured_capability is not None:
        return configured_capability
    try:
        from sllm.backends.capability import get_backend_capability
    except Exception:
        return None
    try:
        return get_backend_capability(model_config)
    except Exception:
        return None


def build_parallel_plan(
    model_name: str,
    backend: str,
    parallel_config: ParallelConfig,
    worker_nodes: Mapping[str, Mapping[str, Any]],
    placement_epoch: int = 0,
    expert_placement_plan: Optional[Mapping[str, Any]] = None,
    reason: str = "replan",
    require_free_gpu_overlap: bool = False,
) -> ParallelPlan:
    return ParallelPlan(
        model_name=model_name,
        backend=backend,
        tensor_parallel_size=parallel_config.tensor_parallel_size,
        data_parallel_size=parallel_config.data_parallel_size,
        pipeline_parallel_size=parallel_config.pipeline_parallel_size,
        replica_count=parallel_config.replica_count,
        enable_expert_parallel=parallel_config.enable_expert_parallel,
        num_gpus=parallel_config.total_gpus,
        batch_size=parallel_config.batch_size,
        target_nodes=(list(parallel_config.runtime_target_nodes)
                      if parallel_config.runtime_target_nodes else select_target_nodes(
                          worker_nodes, parallel_config.total_gpus,
                          free_only=require_free_gpu_overlap)),
        placement_epoch=placement_epoch,
        expert_placement_plan=expert_placement_plan,
        reason=reason,
    )


def _attach_expert_placement_movement_estimates(
    candidates: List[ParallelConfig],
    model_name: str,
    backend: str,
    worker_nodes: Mapping[str, Mapping[str, Any]],
    model_config: Mapping[str, Any],
    planner_config: Mapping[str, Any],
    placement_epoch: int,
    event: Optional[str],
) -> List[ParallelConfig]:
    # Whole-engine recreation already accounts for weight loading in its
    # measured startup cost. Do not add an observe-only placement estimate.
    if not candidates or planner_config.get("disable_logical_expert_placement") is True:
        return candidates

    raw_strategies = planner_config.get("placement_candidate_strategies")
    if raw_strategies is None and planner_config.get(
        "expert_placement_profiles"
    ):
        raw_strategies = ("linear", "round_robin", "hotness_balanced")
    if isinstance(raw_strategies, str):
        strategies = [
            value.strip() for value in raw_strategies.split(",") if value.strip()
        ]
    elif isinstance(raw_strategies, (list, tuple)):
        strategies = [str(value).strip() for value in raw_strategies if value]
    else:
        strategies = [
            str(
                planner_config.get("target_expert_placement_strategy") or ""
            ).strip()
        ]
    strategies = [value for value in strategies if value] or [""]

    enriched: List[ParallelConfig] = []
    seen_mappings: set[tuple[Any, ...]] = set()
    for candidate in candidates:
        for strategy in strategies:
            candidate_planner_config = dict(planner_config)
            if strategy:
                candidate_planner_config[
                    "target_expert_placement_strategy"
                ] = strategy
            candidate_plan = build_parallel_plan(
                model_name=model_name,
                backend=backend,
                parallel_config=candidate,
                worker_nodes=worker_nodes,
                placement_epoch=placement_epoch,
                reason=f"{event or 'manual'}_replan",
            )
            expert_placement_plan = build_logical_expert_placement_plan(
                model_name=model_name,
                target_parallel_plan=candidate_plan.to_dict(),
                model_config=model_config,
                placement_epoch=placement_epoch,
                planner_config=candidate_planner_config,
            )
            if expert_placement_plan is None:
                enriched.append(candidate)
                continue

            plan_payload = expert_placement_plan.to_dict()
            dedupe_key = (
                candidate.tensor_parallel_size,
                candidate.pipeline_parallel_size,
                candidate.data_parallel_size,
                candidate.replica_count,
                str(plan_payload.get("placement_fingerprint", "")),
            )
            if dedupe_key in seen_mappings:
                continue
            seen_mappings.add(dedupe_key)
            enriched.append(replace(
                candidate,
                expert_weight_movement_cost_estimate_ms=(
                    _nonnegative_float(
                        plan_payload["estimated_expert_weight_movement_cost_ms"]
                    )
                    if plan_payload.get(
                        "estimated_expert_weight_movement_cost_ms"
                    ) is not None
                    else None
                ),
                expert_placement_movement_observation_available=bool(
                    plan_payload.get("movement_observation_available", False)
                ),
                expert_placement_movement_source=str(
                    plan_payload.get("movement_source", "unavailable")
                ),
                expert_placement_moved_expert_count=_safe_int(
                    plan_payload.get("moved_expert_count"), 0
                ),
                expert_placement_stationary_expert_count=_safe_int(
                    plan_payload.get("stationary_expert_count"), 0
                ),
                expert_placement_unknown_movement_expert_count=_safe_int(
                    plan_payload.get("unknown_movement_expert_count"), 0
                ),
                expert_placement_moved_weight_bytes=(
                    _safe_int(plan_payload["moved_weight_bytes"], 0)
                    if plan_payload.get("moved_weight_bytes") is not None
                    else None
                ),
                expert_placement_strategy=str(
                    plan_payload.get("placement_strategy", "")
                ),
                expert_placement_fingerprint=str(
                    plan_payload.get("placement_fingerprint", "")
                ),
                expert_placement_hotness_snapshot_id=str(
                    plan_payload.get("hotness_snapshot_id", "")
                ),
                expert_placement_plan=plan_payload,
            ))
    return enriched


def _attach_exact_placement_profiles(
    candidates: List[ParallelConfig],
    planner_config: Mapping[str, Any],
) -> tuple[List[ParallelConfig], Dict[str, Any]]:
    raw_profiles = planner_config.get("expert_placement_profiles")
    if raw_profiles is None:
        return candidates, {
            "enabled": False,
            "reason": "placement_profiles_not_configured",
        }
    if not isinstance(raw_profiles, (list, tuple)):
        raise ValueError("expert_placement_profiles_must_be_a_list")
    profiles = [row for row in raw_profiles if isinstance(row, Mapping)]
    manifest = planner_config.get("expert_placement_profile_manifest")
    if not isinstance(manifest, Mapping):
        manifest = {}
    required_context_fields = (
        "model_id",
        "gpu_type",
        "runtime_fingerprint",
        "dtype",
        "quantization",
        "moe_backend",
    )
    missing_manifest_fields = [
        key
        for key in ("manifest_id", *required_context_fields)
        if key not in manifest
    ]
    if missing_manifest_fields:
        raise ValueError(
            "placement_profile_manifest_missing_fields:"
            + ",".join(missing_manifest_fields)
        )
    active_context = planner_config.get("placement_profile_context")
    if not isinstance(active_context, Mapping):
        active_context = {}
    context_mismatches = [
        key
        for key in required_context_fields
        if str(active_context.get(key)) != str(manifest.get(key))
    ]
    max_conditions = max(1, _safe_int(manifest.get("max_conditions"), 6))
    condition_keys = {
        (
            str(row.get("placement_fingerprint") or ""),
            str(row.get("workload_bucket_id") or ""),
        )
        for row in profiles
    }
    if len(condition_keys) > max_conditions:
        raise ValueError("placement_profile_condition_limit_exceeded")
    workload_bucket_id = str(
        planner_config.get("workload_bucket_id") or ""
    )
    manifest_id = str(manifest.get("manifest_id") or "")
    require_validation = not _truthy_flag(
        planner_config.get("allow_unvalidated_placement_profiles", False)
    )
    max_prediction_error = _safe_float(
        planner_config.get("maximum_profile_prediction_error_ratio", 1.0),
        1.0,
    )
    attached: List[ParallelConfig] = []
    matched = 0
    miss_reasons: Dict[str, int] = {}
    for candidate in candidates:
        match: Optional[Mapping[str, Any]] = None
        reason = (
            "profile_manifest_context_mismatch"
            if context_mismatches
            else "profile_unavailable"
        )
        for row in (profiles if not context_mismatches else ()):
            row_manifest_id = str(row.get("manifest_id") or "")
            if manifest_id and row_manifest_id != manifest_id:
                continue
            if str(row.get("workload_bucket_id") or "") != workload_bucket_id:
                continue
            if str(row.get("placement_fingerprint") or "") != (
                candidate.expert_placement_fingerprint
            ):
                continue
            expected_shape = (
                candidate.tensor_parallel_size,
                candidate.pipeline_parallel_size,
                candidate.data_parallel_size,
                candidate.effective_expert_parallel_size,
                candidate.replica_count,
            )
            row_shape = (
                _safe_int(row.get("tensor_parallel_size"), 0),
                _safe_int(row.get("pipeline_parallel_size"), 0),
                _safe_int(
                    row.get(
                        "vllm_data_parallel_size",
                        row.get("data_parallel_size"),
                    ),
                    0,
                ),
                _safe_int(row.get("effective_expert_parallel_size"), 0),
                _safe_int(
                    row.get("sllm_replica_count", row.get("replica_count")),
                    0,
                ),
            )
            if row_shape != expected_shape:
                continue
            validated = _truthy_flag(
                row.get(
                    "prediction_validated",
                    manifest.get("prediction_validated", False),
                )
            )
            prediction_error = _nonnegative_float(
                row.get("held_out_prediction_error_ratio", 0.0)
            )
            if require_validation and not validated:
                reason = "profile_prediction_not_validated"
                continue
            if prediction_error > max_prediction_error:
                reason = "profile_prediction_error_exceeded"
                continue
            sample_count = _safe_int(row.get("sample_count"), 0)
            latency = _nonnegative_float(
                row.get(
                    "service_latency_mean_ms",
                    row.get("latency_estimate_ms", 0.0),
                )
            )
            throughput = _nonnegative_float(
                row.get(
                    "throughput_req_s",
                    row.get("throughput_estimate_req_s", 0.0),
                )
            )
            if sample_count <= 0 or latency <= 0.0 or throughput <= 0.0:
                reason = "profile_measurements_incomplete"
                continue
            match = row
            break
        if match is None:
            miss_reasons[reason] = miss_reasons.get(reason, 0) + 1
            attached.append(replace(
                candidate,
                latency_estimate_ms=0.0,
                throughput_estimate_req_s=0.0,
                placement_profile_available=False,
                placement_profile_match_reason=reason,
                placement_profile_workload_bucket_id=workload_bucket_id,
            ))
            continue
        matched += 1
        attached.append(replace(
            candidate,
            latency_estimate_ms=_nonnegative_float(
                match.get(
                    "service_latency_mean_ms",
                    match.get("latency_estimate_ms", 0.0),
                )
            ),
            throughput_estimate_req_s=_nonnegative_float(
                match.get(
                    "throughput_req_s",
                    match.get("throughput_estimate_req_s", 0.0),
                )
            ),
            placement_profile_available=True,
            placement_profile_id=str(match.get("profile_id") or ""),
            placement_profile_match_reason="exact_match",
            placement_profile_workload_bucket_id=workload_bucket_id,
        ))
    return attached, {
        "enabled": True,
        "manifest_id": manifest_id,
        "workload_bucket_id": workload_bucket_id,
        "condition_count": len(condition_keys),
        "candidate_count": len(candidates),
        "matched_candidate_count": matched,
        "profile_miss_count": len(candidates) - matched,
        "profile_miss_reasons": miss_reasons,
        "all_candidates_matched": matched == len(candidates),
        "context_match": not context_mismatches,
        "context_mismatches": context_mismatches,
        "lookup": "exact_shape_mapping_workload_manifest",
    }


def _filter_resident_transition_candidates(
    candidates, *, model_name, backend, worker_nodes, model_config, planner_config,
    placement_epoch, resident_transition=None,
):
    required = _truthy_flag(planner_config.get("require_model_context_reuse", False))
    audit = {"required": required, "candidate_count": len(candidates),
             "eligible_candidate_count": len(candidates), "rejected_candidates": [],
             "scope": "serving_transition_not_cold_start_shape_support"}
    if not required:
        return candidates, audit
    source = model_config.get("current_parallel_plan")
    accepted = []
    for candidate in candidates:
        target = build_parallel_plan(
            model_name, backend, candidate, worker_nodes, placement_epoch,
            candidate.expert_placement_plan,
        ).to_dict()
        # A no-op needs no new free GPU and must preserve the actual rank/node
        # order. Re-selecting nodes by capacity would silently change membership.
        if (same_resident_shape(source, target)
                and all(node in worker_nodes
                        and worker_nodes[node].get("state", READY) == READY
                        for node in source["target_nodes"])):
            target["target_nodes"] = list(source["target_nodes"])
        assessment = assess_resident_transition(source, target, worker_nodes)
        if not assessment["eligible"] and resident_transition is not None:
            # An actor-bound controller may admit only its actually supported
            # transaction. Never accept an eligibility assertion from config.
            assessment = resident_transition(source, target, worker_nodes)
        if assessment["eligible"]:
            accepted.append(replace(
                candidate, runtime_target_nodes=tuple(assessment.get("target_nodes", target["target_nodes"])),
                transition_assessment=assessment,
                # Cold-start measurements are not the cost of retaining an
                # unchanged live source. No load or migration is performed.
                **(dict(load_time_estimate_ms=0.0, migration_cost_estimate_ms=0.0,
                        expert_weight_movement_cost_estimate_ms=0.0)
                   if assessment["kind"] == "unchanged" else {}),
            ))
        else:
            audit["rejected_candidates"].append({
                "tensor_parallel_size": candidate.tensor_parallel_size,
                "pipeline_parallel_size": candidate.pipeline_parallel_size,
                "data_parallel_size": candidate.data_parallel_size,
                "target_nodes": target["target_nodes"], **assessment,
            })
    audit["eligible_candidate_count"] = len(accepted)
    return accepted, audit


def _next_placement_epoch(
    model_config: Mapping[str, Any],
    planner_config: Mapping[str, Any],
) -> int:
    backend_config = model_config.get("backend_config", {})
    if not isinstance(backend_config, Mapping):
        backend_config = {}
    current_epoch = max(
        _safe_int(planner_config.get("placement_epoch"), 0),
        _safe_int(planner_config.get("current_placement_epoch"), 0),
        _safe_int(backend_config.get("placement_epoch"), 0),
        _safe_int(model_config.get("placement_epoch"), 0),
    )
    return max(1, current_epoch + 1)


def plan_dynamic_reparallelization(
    model_name: str,
    worker_nodes: Mapping[str, Mapping[str, Any]],
    model_config: Optional[Mapping[str, Any]] = None,
    planner_config: Optional[Mapping[str, Any]] = None,
    event: Optional[str] = None,
    node_id: Optional[str] = None,
    instance_id: Optional[str] = None,
    backend: Optional[str] = None,
    resident_transition=None,
) -> Dict[str, Any]:
    model_config = model_config or {}
    backend_name = str(backend or model_config.get("backend", "unknown"))
    planner_config = dict(planner_config or {})
    requires_resident_context = _truthy_flag(
        planner_config.get("require_model_context_reuse", False)
    )
    if requires_resident_context:
        # Free-GPU overlap belongs to the legacy make-before-break recreate
        # path. Resident transitions require an explicit staging-memory check,
        # not a second set of otherwise idle GPUs.
        planner_config["require_free_gpu_overlap"] = False
    live_remap_value = planner_config.get("enable_live_expert_remap", False)
    live_remap_enabled = (
        live_remap_value.strip().lower() in {"1", "true", "yes", "on"}
        if isinstance(live_remap_value, str)
        else bool(live_remap_value)
    )
    if live_remap_enabled:
        planner_config["max_replica_count"] = min(
            _positive_int(planner_config, "max_replica_count", 1),
            1,
        )
        planner_config["max_pipeline_parallel_size"] = min(
            _positive_int(
                planner_config, "max_pipeline_parallel_size", 1
            ),
            1,
        )
    if "target_replica_gpus" not in planner_config:
        planner_config["target_replica_gpus"] = max(
            int(
                planner_config.get("model_gpu_requirement")
                or model_config.get("num_gpus", 1)
                or 1
            ),
            1,
        )

    availability = summarize_gpu_availability(worker_nodes)
    require_free_gpu_overlap = bool(
        planner_config.get("require_free_gpu_overlap", False)
    )
    overlap_available_gpus = sum(
        _free_gpu_count(node_info)
        for node_info in worker_nodes.values()
        if node_info.get("state", READY) == READY
    )
    candidate_available_gpus = (
        min(availability.available_gpus, overlap_available_gpus)
        if require_free_gpu_overlap
        else availability.available_gpus
    )
    backend_capability = _get_backend_capability(model_config)
    has_backend_capability_configs = _has_supported_configs(
        backend_capability
    )
    candidates = _supported_config_candidates(
        backend_capability=backend_capability,
        available_gpus=candidate_available_gpus,
        worker_nodes=worker_nodes,
        planner_config=planner_config,
    )
    if not candidates and not has_backend_capability_configs:
        candidates = generate_parallel_candidates(
            candidate_available_gpus, planner_config
        )
    placement_epoch = _next_placement_epoch(model_config, planner_config)
    candidates = _attach_expert_placement_movement_estimates(
        candidates=candidates,
        model_name=model_name,
        backend=backend_name,
        worker_nodes=worker_nodes,
        model_config=model_config,
        planner_config=planner_config,
        placement_epoch=placement_epoch,
        event=event,
    )
    candidates, transition_feasibility = _filter_resident_transition_candidates(
        candidates, model_name=model_name, backend=backend_name,
        worker_nodes=worker_nodes, model_config=model_config,
        planner_config=planner_config, placement_epoch=placement_epoch,
        resident_transition=resident_transition,
    )
    candidates, placement_profile_lookup = _attach_exact_placement_profiles(
        candidates,
        planner_config,
    )
    candidates, workload_cost_model = _score_parallel_candidates_for_workload(
        candidates,
        planner_config,
        model_config,
    )
    selected = candidates[0] if candidates else None
    parallel_plan = (
        build_parallel_plan(
            model_name=model_name,
            backend=backend_name,
            parallel_config=selected,
            worker_nodes=worker_nodes,
            placement_epoch=placement_epoch,
            reason=f"{event or 'manual'}_replan",
            require_free_gpu_overlap=require_free_gpu_overlap,
        )
        if selected
        else None
    )
    expert_placement_plan = None
    expert_placement_plan_payload: Optional[Dict[str, Any]] = None
    if (parallel_plan is not None
            and planner_config.get("disable_logical_expert_placement") is not True):
        if selected is not None and isinstance(
            selected.expert_placement_plan, Mapping
        ):
            expert_placement_plan_payload = dict(
                selected.expert_placement_plan
            )
        else:
            expert_placement_plan = build_logical_expert_placement_plan(
                model_name=model_name,
                target_parallel_plan=parallel_plan.to_dict(),
                model_config=model_config,
                placement_epoch=parallel_plan.placement_epoch,
                planner_config=planner_config,
            )
            if expert_placement_plan is not None:
                expert_placement_plan_payload = expert_placement_plan.to_dict()
        if expert_placement_plan_payload is not None:
            parallel_plan = build_parallel_plan(
                model_name=model_name,
                backend=backend_name,
                parallel_config=selected,
                worker_nodes=worker_nodes,
                placement_epoch=parallel_plan.placement_epoch,
                expert_placement_plan=expert_placement_plan_payload,
                reason=f"{event or 'manual'}_replan",
                require_free_gpu_overlap=require_free_gpu_overlap,
            )
    action = (
        "unchanged" if selected is not None and selected.transition_assessment
        and selected.transition_assessment.get("kind") == "unchanged"
        else "reparallelize" if selected is not None
        else "transition_blocked" if transition_feasibility["rejected_candidates"]
        and transition_feasibility["eligible_candidate_count"] == 0
        else "no_capacity"
    )
    synthetic_worker_node_count = sum(
        1
        for node_info in worker_nodes.values()
        if _is_synthetic_worker_node(node_info)
    )
    runtime_worker_node_count = max(
        len(worker_nodes) - synthetic_worker_node_count,
        0,
    )

    decision = {
        "model": model_name,
        "backend": backend_name,
        "event": event,
        "node_id": node_id,
        "instance_id": instance_id,
        "action": action,
        "candidate_count": len(candidates),
        "availability": availability.to_dict(),
        "transition_capacity_mode": (
            "resident_context_preflight" if requires_resident_context
            else "free_gpu_overlap"
            if require_free_gpu_overlap
            else "final_ready_gpu_capacity"
        ),
        "transition_feasibility": transition_feasibility,
        "transition_available_gpus": candidate_available_gpus,
        "ready_free_gpus": overlap_available_gpus,
        "worker_node_count": len(worker_nodes),
        "ready_worker_node_count": len(availability.ready_nodes),
        "synthetic_worker_node_count": synthetic_worker_node_count,
        "runtime_worker_node_count": runtime_worker_node_count,
        "physical_worker_node_count": runtime_worker_node_count,
        "workload_cost_model": workload_cost_model,
        "placement_profile_lookup": placement_profile_lookup,
        "parallel_plan": parallel_plan.to_dict() if parallel_plan else None,
        "expert_placement_plan": (
            expert_placement_plan_payload
        ),
        "selected_config": selected.to_dict() if selected else None,
        "top_candidates": [
            candidate.to_dict() for candidate in candidates[:5]
        ],
    }
    if selected is not None:
        expert_plan_payload = (
            expert_placement_plan_payload or {}
        )
        decision.update(
            {
                "selected_total_gpus": selected.total_gpus,
                "selected_tensor_parallel_size": (
                    selected.tensor_parallel_size
                ),
                "selected_pipeline_parallel_size": (
                    selected.pipeline_parallel_size
                ),
                "selected_data_parallel_size": selected.data_parallel_size,
                "selected_vllm_data_parallel_size": selected.data_parallel_size,
                "selected_replica_count": selected.replica_count,
                "selected_sllm_replica_count": selected.replica_count,
                "selected_effective_expert_parallel_size": (
                    selected.effective_expert_parallel_size
                ),
                "selected_runtime_effective_expert_parallel_size": (
                    selected.effective_expert_parallel_size
                ),
                "selected_derived_effective_expert_parallel_size": (
                    selected.effective_expert_parallel_size
                ),
                "selected_expert_parallel_size": (
                    selected.effective_expert_parallel_size
                ),
                "selected_expert_parallel_size_source": (
                    "derived_from_tp_dp"
                    if selected.enable_expert_parallel
                    else "disabled"
                ),
                "selected_enable_expert_parallel": (
                    selected.enable_expert_parallel
                ),
                "selected_score": selected.score,
                "selected_base_score": (
                    selected.base_score
                    if selected.base_score
                    else selected.score - selected.workload_score_delta
                ),
                "selected_workload_score_delta": (
                    selected.workload_score_delta
                ),
                "selected_arrival_rate_req_s": (
                    selected.arrival_rate_req_s
                ),
                "selected_batch_size": selected.batch_size,
                "selected_latency_estimate_ms": (
                    selected.latency_estimate_ms
                ),
                "selected_throughput_estimate_req_s": (
                    selected.throughput_estimate_req_s
                ),
                "selected_load_time_estimate_ms": (
                    selected.load_time_estimate_ms
                ),
                "selected_migration_cost_estimate_ms": (
                    selected.migration_cost_estimate_ms
                ),
                "selected_expert_weight_movement_cost_estimate_ms": (
                    selected.expert_weight_movement_cost_estimate_ms
                ),
                "selected_expert_placement_movement_observation_available": (
                    selected.expert_placement_movement_observation_available
                ),
                "selected_expert_placement_movement_source": (
                    selected.expert_placement_movement_source
                ),
                "selected_expert_placement_moved_expert_count": (
                    selected.expert_placement_moved_expert_count
                ),
                "selected_expert_placement_stationary_expert_count": (
                    selected.expert_placement_stationary_expert_count
                ),
                "selected_expert_placement_unknown_movement_expert_count": (
                    selected.expert_placement_unknown_movement_expert_count
                ),
                "selected_expert_placement_moved_weight_bytes": (
                    selected.expert_placement_moved_weight_bytes
                ),
                "selected_queue_penalty_ms": selected.queue_penalty_ms,
                "selected_replan_window_cost_ms": (
                    selected.replan_window_cost_ms
                ),
                "selected_replan_window_penalty_cost_ms": (
                    selected.replan_window_penalty_cost_ms
                ),
                "expert_placement_plan_available": bool(
                    expert_plan_payload.get("expert_placement_available")
                ),
                "expert_placement_plan_epoch": (
                    expert_plan_payload.get("placement_epoch", 0)
                ),
                "expert_placement_plan_fingerprint": (
                    expert_plan_payload.get("placement_fingerprint", "")
                ),
                "expert_placement_plan_source": (
                    expert_plan_payload.get("placement_source", "unavailable")
                ),
                "expert_placement_plan_required_experts": (
                    expert_plan_payload.get("required_expert_count", 0)
                ),
                "expert_placement_plan_covered_experts": (
                    expert_plan_payload.get("covered_expert_count", 0)
                ),
                "expert_placement_plan_shards": (
                    expert_plan_payload.get("planned_shard_count", 0)
                ),
                "expert_placement_plan_target_ranks": (
                    expert_plan_payload.get("target_rank_count", 0)
                ),
                "expert_placement_plan_physical_weight_migration": bool(
                    expert_plan_payload.get("physical_weight_migration", False)
                ),
                "expert_placement_plan_movement_observation_available": bool(
                    expert_plan_payload.get(
                        "movement_observation_available", False
                    )
                ),
                "expert_placement_plan_movement_source": (
                    expert_plan_payload.get("movement_source", "unavailable")
                ),
                "expert_placement_plan_moved_experts": (
                    expert_plan_payload.get("moved_expert_count", 0)
                ),
                "expert_placement_plan_stationary_experts": (
                    expert_plan_payload.get("stationary_expert_count", 0)
                ),
                "expert_placement_plan_unknown_movement_experts": (
                    expert_plan_payload.get(
                        "unknown_movement_expert_count", 0
                    )
                ),
                "expert_placement_plan_moved_weight_bytes": (
                    expert_plan_payload.get("moved_weight_bytes", 0)
                ),
                "expert_placement_plan_estimated_weight_movement_cost_ms": (
                    expert_plan_payload.get(
                        "estimated_expert_weight_movement_cost_ms", 0.0
                    )
                ),
                "expert_placement_plan_reason": (
                    expert_plan_payload.get("reason", "unavailable")
                ),
            }
        )
    else:
        decision.update(
            {
                "selected_total_gpus": 0,
                "selected_tensor_parallel_size": 0,
                "selected_pipeline_parallel_size": 0,
                "selected_data_parallel_size": 0,
                "selected_vllm_data_parallel_size": 0,
                "selected_replica_count": 0,
                "selected_sllm_replica_count": 0,
                "selected_effective_expert_parallel_size": 0,
                "selected_runtime_effective_expert_parallel_size": 0,
                "selected_derived_effective_expert_parallel_size": 0,
                "selected_expert_parallel_size": 0,
                "selected_expert_parallel_size_source": "unavailable",
                "selected_enable_expert_parallel": False,
                "selected_score": 0.0,
                "selected_base_score": 0.0,
                "selected_workload_score_delta": 0.0,
                "selected_arrival_rate_req_s": 0.0,
                "selected_batch_size": 0,
                "selected_latency_estimate_ms": 0.0,
                "selected_throughput_estimate_req_s": 0.0,
                "selected_load_time_estimate_ms": 0.0,
                "selected_migration_cost_estimate_ms": 0.0,
                "selected_expert_weight_movement_cost_estimate_ms": 0.0,
                "selected_expert_placement_movement_observation_available": (
                    False
                ),
                "selected_expert_placement_movement_source": "unavailable",
                "selected_expert_placement_moved_expert_count": 0,
                "selected_expert_placement_stationary_expert_count": 0,
                "selected_expert_placement_unknown_movement_expert_count": 0,
                "selected_expert_placement_moved_weight_bytes": 0,
                "selected_queue_penalty_ms": 0.0,
                "selected_replan_window_cost_ms": 0.0,
                "selected_replan_window_penalty_cost_ms": 0.0,
                "expert_placement_plan_available": False,
                "expert_placement_plan_epoch": 0,
                "expert_placement_plan_fingerprint": "",
                "expert_placement_plan_source": "unavailable",
                "expert_placement_plan_required_experts": 0,
                "expert_placement_plan_covered_experts": 0,
                "expert_placement_plan_shards": 0,
                "expert_placement_plan_target_ranks": 0,
                "expert_placement_plan_physical_weight_migration": False,
                "expert_placement_plan_movement_observation_available": False,
                "expert_placement_plan_movement_source": "unavailable",
                "expert_placement_plan_moved_experts": 0,
                "expert_placement_plan_stationary_experts": 0,
                "expert_placement_plan_unknown_movement_experts": 0,
                "expert_placement_plan_moved_weight_bytes": 0,
                "expert_placement_plan_estimated_weight_movement_cost_ms": 0.0,
                "expert_placement_plan_reason": "no_capacity",
            }
        )
    return decision
