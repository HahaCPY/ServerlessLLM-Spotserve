# ---------------------------------------------------------------------------- #
#  serverlessllm                                                               #
#  copyright (c) serverlessllm team 2024                                       #
#                                                                              #
#  licensed under the apache license, version 2.0 (the "license");             #
#  you may not use this file except in compliance with the license.            #
#                                                                              #
#  you may obtain a copy of the license at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/license-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "as is" basis,           #
#  without warranties or conditions of any kind, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
import asyncio
import gc
import inspect
import json
import logging
import os
import time
import uuid
import zlib
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union, cast

import torch
from vllm import (
    AsyncEngineArgs,
    AsyncLLMEngine,
    EmbeddingRequestOutput,
    PoolingParams,
    PromptType,
    RequestOutput,
    SamplingParams,
)
try:
    from vllm.sampling_params import RequestOutputKind
except ImportError:
    RequestOutputKind = None
from vllm.inputs import TokensPrompt
try:
    from vllm.utils import Counter
except ImportError:
    from itertools import count

    class Counter:
        def __init__(self, start: int = 0):
            self._counter = count(start)

        def __next__(self) -> int:
            return next(self._counter)

from sllm.backends.backend_utils import (
    BackendStatus,
    SllmBackend,
)
from sllm.backends.vllm_context_metadata import get_vllm_context_metadata
from sllm.backends.vllm_runtime_metadata import get_vllm_runtime_metadata
from sllm.backends.vllm_state_metadata import get_vllm_inference_state

logger = logging.getLogger("ray")


def process_output(output: RequestOutput, model_name: str) -> Dict[str, Any]:
    choices: List[Dict[str, Any]] = [
        {
            "index": idx,
            "message": {
                "role": "assistant",
                "content": result.text,
            },
            "logprobs": result.logprobs,
            "finish_reason": result.finish_reason,
        }
        for idx, result in enumerate(output.outputs)
    ]

    api_response = {
        "id": output.request_id,
        "object": "chat.completion",
        "created": (
            int(time.time())
            if output.metrics is None
            else output.metrics.arrival_time
        ),
        "model": model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": len(output.prompt_token_ids),
            "completion_tokens": sum(
                len(result.token_ids) for result in output.outputs
            ),
            "total_tokens": len(output.prompt_token_ids)
            + sum(len(result.token_ids) for result in output.outputs),
        },
    }
    return api_response


def process_embedding_output(
    outputs: List[EmbeddingRequestOutput], model_name: str
) -> Dict[str, Any]:
    valid_outputs = [output for output in outputs if output is not None]
    query_tokens = sum(len(output.prompt_token_ids) for output in valid_outputs)
    api_response = {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "index": i,
                "embedding": output.outputs.embedding,
            }
            for i, output in enumerate(outputs)
        ],
        "model": model_name,
        "usage": {
            "query_tokens": query_tokens,
            "total_tokens": query_tokens,
        },
    }
    return api_response


def runtime_metadata_from_request_output(
    result: RequestOutput,
) -> Dict[str, Any]:
    prompt_tokens = list(result.prompt_token_ids or [])
    output_tokens = (
        list(result.outputs[0].token_ids or []) if result.outputs else []
    )
    tokens = prompt_tokens + output_tokens
    kv_transfer_params = getattr(result, "kv_transfer_params", None)
    num_cached_tokens = getattr(result, "num_cached_tokens", None)

    metadata: Dict[str, Any] = {
        "prompt_token_count": len(prompt_tokens),
        "generated_token_count": len(output_tokens),
        "kv_transfer_params_available": kv_transfer_params is not None,
    }
    if num_cached_tokens is not None:
        metadata["num_cached_tokens"] = int(num_cached_tokens)

    runtime_metadata: Dict[str, Any] = {
        "request_id": result.request_id,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "tokens": tokens,
        "metadata": metadata,
    }
    if kv_transfer_params is not None:
        runtime_metadata["kv_transfer_params"] = kv_transfer_params
    return runtime_metadata


def _as_non_negative_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return max(parsed, 0)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    return bool(value)


def _json_fingerprint(value: Any) -> str:
    if not value:
        return ""
    blob = json.dumps(value, sort_keys=True, default=str).encode("utf-8")
    return format(zlib.crc32(blob) & 0xFFFFFFFF, "08x")


def _runtime_hook_bool(
    result: Any,
    *keys: str,
    default: bool = False,
) -> bool:
    if isinstance(result, bool):
        return result
    if isinstance(result, Mapping):
        for key in keys:
            if key in result:
                return _as_bool(result.get(key), default)
    return default


def _runtime_hook_reason(result: Any, default: str) -> str:
    if isinstance(result, Mapping):
        for key in ("reason", "status", "error"):
            value = result.get(key)
            if value:
                return str(value)
    return default


def _runtime_hook_str(result: Any, *keys: str, default: str = "") -> str:
    if isinstance(result, Mapping):
        for key in keys:
            value = result.get(key)
            if value not in (None, ""):
                return str(value)
    return default


def _runtime_hook_any_truthy(result: Any, *keys: str) -> bool:
    if any(_runtime_hook_bool(result, key, default=False) for key in keys):
        return True
    return any(
        any(_runtime_hook_bool(row, key, default=False) for key in keys)
        for row in _runtime_hook_worker_results(result)
    )


def _runtime_hook_int(result: Any, key: str, default: int = 0) -> int:
    if isinstance(result, Mapping) and key in result:
        parsed = _as_non_negative_int(result.get(key))
        if parsed is not None:
            return parsed
    return default


def _runtime_hook_worker_results(result: Any) -> List[Mapping[str, Any]]:
    if not isinstance(result, Mapping):
        return []
    worker_results = result.get("worker_results")
    if not isinstance(worker_results, Sequence) or isinstance(
        worker_results, (str, bytes)
    ):
        return []
    return [
        cast(Mapping[str, Any], row)
        for row in worker_results
        if isinstance(row, Mapping)
    ]


def _runtime_hook_worker_truthy_count(
    result: Any,
    key: str,
    *,
    fallback_key: Optional[str] = None,
) -> int:
    rows = _runtime_hook_worker_results(result)
    if not rows:
        return 1 if _runtime_hook_bool(result, key, default=False) else 0
    return sum(
        1
        for row in rows
        if _runtime_hook_bool(row, key, default=False)
        or (
            fallback_key is not None
            and _runtime_hook_bool(row, fallback_key, default=False)
        )
    )


def _runtime_hook_worker_count(result: Any) -> int:
    rows = _runtime_hook_worker_results(result)
    return _runtime_hook_int(
        result,
        "worker_count",
        len(rows) if rows else (1 if isinstance(result, Mapping) else 0),
    )


def _runtime_hook_worker_int_sum(result: Any, key: str) -> int:
    rows = _runtime_hook_worker_results(result)
    if rows:
        return sum(_runtime_hook_int(row, key, 0) for row in rows)
    return _runtime_hook_int(result, key, 0)


def _runtime_hook_worker_float_max(result: Any, key: str) -> float:
    rows = _runtime_hook_worker_results(result)
    values = []
    for row in rows or ([result] if isinstance(result, Mapping) else []):
        try:
            value = float(row.get(key, 0.0) or 0.0)
        except (TypeError, ValueError):
            continue
        if value >= 0:
            values.append(value)
    return max(values, default=0.0)


def _runtime_hook_contract_seen_by_runtime(
    result: Any,
    plan_fingerprint: str,
) -> bool:
    if not isinstance(result, Mapping):
        return False
    if _runtime_hook_bool(result, "contract_seen_by_runtime", default=False):
        return True
    requested = str(result.get("placement_fingerprint") or "")
    seen = str(result.get("last_seen_placement_fingerprint") or "")
    if plan_fingerprint and requested == plan_fingerprint and seen == plan_fingerprint:
        return True
    rows = _runtime_hook_worker_results(result)
    return bool(
        rows
        and all(
            _runtime_hook_bool(row, "contract_seen_by_runtime", default=False)
            or (
                plan_fingerprint
                and str(row.get("placement_fingerprint") or "") == plan_fingerprint
                and str(row.get("last_seen_placement_fingerprint") or "")
                == plan_fingerprint
            )
            for row in rows
        )
    )


def _expert_placement_runtime_verification_level(
    *,
    contract_seen_by_runtime: bool,
    hook_available: bool,
    physical_weight_migration: bool,
    plan_verified: bool,
) -> str:
    if physical_weight_migration and plan_verified:
        return "physical_migration_verified"
    if plan_verified:
        return "runtime_placement_verified"
    if contract_seen_by_runtime:
        return "contract_seen_only"
    if hook_available:
        return "runtime_boundary_observe_only"
    return "unavailable"


def _merge_expert_placement_runtime_capabilities(
    status: Dict[str, Any],
    result: Any,
) -> None:
    status["expert_placement_runtime_verified_placement"] = bool(
        status["expert_placement_runtime_verified_placement"]
        or _runtime_hook_any_truthy(
            result,
            "runtime_verified_placement",
            "verified_placement",
            "expert_placement_runtime_verified_placement",
        )
    )
    status["expert_placement_runtime_can_verify_physical_placement"] = bool(
        status["expert_placement_runtime_can_verify_physical_placement"]
        or _runtime_hook_any_truthy(
            result,
            "can_verify_physical_placement",
            "physical_placement_verification_supported",
            "expert_placement_runtime_can_verify_physical_placement",
        )
    )
    status["expert_placement_runtime_can_remap_live_ep_rank"] = bool(
        status["expert_placement_runtime_can_remap_live_ep_rank"]
        or _runtime_hook_any_truthy(
            result,
            "can_remap_live_ep_rank",
            "live_ep_rank_remap_supported",
            "expert_placement_runtime_can_remap_live_ep_rank",
        )
    )
    status["expert_placement_runtime_can_measure_all_to_all"] = bool(
        status["expert_placement_runtime_can_measure_all_to_all"]
        or _runtime_hook_any_truthy(
            result,
            "can_measure_all_to_all",
            "all_to_all_traffic_available",
            "real_all_to_all_traffic_available",
            "expert_placement_runtime_can_measure_all_to_all",
        )
    )
    capability_reason = _runtime_hook_str(
        result,
        "capability_reason",
        "capability_reasons",
        "expert_placement_runtime_capability_reason",
        default="",
    )
    if capability_reason:
        status["expert_placement_runtime_capability_reason"] = (
            capability_reason
        )


def _expert_key_from_parts(parts: Sequence[Any]) -> str:
    cleaned = [str(part) for part in parts if str(part) not in {"", "None"}]
    if not cleaned:
        return ""
    if len(cleaned) >= 2 and all(part.isdigit() for part in cleaned[-2:]):
        return f"layer:{cleaned[-2]}/expert:{cleaned[-1]}"
    if len(cleaned) == 1:
        return cleaned[0]
    return "/".join(cleaned)


def _normalize_expert_route_histogram(
    value: Any,
    request_id: Optional[str] = None,
) -> Dict[str, int]:
    if not isinstance(value, Mapping):
        return {}
    if request_id and isinstance(value.get(request_id), Mapping):
        value = value[request_id]

    histogram: Dict[str, int] = {}

    def visit(node: Any, parts: Sequence[Any]) -> None:
        parsed = _as_non_negative_int(node)
        if parsed is not None:
            key = _expert_key_from_parts(parts)
            if key and parsed > 0:
                histogram[key] = histogram.get(key, 0) + parsed
            return
        if isinstance(node, Mapping):
            if "layer_id" in node and "expert_id" in node:
                routed_tokens = _as_non_negative_int(
                    node.get("routed_tokens", node.get("tokens", 0))
                )
                if routed_tokens:
                    key = _expert_key_from_parts(
                        (node["layer_id"], node["expert_id"])
                    )
                    histogram[key] = histogram.get(key, 0) + routed_tokens
                return
            for key, child in node.items():
                visit(child, (*parts, key))
            return
        if isinstance(node, (list, tuple)):
            for index, child in enumerate(node):
                visit(child, (*parts, index))

    visit(value, ())
    return histogram


def _normalize_per_request_expert_route_histogram(
    value: Any,
) -> Dict[str, Dict[str, int]]:
    if not isinstance(value, Mapping):
        return {}
    result: Dict[str, Dict[str, int]] = {}
    for request_id, histogram_payload in value.items():
        histogram = _normalize_expert_route_histogram(histogram_payload)
        if histogram:
            result[str(request_id)] = histogram
    return result


def _histogram_from_routed_expert_chunks(chunks: Any) -> Dict[str, int]:
    """Aggregate vLLM's observed ``[token, layer, top-k]`` route tensors.

    Recent vLLM builds expose routed experts on the frontend output processor
    when ``enable_return_routed_experts`` is enabled.  Reading that existing
    buffer is observability wiring only: it does not alter routing or expert
    placement decisions.
    """
    histogram: Dict[str, int] = {}
    if chunks is None:
        return histogram
    if not isinstance(chunks, (list, tuple)):
        chunks = [chunks]
    for chunk in chunks:
        if chunk is None:
            continue
        payload = chunk.tolist() if hasattr(chunk, "tolist") else chunk
        if not isinstance(payload, (list, tuple)):
            continue
        for token_routes in payload:
            if not isinstance(token_routes, (list, tuple)):
                continue
            for layer_id, expert_ids in enumerate(token_routes):
                if not isinstance(expert_ids, (list, tuple)):
                    continue
                for expert_id in expert_ids:
                    parsed = _as_non_negative_int(expert_id)
                    if parsed is None:
                        continue
                    key = f"layer:{layer_id}/expert:{parsed}"
                    histogram[key] = histogram.get(key, 0) + 1
    return histogram


def _merge_int_histogram(
    target: Dict[str, int],
    source: Mapping[str, int],
) -> None:
    for key, value in source.items():
        target[str(key)] = target.get(str(key), 0) + max(0, int(value or 0))


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class LLMEngineStatusDict:
    def __init__(self):
        self.status_dict: Dict[str, Union[RequestOutput, str]] = {}
        self.lock = asyncio.Lock()

    async def update_status(
        self, request_id: str, request_output: Union[RequestOutput, str]
    ):
        async with self.lock:
            self.status_dict[request_id] = request_output

    async def delete_request(self, request_id: str):
        async with self.lock:
            self.status_dict.pop(request_id, None)

    async def return_all_results(self) -> List[Union[RequestOutput, str]]:
        async with self.lock:
            return list(self.status_dict.values())

    async def return_all_request_ids(self) -> List[str]:
        async with self.lock:
            return list(self.status_dict.keys())

    async def request_count(self) -> int:
        async with self.lock:
            return len(self.status_dict)


# Note the GPU resource will be decided when the backend is created
class VllmBackend(SllmBackend):
    # This class implements every method in vllm.entrypoints.openai.api_server
    # https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/api_server.py
    # except that we use ray.remote instead of @app and we also add a few new methods:
    # - stop: stops every ongoing request and then stops the backend
    # - get_current_tokens: returns a list of all ongoing request tokens
    # - resume_kv_cache: resumes the key-value cache for the given requests
    def __init__(
        self, model: str, backend_config: Optional[Dict[str, Any]] = None
    ) -> None:
        if backend_config is None:
            raise ValueError("Backend config is missing")

        self.model_name = model
        self.status: BackendStatus = BackendStatus.UNINITIALIZED
        self.status_lock = asyncio.Lock()
        self.backend_config = backend_config
        self.request_trace = LLMEngineStatusDict()
        self.pending_kv_restores: Dict[str, int] = {}
        self.expert_placement_runtime_status: Dict[str, Any] = {}
        self.request_expert_route_histograms: Dict[str, Dict[str, int]] = (
            _normalize_per_request_expert_route_histogram(
                backend_config.get("per_request_expert_route_histogram")
            )
        )
        self.request_expert_route_histogram_sources: Dict[str, str] = {}
        configured_histogram_source = str(
            backend_config.get(
                "moe_route_histogram_source",
                "instrumentation"
                if self.request_expert_route_histograms
                else "unavailable",
            )
            or "unavailable"
        )
        for request_id in self.request_expert_route_histograms:
            self.request_expert_route_histogram_sources[request_id] = (
                configured_histogram_source
            )
        self.request_expert_route_histogram_kinds: Dict[str, str] = {
            request_id: str(
                backend_config.get(
                    "moe_route_histogram_kind",
                    "request_instrumentation",
                )
                or "request_instrumentation"
            )
            for request_id in self.request_expert_route_histograms
        }
        self.global_expert_hotness: Dict[str, int] = (
            _normalize_expert_route_histogram(
                backend_config.get("global_expert_hotness")
            )
        )
        self.recent_window_expert_hotness: Dict[str, int] = (
            _normalize_expert_route_histogram(
                backend_config.get("recent_window_expert_hotness")
            )
        )
        self.moe_route_recent_event_count = int(
            backend_config.get("moe_route_recent_event_count", 0) or 0
        )
        self.moe_route_last_observation_time_s = backend_config.get(
            "moe_route_last_observation_time_s"
        )
        self.moe_route_global_reset_marker = str(
            backend_config.get("moe_route_global_reset_marker")
            or f"backend:{os.getpid()}/start_ns:{time.time_ns()}"
        )
        self._model_config_cache: Optional[Dict[str, Any]] = None
        self._forced_failures_seen = set()
        self.abort_reasons: Dict[str, str] = {}
        # Test-only pacing lets a live-migration smoke keep a real GPU request
        # active while a replacement engine is loading.  It is disabled by
        # default and never changes production behavior.
        try:
            self.test_token_delay_s = max(
                0.0,
                float(
                    os.getenv(
                        "SPOTSERVE_TEST_TOKEN_DELAY_S",
                        backend_config.get("test_token_delay_s", 0.0),
                    )
                ),
            )
        except (TypeError, ValueError):
            self.test_token_delay_s = 0.0
        # if trace_debug is True, request trace will not be deleted after completion
        self.trace_debug = backend_config.get("trace_debug", False)
        self.enforce_eager = backend_config.get("enforce_eager", False)
        self.enable_prefix_caching = backend_config.get(
            "enable_prefix_caching", True
        )
        self.task = backend_config.get("task", "auto")

        from sllm.spot.qwen_recovery_config import configure as configure_qwen_recovery
        backend_config = configure_qwen_recovery(backend_config)
        self.backend_config.update(backend_config)
        async_engine_fields = {f.name for f in fields(AsyncEngineArgs)}
        filtered_engine_config = {
            k: v for k, v in backend_config.items() if k in async_engine_fields
        }
        kv_transfer_config = filtered_engine_config.get("kv_transfer_config")
        if isinstance(kv_transfer_config, Mapping):
            kv_connector = kv_transfer_config.get("kv_connector")
        else:
            kv_connector = getattr(kv_transfer_config, "kv_connector", None)
        if (
            _as_bool(backend_config.get("enable_moe_route_instrumentation"))
            and "enable_return_routed_experts" in async_engine_fields
            # Upstream vLLM rejects routed-expert capture with all KV
            # connectors. Keep NIXL initialization valid and report routing
            # unavailable rather than bypassing the runtime safety check.
            and not kv_connector
        ):
            filtered_engine_config["enable_return_routed_experts"] = True

        load_format = backend_config.get("load_format")
        torch_dtype = backend_config.get("torch_dtype")
        if torch_dtype is not None:
            filtered_engine_config["dtype"] = torch_dtype

        if load_format is not None:
            filtered_engine_config["load_format"] = load_format
            filtered_engine_config["model"] = backend_config.get(
                "pretrained_model_name_or_path"
            )
        else:
            storage_path = os.getenv(
                "STORAGE_PATH", os.path.expanduser("~/models")
            )
            model_path = os.path.join(storage_path, "vllm", model)
            filtered_engine_config["model"] = model_path
            filtered_engine_config["load_format"] = "serverless_llm"

        # NOTE: Automatic enable prefix cachinging
        filtered_engine_config["enforce_eager"] = self.enforce_eager
        filtered_engine_config["enable_prefix_caching"] = (
            self.enable_prefix_caching
        )
        # ``task`` is not present in every patched/upstream vLLM release.
        # Keep the backend compatible with runtimes whose AsyncEngineArgs
        # predates the task field instead of making actor creation fail.
        if "task" in async_engine_fields:
            filtered_engine_config["task"] = self.task

        logger.info(
            f"Creating new VLLM engine with config: {filtered_engine_config}"
        )

        ray_dp_pack_strategy = backend_config.get("ray_dp_pack_strategy")
        if ray_dp_pack_strategy is not None:
            normalized_pack_strategy = str(ray_dp_pack_strategy).strip().lower()
            if normalized_pack_strategy not in {"strict", "fill", "span"}:
                raise ValueError(
                    "ray_dp_pack_strategy must be strict, fill, or span"
                )
            os.environ["VLLM_RAY_DP_PACK_STRATEGY"] = normalized_pack_strategy

        reserved_workers = backend_config.get("spotserve_reserved_worker_nodes")
        if reserved_workers:
            import ray
            from vllm import envs
            from sllm.spot.worker_pool import reserved_worker_ips

            if "VLLM_RAY_DP_PLACEMENT_NODE_IPS" not in envs.environment_variables:
                raise RuntimeError("vllm_reserved_worker_placement_patch_required")
            ips = reserved_worker_ips(
                reserved_workers,
                backend_config.get("spotserve_distributed_node_allocations", {}),
                ray.nodes(),
                int(backend_config.get("tensor_parallel_size", 1))
                * int(backend_config.get("pipeline_parallel_size", 1))
                * int(backend_config.get("data_parallel_size", 1)),
            )
            address_arg = (
                "data_parallel_address" if "data_parallel_address" in async_engine_fields
                else "data_parallel_master_ip"
            )
            if address_arg not in async_engine_fields:
                raise RuntimeError("vllm_explicit_dp_master_address_required")
            filtered_engine_config[address_arg] = ips[0]
            first_reserved_worker = str(reserved_workers[0])
            filtered_engine_config["data_parallel_size_local"] = int(
                backend_config["spotserve_distributed_node_allocations"][
                    first_reserved_worker
                ]
            )
            os.environ["VLLM_RAY_DP_PLACEMENT_NODE_IPS"] = ",".join(ips)
            os.environ["VLLM_RAY_DP_PACK_STRATEGY"] = "fill"
            self.backend_config["spotserve_reserved_worker_ips"] = ips

        self.engine_args = AsyncEngineArgs(**filtered_engine_config)
        self._async_engine_fields = async_engine_fields

        self.elastic_ep_enabled = bool(
            backend_config.get("spotserve_elastic_ep_enabled", False)
        )
        self.ray_dp_owns_gpus = bool(
            backend_config.get("spotserve_vllm_ray_dp_owns_gpus", False)
        )
        if self.ray_dp_owns_gpus:
            if backend_config.get("data_parallel_backend") != "ray":
                raise ValueError(
                    "SpotServe Ray-DP GPU ownership requires "
                    "data_parallel_backend='ray'"
                )
            if int(backend_config.get("tensor_parallel_size", 1) or 1) != 1:
                raise ValueError("SpotServe Ray-DP GPU ownership requires TP=1")
            if int(backend_config.get("pipeline_parallel_size", 1) or 1) != 1:
                raise ValueError("SpotServe Ray-DP GPU ownership requires PP=1")
            if not backend_config.get("enable_expert_parallel", False):
                raise ValueError(
                    "SpotServe Ray-DP GPU ownership requires "
                    "enable_expert_parallel=true"
                )
        if self.elastic_ep_enabled:
            if not self.ray_dp_owns_gpus:
                raise ValueError(
                    "SpotServe elastic EP requires "
                    "spotserve_vllm_ray_dp_owns_gpus=true"
                )
            if not backend_config.get("enable_eplb", False):
                raise ValueError(
                    "SpotServe elastic EP requires enable_eplb=true so vLLM "
                    "can redistribute expert weights during EP resize"
                )
            os.environ.setdefault("SPOTSERVE_ELASTIC_EP_DEBUG_STACKS", "1")

        self.engine = None
        self.model_load_time_s = 0.0
        self._resident_context_session = None
        self._resident_context_lock = asyncio.Lock()
        self._qwen_recovery_session = None
        self._qwen_recovery_lock = asyncio.Lock()

    def _config_value_for_runtime(
        self,
        key: str,
        instance_id: str = "",
        node_id: str = "",
    ) -> Any:
        by_instance = self.backend_config.get(f"{key}_by_instance")
        if isinstance(by_instance, Mapping) and instance_id in by_instance:
            return by_instance[instance_id]
        by_node = self.backend_config.get(f"{key}_by_node")
        if isinstance(by_node, Mapping) and node_id in by_node:
            return by_node[node_id]
        return self.backend_config.get(key)

    def _load_model_config(self) -> Dict[str, Any]:
        if getattr(self, "_model_config_cache", None) is not None:
            return self._model_config_cache
        self._model_config_cache = {}
        model_path = self.backend_config.get("pretrained_model_name_or_path")
        if not isinstance(model_path, str) or not model_path.startswith("/"):
            return self._model_config_cache
        config_path = Path(model_path) / "config.json"
        try:
            if config_path.is_file():
                self._model_config_cache = json.loads(
                    config_path.read_text(encoding="utf-8")
                )
        except Exception:
            logger.debug(
                "Unable to read model config for MoE instrumentation",
                exc_info=True,
            )
        return self._model_config_cache

    @staticmethod
    def _first_positive_config_int(
        config: Mapping[str, Any],
        *keys: str,
    ) -> int:
        for key in keys:
            value = _as_non_negative_int(config.get(key))
            if value and value > 0:
                return value
        return 0

    def _instrumented_expert_placement_snapshot(
        self,
        instance_id: str = "",
        node_id: str = "",
        effective_ep_size: int = 1,
    ) -> Optional[Dict[str, Any]]:
        configured = self._config_value_for_runtime(
            "expert_placement_snapshot",
            instance_id=instance_id,
            node_id=node_id,
        )
        if isinstance(configured, Mapping) and configured:
            return dict(configured)

        infer_enabled = bool(
            self.backend_config.get(
                "infer_moe_expert_placement_from_model_config",
                True,
            )
        )
        if not infer_enabled:
            return None

        model_config = self._load_model_config()
        num_layers = self._first_positive_config_int(
            model_config,
            "num_hidden_layers",
            "n_layer",
            "num_layers",
        )
        num_experts = self._first_positive_config_int(
            model_config,
            "num_experts",
            "num_local_experts",
            "n_routed_experts",
            "moe_num_experts",
        )
        if num_layers <= 0 or num_experts <= 0:
            return None

        ep_size = max(1, int(effective_ep_size or 1))
        strategy = str(
            self.backend_config.get("expert_placement_strategy") or "linear"
        ).strip().lower()
        if strategy not in {"linear", "round_robin", "hotness"}:
            return None
        placement: Dict[str, Any] = {}
        for layer_id in range(num_layers):
            ordered_experts = list(range(num_experts))
            if strategy == "hotness":
                histogram = {
                    **self.backend_config.get("global_expert_hotness", {}),
                    **self.backend_config.get("recent_window_expert_hotness", {}),
                }
                ordered_experts = sorted(
                    ordered_experts,
                    key=lambda expert_id: (
                        -float(
                            histogram.get(
                                f"layer:{layer_id}/expert:{expert_id}",
                                histogram.get(f"expert:{expert_id}", 0),
                            )
                            or 0
                        ),
                        expert_id,
                    ),
                )

            if strategy == "linear":
                experts_per_rank, remainder = divmod(num_experts, ep_size)
                linear_ranks = [
                    rank
                    for rank in range(ep_size)
                    for _ in range(
                        experts_per_rank + int(rank < remainder)
                    )
                ]
                rank_for_expert = {
                    expert_id: linear_ranks[expert_id]
                    for expert_id in range(num_experts)
                }
            elif strategy == "round_robin":
                rank_for_expert = {
                    expert_id: expert_id % ep_size
                    for expert_id in range(num_experts)
                }
            else:  # hotness
                rank_for_expert = {}
                for position, expert_id in enumerate(ordered_experts):
                    rank_for_expert[expert_id] = min(
                        (position * ep_size) // max(1, len(ordered_experts)),
                        ep_size - 1,
                    )
            for expert_id in range(num_experts):
                rank_index = rank_for_expert[expert_id]
                rank_id = f"ep-rank-{rank_index}"
                placement[f"layer:{layer_id}/expert:{expert_id}"] = {
                    "layer_id": layer_id,
                    "expert_id": expert_id,
                    "rank_id": rank_id,
                    "node_id": node_id,
                    "gpu_id": str(rank_index),
                    "placement_source": "derived_from_model_config",
                }
        return placement

    def _configured_expert_placement_plan(
        self,
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        configured = self._config_value_for_runtime(
            "expert_placement_plan",
            instance_id=instance_id,
            node_id=node_id,
        )
        return dict(configured) if isinstance(configured, Mapping) else {}

    def _expert_placement_contract_metadata(
        self,
        placement_snapshot: Optional[Mapping[str, Any]],
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        plan = self._configured_expert_placement_plan(
            instance_id=instance_id,
            node_id=node_id,
        )
        plan_available = bool(plan)
        plan_fingerprint = str(plan.get("placement_fingerprint") or "")
        contract_snapshot = plan.get("expert_placement_snapshot")
        if not isinstance(contract_snapshot, Mapping):
            contract_snapshot = None
        snapshot_fingerprint = _json_fingerprint(placement_snapshot)
        contract_snapshot_fingerprint = _json_fingerprint(contract_snapshot)
        snapshot_match = bool(
            snapshot_fingerprint
            and contract_snapshot_fingerprint
            and snapshot_fingerprint == contract_snapshot_fingerprint
        )
        runtime_status = dict(
            getattr(self, "expert_placement_runtime_status", {}) or {}
        )
        runtime_applied_value = runtime_status.get(
            "expert_placement_plan_applied"
        )
        runtime_verified_value = runtime_status.get(
            "expert_placement_plan_verified"
        )
        configured_plan_applied = self._config_value_for_runtime(
            "expert_placement_plan_applied",
            instance_id=instance_id,
            node_id=node_id,
        )
        configured_plan_verified = self._config_value_for_runtime(
            "expert_placement_plan_verified",
            instance_id=instance_id,
            node_id=node_id,
        )
        plan_applied = bool(
            plan_available
            and _as_bool(
                runtime_applied_value
                if runtime_applied_value is not None
                else configured_plan_applied,
                default=False,
            )
        )
        explicit_plan_verified = _as_bool(
            runtime_verified_value
            if runtime_verified_value is not None
            else configured_plan_verified,
            default=False,
        )
        plan_verified = bool(
            plan_available
            and plan_applied
            and explicit_plan_verified
        )
        contract_bound = bool(plan_available and placement_snapshot)
        if not plan_available:
            reason = "no_expert_placement_contract"
        elif not contract_bound:
            reason = "contract_without_runtime_snapshot"
        elif not snapshot_match:
            reason = "contract_snapshot_mismatch"
        elif not plan_applied:
            reason = str(
                runtime_status.get("expert_placement_apply_reason")
                or "runtime_not_applied"
            )
        elif plan_verified:
            reason = "verified_runtime_plan"
        else:
            reason = "runtime_applied_unverified"
        replanning_execution_model = str(
            runtime_status.get("reparallelization_execution_model")
            or self._config_value_for_runtime(
                "reparallelization_execution_model",
                instance_id=instance_id,
                node_id=node_id,
            )
            or ("actor_recreate" if plan_available else "unavailable")
        )
        replanning_execution_model_reason = str(
            runtime_status.get("reparallelization_execution_model_reason")
            or self._config_value_for_runtime(
                "reparallelization_execution_model_reason",
                instance_id=instance_id,
                node_id=node_id,
            )
            or (
                "vllm_actor_recreate"
                if plan_available
                else "no_reparallelization_execution_model"
            )
        )
        expert_execution_model = str(
            runtime_status.get("expert_placement_execution_model")
            or self._config_value_for_runtime(
                "expert_placement_execution_model",
                instance_id=instance_id,
                node_id=node_id,
            )
            or (
                "expert_aware_actor_recreate"
                if plan_available
                else "unavailable"
            )
        )
        expert_execution_model_reason = str(
            runtime_status.get("expert_placement_execution_model_reason")
            or self._config_value_for_runtime(
                "expert_placement_execution_model_reason",
                instance_id=instance_id,
                node_id=node_id,
            )
            or (
                "logical_expert_placement_plan_carried_into_recreated_actor"
                if plan_available
                else "no_expert_placement_plan"
            )
        )
        contract_mode = str(
            runtime_status.get("expert_placement_runtime_contract_mode")
            or self._config_value_for_runtime(
                "expert_placement_runtime_contract_mode",
                instance_id=instance_id,
                node_id=node_id,
            )
            or ("observe_only_contract" if plan_available else "unavailable")
        )
        raw_live_migration_enabled = runtime_status.get(
            "expert_placement_live_migration_enabled"
        )
        raw_quiescent_remap_enabled = runtime_status.get(
            "expert_placement_quiescent_remap_enabled"
        )
        raw_physical_migration_required = runtime_status.get(
            "expert_placement_physical_migration_required"
        )
        live_migration_enabled = _as_bool(
            raw_live_migration_enabled
            if raw_live_migration_enabled is not None
            else self._config_value_for_runtime(
                "expert_placement_live_migration_enabled",
                instance_id=instance_id,
                node_id=node_id,
            ),
            default=False,
        )
        quiescent_remap_enabled = _as_bool(
            raw_quiescent_remap_enabled
            if raw_quiescent_remap_enabled is not None
            else self._config_value_for_runtime(
                "expert_placement_quiescent_remap_enabled",
                instance_id=instance_id,
                node_id=node_id,
            ),
            default=False,
        )
        physical_migration_required = _as_bool(
            raw_physical_migration_required
            if raw_physical_migration_required is not None
            else self._config_value_for_runtime(
                "expert_placement_physical_migration_required",
                instance_id=instance_id,
                node_id=node_id,
            ),
            default=False,
        )

        return {
            "expert_placement_contract_available": plan_available,
            "expert_placement_contract_bound": contract_bound,
            "expert_placement_contract_source": str(
                plan.get("placement_source", "unavailable") or "unavailable"
            ),
            "expert_placement_contract_epoch": (
                _as_non_negative_int(plan.get("placement_epoch"))
            ),
            "expert_placement_contract_fingerprint": plan_fingerprint,
            "expert_placement_plan_fingerprint": plan_fingerprint,
            "expert_placement_snapshot_fingerprint": snapshot_fingerprint,
            "expert_placement_contract_snapshot_fingerprint": (
                contract_snapshot_fingerprint
            ),
            "expert_placement_contract_snapshot_match": snapshot_match,
            "expert_placement_plan_applied": plan_applied,
            "expert_placement_plan_verified": plan_verified,
            "expert_placement_contract_reason": reason,
            "expert_placement_apply_hook_available": bool(
                runtime_status.get("expert_placement_apply_hook_available", False)
            ),
            "expert_placement_apply_attempted": bool(
                runtime_status.get("expert_placement_apply_attempted", False)
            ),
            "expert_placement_apply_success": bool(
                runtime_status.get("expert_placement_apply_success", False)
            ),
            "expert_placement_apply_worker_count": int(
                runtime_status.get("expert_placement_apply_worker_count", 0)
                or 0
            ),
            "expert_placement_apply_worker_success_count": int(
                runtime_status.get(
                    "expert_placement_apply_worker_success_count", 0
                )
                or 0
            ),
            "expert_placement_apply_duration_ms": float(
                runtime_status.get("expert_placement_apply_duration_ms", 0.0)
                or 0.0
            ),
            "expert_placement_apply_reason": str(
                runtime_status.get("expert_placement_apply_reason", "")
                or ""
            ),
            "expert_placement_verify_hook_available": bool(
                runtime_status.get("expert_placement_verify_hook_available", False)
            ),
            "expert_placement_verify_attempted": bool(
                runtime_status.get("expert_placement_verify_attempted", False)
            ),
            "expert_placement_verify_success": bool(
                runtime_status.get("expert_placement_verify_success", False)
            ),
            "expert_placement_verify_worker_count": int(
                runtime_status.get("expert_placement_verify_worker_count", 0)
                or 0
            ),
            "expert_placement_verify_worker_success_count": int(
                runtime_status.get(
                    "expert_placement_verify_worker_success_count", 0
                )
                or 0
            ),
            "expert_placement_verify_reason": str(
                runtime_status.get("expert_placement_verify_reason", "")
                or ""
            ),
            "expert_placement_contract_seen_by_runtime": bool(
                runtime_status.get(
                    "expert_placement_contract_seen_by_runtime", False
                )
            ),
            "expert_placement_contract_seen_by_all_workers": bool(
                runtime_status.get(
                    "expert_placement_contract_seen_by_all_workers", False
                )
            ),
            "expert_placement_contract_seen_worker_count": int(
                runtime_status.get(
                    "expert_placement_contract_seen_worker_count", 0
                )
                or 0
            ),
            "expert_placement_contract_seen_worker_total": int(
                runtime_status.get(
                    "expert_placement_contract_seen_worker_total", 0
                )
                or 0
            ),
            "expert_placement_physical_weight_migration": bool(
                runtime_status.get(
                    "expert_placement_physical_weight_migration", False
                )
            ),
            "expert_placement_runtime_moved_expert_shards": int(
                runtime_status.get(
                    "expert_placement_runtime_moved_expert_shards", 0
                )
                or 0
            ),
            "expert_placement_runtime_moved_weight_bytes": int(
                runtime_status.get(
                    "expert_placement_runtime_moved_weight_bytes", 0
                )
                or 0
            ),
            "expert_placement_runtime_remap_duration_ms": float(
                runtime_status.get(
                    "expert_placement_runtime_remap_duration_ms", 0.0
                )
                or 0.0
            ),
            "expert_placement_runtime_active_request_remap": bool(
                runtime_status.get(
                    "expert_placement_runtime_active_request_remap", False
                )
            ),
            "expert_placement_runtime_step_boundary_barrier": bool(
                runtime_status.get(
                    "expert_placement_runtime_step_boundary_barrier", False
                )
            ),
            "expert_placement_runtime_physical_host_ids_observed": bool(
                runtime_status.get(
                    "expert_placement_runtime_physical_host_ids_observed", False
                )
            ),
            "expert_placement_runtime_physical_host_count": int(
                runtime_status.get(
                    "expert_placement_runtime_physical_host_count", 0
                )
                or 0
            ),
            "expert_placement_runtime_physical_host_ids": list(
                runtime_status.get(
                    "expert_placement_runtime_physical_host_ids", []
                )
                or []
            ),
            "expert_placement_runtime_ray_node_count": int(
                runtime_status.get("expert_placement_runtime_ray_node_count", 0)
                or 0
            ),
            "expert_placement_runtime_ray_node_ids": list(
                runtime_status.get("expert_placement_runtime_ray_node_ids", [])
                or []
            ),
            "expert_placement_runtime_failure_domain_count": int(
                runtime_status.get(
                    "expert_placement_runtime_failure_domain_count", 0
                )
                or 0
            ),
            "expert_placement_runtime_failure_domain_ids": list(
                runtime_status.get(
                    "expert_placement_runtime_failure_domain_ids", []
                )
                or []
            ),
            "expert_placement_runtime_host_mode": str(
                runtime_status.get(
                    "expert_placement_runtime_host_mode", "single_host"
                )
                or "single_host"
            ),
            "expert_placement_runtime_cross_failure_domain_weight_migration": bool(
                runtime_status.get(
                    "expert_placement_runtime_cross_failure_domain_weight_migration",
                    False,
                )
            ),
            "expert_placement_runtime_cross_failure_domain_moved_expert_shards": int(
                runtime_status.get(
                    "expert_placement_runtime_cross_failure_domain_moved_expert_shards",
                    0,
                )
                or 0
            ),
            "expert_placement_runtime_cross_failure_domain_moved_weight_bytes": int(
                runtime_status.get(
                    "expert_placement_runtime_cross_failure_domain_moved_weight_bytes",
                    0,
                )
                or 0
            ),
            "expert_placement_runtime_cross_node_weight_migration": bool(
                runtime_status.get(
                    "expert_placement_runtime_cross_node_weight_migration", False
                )
            ),
            "expert_placement_runtime_cross_node_moved_expert_shards": int(
                runtime_status.get(
                    "expert_placement_runtime_cross_node_moved_expert_shards", 0
                ) or 0
            ),
            "expert_placement_runtime_cross_node_moved_weight_bytes": int(
                runtime_status.get(
                    "expert_placement_runtime_cross_node_moved_weight_bytes", 0
                ) or 0
            ),
            "expert_placement_runtime_verification_level": str(
                runtime_status.get(
                    "expert_placement_runtime_verification_level",
                    _expert_placement_runtime_verification_level(
                        contract_seen_by_runtime=bool(
                            runtime_status.get(
                                "expert_placement_contract_seen_by_runtime",
                                False,
                            )
                        ),
                        hook_available=bool(
                            runtime_status.get(
                                "expert_placement_apply_hook_available", False
                            )
                            or runtime_status.get(
                                "expert_placement_verify_hook_available", False
                            )
                        ),
                        physical_weight_migration=bool(
                            runtime_status.get(
                                "expert_placement_physical_weight_migration",
                                False,
                            )
                        ),
                        plan_verified=plan_verified,
                    ),
                )
            ),
            "expert_placement_runtime_verified_placement": bool(
                runtime_status.get(
                    "expert_placement_runtime_verified_placement",
                    plan_verified,
                )
            ),
            "expert_placement_runtime_can_verify_physical_placement": bool(
                runtime_status.get(
                    "expert_placement_runtime_can_verify_physical_placement",
                    False,
                )
            ),
            "expert_placement_runtime_can_remap_live_ep_rank": bool(
                runtime_status.get(
                    "expert_placement_runtime_can_remap_live_ep_rank", False
                )
            ),
            "expert_placement_runtime_can_measure_all_to_all": bool(
                runtime_status.get(
                    "expert_placement_runtime_can_measure_all_to_all", False
                )
            ),
            "expert_placement_runtime_all_to_all_counters_available": bool(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_counters_available",
                    False,
                )
            ),
            "expert_placement_runtime_all_to_all_collective_calls": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_collective_calls", 0
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_dispatch_calls": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_dispatch_calls", 0
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_combine_calls": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_combine_calls", 0
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_observed_input_bytes": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_observed_input_bytes",
                    0,
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_observed_output_bytes": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_observed_output_bytes",
                    0,
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_internode_calls": int(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_internode_calls", 0
                ) or 0
            ),
            "expert_placement_runtime_all_to_all_measurement_kind": str(
                runtime_status.get(
                    "expert_placement_runtime_all_to_all_measurement_kind",
                    "unavailable",
                ) or "unavailable"
            ),
            "expert_placement_runtime_capability_reason": str(
                runtime_status.get(
                    "expert_placement_runtime_capability_reason",
                    reason,
                )
                or ""
            ),
            "reparallelization_execution_model": replanning_execution_model,
            "reparallelization_execution_model_reason": (
                replanning_execution_model_reason
            ),
            "expert_placement_execution_model": expert_execution_model,
            "expert_placement_execution_model_reason": (
                expert_execution_model_reason
            ),
            "expert_placement_runtime_contract_mode": contract_mode,
            "expert_placement_live_migration_enabled": (
                live_migration_enabled
            ),
            "expert_placement_quiescent_remap_enabled": (
                quiescent_remap_enabled
            ),
            "expert_placement_physical_migration_required": (
                physical_migration_required
            ),
        }

    def _record_request_expert_route_histogram(
        self,
        request_id: str,
        histogram: Mapping[str, int],
        source: str,
        kind: str = "request_instrumentation",
    ) -> None:
        normalized: Dict[str, int] = {}
        for key, value in histogram.items():
            parsed = _as_non_negative_int(value)
            if parsed and parsed > 0:
                normalized[str(key)] = parsed
        if not normalized:
            return
        request_key = str(request_id)
        if not hasattr(self, "request_expert_route_histograms"):
            self.request_expert_route_histograms = {}
        if not hasattr(self, "request_expert_route_histogram_sources"):
            self.request_expert_route_histogram_sources = {}
        if not hasattr(self, "request_expert_route_histogram_kinds"):
            self.request_expert_route_histogram_kinds = {}
        if not hasattr(self, "global_expert_hotness"):
            self.global_expert_hotness = {}
        self.request_expert_route_histograms[request_key] = normalized
        self.request_expert_route_histogram_sources[request_key] = (
            str(source or "instrumentation")
        )
        self.request_expert_route_histogram_kinds[request_key] = (
            str(kind or "request_instrumentation")
        )
        _merge_int_histogram(self.global_expert_hotness, normalized)
        self.moe_route_recent_event_count = int(
            getattr(self, "moe_route_recent_event_count", 0) or 0
        ) + 1
        self.moe_route_last_observation_time_s = time.time()

    def _clear_request_expert_route_histogram(self, request_id: str) -> None:
        request_key = str(request_id)
        getattr(self, "request_expert_route_histograms", {}).pop(
            request_key, None
        )
        getattr(self, "request_expert_route_histogram_sources", {}).pop(
            request_key, None
        )
        getattr(self, "request_expert_route_histogram_kinds", {}).pop(
            request_key, None
        )

    def _pop_request_expert_route_histogram(
        self,
        request_data: Dict[str, Any],
        request_id: str,
    ) -> None:
        raw_histogram = request_data.pop(
            "_spotserve_per_request_expert_route_histogram", None
        )
        if raw_histogram is None:
            raw_histogram = request_data.pop(
                "per_request_expert_route_histogram", None
            )
        source = request_data.pop(
            "_spotserve_moe_route_histogram_source",
            "request_instrumentation",
        )
        kind = request_data.pop(
            "_spotserve_moe_route_histogram_kind",
            "request_instrumentation",
        )
        histogram = _normalize_expert_route_histogram(
            raw_histogram,
            request_id=request_id,
        )
        if histogram:
            self._record_request_expert_route_histogram(
                request_id=request_id,
                histogram=histogram,
                source=str(source or "request_instrumentation"),
                kind=str(kind or "request_instrumentation"),
            )

    def _request_expert_route_metadata(
        self,
        request_id: str,
        runtime_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        request_key = str(request_id)
        runtime_metadata = runtime_metadata or {}
        runtime_histogram = _normalize_expert_route_histogram(
            runtime_metadata.get("per_request_expert_route_histogram"),
            request_id=request_key,
        )
        if runtime_histogram:
            return {
                "per_request_expert_route_histogram": {
                    request_key: runtime_histogram
                },
                "moe_route_histogram_available": True,
                "moe_route_histogram_source": str(
                    runtime_metadata.get("moe_route_histogram_source")
                    or "runtime"
                ),
                "moe_route_histogram_kind": str(
                    runtime_metadata.get("moe_route_histogram_kind")
                    or (
                        "runtime_observed_topk"
                        if runtime_metadata.get("moe_route_histogram_source")
                        == "vllm_runtime_topk"
                        else "runtime"
                    )
                ),
            }

        histogram = getattr(
            self, "request_expert_route_histograms", {}
        ).get(request_key)
        if not histogram:
            return {}
        return {
            "per_request_expert_route_histogram": {
                request_key: dict(histogram)
            },
            "moe_route_histogram_available": True,
            "moe_route_histogram_source": (
                getattr(
                    self,
                    "request_expert_route_histogram_sources",
                    {},
                ).get(
                    request_key,
                    "instrumentation",
                )
            ),
            "moe_route_histogram_kind": (
                getattr(
                    self,
                    "request_expert_route_histogram_kinds",
                    {},
                ).get(
                    request_key,
                    "request_instrumentation",
                )
            ),
        }

    def _merge_request_expert_route_metadata(
        self,
        runtime_metadata: Mapping[str, Any],
        request_id: str,
    ) -> Dict[str, Any]:
        merged = dict(runtime_metadata)
        merged.update(
            self._request_expert_route_metadata(
                request_id=request_id,
                runtime_metadata=merged,
            )
        )
        return merged

    def _engine_parallel_metadata(
        self,
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        metadata: Dict[str, Any] = {}
        engine_args = getattr(self, "engine_args", None)
        for field_name in (
            "tensor_parallel_size",
            "pipeline_parallel_size",
            "data_parallel_size",
            "enable_expert_parallel",
        ):
            value = getattr(
                engine_args,
                field_name,
                self.backend_config.get(field_name),
            )
            if value is not None:
                metadata[field_name] = value
        enable_ep = bool(metadata.get("enable_expert_parallel", False))
        tensor_parallel_size = max(
            1, int(metadata.get("tensor_parallel_size", 1) or 1)
        )
        data_parallel_size = max(
            1, int(metadata.get("data_parallel_size", 1) or 1)
        )
        effective_ep_size = (
            tensor_parallel_size * data_parallel_size if enable_ep else 1
        )
        metadata["expert_parallel_enabled"] = enable_ep
        planned_ep_size = self.backend_config.get(
            "planned_effective_expert_parallel_size",
            self.backend_config.get(
                "planned_expert_parallel_size",
                self.backend_config.get("expert_parallel_size", 1),
            )
        )
        try:
            planned_ep_size = max(1, int(planned_ep_size or 1))
        except (TypeError, ValueError):
            planned_ep_size = 1
        metadata["planned_effective_expert_parallel_size"] = planned_ep_size
        metadata["planned_expert_parallel_size"] = metadata[
            "planned_effective_expert_parallel_size"
        ]
        metadata["effective_expert_parallel_size"] = effective_ep_size
        metadata["runtime_effective_expert_parallel_size"] = effective_ep_size
        metadata["derived_effective_expert_parallel_size"] = effective_ep_size
        metadata["expert_parallel_size"] = effective_ep_size
        metadata["expert_parallel_size_verified"] = False
        metadata["expert_parallel_size_source"] = (
            "configured_tp_dp_not_runtime_readback" if enable_ep else "disabled"
        )
        metadata["vllm_data_parallel_size"] = data_parallel_size
        metadata["sllm_replica_count"] = max(
            1, int(self.backend_config.get("replica_count", 1) or 1)
        )
        metadata["expert_physical_replication_factor"] = max(
            1,
            int(
                self.backend_config.get(
                    "expert_physical_replication_factor", 1
                )
                or 1
            ),
        )
        placement_snapshot = self._instrumented_expert_placement_snapshot(
            instance_id=instance_id,
            node_id=node_id,
            effective_ep_size=effective_ep_size,
        )
        configured_placement = self._config_value_for_runtime(
            "expert_placement_snapshot",
            instance_id=instance_id,
            node_id=node_id,
        )
        default_placement_source = "unavailable"
        if isinstance(configured_placement, Mapping) and configured_placement:
            default_placement_source = "instrumentation"
        elif placement_snapshot:
            default_placement_source = "derived_from_model_config"
        placement_contract = self._expert_placement_contract_metadata(
            placement_snapshot,
            instance_id=instance_id,
            node_id=node_id,
        )
        metadata["expert_placement_available"] = bool(placement_snapshot)
        metadata["placement_epoch"] = (
            _as_non_negative_int(
                self.backend_config.get("placement_epoch", 0)
            )
            or 0
        )
        metadata["placement_version"] = metadata["placement_epoch"]
        metadata["placement_source"] = (
            str(
                self.backend_config.get(
                    "placement_source",
                    default_placement_source,
                )
            )
            or "unavailable"
        )
        if placement_snapshot:
            metadata["expert_placement_snapshot"] = placement_snapshot
        metadata.update(placement_contract)
        metadata["expert_placement_fingerprint"] = (
            placement_contract["expert_placement_plan_fingerprint"]
            or placement_contract["expert_placement_snapshot_fingerprint"]
            or str(
                self.backend_config.get("expert_placement_fingerprint", "") or ""
            )
        )
        metadata["expert_placement_epoch"] = metadata["placement_epoch"]
        request_histograms = getattr(
            self, "request_expert_route_histograms", {}
        )
        route_histogram_available = bool(request_histograms)
        request_histogram_kinds = getattr(
            self, "request_expert_route_histogram_kinds", {}
        )
        metadata["moe_route_histogram_available"] = route_histogram_available
        metadata["moe_route_histogram_source"] = (
            ",".join(
                sorted(
                    {
                        source
                        for source in (
                            getattr(
                                self,
                                "request_expert_route_histogram_sources",
                                {},
                            )
                        ).values()
                        if source
                    }
                )
            )
            if route_histogram_available
            else "unavailable"
        )
        metadata["moe_route_histogram_kind"] = (
            ",".join(
                sorted(
                    {
                        kind
                        for kind in request_histogram_kinds.values()
                        if kind
                    }
                )
            )
            if route_histogram_available
            else "unavailable"
        )
        if route_histogram_available:
            metadata["per_request_expert_route_histogram"] = {
                request_id: dict(histogram)
                for request_id, histogram in request_histograms.items()
            }
        if getattr(self, "global_expert_hotness", {}):
            metadata["global_expert_hotness"] = dict(
                self.global_expert_hotness
            )
        if getattr(self, "recent_window_expert_hotness", {}):
            metadata["recent_window_expert_hotness"] = dict(
                self.recent_window_expert_hotness
            )
        if (
            getattr(self, "global_expert_hotness", {})
            or getattr(self, "recent_window_expert_hotness", {})
        ):
            metadata.update({
                "moe_route_counter_unit": "topk_routed_assignments",
                "moe_route_aggregation_scope": "engine",
                "moe_route_histogram_key_granularity": "layer_expert",
                "moe_route_histogram_complete_sparse": True,
                "moe_route_global_sample_count": sum(
                    getattr(self, "global_expert_hotness", {}).values()
                ),
                "moe_route_recent_sample_count": sum(
                    getattr(self, "recent_window_expert_hotness", {}).values()
                ),
                "moe_route_recent_event_count": int(
                    getattr(self, "moe_route_recent_event_count", 0) or 0
                ),
                "moe_route_last_observation_time_s": getattr(
                    self, "moe_route_last_observation_time_s", None
                ),
                "moe_route_global_reset_marker": str(
                    getattr(self, "moe_route_global_reset_marker", "") or ""
                ),
            })
        metadata["parallel_plan_mismatch"] = (
            metadata["planned_effective_expert_parallel_size"] != effective_ep_size
        )
        return metadata

    def _runtime_hook(self, *names: str):
        """Find an optional state-transfer hook exposed by the vLLM runtime.

        Upstream vLLM does not currently have one stable public API for this.
        Keeping the discovery here lets patched engines/connectors expose the
        small CPY contract without depending on scheduler internals.
        """
        owners = [self.engine]
        for attribute in ("engine_core", "engine", "_engine"):
            owner = getattr(self.engine, attribute, None)
            if owner is not None and owner not in owners:
                owners.append(owner)
        for owner in owners:
            for name in names:
                hook = getattr(owner, name, None)
                if callable(hook):
                    return hook
        return None

    async def _call_runtime_hook(self, names, **kwargs):
        hook = self._runtime_hook(*names)
        if hook is None:
            return None
        try:
            signature = inspect.signature(hook)
        except (TypeError, ValueError):
            # Some RPC/proxy callables do not expose an inspectable signature.
            call_kwargs = kwargs
        else:
            accepts_kwargs = any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in signature.parameters.values()
            )
            call_kwargs = (
                kwargs
                if accepts_kwargs
                else {
                    k: v
                    for k, v in kwargs.items()
                    if k in signature.parameters
                }
            )
        return await _maybe_await(hook(**call_kwargs))

    async def _apply_configured_expert_placement_plan(self) -> Dict[str, Any]:
        plan = self._configured_expert_placement_plan()
        if not plan:
            self.expert_placement_runtime_status = {}
            return self.expert_placement_runtime_status

        status: Dict[str, Any] = {
            "expert_placement_apply_hook_available": False,
            "expert_placement_apply_attempted": False,
            "expert_placement_apply_success": False,
            "expert_placement_apply_duration_ms": 0.0,
            "expert_placement_apply_reason": "",
            "expert_placement_apply_worker_count": 0,
            "expert_placement_apply_worker_success_count": 0,
            "expert_placement_verify_hook_available": False,
            "expert_placement_verify_attempted": False,
            "expert_placement_verify_success": False,
            "expert_placement_verify_reason": "",
            "expert_placement_verify_worker_count": 0,
            "expert_placement_verify_worker_success_count": 0,
            "expert_placement_contract_seen_by_runtime": False,
            "expert_placement_contract_seen_by_all_workers": False,
            "expert_placement_contract_seen_worker_count": 0,
            "expert_placement_contract_seen_worker_total": 0,
            "expert_placement_physical_weight_migration": False,
            "expert_placement_runtime_moved_expert_shards": 0,
            "expert_placement_runtime_moved_weight_bytes": 0,
            "expert_placement_runtime_remap_duration_ms": 0.0,
            "expert_placement_runtime_active_request_remap": False,
            "expert_placement_runtime_step_boundary_barrier": False,
            "expert_placement_runtime_physical_host_ids_observed": False,
            "expert_placement_runtime_physical_host_count": 0,
            "expert_placement_runtime_physical_host_ids": [],
            "expert_placement_runtime_ray_node_count": 0,
            "expert_placement_runtime_ray_node_ids": [],
            "expert_placement_runtime_failure_domain_count": 0,
            "expert_placement_runtime_failure_domain_ids": [],
            "expert_placement_runtime_host_mode": "single_host",
            "expert_placement_runtime_cross_failure_domain_weight_migration": False,
            "expert_placement_runtime_cross_failure_domain_moved_expert_shards": 0,
            "expert_placement_runtime_cross_failure_domain_moved_weight_bytes": 0,
            "expert_placement_runtime_cross_node_weight_migration": False,
            "expert_placement_runtime_cross_node_moved_expert_shards": 0,
            "expert_placement_runtime_cross_node_moved_weight_bytes": 0,
            "expert_placement_runtime_verification_level": "unavailable",
            "expert_placement_runtime_verified_placement": False,
            "expert_placement_runtime_can_verify_physical_placement": False,
            "expert_placement_runtime_can_remap_live_ep_rank": False,
            "expert_placement_runtime_can_measure_all_to_all": False,
            "expert_placement_runtime_all_to_all_counters_available": False,
            "expert_placement_runtime_all_to_all_collective_calls": 0,
            "expert_placement_runtime_all_to_all_dispatch_calls": 0,
            "expert_placement_runtime_all_to_all_combine_calls": 0,
            "expert_placement_runtime_all_to_all_observed_input_bytes": 0,
            "expert_placement_runtime_all_to_all_observed_output_bytes": 0,
            "expert_placement_runtime_all_to_all_internode_calls": 0,
            "expert_placement_runtime_all_to_all_measurement_kind": "unavailable",
            "expert_placement_runtime_capability_reason": "",
            "expert_placement_physical_migration_required": False,
            "expert_placement_plan_applied": False,
            "expert_placement_plan_verified": False,
        }
        plan_fingerprint = str(plan.get("placement_fingerprint") or "")
        status["expert_placement_physical_migration_required"] = bool(
            _as_bool(plan.get("physical_weight_migration"), default=False)
            or _as_bool(
                plan.get("expert_placement_physical_migration_required"),
                default=False,
            )
            or _as_bool(
                self._config_value_for_runtime(
                    "expert_placement_physical_migration_required"
                ),
                default=False,
            )
        )

        apply_names = (
            "apply_expert_placement_plan",
            "apply_moe_expert_placement_plan",
            "apply_spotserve_expert_placement_plan",
        )
        apply_hook = self._runtime_hook(*apply_names)
        status["expert_placement_apply_hook_available"] = apply_hook is not None
        if apply_hook is None:
            status["expert_placement_apply_reason"] = (
                "runtime_apply_hook_unavailable"
            )
        else:
            status["expert_placement_apply_attempted"] = True
            started_at = time.monotonic()
            try:
                apply_result = await self._call_runtime_hook(
                    apply_names,
                    expert_placement_plan=plan,
                    placement_plan=plan,
                    plan=plan,
                    backend_config=self.backend_config,
                )
            except Exception as exc:
                logger.exception("vLLM expert placement plan apply failed")
                status["expert_placement_apply_reason"] = repr(exc)
            else:
                status["expert_placement_apply_success"] = _runtime_hook_bool(
                    apply_result,
                    "applied",
                    "success",
                    "ok",
                    "expert_placement_plan_applied",
                )
                status["expert_placement_apply_reason"] = (
                    _runtime_hook_reason(
                        apply_result,
                        "runtime_apply_succeeded"
                        if status["expert_placement_apply_success"]
                        else "runtime_apply_returned_false",
                    )
                )
                apply_worker_count = _runtime_hook_worker_count(apply_result)
                status["expert_placement_apply_worker_count"] = (
                    apply_worker_count
                )
                status["expert_placement_apply_worker_success_count"] = (
                    _runtime_hook_int(
                        apply_result,
                        "worker_success_count",
                        _runtime_hook_worker_truthy_count(
                            apply_result,
                            "applied",
                            fallback_key="success",
                        ),
                    )
                )
                apply_contract_seen_count = _runtime_hook_int(
                    apply_result,
                    "contract_seen_count",
                    _runtime_hook_worker_truthy_count(
                        apply_result,
                        "contract_seen_by_runtime",
                    ),
                )
                apply_contract_seen_by_runtime = (
                    _runtime_hook_contract_seen_by_runtime(
                        apply_result,
                        plan_fingerprint,
                    )
                )
                if (
                    apply_contract_seen_by_runtime
                    and apply_contract_seen_count == 0
                ):
                    apply_contract_seen_count = apply_worker_count or 1
                apply_contract_seen_worker_count = _runtime_hook_int(
                    apply_result,
                    "contract_seen_worker_count",
                    apply_contract_seen_count,
                )
                apply_contract_seen_worker_total = _runtime_hook_int(
                    apply_result,
                    "contract_seen_worker_total",
                    apply_worker_count,
                )
                status["expert_placement_contract_seen_by_runtime"] = (
                    apply_contract_seen_by_runtime
                )
                status["expert_placement_contract_seen_worker_count"] = (
                    apply_contract_seen_worker_count
                )
                status["expert_placement_contract_seen_worker_total"] = (
                    apply_contract_seen_worker_total
                )
                status["expert_placement_contract_seen_by_all_workers"] = bool(
                    apply_contract_seen_worker_total > 0
                    and apply_contract_seen_worker_count
                    == apply_contract_seen_worker_total
                )
                status["expert_placement_physical_weight_migration"] = (
                    bool(status["expert_placement_physical_weight_migration"])
                    or _runtime_hook_bool(
                        apply_result,
                        "physical_weight_migration",
                        default=False,
                    )
                )
                status["expert_placement_runtime_moved_expert_shards"] = (
                    _runtime_hook_worker_int_sum(
                        apply_result, "moved_local_expert_shards"
                    )
                )
                status["expert_placement_runtime_moved_weight_bytes"] = (
                    _runtime_hook_worker_int_sum(
                        apply_result, "moved_local_weight_bytes"
                    )
                )
                status["expert_placement_runtime_remap_duration_ms"] = (
                    _runtime_hook_worker_float_max(
                        apply_result, "remap_duration_ms"
                    )
                )
                status["expert_placement_runtime_active_request_remap"] = (
                    _runtime_hook_bool(
                        apply_result,
                        "active_requests_at_barrier",
                        default=False,
                    )
                )
                status["expert_placement_runtime_step_boundary_barrier"] = (
                    _runtime_hook_bool(
                        apply_result,
                        "step_boundary_barrier",
                        default=False,
                    )
                )
                status["expert_placement_runtime_physical_host_ids_observed"] = (
                    _runtime_hook_bool(
                        apply_result, "physical_host_ids_observed", default=False
                    )
                )
                status["expert_placement_runtime_physical_host_count"] = (
                    _runtime_hook_int(apply_result, "physical_host_count", 0)
                )
                if isinstance(apply_result, Mapping):
                    status["expert_placement_runtime_physical_host_ids"] = [
                        str(value)
                        for value in apply_result.get("physical_host_ids", [])
                        if value
                    ]
                    status["expert_placement_runtime_ray_node_count"] = (
                        _runtime_hook_int(apply_result, "ray_node_count", 0)
                    )
                    status["expert_placement_runtime_ray_node_ids"] = [
                        str(value)
                        for value in apply_result.get("ray_node_ids", [])
                        if value
                    ]
                    status[
                        "expert_placement_runtime_failure_domain_count"
                    ] = _runtime_hook_int(
                        apply_result, "failure_domain_count", 0
                    )
                    status[
                        "expert_placement_runtime_failure_domain_ids"
                    ] = [
                        str(value)
                        for value in apply_result.get(
                            "failure_domain_ids", []
                        )
                        if value
                    ]
                    status["expert_placement_runtime_host_mode"] = str(
                        apply_result.get("host_mode", "single_host")
                        or "single_host"
                    )
                status[
                    "expert_placement_runtime_cross_failure_domain_weight_migration"
                ] = _runtime_hook_bool(
                    apply_result,
                    "cross_failure_domain_weight_migration",
                    default=False,
                )
                status[
                    "expert_placement_runtime_cross_failure_domain_moved_expert_shards"
                ] = _runtime_hook_worker_int_sum(
                    apply_result,
                    "cross_failure_domain_moved_local_expert_shards",
                )
                status[
                    "expert_placement_runtime_cross_failure_domain_moved_weight_bytes"
                ] = _runtime_hook_worker_int_sum(
                    apply_result,
                    "cross_failure_domain_moved_local_weight_bytes",
                )
                status["expert_placement_runtime_cross_node_weight_migration"] = (
                    _runtime_hook_bool(
                        apply_result, "cross_node_weight_migration", default=False
                    )
                )
                status["expert_placement_runtime_cross_node_moved_expert_shards"] = (
                    _runtime_hook_worker_int_sum(
                        apply_result, "cross_node_moved_local_expert_shards"
                    )
                )
                status["expert_placement_runtime_cross_node_moved_weight_bytes"] = (
                    _runtime_hook_worker_int_sum(
                        apply_result, "cross_node_moved_local_weight_bytes"
                    )
                )
                status[
                    "expert_placement_runtime_all_to_all_counters_available"
                ] = _runtime_hook_any_truthy(
                    apply_result, "all_to_all_available"
                )
                for status_suffix, result_key in (
                    ("collective_calls", "all_to_all_collective_calls"),
                    ("dispatch_calls", "all_to_all_dispatch_calls"),
                    ("combine_calls", "all_to_all_combine_calls"),
                    ("observed_input_bytes", "all_to_all_observed_input_bytes"),
                    ("observed_output_bytes", "all_to_all_observed_output_bytes"),
                    ("internode_calls", "all_to_all_internode_calls"),
                ):
                    status[
                        "expert_placement_runtime_all_to_all_" + status_suffix
                    ] = _runtime_hook_worker_int_sum(apply_result, result_key)
                status[
                    "expert_placement_runtime_all_to_all_measurement_kind"
                ] = (
                    "runtime_collective_tensor_payload"
                    if status[
                        "expert_placement_runtime_all_to_all_counters_available"
                    ]
                    else "unavailable"
                )
                _merge_expert_placement_runtime_capabilities(
                    status, apply_result
                )
            finally:
                status["expert_placement_apply_duration_ms"] = (
                    time.monotonic() - started_at
                ) * 1000.0

        verify_names = (
            "verify_expert_placement_plan",
            "verify_moe_expert_placement_plan",
            "verify_spotserve_expert_placement_plan",
        )
        verify_hook = self._runtime_hook(*verify_names)
        status["expert_placement_verify_hook_available"] = (
            verify_hook is not None
        )
        if verify_hook is None:
            status["expert_placement_verify_reason"] = (
                "runtime_verify_hook_unavailable"
            )
        else:
            status["expert_placement_verify_attempted"] = True
            try:
                verify_result = await self._call_runtime_hook(
                    verify_names,
                    expert_placement_plan=plan,
                    placement_plan=plan,
                    plan=plan,
                    backend_config=self.backend_config,
                )
            except Exception as exc:
                logger.exception("vLLM expert placement plan verify failed")
                status["expert_placement_verify_reason"] = repr(exc)
            else:
                status["expert_placement_verify_success"] = _runtime_hook_bool(
                    verify_result,
                    "verified",
                    "success",
                    "ok",
                    "expert_placement_plan_verified",
                )
                status["expert_placement_verify_reason"] = (
                    _runtime_hook_reason(
                        verify_result,
                        "runtime_verify_succeeded"
                        if status["expert_placement_verify_success"]
                        else "runtime_verify_returned_false",
                    )
                )
                verify_worker_count = _runtime_hook_worker_count(verify_result)
                contract_seen_count = _runtime_hook_int(
                    verify_result,
                    "contract_seen_count",
                    _runtime_hook_worker_truthy_count(
                        verify_result,
                        "contract_seen_by_runtime",
                    ),
                )
                contract_seen_by_runtime = (
                    _runtime_hook_contract_seen_by_runtime(
                        verify_result,
                        plan_fingerprint,
                    )
                )
                if contract_seen_by_runtime and contract_seen_count == 0:
                    contract_seen_count = verify_worker_count or 1
                contract_seen_worker_count = _runtime_hook_int(
                    verify_result,
                    "contract_seen_worker_count",
                    contract_seen_count,
                )
                contract_seen_worker_total = _runtime_hook_int(
                    verify_result,
                    "contract_seen_worker_total",
                    verify_worker_count,
                )
                status["expert_placement_verify_worker_count"] = (
                    verify_worker_count
                )
                status["expert_placement_verify_worker_success_count"] = (
                    _runtime_hook_int(
                        verify_result,
                        "worker_success_count",
                        _runtime_hook_worker_truthy_count(
                            verify_result,
                            "verified",
                            fallback_key="success",
                        ),
                    )
                )
                status["expert_placement_contract_seen_by_runtime"] = bool(
                    status["expert_placement_contract_seen_by_runtime"]
                    or contract_seen_by_runtime
                )
                status["expert_placement_contract_seen_worker_count"] = (
                    max(
                        int(
                            status[
                                "expert_placement_contract_seen_worker_count"
                            ]
                            or 0
                        ),
                        contract_seen_worker_count,
                    )
                )
                status["expert_placement_contract_seen_worker_total"] = (
                    max(
                        int(
                            status[
                                "expert_placement_contract_seen_worker_total"
                            ]
                            or 0
                        ),
                        contract_seen_worker_total,
                    )
                )
                status["expert_placement_contract_seen_by_all_workers"] = bool(
                    status["expert_placement_contract_seen_by_all_workers"]
                    or (
                        status[
                            "expert_placement_contract_seen_worker_total"
                        ]
                        > 0
                        and status[
                            "expert_placement_contract_seen_worker_count"
                        ]
                        == status[
                            "expert_placement_contract_seen_worker_total"
                        ]
                    )
                )
                status["expert_placement_physical_weight_migration"] = (
                    bool(status["expert_placement_physical_weight_migration"])
                    or _runtime_hook_bool(
                        verify_result,
                        "physical_weight_migration",
                        default=False,
                    )
                )
                _merge_expert_placement_runtime_capabilities(
                    status, verify_result
                )

        status["expert_placement_plan_applied"] = bool(
            status["expert_placement_apply_success"]
            or status["expert_placement_verify_success"]
        )
        status["expert_placement_plan_verified"] = bool(
            status["expert_placement_verify_success"]
        )
        status["expert_placement_runtime_verified_placement"] = bool(
            status["expert_placement_runtime_verified_placement"]
            or status["expert_placement_plan_verified"]
        )
        if (
            status["expert_placement_physical_weight_migration"]
            and status["expert_placement_runtime_verified_placement"]
        ):
            status[
                "expert_placement_runtime_can_verify_physical_placement"
            ] = True
        status["expert_placement_runtime_verification_level"] = (
            _expert_placement_runtime_verification_level(
                contract_seen_by_runtime=bool(
                    status["expert_placement_contract_seen_by_runtime"]
                ),
                hook_available=bool(
                    status["expert_placement_apply_hook_available"]
                    or status["expert_placement_verify_hook_available"]
                ),
                physical_weight_migration=bool(
                    status["expert_placement_physical_weight_migration"]
                ),
                plan_verified=bool(
                    status["expert_placement_runtime_verified_placement"]
                ),
            )
        )
        if not status["expert_placement_runtime_capability_reason"]:
            status["expert_placement_runtime_capability_reason"] = str(
                status.get("expert_placement_verify_reason")
                or status.get("expert_placement_apply_reason")
                or status["expert_placement_runtime_verification_level"]
            )
        self.expert_placement_runtime_status = status
        if (
            status["expert_placement_physical_migration_required"]
            and not status["expert_placement_physical_weight_migration"]
        ):
            raise RuntimeError(
                "required_physical_expert_placement_migration_not_supported"
            )
        return status

    async def apply_expert_placement_plan(
        self,
        expert_placement_plan: Mapping[str, Any],
    ) -> Dict[str, Any]:
        if not isinstance(expert_placement_plan, Mapping):
            return {
                "applied": False,
                "verified": False,
                "success": False,
                "reason": "expert_placement_plan_required",
            }
        self.backend_config["expert_placement_plan"] = dict(
            expert_placement_plan
        )
        try:
            status = await self._apply_configured_expert_placement_plan()
        except Exception as exc:
            status = dict(self.expert_placement_runtime_status or {})
            status.setdefault("expert_placement_apply_reason", repr(exc))
            return {
                "applied": False,
                "verified": False,
                "success": False,
                "reason": str(exc),
                "runtime_status": status,
            }
        applied = bool(status.get("expert_placement_apply_success"))
        verified = bool(status.get("expert_placement_verify_success"))
        return {
            "applied": applied,
            "verified": verified,
            "success": bool(applied and verified),
            "reason": str(
                status.get("expert_placement_verify_reason")
                or status.get("expert_placement_apply_reason")
                or ""
            ),
            "runtime_status": dict(status),
        }

    async def _request_runtime_moe_metadata(
        self,
        request_id: str,
    ) -> Dict[str, Any]:
        extra = await self._call_runtime_hook(
            (
                "get_request_moe_metadata",
                "get_request_expert_route_metadata",
                "get_request_expert_routing_metadata",
            ),
            request_id=str(request_id),
        )
        if isinstance(extra, dict) and _normalize_expert_route_histogram(
            extra.get("per_request_expert_route_histogram"),
            request_id=str(request_id),
        ):
            return dict(extra)

        # Upstream vLLM exposes routed-expert observations through the
        # frontend output processor rather than an EngineCore utility hook.
        # Consume that public-runtime buffer when available so SpotServe's
        # planner sees real top-k decisions instead of request fixtures.
        output_processor = getattr(self.engine, "output_processor", None)
        if output_processor is None:
            return dict(extra) if isinstance(extra, dict) else {}
        internal_ids = list(
            getattr(output_processor, "external_req_ids", {}).get(
                str(request_id), []
            )
        )
        if not internal_ids and str(request_id) in getattr(
            output_processor, "request_states", {}
        ):
            internal_ids = [str(request_id)]
        histogram: Dict[str, int] = {}
        for internal_id in internal_ids:
            state = getattr(output_processor, "request_states", {}).get(
                internal_id
            )
            observed = _histogram_from_routed_expert_chunks(
                getattr(state, "routed_experts_chunks", None)
            )
            _merge_int_histogram(histogram, observed)
        if not histogram:
            return dict(extra) if isinstance(extra, dict) else {}
        return {
            "per_request_expert_route_histogram": histogram,
            "moe_route_histogram_available": True,
            "moe_route_histogram_source": "vllm_runtime_topk",
            "moe_route_histogram_kind": "runtime_observed_topk",
        }

    async def _runtime_moe_metadata(
        self,
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        extra = await self._call_runtime_hook(
            (
                "get_moe_runtime_metadata",
                "get_expert_placement_metadata",
                "get_moe_placement_metadata",
            ),
            instance_id=instance_id,
            node_id=node_id,
        )
        return dict(extra) if isinstance(extra, dict) else {}

    def _verify_elastic_ep_runtime_placement(
        self,
        runtime_metadata: Mapping[str, Any],
        expected_dp_size: int,
    ) -> Dict[str, Any]:
        """Verify an EPLB resize from the runtime's physical placement.

        Elastic EPLB may replicate logical experts, so its physical layout
        cannot be checked against the single-owner fixed-EP remap contract.
        Instead, require every resized DP rank to expose resident weights,
        the observed EP size to match the target, and complete logical expert
        coverage across the aggregate runtime snapshot.
        """
        snapshots = runtime_metadata.get(
            "runtime_expert_placement_worker_snapshots", {}
        )
        shards = runtime_metadata.get("runtime_expert_placement_shards", {})
        if not isinstance(snapshots, Mapping):
            snapshots = {}
        if not isinstance(shards, Mapping):
            shards = {}

        expected_snapshot = self._instrumented_expert_placement_snapshot(
            effective_ep_size=expected_dp_size,
        ) or {}
        expected_keys = set(expected_snapshot)
        observed_keys = set(str(key) for key in shards)
        unavailable_workers = sorted(
            str(worker)
            for worker, snapshot in snapshots.items()
            if not isinstance(snapshot, Mapping)
            or not snapshot.get("available")
        )
        observed_ep_sizes = {
            int(row.get("ep_size"))
            for rows in shards.values()
            if isinstance(rows, Sequence)
            and not isinstance(rows, (str, bytes))
            for row in rows
            if isinstance(row, Mapping) and row.get("ep_size") is not None
        }
        worker_count = int(
            runtime_metadata.get(
                "runtime_expert_placement_worker_count", len(snapshots)
            )
            or 0
        )
        missing_experts = sorted(expected_keys - observed_keys)
        verified = bool(
            worker_count == expected_dp_size
            and len(snapshots) == expected_dp_size
            and not unavailable_workers
            and bool(observed_keys)
            and not missing_experts
            and observed_ep_sizes == {expected_dp_size}
        )
        if worker_count != expected_dp_size or len(snapshots) != expected_dp_size:
            reason = "elastic_ep_runtime_worker_count_mismatch"
        elif unavailable_workers:
            reason = "elastic_ep_runtime_worker_placement_unavailable"
        elif missing_experts:
            reason = "elastic_ep_runtime_expert_coverage_incomplete"
        elif observed_ep_sizes != {expected_dp_size}:
            reason = "elastic_ep_runtime_ep_size_mismatch"
        else:
            reason = "elastic_ep_runtime_placement_verified"
        return {
            "verified": verified,
            "reason": reason,
            "worker_count": worker_count,
            "worker_snapshot_count": len(snapshots),
            "unavailable_workers": unavailable_workers,
            "observed_ep_sizes": sorted(observed_ep_sizes),
            "expected_expert_count": len(expected_keys),
            "observed_expert_count": len(observed_keys),
            "missing_experts": missing_experts,
        }

    async def _request_runtime_metadata(
        self, result: RequestOutput
    ) -> Dict[str, Any]:
        metadata = runtime_metadata_from_request_output(result)
        extra = await self._call_runtime_hook(
            ("get_request_kv_metadata", "get_kv_cache_metadata"),
            request_id=result.request_id,
        )
        if isinstance(extra, dict):
            metadata.update(extra)
        metadata.update(
            await self._request_runtime_moe_metadata(result.request_id)
        )
        metadata = self._merge_request_expert_route_metadata(
            metadata,
            str(result.request_id),
        )
        restore_supported = await self.supports_state_restore()
        metadata["supports_state_export"] = restore_supported
        metadata["supports_state_restore"] = restore_supported
        return metadata

    async def init_backend(self) -> None:
        async with self.status_lock:
            if self.status != BackendStatus.UNINITIALIZED:
                return
            started_at = time.monotonic()
            self._configure_spotserve_nixl_side_channel_port()
            self._configure_spotserve_moe_route_tracing()
            self.engine = AsyncLLMEngine.from_engine_args(self.engine_args)
            self.model_load_time_s = time.monotonic() - started_at
            await self._apply_configured_expert_placement_plan()
            self.status = BackendStatus.RUNNING

    async def scale_elastic_ep(
        self,
        new_data_parallel_size: int,
        drain_timeout_s: float = 300.0,
        expert_placement_plan: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Resize vLLM Ray-DP expert parallelism on the existing engine."""
        new_dp = int(new_data_parallel_size)
        if new_dp < 1:
            raise ValueError("new_data_parallel_size must be positive")
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING or self.engine is None:
                raise RuntimeError("vLLM engine is not running")
            if not self.elastic_ep_enabled or not self.ray_dp_owns_gpus:
                raise RuntimeError("spotserve_elastic_ep_not_enabled")
            scale = getattr(self.engine, "scale_elastic_ep", None)
            if not callable(scale):
                raise RuntimeError("vllm_scale_elastic_ep_not_available")
            current_dp = int(
                self.backend_config.get("data_parallel_size", 1) or 1
            )
            if current_dp == new_dp:
                return {
                    "resized": False,
                    "previous_data_parallel_size": current_dp,
                    "data_parallel_size": new_dp,
                    "effective_expert_parallel_size": new_dp,
                    "reason": "already_at_target_size",
                }

        started_at = time.monotonic()
        resize_applied = False
        try:
            await scale(
                new_dp,
                drain_timeout=max(1, int(drain_timeout_s)),
            )
            resize_applied = True
            runtime_metadata = await self._runtime_moe_metadata()
            verification = self._verify_elastic_ep_runtime_placement(
                runtime_metadata,
                new_dp,
            )
            if not verification["verified"]:
                raise RuntimeError(
                    "elastic_ep_runtime_placement_verification_failed:"
                    f"{verification}"
                )
        except Exception as resize_error:
            if resize_applied:
                try:
                    await scale(
                        current_dp,
                        drain_timeout=max(1, int(drain_timeout_s)),
                    )
                except Exception as rollback_error:
                    async with self.status_lock:
                        self.status = BackendStatus.STOPPING
                    raise RuntimeError(
                        "elastic_ep_resize_rollback_failed:"
                        f"resize_error={resize_error!r}; "
                        f"rollback_error={rollback_error!r}"
                    ) from resize_error
                raise
            # A failed process-group reconfiguration may leave only a subset
            # of ranks usable. Stop accepting requests until the controller
            # replaces this deployment.
            async with self.status_lock:
                self.status = BackendStatus.STOPPING
            raise

        self.backend_config["data_parallel_size"] = new_dp
        self.backend_config["vllm_data_parallel_size"] = new_dp
        self.backend_config["planned_effective_expert_parallel_size"] = new_dp
        self.backend_config["planned_expert_parallel_size"] = new_dp
        self.backend_config["expert_parallel_size_verified"] = True
        self.backend_config["reparallelization_execution_model"] = (
            "in_place_elastic_ep_resize"
        )
        self.backend_config["reparallelization_execution_model_reason"] = (
            "vllm_ray_dp_elastic_ep"
        )
        # AsyncLLM updates its live vLLM config internally. Keep the retained
        # construction args in sync because runtime metadata reads them first.
        if getattr(self, "engine_args", None) is not None:
            self.engine_args.data_parallel_size = new_dp
        if expert_placement_plan:
            # Preserve the planner contract for audit only. EPLB owns the
            # physical replicated layout after an elastic resize.
            self.backend_config["expert_placement_plan"] = dict(
                expert_placement_plan
            )
        self.expert_placement_runtime_status = {
            "reparallelization_execution_model": (
                "in_place_elastic_ep_resize"
            ),
            "reparallelization_execution_model_reason": (
                "vllm_ray_dp_elastic_ep"
            ),
            "expert_placement_execution_model": (
                "quiescent_elastic_ep_resize"
            ),
            "expert_placement_execution_model_reason": (
                "vllm_eplb_runtime_placement"
            ),
            "expert_placement_runtime_contract_mode": (
                "runtime_observed_elastic_ep"
            ),
            "expert_placement_apply_hook_available": True,
            "expert_placement_apply_attempted": True,
            "expert_placement_apply_success": verification["verified"],
            "expert_placement_apply_reason": verification["reason"],
            "expert_placement_apply_worker_count": verification[
                "worker_count"
            ],
            "expert_placement_apply_worker_success_count": (
                verification["worker_count"]
                - len(verification["unavailable_workers"])
            ),
            "expert_placement_verify_hook_available": True,
            "expert_placement_verify_attempted": True,
            "expert_placement_verify_success": verification["verified"],
            "expert_placement_verify_reason": verification["reason"],
            "expert_placement_verify_worker_count": verification[
                "worker_count"
            ],
            "expert_placement_verify_worker_success_count": (
                verification["worker_count"]
                - len(verification["unavailable_workers"])
            ),
            "expert_placement_plan_applied": verification["verified"],
            "expert_placement_plan_verified": verification["verified"],
            "expert_placement_physical_weight_migration": verification[
                "verified"
            ],
            "expert_placement_runtime_verified_placement": verification[
                "verified"
            ],
            "expert_placement_runtime_can_verify_physical_placement": True,
            "expert_placement_runtime_verification_level": (
                "physical_migration_verified"
                if verification["verified"]
                else "runtime_placement_unverified"
            ),
            "elastic_ep_runtime_verification": verification,
        }
        return {
            "resized": True,
            "previous_data_parallel_size": current_dp,
            "data_parallel_size": new_dp,
            "effective_expert_parallel_size": new_dp,
            "duration_ms": (time.monotonic() - started_at) * 1000,
            "reason": "vllm_ray_dp_elastic_ep",
            "runtime_placement_verification": verification,
        }

    def _spotserve_runtime_identity(self) -> str:
        try:
            import ray

            context = ray.get_runtime_context()
            actor_id = context.get_actor_id()
            actor_name = ""
            get_actor_name = getattr(context, "get_actor_name", None)
            if callable(get_actor_name):
                actor_name = str(get_actor_name() or "")
            actor_id_text = (
                actor_id.hex()
                if callable(getattr(actor_id, "hex", None))
                else str(actor_id)
            )
            return f"{actor_name}:{actor_id_text}"
        except Exception:
            return f"{self.model_name}:{id(self)}"

    def _derive_spotserve_nixl_side_channel_port(
        self, identity: str
    ) -> int:
        exact_port = self.backend_config.get("nixl_side_channel_port")
        if exact_port is not None:
            return int(exact_port)
        base_port = int(
            self.backend_config.get(
                "nixl_side_channel_base_port",
                os.getenv(
                    "SPOTSERVE_NIXL_SIDE_CHANNEL_BASE_PORT",
                    os.getenv("VLLM_NIXL_SIDE_CHANNEL_PORT", "5600"),
                ),
            )
        )
        port_span = max(
            1,
            int(
                self.backend_config.get(
                    "nixl_side_channel_port_span",
                    os.getenv("SPOTSERVE_NIXL_SIDE_CHANNEL_PORT_SPAN", "20000"),
                )
            ),
        )
        return base_port + (zlib.crc32(identity.encode("utf-8")) % port_span)

    def _configure_spotserve_nixl_side_channel_port(self) -> None:
        kv_transfer_config = self.backend_config.get("kv_transfer_config") or {}
        if kv_transfer_config.get("kv_connector") != "NixlConnector":
            return
        port = self._derive_spotserve_nixl_side_channel_port(
            self._spotserve_runtime_identity()
        )
        os.environ["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(port)
        logger.info("Configured vLLM NIXL side-channel port: %s", port)

    def _configure_spotserve_moe_route_tracing(self) -> None:
        configured = self.backend_config.get(
            "enable_moe_route_instrumentation",
            self.backend_config.get("spotserve_moe_route_tracing"),
        )
        if configured is None:
            return
        enabled = _as_bool(configured)
        os.environ["VLLM_SPOTSERVE_MOE_TRACE"] = "1" if enabled else "0"
        logger.info("Configured vLLM MoE route tracing: %s", enabled)

    def _pop_spotserve_request_controls(
        self,
        request_data: Dict[str, Any],
        request_id: str,
        skip_forced_failure: bool = False,
    ) -> Optional[Dict[str, Any]]:
        failure_mode = request_data.pop("force_failure", None)
        alternate_failure_mode = request_data.pop(
            "force_backend_failure", None
        )
        failure_mode = failure_mode or alternate_failure_mode

        fail_after_tokens = request_data.pop("force_fail_after_tokens", None)
        alternate_fail_after_tokens = request_data.pop(
            "force_preempt_after_tokens", None
        )
        if fail_after_tokens is None:
            fail_after_tokens = alternate_fail_after_tokens

        force_once = bool(request_data.pop("force_fail_once", True))
        no_current_tokens = bool(
            request_data.pop("force_no_current_tokens", False)
        )
        request_data.pop("_completed_tokens", None)

        if not failure_mode or fail_after_tokens is None:
            return None
        if skip_forced_failure:
            return None

        failure_mode = str(failure_mode).lower()
        failure_key = f"{self.model_name}:{request_id}:{failure_mode}"
        if force_once and failure_key in self._forced_failures_seen:
            return None

        return {
            "failure_mode": failure_mode,
            "fail_after_tokens": int(fail_after_tokens),
            "failure_key": failure_key,
            "force_once": force_once,
            "no_current_tokens": no_current_tokens,
        }

    def _forced_failure_ready(
        self,
        forced_failure: Optional[Dict[str, Any]],
        output: RequestOutput,
    ) -> bool:
        if not forced_failure or not output.outputs:
            return False
        output_tokens = list(output.outputs[0].token_ids or [])
        return len(output_tokens) >= int(forced_failure["fail_after_tokens"])

    async def _decode_output_token_ids(
        self,
        token_ids: List[int],
        *,
        skip_special_tokens: bool,
    ) -> str:
        tokenizer = await _maybe_await(self.engine.get_tokenizer())
        return tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    async def _forced_failure_result(
        self,
        request_data: Dict[str, Any],
        forced_failure: Dict[str, Any],
        output: RequestOutput,
    ) -> Dict[str, Any]:
        if forced_failure.get("force_once", True):
            self._forced_failures_seen.add(str(forced_failure["failure_key"]))

        output_tokens = (
            list(output.outputs[0].token_ids or []) if output.outputs else []
        )
        tokens = list(output.prompt_token_ids or []) + output_tokens
        current_output = [] if forced_failure["no_current_tokens"] else [tokens]
        completed_tokens = len(output_tokens)
        state_snapshot = await self.export_inference_state(
            request_data=request_data,
            current_output=current_output,
            completed_tokens=completed_tokens,
        )
        try:
            await self.engine.abort(output.request_id)
        except Exception:
            logger.debug(
                "Could not abort forced-preempted vLLM request",
                exc_info=True,
            )

        failure_mode = str(forced_failure["failure_mode"])
        if failure_mode in {"preempt", "preempted", "preemption"}:
            self._clear_request_expert_route_histogram(output.request_id)
            return {
                "error": (
                    "Forced vLLM backend preemption after "
                    f"{completed_tokens} tokens"
                ),
                "preempted": True,
                "current_output": current_output,
                "completed_tokens": completed_tokens,
                "_spotserve_inference_state": state_snapshot,
            }

        raise RuntimeError(
            "Forced vLLM backend failure after "
            f"{completed_tokens} tokens"
        )

    async def generate(self, request_data: Dict[str, Any], *, _resident_context=None, _resident_rank=None,
                       _qwen_context=None, _qwen_rank=None):
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"error": "Engine is not running"}

        assert self.engine is not None

        if request_data is None:
            return {"error": "Request data is missing"}

        generation_kwargs = {}
        if _qwen_context is not None:
            if getattr(self, "_qwen_recovery_session", None) is not _qwen_context or _resident_context is not None:
                raise ValueError("qwen_generate_session_not_owned")
            generation_kwargs = _qwen_context.generation_kwargs(request_data, _qwen_rank)
        elif _qwen_rank is not None:
            raise ValueError("qwen_generate_rank_requires_owned_admission")
        elif _resident_context is not None:
            if self._resident_context_session is not _resident_context:
                raise ValueError("resident_generate_context_not_owned_by_this_backend")
            generation_kwargs = _resident_context.generation_kwargs(_resident_context, _resident_rank, request_data)
        elif _resident_rank is not None:
            raise ValueError("resident_generate_rank_requires_owned_admission")

        model_name: str = request_data.pop("model", "vllm-model")
        messages: Dict[Dict[str, str], str] = request_data.pop("messages", [])
        construct_prompt: str = "\n".join(
            [
                f"{message['role']}: {message['content']}"
                for message in messages
                if "content" in message
            ]
        )

        # If prompt is not provided, construct it from messages
        inputs: Union[str, TokensPrompt] = request_data.pop(
            "prompt", construct_prompt
        )
        has_input_tokens = request_data.get("input_tokens") is not None
        if request_data.get("input_tokens") is not None:
            inputs = TokensPrompt(
                prompt_token_ids=request_data.pop("input_tokens"),
            )

        request_id: str = request_data.pop(
            "request_id", f"chatcmpl-{uuid.uuid4()}"
        )
        self._pop_request_expert_route_histogram(request_data, request_id)
        # Test-only observability for deterministic migration experiments.
        # The private request flag is removed before SamplingParams is built,
        # so it cannot change production sampling semantics or leak into the
        # public response unless explicitly requested by a smoke test.
        return_token_ids = bool(
            request_data.pop("_spotserve_return_token_ids", False)
        )
        committed_output_tokens = request_data.pop("_spotserve_committed_output_tokens", [])
        original_prompt_tokens = request_data.pop("_spotserve_original_prompt_tokens", None)
        request_token_delay_s = request_data.pop(
            "_spotserve_token_delay_s", self.test_token_delay_s
        )
        try:
            request_token_delay_s = max(0.0, float(request_token_delay_s))
        except (TypeError, ValueError):
            request_token_delay_s = self.test_token_delay_s
        # A replay/restore request already carries the exported prefix as
        # input_tokens.  Do not apply the synthetic source hold to that retry;
        # it is only there to create a preemption window on the original
        # prompt request.
        if has_input_tokens:
            request_token_delay_s = 0.0
        # Keep migration requests genuinely in-flight.  DELTA output prevents
        # the engine from materializing the full sequence before the planner
        # exports its KV lease, while leaving normal requests unchanged.
        if (
            request_token_delay_s > 0
            and not has_input_tokens
            and RequestOutputKind is not None
        ):
            request_data.setdefault("output_kind", RequestOutputKind.DELTA)
        forced_failure = self._pop_spotserve_request_controls(
            request_data,
            request_id,
            skip_forced_failure=has_input_tokens,
        )
        state_request_data = dict(request_data)
        state_request_data.update(
            {
                "model": model_name,
                "messages": messages,
                "request_id": request_id,
            }
        )
        if isinstance(inputs, str):
            state_request_data["prompt"] = inputs

        try:
            sampling_params = SamplingParams(**request_data)
        except Exception as e:
            self._clear_request_expert_route_histogram(request_id)
            return {"error": f"Invalid sampling parameters: {e}"}

        results_generator = self.engine.generate(
            inputs, sampling_params, request_id, **generation_kwargs
        )

        # TODO stream results

        # Non-stream case.  A V6 replan can abort this generator after the
        # router has exported the request state.  Return a structured marker
        # so the original request coroutine retries on the new deployment
        # instead of surfacing an engine cancellation to the client.
        final_output = None
        try:
            async for response_output in results_generator:
                final_output = response_output
                await self.request_trace.update_status(
                    request_id, response_output
                )
                if request_token_delay_s > 0:
                    # Keep the test-only hold interruptible.  A real abort
                    # must wake the backend quickly so the router can switch
                    # traffic instead of waiting for the whole synthetic
                    # delay during actor shutdown.
                    remaining = request_token_delay_s
                    while remaining > 0 and request_id not in self.abort_reasons:
                        interval = min(0.1, remaining)
                        await asyncio.sleep(interval)
                        remaining -= interval
                if self._forced_failure_ready(forced_failure, response_output):
                    return await self._forced_failure_result(
                        state_request_data, forced_failure, response_output
                    )
        except BaseException:
            reason = self.abort_reasons.pop(request_id, None)
            if reason is not None:
                return await self._reparallelization_abort_result(
                    request_id, reason
                )
            self._clear_request_expert_route_histogram(request_id)
            raise

        reason = self.abort_reasons.pop(request_id, None)
        if reason is not None:
            return await self._reparallelization_abort_result(
                request_id, reason, final_output
            )
        if final_output is None:
            raise RuntimeError("vLLM returned no final output")

        if not self.trace_debug:
            await self.request_trace.delete_request(request_id)
            self._clear_request_expert_route_histogram(request_id)

        response = process_output(final_output, model_name)
        output_token_ids = list(final_output.outputs[0].token_ids or [])
        prompt_token_ids = list(final_output.prompt_token_ids or [])
        if committed_output_tokens:
            from sllm.backends.vllm_response_state import completed_response_tokens

            if len(final_output.outputs) != 1:
                raise ValueError("committed_output_requires_single_sequence")
            output_token_ids = completed_response_tokens(
                committed_output_tokens, output_token_ids,
                original_prompt_tokens, prompt_token_ids,
            )
            response["choices"][0]["message"]["content"] = (
                await self._decode_output_token_ids(
                    output_token_ids,
                    skip_special_tokens=sampling_params.skip_special_tokens,
                )
            )
            prompt_token_ids = prompt_token_ids[:original_prompt_tokens]
            response["usage"].update(
                prompt_tokens=original_prompt_tokens,
                completion_tokens=len(output_token_ids),
                total_tokens=original_prompt_tokens + len(output_token_ids),
            )
        expected_blocks = self.pending_kv_restores.pop(request_id, 0)
        if expected_blocks:
            cached_tokens = int(
                getattr(final_output, "num_cached_tokens", 0) or 0
            )
            response["_spotserve_kv_restore"] = {
                "restored": cached_tokens > 0,
                "restored_blocks": expected_blocks if cached_tokens > 0 else 0,
                "cached_tokens": cached_tokens,
                "reason": (
                    "nixl_kv_attach_completed"
                    if cached_tokens > 0
                    else "nixl_kv_attach_empty"
                ),
            }
        if return_token_ids:
            response["_spotserve_token_ids"] = output_token_ids
            response["_spotserve_prompt_token_ids"] = prompt_token_ids
        return response

    async def _reparallelization_abort_result(
        self,
        request_id: str,
        reason: str,
        final_output: Optional[RequestOutput] = None,
    ) -> Dict[str, Any]:
        """Build a retry marker after V6 exported and aborted a request."""
        if final_output is None:
            results = await self.request_trace.return_all_results()
            for result in results:
                if isinstance(result, RequestOutput) and result.request_id == request_id:
                    final_output = result
                    break

        current_output: List[List[int]] = []
        if final_output is not None:
            prompt_tokens = list(final_output.prompt_token_ids or [])
            generated_tokens = list(
                final_output.outputs[0].token_ids or []
            ) if final_output.outputs else []
            tokens = prompt_tokens + generated_tokens
            if tokens:
                current_output = [tokens]

        await self.request_trace.delete_request(request_id)
        self._clear_request_expert_route_histogram(request_id)
        return {
            "preempted": True,
            "_spotserve_reparallelization": reason == "reparallelization",
            "request_id": request_id,
            "current_output": current_output,
            "completed_tokens": len(current_output[0]) if current_output else 0,
            "reason": reason,
        }

    async def abort_request(
        self, request_id: str, reason: str = "preempted"
    ) -> Dict[str, Any]:
        """Abort one live request for a controlled deployment transition."""
        request_id = str(request_id)
        if self.engine is None:
            return {"aborted": False, "reason": "engine_not_initialized"}
        self.abort_reasons[request_id] = str(reason)
        try:
            await self.engine.abort(request_id)
        except Exception as exc:
            self.abort_reasons.pop(request_id, None)
            logger.info("Could not abort request %s: %s", request_id, exc)
            return {"aborted": False, "reason": str(exc)}
        return {"aborted": True, "request_id": request_id, "reason": reason}

    async def shutdown(self):
        """Abort all requests and shutdown the backend."""
        async with self.status_lock:
            if self.status == BackendStatus.DELETING:
                return
            self.status = BackendStatus.DELETING

        # Abort all requests
        requests = await self.request_trace.return_all_request_ids()
        tasks = [self.engine.abort(request_id) for request_id in requests]
        await asyncio.gather(*tasks)
        if hasattr(self, "engine"):
            del self.engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

    async def stop(self) -> None:
        """Wait for all requests to finish and shutdown the backend."""
        async with self.status_lock:
            if self.status.value >= BackendStatus.STOPPING.value:
                return
            self.status = BackendStatus.STOPPING
        deadline = time.monotonic() + max(
            5.0,
            float(self.backend_config.get("stop_timeout_s", 30.0) or 30.0),
        )
        while (
            await self.request_trace.request_count() > 0
            and time.monotonic() < deadline
        ):
            logger.info("Waiting for all requests to finish")
            await asyncio.sleep(1)
        if await self.request_trace.request_count() > 0:
            logger.warning(
                "Stopping vLLM backend with unfinished requests after timeout"
            )
        logger.info("All requests finished. Shutting down the backend.")
        await self.shutdown()

    async def get_current_tokens(self) -> List[List[int]]:
        """Return a list of all ongoing request tokens."""
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return []
        results = await self.request_trace.return_all_results()
        ongoing_results: List[RequestOutput] = [
            result for result in results if isinstance(result, RequestOutput)
        ]
        tokens: List[List[int]] = []
        for result in ongoing_results:
            if not result.outputs:
                continue
            prompt_tokens = list(result.prompt_token_ids or [])
            output_tokens = list(result.outputs[0].token_ids or [])
            if prompt_tokens or output_tokens:
                tokens.append(prompt_tokens + output_tokens)
        return tokens

    async def get_context_metadata(
        self,
        instance_id: str = "",
        node_id: str = "",
    ) -> List[Dict[str, Any]]:
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return []

        all_metadata_hook = self._runtime_hook(
            "get_all_request_kv_metadata"
        )
        if all_metadata_hook is not None:
            try:
                runtime_snapshots = await _maybe_await(all_metadata_hook())
            except Exception:
                logger.exception("Could not query active vLLM KV metadata")
            else:
                if isinstance(runtime_snapshots, list):
                    restore_supported = await self.supports_state_restore()
                    contexts = []
                    for snapshot in runtime_snapshots:
                        if not isinstance(snapshot, dict):
                            continue
                        if not snapshot.get("found", True):
                            continue
                        request_id = str(snapshot.get("request_id", ""))
                        snapshot.update(
                            await self._request_runtime_moe_metadata(
                                request_id
                            )
                        )
                        snapshot = self._merge_request_expert_route_metadata(
                            snapshot,
                            request_id,
                        )
                        snapshot["supports_state_export"] = restore_supported
                        snapshot["supports_state_restore"] = restore_supported
                        contexts.append(
                            get_vllm_context_metadata(
                                model_name=self.model_name,
                                instance_id=instance_id or self.model_name,
                                node_id=node_id,
                                runtime_metadata=snapshot,
                            )
                        )
                    return contexts

        results = await self.request_trace.return_all_results()
        ongoing_results: List[RequestOutput] = [
            result for result in results if isinstance(result, RequestOutput)
        ]

        metadata: List[Dict[str, Any]] = []
        for result in ongoing_results:
            if not result.outputs:
                continue
            metadata.append(
                get_vllm_context_metadata(
                    model_name=self.model_name,
                    instance_id=instance_id or self.model_name,
                    node_id=node_id,
                    runtime_metadata=await self._request_runtime_metadata(result),
                )
            )
        return metadata

    async def get_request_kv_metadata(
        self,
        request_id: str,
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        """Return one live request's connector metadata.

        The vLLM frontend keeps an external request ID to internal sequence
        ID map.  Querying that map directly is important during a replan:
        ``get_all_request_kv_metadata`` can legitimately return an empty
        list while another output is being coalesced, even though this
        request still owns live KV blocks.
        """
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"request_id": request_id, "found": False}

        live = await self._call_runtime_hook(
            ("get_request_kv_metadata", "get_kv_cache_metadata"),
            request_id=str(request_id),
        )
        if isinstance(live, dict):
            payload = dict(live)
            payload.setdefault("request_id", str(request_id))
            if not payload.get("found", True):
                return payload
            payload.update(
                await self._request_runtime_moe_metadata(str(request_id))
            )
            payload = self._merge_request_expert_route_metadata(
                payload,
                str(request_id),
            )
            return get_vllm_context_metadata(
                model_name=self.model_name,
                instance_id=instance_id or self.model_name,
                node_id=node_id,
                runtime_metadata={
                    **payload,
                    "supports_state_export": await self.supports_state_restore(),
                    "supports_state_restore": await self.supports_state_restore(),
                },
            )

        # Fallback for runtimes exposing only the request trace.  This path is
        # still useful for token replay, but it is deliberately conservative
        # about KV capability fields.
        results = await self.request_trace.return_all_results()
        for result in results:
            if not isinstance(result, RequestOutput):
                continue
            if str(result.request_id) != str(request_id):
                continue
            return get_vllm_context_metadata(
                model_name=self.model_name,
                instance_id=instance_id or self.model_name,
                node_id=node_id,
                runtime_metadata=await self._request_runtime_metadata(result),
            )
        return {"request_id": str(request_id), "found": False}

    async def resume_kv_cache(self, request_datas: List[List[int]]) -> Dict[str, Any]:
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {
                    "action": "prefix_warmup",
                    "warmed": False,
                    "reason": "engine_not_running",
                    "true_kv_block_transfer": False,
                }
        constructed_inputs = [
            {
                "input_tokens": request_data,
                "max_tokens": 1,
            }
            for request_data in request_datas
        ]
        tasks = [self.generate(inputs) for inputs in constructed_inputs]
        await asyncio.gather(*tasks)
        return {
            "action": "prefix_warmup",
            "operation_kind": "prefix_warmup",
            "warmed": True,
            "warmed_sequences": len(request_datas),
            "warmed_tokens": sum(len(tokens) for tokens in request_datas),
            "true_kv_block_transfer": False,
            "reason": "resume_kv_cache_token_replay",
        }

    async def supports_state_restore(self) -> bool:
        if self.engine is None:
            return False
        advertised = self._runtime_hook("supports_state_restore")
        if advertised is not None:
            try:
                if not bool(await _maybe_await(advertised())):
                    return False
            except Exception:
                logger.exception("vLLM state-restore capability probe failed")
                return False
        return (
            self._runtime_hook("export_inference_state", "export_kv_cache_state")
            is not None
            and self._runtime_hook(
                "restore_inference_state", "restore_kv_cache_state"
            )
            is not None
        )

    async def get_state_restore_diagnostics(self) -> Dict[str, Any]:
        """Expose the live engine capability probe for smoke-test diagnosis."""
        advertised = self._runtime_hook("supports_state_restore")
        exporter = self._runtime_hook(
            "export_inference_state", "export_kv_cache_state"
        )
        restorer = self._runtime_hook(
            "restore_inference_state", "restore_kv_cache_state"
        )
        advertised_value = None
        advertised_error = None
        if advertised is not None:
            try:
                advertised_value = bool(await _maybe_await(advertised()))
            except Exception as exc:
                advertised_error = repr(exc)
        return {
            "supports_state_restore": await self.supports_state_restore(),
            "advertised_support": advertised_value,
            "advertised_error": advertised_error,
            "export_hook": getattr(exporter, "__qualname__", repr(exporter))
            if exporter is not None
            else None,
            "restore_hook": getattr(restorer, "__qualname__", repr(restorer))
            if restorer is not None
            else None,
        }

    async def export_inference_state(
        self,
        request_data: Optional[Dict[str, Any]] = None,
        current_output: Optional[List[List[int]]] = None,
        completed_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        request_data = request_data or {}
        request_id = request_data.get("request_id")
        runtime_metadata: Dict[str, Any] = {}
        results = await self.request_trace.return_all_results()
        for result in results:
            if not isinstance(result, RequestOutput):
                continue
            if request_id is not None and result.request_id != request_id:
                continue
            runtime_metadata = await self._request_runtime_metadata(result)
            break
        if request_id is not None and not runtime_metadata:
            live_metadata = await self._call_runtime_hook(
                ("get_request_kv_metadata", "get_kv_cache_metadata"),
                request_id=request_id,
            )
            if isinstance(live_metadata, dict) and live_metadata.get(
                "found", True
            ):
                live_metadata.update(
                    await self._request_runtime_moe_metadata(str(request_id))
                )
                runtime_metadata = self._merge_request_expert_route_metadata(
                    dict(live_metadata),
                    str(request_id),
                )
        if current_output is None:
            if runtime_metadata.get("tokens"):
                current_output = [list(runtime_metadata["tokens"])]
            else:
                current_output = await self.get_current_tokens()
        fallback = get_vllm_inference_state(
            model_name=self.model_name,
            request_data=request_data or {},
            current_output=current_output,
            completed_tokens=completed_tokens,
            instance_id=str(request_data.get("instance_id", "")),
            node_id=str(request_data.get("node_id", "")),
            runtime_metadata=runtime_metadata,
        )
        if not await self.supports_state_restore():
            return fallback

        export_error = None
        try:
            exported = await self._call_runtime_hook(
                ("export_inference_state", "export_kv_cache_state"),
                request_id=request_id or runtime_metadata.get("request_id"),
                request_data=request_data,
                runtime_metadata=runtime_metadata,
            )
        except Exception as exc:
            logger.exception("vLLM KV state export failed")
            exported = None
            export_error = repr(exc)
        if (
            not isinstance(exported, dict)
            or exported.get("supports_restore") is not True
            or exported.get("state_kind") != "vllm_kv_snapshot"
            or not isinstance(exported.get("runtime_state"), dict)
            or not exported["runtime_state"]
        ):
            fallback["metadata"]["reason"] = "vllm_kv_export_failed"
            if isinstance(exported, dict) and exported.get("error"):
                fallback["metadata"]["export_error"] = exported["error"]
            if isinstance(exported, dict) and exported.get("reason"):
                fallback["metadata"]["export_reason"] = exported["reason"]
            elif export_error is not None:
                fallback["metadata"]["export_error"] = export_error
            return fallback

        state = dict(fallback)
        state.update(exported)
        state["backend"] = "vllm"
        state["model_name"] = self.model_name
        state["state_kind"] = "vllm_kv_snapshot"
        state["supports_restore"] = True
        state_metadata = dict(fallback["metadata"])
        state_metadata.update(exported.get("metadata", {}) or {})
        state_metadata.pop("reason", None)
        state_metadata.setdefault("cache_engine", "vllm")
        state_metadata.setdefault("can_restore_same_node", False)
        state_metadata.setdefault("can_restore_cross_node", False)
        if self.backend_config.get(
            "allow_experimental_cross_node_kv_restore", False
        ):
            kv_transfer_config = self.backend_config.get(
                "kv_transfer_config"
            ) or {}
            if kv_transfer_config.get("kv_connector") != "NixlConnector":
                raise RuntimeError(
                    "experimental_cross_node_kv_restore_requires_nixl"
                )
            # The CSCC two-worker canary validates the same patched NIXL
            # export/stage/attach/ack API.  Production use remains opt-in;
            # receipt and restored-block gates still fail closed downstream.
            state_metadata["can_restore_cross_node"] = True
            state_metadata["cross_node_restore_validation_scope"] = (
                "experimental_cscc_nixl_direct_api"
            )
        parallel_metadata = self._engine_parallel_metadata()
        config_metadata = {
            "tensor_parallel_size": parallel_metadata.get(
                "tensor_parallel_size"
            ),
            "pipeline_parallel_size": parallel_metadata.get(
                "pipeline_parallel_size"
            ),
            "data_parallel_size": parallel_metadata.get(
                "data_parallel_size"
            ),
            "vllm_data_parallel_size": parallel_metadata.get(
                "vllm_data_parallel_size"
            ),
            "replica_count": parallel_metadata.get("sllm_replica_count"),
            "sllm_replica_count": parallel_metadata.get("sllm_replica_count"),
            "expert_parallel_enabled": parallel_metadata.get(
                "expert_parallel_enabled"
            ),
            "planned_expert_parallel_size": parallel_metadata.get(
                "planned_expert_parallel_size"
            ),
            "planned_effective_expert_parallel_size": parallel_metadata.get(
                "planned_effective_expert_parallel_size"
            ),
            "effective_expert_parallel_size": parallel_metadata.get(
                "effective_expert_parallel_size"
            ),
            "runtime_effective_expert_parallel_size": (
                parallel_metadata.get("runtime_effective_expert_parallel_size")
            ),
            "derived_effective_expert_parallel_size": (
                parallel_metadata.get("derived_effective_expert_parallel_size")
            ),
            "expert_parallel_size_verified": parallel_metadata.get(
                "expert_parallel_size_verified"
            ),
            "expert_parallel_size_source": parallel_metadata.get(
                "expert_parallel_size_source"
            ),
            "parallel_plan_mismatch": parallel_metadata.get(
                "parallel_plan_mismatch"
            ),
            "expert_physical_replication_factor": parallel_metadata.get(
                "expert_physical_replication_factor"
            ),
            "expert_placement_available": parallel_metadata.get(
                "expert_placement_available"
            ),
            "placement_epoch": parallel_metadata.get("placement_epoch"),
            "placement_version": parallel_metadata.get("placement_version"),
            "expert_placement_epoch": parallel_metadata.get(
                "expert_placement_epoch"
            ),
            "placement_source": parallel_metadata.get("placement_source"),
            "expert_placement_fingerprint": parallel_metadata.get(
                "expert_placement_fingerprint"
            ),
            "expert_placement_plan_fingerprint": parallel_metadata.get(
                "expert_placement_plan_fingerprint"
            ),
            "expert_placement_snapshot_fingerprint": parallel_metadata.get(
                "expert_placement_snapshot_fingerprint"
            ),
            "expert_placement_contract_available": parallel_metadata.get(
                "expert_placement_contract_available"
            ),
            "expert_placement_contract_bound": parallel_metadata.get(
                "expert_placement_contract_bound"
            ),
            "expert_placement_contract_source": parallel_metadata.get(
                "expert_placement_contract_source"
            ),
            "expert_placement_contract_epoch": parallel_metadata.get(
                "expert_placement_contract_epoch"
            ),
            "expert_placement_contract_fingerprint": parallel_metadata.get(
                "expert_placement_contract_fingerprint"
            ),
            "expert_placement_contract_snapshot_fingerprint": (
                parallel_metadata.get(
                    "expert_placement_contract_snapshot_fingerprint"
                )
            ),
            "expert_placement_contract_snapshot_match": parallel_metadata.get(
                "expert_placement_contract_snapshot_match"
            ),
            "expert_placement_plan_applied": parallel_metadata.get(
                "expert_placement_plan_applied"
            ),
            "expert_placement_plan_verified": parallel_metadata.get(
                "expert_placement_plan_verified"
            ),
            "expert_placement_contract_reason": parallel_metadata.get(
                "expert_placement_contract_reason"
            ),
            "expert_placement_apply_hook_available": parallel_metadata.get(
                "expert_placement_apply_hook_available"
            ),
            "expert_placement_apply_attempted": parallel_metadata.get(
                "expert_placement_apply_attempted"
            ),
            "expert_placement_apply_success": parallel_metadata.get(
                "expert_placement_apply_success"
            ),
            "expert_placement_apply_duration_ms": parallel_metadata.get(
                "expert_placement_apply_duration_ms"
            ),
            "expert_placement_apply_reason": parallel_metadata.get(
                "expert_placement_apply_reason"
            ),
            "expert_placement_verify_hook_available": parallel_metadata.get(
                "expert_placement_verify_hook_available"
            ),
            "expert_placement_verify_attempted": parallel_metadata.get(
                "expert_placement_verify_attempted"
            ),
            "expert_placement_verify_success": parallel_metadata.get(
                "expert_placement_verify_success"
            ),
            "expert_placement_verify_reason": parallel_metadata.get(
                "expert_placement_verify_reason"
            ),
            "expert_placement_runtime_verification_level": (
                parallel_metadata.get(
                    "expert_placement_runtime_verification_level"
                )
            ),
            "expert_placement_runtime_verified_placement": (
                parallel_metadata.get(
                    "expert_placement_runtime_verified_placement"
                )
            ),
            "expert_placement_runtime_can_verify_physical_placement": (
                parallel_metadata.get(
                    "expert_placement_runtime_can_verify_physical_placement"
                )
            ),
            "expert_placement_runtime_can_remap_live_ep_rank": (
                parallel_metadata.get(
                    "expert_placement_runtime_can_remap_live_ep_rank"
                )
            ),
            "expert_placement_runtime_can_measure_all_to_all": (
                parallel_metadata.get(
                    "expert_placement_runtime_can_measure_all_to_all"
                )
            ),
            "expert_placement_runtime_capability_reason": (
                parallel_metadata.get(
                    "expert_placement_runtime_capability_reason"
                )
            ),
            "moe_route_histogram_available": parallel_metadata.get(
                "moe_route_histogram_available"
            ),
            "moe_route_histogram_source": parallel_metadata.get(
                "moe_route_histogram_source"
            ),
            "moe_route_histogram_kind": parallel_metadata.get(
                "moe_route_histogram_kind"
            ),
            "per_request_expert_route_histogram": parallel_metadata.get(
                "per_request_expert_route_histogram"
            ),
            "global_expert_hotness": parallel_metadata.get(
                "global_expert_hotness"
            ),
            "recent_window_expert_hotness": parallel_metadata.get(
                "recent_window_expert_hotness"
            ),
            "global_source_rank_expert_hotness": parallel_metadata.get(
                "global_source_rank_expert_hotness"
            ),
            "recent_window_source_rank_expert_hotness": (
                parallel_metadata.get(
                    "recent_window_source_rank_expert_hotness"
                )
            ),
            "moe_source_rank_expert_histogram_available": (
                parallel_metadata.get(
                    "moe_source_rank_expert_histogram_available"
                )
            ),
            "moe_source_rank_expert_observation_point": (
                parallel_metadata.get(
                    "moe_source_rank_expert_observation_point"
                )
            ),
            "moe_source_rank_expert_key_granularity": (
                parallel_metadata.get(
                    "moe_source_rank_expert_key_granularity"
                )
            ),
            "moe_source_rank_semantics": parallel_metadata.get(
                "moe_source_rank_semantics"
            ),
            "cache_block_size": self.backend_config.get("block_size"),
            "cache_dtype": self.backend_config.get("kv_cache_dtype"),
            "cache_layout": self.backend_config.get("kv_cache_layout"),
            "state_restore_requires_ep_layout": self.backend_config.get(
                "state_restore_requires_ep_layout"
            ),
        }
        config_metadata["expert_parallel_size"] = parallel_metadata.get(
            "expert_parallel_size"
        )
        for key, value in config_metadata.items():
            if value is not None:
                state_metadata.setdefault(key, value)
        state["metadata"] = state_metadata
        return state

    async def restore_inference_state(
        self,
        state: Dict[str, Any],
        request_data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        state_kind = state.get("state_kind", "token_snapshot")
        if (
            state_kind != "vllm_kv_snapshot"
            or not state.get("supports_restore")
            or not isinstance(state.get("runtime_state"), dict)
            or not state["runtime_state"]
            or not await self.supports_state_restore()
        ):
            return {
                "restored": False,
                "reason": "vllm_kv_restore_not_available",
                "state_kind": state_kind,
            }
        if (
            state.get("backend") != "vllm"
            or state.get("model_name") != self.model_name
        ):
            return {
                "restored": False,
                "reason": "incompatible_model",
                "state_kind": state_kind,
            }

        request_data = request_data or {}
        metadata = state.get("metadata", {}) or {}
        source_node = state.get("node_id") or metadata.get("source_node_id")
        target_node = request_data.get("node_id") or request_data.get(
            "target_node_id"
        )
        if not source_node or not target_node:
            return {
                "restored": False,
                "reason": "unknown_restore_scope",
                "state_kind": state_kind,
            }
        cross_node = bool(
            source_node and target_node and source_node != target_node
        )
        if cross_node and not metadata.get("can_restore_cross_node", False):
            return {
                "restored": False,
                "reason": "cross_node_restore_unsupported",
                "state_kind": state_kind,
            }
        if not cross_node and not metadata.get("can_restore_same_node", False):
            return {
                "restored": False,
                "reason": "same_node_restore_unsupported",
                "state_kind": state_kind,
            }

        compatibility_keys = {
            "model_revision": "revision",
            "tensor_parallel_size": "tensor_parallel_size",
            "pipeline_parallel_size": "pipeline_parallel_size",
            "cache_block_size": "block_size",
            "cache_dtype": "kv_cache_dtype",
            "cache_layout": "kv_cache_layout",
        }
        for state_key, config_key in compatibility_keys.items():
            source_value = metadata.get(state_key)
            target_value = self.backend_config.get(config_key)
            if (
                source_value is not None
                and target_value is not None
                and str(source_value) != str(target_value)
            ):
                return {
                    "restored": False,
                    "reason": "incompatible_cache_config",
                    "state_kind": state_kind,
                }

        ep_required = _as_bool(
            metadata.get(
                "state_restore_requires_ep_layout",
                self.backend_config.get("state_restore_requires_ep_layout"),
            ),
            False,
        )
        if ep_required:
            target_parallel_metadata = self._engine_parallel_metadata(
                instance_id=str(request_data.get("target_instance_id", "")),
                node_id=str(target_node or ""),
            )
            for state_key in (
                "effective_expert_parallel_size",
                "expert_parallel_enabled",
                "expert_placement_fingerprint",
            ):
                source_value = metadata.get(state_key)
                target_value = target_parallel_metadata.get(state_key)
                if (
                    source_value is not None
                    and target_value is not None
                    and str(source_value) != str(target_value)
                ):
                    return {
                        "restored": False,
                        "reason": "incompatible_ep_layout",
                        "state_kind": state_kind,
                    }

        try:
            restored = await self._call_runtime_hook(
                ("restore_inference_state", "restore_kv_cache_state"),
                state=state,
                request_id=request_data.get("request_id")
                or state.get("request_id"),
                request_data=request_data,
            )
        except Exception:
            logger.exception("vLLM KV state restore failed")
            restored = None
        if not isinstance(restored, dict):
            restored = {"restored": bool(restored)}
        if restored.get("staged"):
            request_id = request_data.get("request_id") or state.get("request_id")
            expected_blocks = int(restored.get("expected_blocks", 0) or 0)
            if not request_id or expected_blocks <= 0:
                return {
                    "restored": False,
                    "reason": "vllm_kv_restore_staging_failed",
                    "state_kind": state_kind,
                }
            self.pending_kv_restores[str(request_id)] = expected_blocks
            return {
                "restored": False,
                "staged": True,
                "expected_blocks": expected_blocks,
                "state_kind": state_kind,
            }
        if restored.get("state_kind", state_kind) != state_kind:
            return {
                "restored": False,
                "reason": "vllm_kv_restore_state_kind_mismatch",
                "state_kind": state_kind,
            }
        restored["state_kind"] = state_kind
        if restored.get("restored"):
            restored_blocks = restored.get(
                "restored_blocks", metadata.get("kv_block_count", 0)
            )
            try:
                restored_blocks = int(restored_blocks or 0)
            except (TypeError, ValueError):
                restored_blocks = 0
            if restored_blocks <= 0:
                return {
                    "restored": False,
                    "reason": "vllm_kv_restore_empty",
                    "state_kind": state_kind,
                }
            restored.setdefault(
                "recovered_tokens", state.get("completed_tokens", 0)
            )
            restored["restored_blocks"] = restored_blocks
            restored.setdefault(
                "restore_scope", "cross_node" if cross_node else "same_node"
            )
        else:
            restored.setdefault("reason", "vllm_kv_restore_failed")
        return restored

    async def qwen_recovery_open(self, transaction_id, role):
        from sllm.backends.qwen_recovery import QwenBackendSession
        async with self._qwen_recovery_lock:
            if self._qwen_recovery_session is not None:
                raise RuntimeError("qwen_recovery_session_already_owned_no_retry")
            if self.status != BackendStatus.RUNNING or self.engine is None:
                raise RuntimeError("qwen_recovery_running_native_engine_required")
            self._qwen_recovery_session = QwenBackendSession(self, transaction_id, role)
            return dict(self._qwen_recovery_session.binding)

    async def qwen_recovery_command(self, binding, action, payload, duration_s):
        if self._qwen_recovery_session is None:
            raise RuntimeError("qwen_recovery_unbound")
        return await self._qwen_recovery_session.command(binding, action, payload, duration_s)

    async def qwen_recovery_admit(self, binding, request):
        if self._qwen_recovery_session is None:
            raise RuntimeError("qwen_recovery_unbound")
        return await self._qwen_recovery_session.admit(binding, request)

    async def resident_context_open(self, transaction_id: str, role: str,
                                     model_fingerprint: str, manifest_digest: str):
        """Bind one explicit native pilot transaction; never called by the planner."""
        from sllm.backends.resident_context import ResidentBackendSession
        async with self._resident_context_lock:
            async with self.status_lock:
                if self.status != BackendStatus.RUNNING or self.engine is None:
                    raise RuntimeError("resident_context_requires_running_engine")
            if self._resident_context_session is not None:
                raise RuntimeError("resident_context_session_already_owned_no_retry")
            session = ResidentBackendSession(self, transaction_id, role, model_fingerprint, manifest_digest)
            self._resident_context_session = session
            return await session.open()

    def _owned_resident_context(self):
        if self._resident_context_session is None:
            raise RuntimeError("resident_context_not_bound")
        return self._resident_context_session

    async def resident_context_control(self, binding, rank, action, payload=None):
        return await self._owned_resident_context().control(binding, rank, action, payload)

    async def resident_context_weights(self, binding, rank):
        return await self._owned_resident_context().weights(binding, rank)

    async def resident_context_admit(self, binding, rank, request_data):
        return await self._owned_resident_context().admit(binding, rank, request_data)

    async def resident_context_release_engine(self, binding, proof):
        """Native child exit only; this ACK must NOT free Ray actor resources."""
        return await self._owned_resident_context().release_engine(binding, proof)

    async def resident_context_close_unmutated(self, binding):
        return await self._owned_resident_context().close_unmutated(binding)

    async def resident_context_bind_target(self, binding, target_actor, target_binding):
        return await self._owned_resident_context().bind_target(binding, target_actor, target_binding)

    async def resident_context_commit_proof(self, binding, receipt_digest):
        return await self._owned_resident_context().commit_proof(binding, receipt_digest)

    async def diagnose_retained_ep_weight_staging(
        self, revision: str, transaction_id: str, reserve_bytes: int,
        timeout_s: float = 60.0,
    ) -> Dict[str, Any]:
        """Exclusive quiescent diagnostic, not resize or stateful recovery.

        Uses existing workers and old process groups. New expert buffers are
        verified and discarded; the EP4 serving configuration is never changed.
        An uncertain collective failure requires reconciliation, not retry.
        """
        from sllm.spot.retained_ep_adapter import RetainedEPStagingAdapter

        async with self.status_lock:
            if self.status != BackendStatus.RUNNING or self.engine is None:
                raise RuntimeError("weight_stage_requires_running_engine")
        adapter = RetainedEPStagingAdapter(
            self, revision=revision, transaction_id=transaction_id,
            reserve_bytes=reserve_bytes, timeout_s=timeout_s,
        )
        return await adapter.run()

    async def get_model_context_inventory(
        self, revision: str, include_digests: bool = False, pin: bool = False,
        timeout_s: float = 60.0, snapshot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Explicit diagnostic RPC; never run implicitly in a benchmark.

        Content hashing copies parameter bytes to CPU and can be expensive.
        Pinning retains references in the worker, not across worker death.
        """
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING or self.engine is None:
                raise RuntimeError("model_context_requires_running_engine")
        if not revision:
            raise ValueError("model_revision_required")
        if pin and (not include_digests or not snapshot_id):
            raise ValueError("verified_inventory_and_caller_snapshot_id_required")
        core = self.engine.engine_core
        engines = list(getattr(core, "core_engines", ()) or ())
        kwargs = {"revision": revision, "include_digests": include_digests,
                  "pin": pin, "snapshot_id": snapshot_id}
        call_one = getattr(core, "_call_utility_async", None)
        if len(engines) > 1:
            if not callable(call_one):
                raise RuntimeError("all_dp_engine_inventory_rpc_unavailable")
            results = await asyncio.wait_for(asyncio.gather(*(
                call_one("collective_rpc", "get_model_context_inventory",
                         timeout_s, (), kwargs, engine=engine)
                for engine in engines
            )), timeout=timeout_s)
        else:
            results = [await asyncio.wait_for(
                core.call_utility_async("collective_rpc", "get_model_context_inventory",
                                        timeout_s, (), kwargs), timeout=timeout_s)]
        rows = [row for result in results for row in result]
        expected_workers = int(self.backend_config.get("data_parallel_size", 1))
        if (len(rows) != expected_workers
                or len({row["owner"] for row in rows}) != len(rows)):
            raise RuntimeError("model_context_inventory_owner_coverage_invalid")
        return {"workers": rows, "worker_count": len(rows),
                "scope": "loaded_model_inventory_not_weight_migration",
                "gpu_migration_verified": False}

    async def unpin_model_context_inventory(
        self, snapshot_id: str, timeout_s: float = 30.0,
    ) -> Dict[str, Any]:
        """Explicit idempotent cleanup, including a partially timed-out inventory."""
        if not snapshot_id or self.engine is None:
            raise ValueError("running_engine_and_snapshot_id_required")
        core = self.engine.engine_core
        engines = list(getattr(core, "core_engines", ()) or ())
        call_one = getattr(core, "_call_utility_async", None)
        if len(engines) > 1:
            if not callable(call_one):
                raise RuntimeError("all_dp_engine_inventory_rpc_unavailable")
            results = await asyncio.wait_for(asyncio.gather(*(
                call_one("collective_rpc", "unpin_model_context_inventory",
                         timeout_s, (snapshot_id,), {}, engine=engine)
                for engine in engines
            )), timeout=timeout_s)
        else:
            results = [await asyncio.wait_for(core.call_utility_async(
                "collective_rpc", "unpin_model_context_inventory", timeout_s,
                (snapshot_id,), {}), timeout=timeout_s)]
        return {"snapshot_id": snapshot_id, "worker_results": results}

    async def get_runtime_metadata(
        self,
        instance_id: str = "",
        node_id: str = "",
    ) -> Dict[str, Any]:
        gpu_metadata: Dict[str, Any] = {}
        if torch.cuda.is_available():
            try:
                free_bytes, total_bytes = torch.cuda.mem_get_info()
                gpu_metadata = {
                    "free_gpu_memory_gb": free_bytes / (1024**3),
                    "total_gpu_memory_gb": total_bytes / (1024**3),
                    "total_gpu": torch.cuda.device_count(),
                    "free_gpu": torch.cuda.device_count(),
                }
            except Exception:
                logger.debug("Unable to query CUDA runtime metadata", exc_info=True)
        runtime_moe_metadata = await self._runtime_moe_metadata(
            instance_id=instance_id,
            node_id=node_id,
        )
        return get_vllm_runtime_metadata(
            model_name=self.model_name,
            backend_config=self.backend_config,
            instance_id=instance_id,
            node_id=node_id,
            runtime_metadata={
                "load_time_s": getattr(self, "model_load_time_s", 0.0),
                **gpu_metadata,
                **self._engine_parallel_metadata(
                    instance_id=instance_id,
                    node_id=node_id,
                ),
                **runtime_moe_metadata,
            },
        )

    async def encode(self, request_data: Dict[str, Any]):
        async with self.status_lock:
            if self.status != BackendStatus.RUNNING:
                return {"error": "Engine is not running"}

        assert self.engine is not None

        if not request_data:
            return {"error": "Request data is missing"}

        request_counter: Counter = Counter()
        pooling_params: PoolingParams = PoolingParams()
        model_name = request_data.get("model", "vllm-model")
        query = request_data.get("input", [])

        if not query:
            return {"error": "No inputs provided"}

        inputs = cast(Union[PromptType, Sequence[PromptType]], query)

        async def process_input(input_data) -> List[EmbeddingRequestOutput]:
            request_id = str(next(request_counter))
            res = self.engine.encode(input_data, pooling_params, request_id)
            return [result async for result in res]

        raw_outputs = await asyncio.gather(
            *[process_input(input_data) for input_data in inputs],
            return_exceptions=True,
        )

        valid_outputs = []
        for output in raw_outputs:
            if isinstance(output, Exception):
                logger.error(f"Error encountered: {output}")
            else:
                valid_outputs.extend(output)

        if not valid_outputs:
            return {"error": "All inputs failed"}

        return process_embedding_output(valid_outputs, model_name)
