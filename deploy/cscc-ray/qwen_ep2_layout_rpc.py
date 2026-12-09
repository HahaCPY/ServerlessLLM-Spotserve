"""Named, read-only RPC on a fresh isolated EP2 engine; no rebinding/transfer."""

import hashlib
import json
from pathlib import Path

from qwen_checkpoint_tensor_plan import validate_plan
from qwen_ep2_topology_rpc import BaselineWorkerExtension, _all_workers
import inspect_qwen_runtime_contract as sources

REVISION = "qwen_EP2_loaded_expert_layout_probe_r3"
SOURCE_PROFILES = (sources.UPSTREAM_PROFILE, sources.PATCHED_PROFILE)
METHOD = "spotserve_ep2_loaded_expert_layout"
EXTENSION = "qwen_ep2_layout_rpc.LayoutWorkerExtension"
PERSONAL_RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")


def _digest(tensor):
    import torch
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def _allocation(tensor):
    return dict(storage_ptr=tensor.untyped_storage().data_ptr(),
        storage_bytes=tensor.untyped_storage().nbytes(), data_ptr=tensor.data_ptr(),
        offset=tensor.storage_offset(), shape=list(tensor.shape), stride=list(tensor.stride()),
        dtype=str(tensor.dtype), device=str(tensor.device))


def inspect_buffers(module, plan, expected, *, on_observation=None):
    """Device-neutral tensor contract helper; CPU tests do not prove GPU work."""
    import torch
    validate_plan(plan)
    names = {row["name"] for row in plan["tensors"]}
    if set(expected) != names:
        raise ValueError("exact_three_checkpoint_digests_required")
    h, m, expert = plan["hidden_size"], plan["moe_intermediate_size"], plan["expert"]
    mapping = module.expert_map
    if (not isinstance(mapping, torch.Tensor) or mapping.dtype != torch.int32
            or not mapping.is_contiguous() or tuple(mapping.shape) != (60,)
            or type(module.local_num_experts) is not int or module.local_num_experts != 30):
        raise RuntimeError("observed_EP2_expert_map_geometry_invalid")
    before = {key: _allocation(getattr(module, key)) for key in (
        "w13_weight", "w2_weight", "expert_map")}
    global_to_local = mapping.detach().cpu().tolist()
    slot = global_to_local[expert]
    if not 0 <= slot < module.local_num_experts:
        raise RuntimeError("selected_global_expert_not_local")
    for name, shape in (("w13_weight", (30, 2 * m, h)), ("w2_weight", (30, h, m))):
        tensor = getattr(module, name)
        if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.bfloat16
                or tuple(tensor.shape) != shape or not tensor.is_contiguous()
                or tensor.requires_grad):
            raise RuntimeError("loaded_plain_BF16_expert_shape_or_stride_mismatch")
    w13, w2 = module.w13_weight[slot], module.w2_weight[slot]
    prefix = f"model.layers.{plan['layer']}.mlp.experts.{expert}."
    views = {prefix + "gate_proj.weight": w13[:m],
             prefix + "up_proj.weight": w13[m:], prefix + "down_proj.weight": w2}
    actual = {name: _digest(view) for name, view in views.items()}
    if on_observation is not None:
        on_observation(dict(projection_digests=actual, expected_checkpoint_digests=expected))
    if actual != expected:
        raise RuntimeError("loaded_expert_projection_differs_from_checkpoint_or_backend_layout")
    after = {key: _allocation(getattr(module, key)) for key in before}
    if before != after or mapping.detach().cpu().tolist() != global_to_local:
        raise RuntimeError("model_buffer_or_map_changed_during_read_only_probe")
    return dict(global_expert_id=expert, local_slot=slot, expert_map=global_to_local,
        allocations_before=before, allocations_after=after, projection_digests=actual,
        selected_bytes=plan["selected_bytes"], allocations_and_map_unchanged=True,
        projection_bytes_match_checkpoint=True, tensor_device_type=w13.device.type)


_MISSING = object()
BACKEND_GUARD_REVISION = "cuda_non_rocm_nullable_aiter_v1"


def _typed(value=_MISSING):
    present = value is not _MISSING
    kind = type(value).__name__ if present else "missing"
    if present and value is not None and type(value) not in (bool, int, str):
        value = repr(value)[:256]
    return dict(present=present, python_type=kind, value=value if present else None)


def _field(observed, name):
    row = observed.get(name)
    if (not isinstance(row, dict) or row.get("present") is not True
            or type(row.get("value")) not in (bool, int, str, type(None))
            or row.get("python_type") != type(row.get("value")).__name__):
        return _MISSING
    return row["value"]


def _platform_observation(module):
    import torch
    from vllm.platforms import current_platform
    return dict(platform_is_cuda=current_platform.is_cuda(),
        platform_is_rocm=current_platform.is_rocm(), torch_cuda_version=torch.version.cuda,
        torch_hip_version=torch.version.hip, buffer_device_type=module.w13_weight.device.type)


def _backend_expected(rank):
    return dict(method_type_exact=True, quant_config=None, global_num_experts=60,
        enable_eplb=False, num_fused_shared_experts=0, tp_size=1, ep_size=2, dp_size=2,
        tp_rank=0, ep_rank=rank, dp_rank=rank, use_ep=True,
        all2all_backend="allgather_reducescatter", has_bias=False, is_lora_enabled=False,
        is_act_and_mul=True, num_experts=60, num_local_experts=30,
        flashinfer_cutlass_moe_enabled=False, rocm_aiter_fused_experts=None,
        platform_is_cuda=True, platform_is_rocm=False, torch_hip_version=None,
        buffer_device_type="cuda")


def _backend_checks(observed, rank):
    """Pure typed evidence check, also re-evaluated by the driver."""
    expected = _backend_expected(rank)
    checks = {name: type(_field(observed, name)) is type(value)
              and _field(observed, name) == value for name, value in expected.items()}
    cuda_version = _field(observed, "torch_cuda_version")
    checks["torch_cuda_version"] = isinstance(cuda_version, str) and bool(cuda_version)
    flag = _field(observed, "rocm_aiter_moe_enabled")
    known_cuda = all(checks[name] for name in (
        "platform_is_cuda", "platform_is_rocm", "torch_cuda_version", "torch_hip_version",
        "buffer_device_type", "rocm_aiter_fused_experts"))
    # Only this observed non-ROCm sentinel is recognized. Missing, 0, empty
    # strings, unknown values and a null FlashInfer flag are NOT coerced.
    checks["rocm_aiter_disabled"] = flag is False or (flag is None and known_cuda)
    return checks


def _backend(module, rank, *, on_observation=None):
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    method = getattr(module, "quant_method", _MISSING)
    parallel, config = getattr(module, "moe_parallel_config", None), getattr(module, "moe_config", None)
    values = dict(method_type_exact=type(method) is UnquantizedFusedMoEMethod)
    for owner, names in ((module, ("quant_config", "global_num_experts", "enable_eplb",
                                   "num_fused_shared_experts")),
            (parallel, ("tp_size", "ep_size", "dp_size", "tp_rank", "ep_rank", "dp_rank",
                        "use_ep", "all2all_backend")),
            (config, ("has_bias", "is_lora_enabled", "is_act_and_mul", "num_experts", "num_local_experts")),
            (method, ("rocm_aiter_moe_enabled", "rocm_aiter_fused_experts", "flashinfer_cutlass_moe_enabled"))):
        for name in names:
            values[name] = getattr(owner, name, _MISSING)
    platform_error = None
    try:
        values.update(_platform_observation(module))
    except Exception as exc:
        platform_error = repr(exc)
    for name in ("platform_is_cuda", "platform_is_rocm", "torch_cuda_version",
                 "torch_hip_version", "buffer_device_type"):
        values.setdefault(name, _MISSING)
    observed = {name: _typed(value) for name, value in values.items()}
    checks = _backend_checks(observed, rank)
    report = dict(revision=BACKEND_GUARD_REVISION, rank=rank, observed=observed,
        expected=_backend_expected(rank), checks=checks,
        failed_checks=[name for name, passed in checks.items() if not passed],
        platform_probe_error=platform_error)
    if on_observation is not None:
        on_observation(report)
    if report["failed_checks"]:
        raise RuntimeError("unsupported_active_expert_backend_or_parallel_geometry:"
                           + ",".join(report["failed_checks"]))
    return dict(quant_method_type=type(method).__module__ + "." + type(method).__qualname__,
        rocm_aiter_moe_enabled=method.rocm_aiter_moe_enabled,
        flashinfer_cutlass_moe_enabled=method.flashinfer_cutlass_moe_enabled,
        all2all_backend=parallel.all2all_backend, ep_size=parallel.ep_size,
        ep_rank=parallel.ep_rank, tp_size=parallel.tp_size, backend_guard=report,
        rocm_aiter_disabled=True, rocm_aiter_none_recognized=method.rocm_aiter_moe_enabled is None,
        note="observed_flags_and_bytes_not_a_kernel_execution_or_rebinding_proof")


class LayoutWorkerExtension(BaselineWorkerExtension):
    def spotserve_ep2_loaded_expert_layout(self, payload):
        import torch
        from inspect_qwen_runtime_contract import inspect
        from qwen_checkpoint_tensor_plan import make_plan
        from topology_evidence import engine_rank_identity
        if (not isinstance(payload, dict) or payload.get("revision") != REVISION
                or not isinstance(payload.get("epoch"), str) or not payload["epoch"]
                or len(payload["epoch"]) > 128 or not payload["epoch"].isascii()
                or payload.get("loader_source_profile") not in SOURCE_PROFILES):
            raise ValueError("bounded_layout_probe_identity_required")
        p = self.vllm_config.parallel_config
        if (p.data_parallel_size != 2 or p.data_parallel_rank not in (0, 1)
                or p.tensor_parallel_size != 1 or p.pipeline_parallel_size != 1
                or not p.enable_expert_parallel or p.enable_eplb
                or self.vllm_config.model_config.quantization is not None
                or self.device.type != "cuda" or torch.cuda.device_count() != 1):
            raise RuntimeError("layout_probe_requires_unquantized_TP1_PP1_EP2_CUDA")
        rank = p.data_parallel_rank
        from run_qwen_fixed_history_logits import write_json
        output = Path(payload["output_dir"]).resolve()
        personal = PERSONAL_RESULTS.resolve()
        if not output.is_relative_to(personal) or not output.is_dir():
            raise RuntimeError("existing_personal_persistent_layout_output_required")
        record = dict(rank=rank, revision=REVISION, capture_phase="loader_source", error=None)
        try:
            profile = payload["loader_source_profile"]
            source = record["loader_source_report"] = inspect(allowed_profiles=(profile,))
            if not sources.installed_profile_matches(source, profile):
                raise RuntimeError("GPU_worker_loader_source_not_pinned")
            plan, expected = payload["plans"][rank], payload["expected"][rank]
            validate_plan(plan)
            if (plan["expert"] != rank * 30 or plan != make_plan(
                    plan["model_dir"], plan["metadata_report"], plan["layer"], plan["expert"])):
                raise RuntimeError("worker_checkpoint_or_selected_expert_identity_mismatch")
            record["capture_phase"] = "model_owned_buffers_and_backend"
            model = self.get_model()
            record["model_type"] = type(model).__module__ + "." + type(model).__qualname__
            if type(model).__name__ != "Qwen2MoeForCausalLM":
                raise RuntimeError("actual_Qwen2MoeForCausalLM_required")
            module_name = f"model.layers.{plan['layer']}.mlp.experts"
            module = dict(model.named_modules()).get(module_name)
            if module is None or any(getattr(module, name).device != self.device
                                     for name in ("w13_weight", "w2_weight", "expert_map")):
                raise RuntimeError("actual_CUDA_model_owned_expert_buffers_required")
            # Save observations even if backend/geometry validation rejects them.
            record["allocations"] = {name: _allocation(getattr(module, name))
                                     for name in ("w13_weight", "w2_weight", "expert_map")}
            record["expert_map"] = module.expert_map.detach().cpu().tolist()
            method = module.quant_method
            record["backend_observed"] = dict(
                quant_method_type=type(method).__module__ + "." + type(method).__qualname__,
                rocm_aiter_moe_enabled=getattr(method, "rocm_aiter_moe_enabled", None),
                flashinfer_cutlass_moe_enabled=getattr(method, "flashinfer_cutlass_moe_enabled", None),
                all2all_backend=module.moe_parallel_config.all2all_backend)
            backend = _backend(module, rank, on_observation=lambda report: record.update(backend_guard=report))
            before_identity = engine_rank_identity(self, payload["epoch"])
            record["identity"] = before_identity
            record["capture_phase"] = "selected_projection_digests"
            torch.cuda.synchronize(self.device)
            result = inspect_buffers(module, plan, expected,
                on_observation=lambda row: record.update(content_observed=row))
            torch.cuda.synchronize(self.device)
            if engine_rank_identity(self, payload["epoch"]) != before_identity:
                raise RuntimeError("worker_identity_changed_during_layout_capture")
            result = dict(before_identity, **result, backend=backend, module_name=module_name,
                loader_source_report=source, plan_digest=plan["plan_digest"], revision=REVISION,
                evidence_scope="one_selected_loaded_expert_per_EP2_worker_read_only",
                native_inference_verified=False, active_model_rebound=False, formal_ready=False)
            record.update(capture_phase="completed", result=result)
            return result
        except BaseException as exc:
            record["error"] = repr(exc)
            raise
        finally:
            write_json(output / f"loaded-layout-worker-{rank}.json", record)


async def engine_layout(client, payload, timeout_s=120):
    # Ordinary bounded JSON data and a named method, never a serialized callable.
    if len(json.dumps(payload, allow_nan=False).encode()) > 131072:
        raise ValueError("bounded_layout_RPC_payload_required")
    return await _all_workers(client, METHOD, payload, timeout_s)


def evaluate(rows, payload, expected_workers):
    profile = payload.get("loader_source_profile")
    if profile not in SOURCE_PROFILES:
        raise RuntimeError("reviewed_Head_loader_profile_required")
    if len(rows) != 2 or [r.get("rank") for r in rows] != [0, 1]:
        raise RuntimeError("exact_two_loaded_worker_rows_required")
    if len({r.get("ray_node_id") for r in rows}) != 2 or len({r.get("gpu_uuid") for r in rows}) != 2:
        raise RuntimeError("distinct_loaded_worker_nodes_and_GPUs_required")
    for rank, row in enumerate(rows):
        plan = payload["plans"][rank]
        expected_map = [-1] * 60
        expected_map[rank * 30:(rank + 1) * 30] = range(30)
        before, after = row.get("allocations_before"), row.get("allocations_after")
        if (row.get("revision") != REVISION or row.get("topology_epoch") != payload["epoch"]
                or row.get("ray_node_id") != expected_workers[rank]["ray_node_id"]
                or row.get("gpu_uuid") != expected_workers[rank]["gpu_uuid"]
                or not row.get("actor_id") or row.get("actor_id") != expected_workers[rank]["actor_id"]
                or row.get("placement_group_id") != expected_workers[rank]["placement_group_id"]
                or row.get("evidence_stage") != "engine" or row.get("gpu_resource_request") != 1
                or row.get("tensor_device_type") != "cuda"
                or row.get("global_expert_id") != rank * 30 or row.get("local_slot") != 0
                or row.get("plan_digest") != plan["plan_digest"]
                or row.get("module_name") != f"model.layers.{plan['layer']}.mlp.experts"
                or row.get("expert_map") != expected_map
                or row.get("selected_bytes") != plan["selected_bytes"]
                or row.get("projection_digests") != payload["expected"][rank]
                or row.get("projection_bytes_match_checkpoint") is not True
                or row.get("allocations_and_map_unchanged") is not True
                or not isinstance(before, dict) or set(before) != {"w13_weight", "w2_weight", "expert_map"}
                or before != after or row.get("active_model_rebound") is not False
                or row.get("formal_ready") is not False
                or not sources.installed_profile_matches(row.get("loader_source_report"), profile)):
            raise RuntimeError("loaded_worker_layout_evidence_mismatch")
        h, m = plan["hidden_size"], plan["moe_intermediate_size"]
        for name, shape, stride, dtype in (
            ("w13_weight", [30, 2 * m, h], [2 * m * h, h, 1], "torch.bfloat16"),
            ("w2_weight", [30, h, m], [h * m, m, 1], "torch.bfloat16"),
            ("expert_map", [60], [1], "torch.int32"),
        ):
            allocation = before[name]
            if (allocation.get("shape") != shape or allocation.get("stride") != stride
                    or allocation.get("dtype") != dtype or allocation.get("device") != "cuda:0"
                    or type(allocation.get("data_ptr")) is not int or allocation["data_ptr"] <= 0
                    or type(allocation.get("storage_ptr")) is not int or allocation["storage_ptr"] <= 0):
                raise RuntimeError("loaded_worker_allocation_metadata_mismatch")
        backend = row.get("backend", {})
        if not isinstance(backend, dict) or not isinstance(backend.get("backend_guard"), dict):
            raise RuntimeError("loaded_worker_backend_evidence_mismatch")
        guard = backend.get("backend_guard", {})
        observed = guard.get("observed", {})
        checks = _backend_checks(observed, rank) if isinstance(observed, dict) else {}
        if (guard.get("revision") != BACKEND_GUARD_REVISION
                or type(guard.get("rank")) is not int or guard.get("rank") != rank
                or guard.get("platform_probe_error") is not None
                or guard.get("expected") != _backend_expected(rank)
                or not checks or not all(checks.values())
                or guard.get("checks") != checks or guard.get("failed_checks") != []
                or any(value is not True for value in guard.get("checks", {}).values())
                or type(backend.get("rocm_aiter_moe_enabled")) is not type(_field(observed, "rocm_aiter_moe_enabled"))
                or backend.get("rocm_aiter_moe_enabled") != _field(observed, "rocm_aiter_moe_enabled")
                or backend.get("rocm_aiter_disabled") is not True
                or backend.get("rocm_aiter_none_recognized") is not (backend.get("rocm_aiter_moe_enabled") is None)
                or backend.get("flashinfer_cutlass_moe_enabled") is not False
                or backend.get("all2all_backend") != "allgather_reducescatter"
                or backend.get("ep_size") != 2 or backend.get("ep_rank") != rank
                or backend.get("tp_size") != 1):
            raise RuntimeError("loaded_worker_backend_evidence_mismatch")
    return dict(selected_loaded_experts_verified=2,
        selected_loaded_projection_bytes=sum(p["selected_bytes"] for p in payload["plans"]),
        expert_maps_verified=True, selected_projection_hashes_verified=True,
        observed_plain_layout_only=True, runtime_rebinding_verified=False, formal_ready=False)
