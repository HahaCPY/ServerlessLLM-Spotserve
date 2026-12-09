"""Real vLLM fused-layer diagnostic, without Qwen/checkpoint/EngineCore/KV.

Requires the installed vLLM 0.11.2 CUDA runtime. This is deliberately separate
from the immutable ordinary-PyTorch r1 canary. No serving readiness is granted.
"""

from sllm.spot.model_context import ModelContextError
from sllm.vllm_model_context import WorkerModelContext, tensor_digest
from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan
from sllm.vllm_retained_install import (
    RetainedExpertBinding, VllmEPGroupCandidate, make_vllm_unquantized_metadata,
)

EXPERTS = 12
HIDDEN = 128
INTERMEDIATE = 128
TOKENS = 24
ORACLE_ID = "vllm_0.11.2_bf16_two_stage_activation_v2"


def expert_weights(expert, device, dtype):
    import torch

    # No checkpoint and no random generator shared with a model runner.
    w13 = torch.sin(torch.arange(2 * INTERMEDIATE * HIDDEN, device=device).float()
                    .reshape(2 * INTERMEDIATE, HIDDEN) * .017 + expert * .71) * .08
    w2 = torch.cos(torch.arange(HIDDEN * INTERMEDIATE, device=device).float()
                   .reshape(HIDDEN, INTERMEDIATE) * .013 + expert * .43) * .08
    return w13.to(dtype), w2.to(dtype)


def inputs(rank, device, dtype):
    import torch

    x = torch.sin(torch.arange(TOKENS * HIDDEN, device=device).float()
                  .reshape(TOKENS, HIDDEN) * .021 + rank * .31).to(dtype) * .3
    logits = torch.full((TOKENS, EXPERTS), -9., dtype=torch.float32, device=device)
    for token in range(TOKENS):
        first = (token + rank * 3) % EXPERTS
        logits[token, first] = 2.
        logits[token, (first + 5) % EXPERTS] = 1.
    return x, logits


def reference(x, logits):
    """Independent FP32 expert arithmetic using the quantized-to-BF16 weights."""
    import torch
    import torch.nn.functional as F

    scores = logits.float().softmax(-1)
    values, ids = scores.topk(2, dim=-1)
    values = values / values.sum(-1, keepdim=True)
    out = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(EXPERTS):
        w13, w2 = expert_weights(expert, x.device, x.dtype)
        gate, up = F.linear(x.float(), w13.float()).chunk(2, dim=-1)
        expert_out = F.linear(F.silu(gate) * up, w2.float())
        weight = ((ids == expert) * values).sum(-1, keepdim=True)
        out += expert_out * weight
    return out


def reference_bf16_intermediates(x, logits):
    """Independent arithmetic with the pinned CUDA path's BF16 rounding points.

    Pinned vLLM 0.11.2 fused_moe.py stores the first GEMM, fused SiLU/mul,
    and weighted second GEMM in input-dtype buffers. Importantly,
    csrc/activation_kernels.cu::silu_kernel<T> returns T BEFORE compute<T>
    multiplies by the up activation: SiLU and multiplication round separately.
    The r3 diagnostic missed that first activation cast. For this top-2 BF16
    fixture, stored expert contributions are summed into BF16. FP32 matmuls
    model accumulation, not an identical CUDA reduction order. Retain the
    all-FP32 reference for diagnostic comparison, not bitwise acceptance.
    """
    import torch
    import torch.nn.functional as F

    if x.dtype != torch.bfloat16:
        raise ModelContextError("numerics_diagnostic_requires_bfloat16")
    values, ids = logits.float().softmax(-1).topk(2, dim=-1)
    values = values / values.sum(-1, keepdim=True)
    terms = torch.zeros((x.shape[0], 2, HIDDEN), dtype=x.dtype, device=x.device)
    for expert in range(EXPERTS):
        w13, w2 = expert_weights(expert, x.device, x.dtype)
        gate, up = F.linear(x.float(), w13.float()).to(x.dtype).chunk(2, dim=-1)
        activated_gate = F.silu(gate.float()).to(x.dtype)
        hidden = (activated_gate * up).to(x.dtype)
        down = F.linear(hidden.float(), w2.float())
        token, slot = torch.where(ids == expert)
        # The fused second GEMM multiplies routing weights BEFORE its BF16
        # store, rather than rounding the unweighted second GEMM first.
        terms[token, slot] = (down[token] * values[token, slot, None]).to(x.dtype)
    return terms.float().sum(dim=1).to(x.dtype).float()


def comparison_summary(actual, expected):
    """Measure BOTH oracles with the unchanged r2 thresholds; never widen them."""
    import torch

    if actual.shape != expected.shape:
        raise ModelContextError("numerics_diagnostic_shape_mismatch")
    actual, expected = actual.float(), expected.float()
    finite = torch.isfinite(actual) & torch.isfinite(expected)
    difference = (actual - expected).abs()
    threshold = .002 + .02 * expected.abs()
    close = finite & (difference <= threshold)
    # Do not emit non-standard JSON NaN/Infinity, or hide a non-finite failure.
    worst = int(torch.where(finite, difference / threshold,
                            torch.full_like(difference, float("inf"))).flatten().argmax())
    index = [worst // actual.shape[-1], worst % actual.shape[-1]]
    all_finite = bool(finite.all())
    return {"rtol": .02, "atol": .002, "matches": bool(close.all()),
            "all_finite": all_finite, "elements": actual.numel(),
            "mismatched_elements": int((~close).sum()), "worst_index": index,
            "max_abs_difference": float(difference.max()) if all_finite else None,
            "max_threshold_ratio": float((difference / threshold).max()) if all_finite else None}


def _numerics_diagnostic(model, config, rank, output_dir, progress):
    """One initial EP4 forward; no inventory staging, EP3, rollback or retries."""
    import hashlib
    from pathlib import Path
    import torch

    progress("initial_ep4_weight_check")
    layer = model.experts
    checks = []
    before = {name: (parameter.data_ptr(), tensor_digest(parameter))
              for name, parameter in model.named_parameters()}
    for expert in range(EXPERTS):
        slot = int(layer.expert_map[expert])
        if slot >= 0:
            w13, w2 = expert_weights(expert, layer.w13_weight.device, layer.w13_weight.dtype)
            checks.append({"expert": expert, "slot": slot,
                           "w13_exact": torch.equal(layer.w13_weight[slot], w13),
                           "w2_exact": torch.equal(layer.w2_weight[slot], w2)})
    if len(checks) != 3 or not all(row["w13_exact"] and row["w2_exact"] for row in checks):
        raise ModelContextError("numerics_diagnostic_initial_resident_weights_mismatch")
    # Same native construction and forward as r2; only the assertion is
    # replaced by measurement in this explicit diagnostic-only branch.
    progress("initial_ep4_native_forward")
    actual, x, logits = _native_forward(model, config, rank)
    progress("initial_ep4_oracle_measurement")
    fp32, rounded = reference(x, logits), reference_bf16_intermediates(x, logits)
    comparisons = {"original_fp32": comparison_summary(actual, fp32),
                   "bf16_intermediates": comparison_summary(actual, rounded)}
    unchanged = before == {name: (parameter.data_ptr(), tensor_digest(parameter))
                           for name, parameter in model.named_parameters()}
    if not unchanged:
        raise ModelContextError("numerics_diagnostic_forward_modified_resident_weights")
    # A unique output directory is owned by the driver. Save actual tensors,
    # not just a pass/fail label, for later offline diagnosis without more GPUs.
    progress("saving_initial_ep4_tensor_evidence")
    artifact = Path(output_dir) / ("rank-%d-numerics.pt" % rank)
    with artifact.open("xb") as stream:
        torch.save({"x": x.cpu(), "logits": logits.cpu(), "actual": actual.cpu(),
                    "original_fp32": fp32.cpu(), "bf16_intermediates": rounded.cpu()}, stream)
    return {"rank": rank, "status": "measured_ep4_numerics_only",
            "scope": "initial_ep4_numerics_not_resize_or_canary_pass",
            "native_ep_size": 4, "dtype": "torch.bfloat16", "comparisons": comparisons,
            "weight_checks": checks, "resident_weights_unchanged": unchanged,
            "expert_map": layer.expert_map.cpu().tolist(),
            "artifact": str(artifact), "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
            "torch_float32_matmul_precision": torch.get_float32_matmul_precision(),
            "vllm_kernels_tested": True, "resize_tested": False, "engine_core_tested": False,
            "kv_recovery_verified": False, "formal_ready": False}


def _config(rank):
    from vllm.config import VllmConfig

    # Same model-free setup used by upstream v0.11.2 MoE kernel tests. Mutate
    # only this actor's config; do not invoke an engine or a checkpoint loader.
    config = VllmConfig()
    p = config.parallel_config
    p.data_parallel_size, p.data_parallel_size_local, p.data_parallel_rank = 4, 1, rank
    p.tensor_parallel_size = p.pipeline_parallel_size = 1
    p.enable_expert_parallel = True
    p.enable_eplb = False
    p.all2all_backend = "allgather_reducescatter"
    p.distributed_executor_backend = "external_launcher"
    config.compilation_config.static_forward_context = {}
    return config


def _model(config, rank, device, dtype):
    import torch
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    model = torch.nn.Module()
    model.experts = FusedMoE(
        num_experts=EXPERTS, top_k=2, hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE, params_dtype=dtype, renormalize=True,
        reduce_results=False, enable_eplb=False, prefix="retained-canary.experts",
    ).to(device)
    layer = model.experts
    if (type(layer.quant_method) is not UnquantizedFusedMoEMethod
            or layer.ep_size != 4 or layer.local_num_experts != 3
            or layer.quant_method.flashinfer_cutlass_moe_enabled
            or layer.quant_method.rocm_aiter_moe_enabled):
        raise ModelContextError("kernel_canary_requires_plain_cuda_unquantized_ep4")
    with torch.no_grad():
        for expert in range(EXPERTS):
            slot = int(layer.expert_map[expert])
            if slot >= 0:
                w13, w2 = expert_weights(expert, device, dtype)
                layer.w13_weight[slot].copy_(w13)
                layer.w2_weight[slot].copy_(w2)
    layer.quant_method.process_weights_after_loading(layer)
    # Retention checks also cover non-routed storage. These tiny linears are
    # not a transformer attention implementation and do not contain KV.
    model.attention = torch.nn.Linear(HIDDEN, HIDDEN, bias=False, device=device, dtype=dtype)
    model.shared_expert = torch.nn.Linear(HIDDEN, HIDDEN, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        model.attention.weight.fill_(.01)
        model.shared_expert.weight.fill_(.02)
    return model


def _native_forward(model, config, rank):
    import torch
    from vllm.forward_context import set_forward_context

    x, logits = inputs(rank, model.experts.w13_weight.device, model.experts.w13_weight.dtype)
    counts = torch.full((config.parallel_config.data_parallel_size,), TOKENS, dtype=torch.int32)
    with torch.inference_mode(), set_forward_context(
            None, config, num_tokens=TOKENS, num_tokens_across_dp=counts):
        result = model.experts(x.clone(), logits.clone())
    if not isinstance(result, torch.Tensor):
        raise ModelContextError("kernel_canary_unexpected_fused_layer_result")
    return result.detach().clone(), x, logits


def _forward(model, config, rank):
    import torch

    result, x, logits = _native_forward(model, config, rank)
    # r4 corrects the independently verified oracle, NOT the kernel or the
    # tolerance. The old all-FP32 predicate rejects the unchanged initial EP4
    # outputs before any transport; archived r2/r3 reports remain unchanged.
    torch.testing.assert_close(result.float(), reference_bf16_intermediates(x, logits),
                               rtol=.02, atol=.002)
    return result


def run_vllm_kernel_rank(rank, device, physical_device_identity, *, numerics_output_dir=None,
                         progress=None):
    import torch
    import torch.distributed as dist
    from importlib.metadata import version
    from vllm.config import set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    if (version("vllm") != "0.11.2" or dist.get_world_size() != 4
            or dist.get_rank() != rank or dist.get_backend() != "nccl"
            or str(device) != "cuda:0"):
        raise ModelContextError("kernel_canary_requires_vllm_0112_four_cuda_nccl_ranks")
    mark = progress if progress is not None else lambda phase: None
    mark("initial_ep4_group_setup")
    config, stage_report = _config(rank), None
    with set_current_vllm_config(config):
        ps.set_custom_all_reduce(False)
        # The driver already initialized a four-rank default group. The
        # external_launcher setting prevents vLLM from applying DP offsets
        # a second time; the local visible device remains zero in every pod.
        ps.init_distributed_environment(world_size=4, rank=rank, local_rank=0, backend="nccl")
        ps.initialize_model_parallel(1, 1, backend="nccl")
        try:
            mark("initial_ep4_model_construction")
            model = _model(config, rank, device, torch.bfloat16)
            if numerics_output_dir is not None:
                return _numerics_diagnostic(model, config, rank, numerics_output_dir, mark)
            mark("initial_ep4_reference_check")
            baseline = _forward(model, config, rank)
            mark("resident_inventory")
            owner = WorkerModelContext(physical_device_identity)
            report = owner.inventory(model, "synthetic-vllm-fused-layer-not-qwen",
                                     include_digests=True, pin=True, snapshot_id="vllm-kernel")
            report.update(data_parallel_rank=rank, data_parallel_size=4)
            rows = [None] * 4
            dist.all_gather_object(rows, report)
            mark("prepare_ep4_to_ep3_weight_plan")
            plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
                {"workers": rows, "worker_count": 4}, "vllm-kernel-install")
            old = {name: (id(p), p.data_ptr(), tensor_digest(p)) for name, p in model.named_parameters()}
            old_dp, old_ep = ps.get_dp_group(), ps.get_ep_group()
            for inject_failure in (False, True):
                round_name = "injected_failure" if inject_failure else "normal_install"
                mark(round_name + ":weight_staging")
                free_bytes, _ = torch.cuda.mem_get_info(device)
                budget = min(32 * 1024**2, max(0, free_bytes - 64 * 1024**2))
                stage = RetainedEPWeightStager(
                    model=model, owner=owner, snapshot_id=snapshot, plan=plan, rank_owners=owners,
                    group=old_ep.device_group, stage_budget_bytes=budget)
                stage_report = stage.stage()
                candidate = VllmEPGroupCandidate(stage, config.parallel_config)
                binding = RetainedExpertBinding(
                    stage, candidate, model=model, metadata_factory=make_vllm_unquantized_metadata)
                if inject_failure and rank == 1:
                    def fail():
                        raise ModelContextError("vllm_kernel_injected_install_failure")
                    binding.verify_local_weights = fail
                if inject_failure:
                    mark(round_name + ":collective_install_and_rollback")
                    try:
                        binding.install_collective()
                    except ModelContextError as exc:
                        if "all_ranks_reverted_failed_installation" not in str(exc):
                            raise
                    else:
                        raise ModelContextError("vllm_kernel_injection_was_not_detected")
                else:
                    mark(round_name + ":collective_install")
                    binding.install_collective()
                    mark(round_name + ":activate_candidate_groups")
                    candidate.activate_local()
                    try:
                        if candidate.member:
                            if ps.get_dp_group().world_size != 3 or ps.get_ep_group().world_size != 3:
                                raise ModelContextError("vllm_kernel_candidate_groups_not_active")
                            mark(round_name + ":ep3_reference_and_baseline_check")
                            actual = _forward(model, config, rank)
                            torch.testing.assert_close(actual, baseline, rtol=.02, atol=.002)
                    finally:
                        candidate.restore_local()
                    mark(round_name + ":restore_old_storage")
                    binding.rollback_local()
                mark(round_name + ":old_groups_and_storage_check")
                dist.barrier()
                if ps.get_dp_group() is not old_dp or ps.get_ep_group() is not old_ep:
                    raise ModelContextError("vllm_kernel_old_group_not_restored")
                if {name: (id(p), p.data_ptr(), tensor_digest(p))
                        for name, p in model.named_parameters()} != old:
                    raise ModelContextError("vllm_kernel_source_allocations_not_restored")
                candidate.dispose()
                stage.abort()
                mark(round_name + ":restored_ep4_exact_output_check")
                torch.testing.assert_close(_forward(model, config, rank), baseline, rtol=0, atol=0)
            owner.unpin(snapshot)
            return {"rank": rank, "status": "passed_vllm_fused_layer_nccl_only",
                    "vllm": version("vllm"), "dtype": "torch.bfloat16", "oracle_id": ORACLE_ID,
                    "native_ep4_reference_matches": True, "target_member": rank < 3,
                    "native_ep3_reference_matches": True if rank < 3 else None,
                    "old_storage_and_output_restored": True, "injected_failure_reverted": True,
                    "peer_sent_bytes": stage_report["sent_bytes"],
                    "peer_received_bytes": stage_report["received_bytes"],
                    "scope": "synthetic_vllm_fused_layer_not_engine_qwen_kv_or_formal",
                    "vllm_kernels_tested": True, "engine_core_tested": False,
                    "kv_recovery_verified": False, "formal_ready": False}
        finally:
            # Everything belongs to these fresh diagnostic actors. Ambiguous
            # failures are not serving rollback; driver cleanup terminates them.
            ps.destroy_model_parallel()
            ps.destroy_distributed_environment()
