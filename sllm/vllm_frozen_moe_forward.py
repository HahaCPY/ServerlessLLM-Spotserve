"""Tiny loaded-Qwen MoE-block forward with reversible worker-only EP3 groups.

No attention, ModelRunner execution, scheduler mutation, KV handoff, Core group
activation, serving cutover or checkpoint loader is entered. The old EP4 world
and source pins stay alive. Uncertain outcomes require owned engine teardown.
"""

import math

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _transaction
from sllm.vllm_frozen_binding import _agree, _metadata
from sllm.vllm_retained_install import (
    RetainedExpertBinding, VllmEPGroupCandidate, make_vllm_unquantized_metadata,
)

RTOL, ATOL, TOKENS = .02, .002, 12
SCOPE = "tiny_loaded_MoE_blocks_only_not_attention_full_engine_resize_or_KV"


def validate_forward_receipt(row, transaction_id, snapshot_id, rank, owner):
    member = rank < 3
    maximum = row.get("maximum_candidate_absolute_difference") if isinstance(row, dict) else None
    if (not isinstance(row, dict) or row.get("status") != "moe_forward_rolled_back"
            or row.get("transaction_id") != transaction_id or row.get("snapshot_id") != snapshot_id
            or type(row.get("rank")) is not int or row["rank"] != rank or row.get("owner") != owner
            or row.get("scope") != SCOPE or row.get("source_ep_size") != 4
            or row.get("candidate_ep_size") != 3 or row.get("tokens_per_rank") != TOKENS
            or row.get("rtol") != RTOL or row.get("atol") != ATOL
            or "maximum_candidate_absolute_difference" not in row
            or row.get("candidate_moe_blocks_forwarded") is not member
            or row.get("candidate_worker_groups_exercised") is not member
            or type(row.get("compared_tensors")) is not int
            or row["compared_tensors"] != (6 if member else 0)
            or (member and (type(maximum) not in (int, float) or not math.isfinite(maximum) or maximum < 0))
            or (not member and maximum is not None)
            or any(row.get(key) is not True for key in (
                "restored_moe_outputs_exact", "source_weights_unchanged", "source_metadata_restored",
                "source_worker_groups_restored", "all_ranks_rollback_verified", "owned_pin_retained"))
            or any(row.get(key) is not False for key in (
                "candidate_worker_groups_active", "active_model_rebound", "model_runner_executed",
                "full_model_forward_tested", "kv_recovery_verified", "resize_committed", "formal_ready"))):
        raise ModelContextError("frozen_moe_forward_receipt_identity_scope_or_rollback_invalid")


def frozen_moe_forward(core, transaction_id, metadata_digest, payload):
    # Import lazily: the original staging helper dispatches to this function.
    from sllm.vllm_frozen_weight_stage import _frozen

    if not isinstance(payload, dict) or payload:
        raise ModelContextError("frozen_moe_forward_payload_must_be_empty")
    _frozen(core, transaction_id, metadata_digest)
    record = getattr(core, "_spotserve_frozen_weight_stage", None)
    if (record is None or record.get("phase") != "staged"
            or record.get("transaction_id") != transaction_id
            or record.get("metadata_digest") != metadata_digest
            or getattr(core, "_spotserve_weight_stage_txn", None) != transaction_id
            or "binding_probe" in record or "moe_forward_probe" in record):
        raise ModelContextError("frozen_moe_forward_requires_new_owned_verified_stage")
    record["phase"] = "moe_forward_entered"
    try:
        rows = core.model_executor.collective_rpc("probe_frozen_context_moe_forward",
                                                 args=(transaction_id, record["snapshot_id"]))
        _frozen(core, transaction_id, metadata_digest)
        if not isinstance(rows, list) or len(rows) != 1:
            raise ModelContextError("frozen_moe_forward_requires_one_owned_worker_per_core")
        validate_forward_receipt(rows[0], transaction_id, record["snapshot_id"], core.dp_rank, record["owner"])
        record.update(phase="staged", moe_forward_probe=dict(rows[0]))
        return rows
    except BaseException:
        record["phase"] = "reconciliation_required"
        raise


def _blocks(worker, stage):
    from vllm.model_executor.models.qwen2_moe import Qwen2MoeSparseMoeBlock

    hf = worker.vllm_config.model_config.hf_config
    if (hf.hidden_size != 256 or hf.num_hidden_layers != 2
            or hf.num_experts != 12 or hf.num_experts_per_tok != 2):
        raise ModelContextError("frozen_moe_forward_is_tiny_Qwen12_only")
    modules = dict(worker.get_model().named_modules())
    result = []
    for index in range(2):
        name = f"model.layers.{index}.mlp"
        block = modules.get(name)
        if (type(block) is not Qwen2MoeSparseMoeBlock or block.tp_size != 1
                or block.shared_expert is None or block.experts.global_num_experts != 12
                or block.experts.w13_weight.dtype != stage.torch.bfloat16):
            raise ModelContextError("frozen_moe_forward_requires_native_Qwen_blocks_with_shared_experts")
        result.append((name, block))
    expected = {name + ".experts" for name, _ in result} if stage.rank < 3 else set()
    if set(stage.buffers) != expected:
        raise ModelContextError("frozen_moe_forward_staged_block_coverage_invalid")
    return result


def _sync():
    import torch
    torch.cuda.synchronize()


def _native_outputs(worker, blocks):
    import torch
    from vllm.forward_context import set_forward_context

    config, device = worker.vllm_config, worker.device
    rank, size = config.parallel_config.data_parallel_rank, config.parallel_config.data_parallel_size
    if size not in (3, 4) or rank >= size:
        raise ModelContextError("native_moe_forward_group_geometry_invalid")
    values = torch.arange(TOKENS * 256, device=device, dtype=torch.float32).reshape(TOKENS, 256)
    x = (3 * torch.sin(values * .013 + rank)).to(torch.bfloat16)
    logits = torch.full((TOKENS, 12), -8., dtype=torch.float32, device=device)
    token = torch.arange(TOKENS, device=device)
    chosen = (token + rank * 3) % 12
    logits[token, chosen], logits[token, (chosen + 5) % 12] = 4., 3.
    counts = torch.full((size,), TOKENS, dtype=torch.int32)
    outputs = {}
    with torch.inference_mode(), set_forward_context(None, config, num_tokens=TOKENS,
                                                     num_tokens_across_dp=counts):
        for name, block in blocks:
            # Forced routing covers every expert. The complete MoE block case
            # separately exercises its loaded router, shared expert and gate.
            pair = block.experts(hidden_states=x.clone(), router_logits=logits.clone())
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ModelContextError("native_shared_fused_moe_pair_required")
            values = (*pair, block(x.clone()))
            for index, value in enumerate(values):
                if (not isinstance(value, torch.Tensor) or tuple(value.shape) != (TOKENS, 256)
                        or not bool(torch.isfinite(value).all())):
                    raise ModelContextError("native_moe_forward_nonfinite_or_wrong_shape")
                outputs[f"{name}/{index}"] = value.detach().clone()
    _sync()
    return outputs


def _compare(actual, expected, *, exact):
    import torch
    if not actual or set(actual) != set(expected):
        raise ModelContextError("moe_forward_output_coverage_mismatch")
    maximum = 0.
    for name in sorted(actual):
        a, b = actual[name].detach(), expected[name].detach()
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            raise ModelContextError("moe_forward_nonfinite_comparison")
        if exact:
            if not torch.equal(a, b):
                raise ModelContextError("moe_forward_source_output_not_exactly_restored")
        else:
            # Fixed pre-existing r4 BF16 cross-shape tolerance. Never adjust it
            # after a failed GPU result or call this exact full-engine decode.
            torch.testing.assert_close(a.float(), b.float(), rtol=RTOL, atol=ATOL)
        maximum = max(maximum, float((a.float() - b.float()).abs().max()))
    return maximum


def probe_frozen_worker_moe_forward(worker, transaction_id, snapshot_id):
    _transaction(transaction_id)
    pin = getattr(worker, "_spotserve_frozen_weight_pin", None)
    stage = getattr(worker, "_spotserve_retained_ep_stage", None)
    previous = getattr(worker, "_spotserve_frozen_moe_forward", None)
    if (pin is None or pin.get("transaction_id") != transaction_id
            or pin.get("snapshot_id") != snapshot_id or pin.get("phase") != "pinned"
            or pin.get("inventory") is None or stage is None or stage.status != "staged"
            or stage.plan.transaction_id != transaction_id
            or stage.owner is not getattr(worker, "_spotserve_model_context", None)
            or snapshot_id not in stage.owner.pins
            or (previous is not None and (previous["phase"] != "rolled_back"
                                         or previous["transaction_id"] == transaction_id))):
        raise ModelContextError("frozen_moe_forward_requires_fresh_owned_stage_and_pin")
    record = {"phase": "preflight", "transaction_id": transaction_id}
    worker._spotserve_frozen_moe_forward = record
    model, config = worker.get_model(), worker.vllm_config.parallel_config
    before, geometry = _metadata(model), (config.data_parallel_size, config.data_parallel_rank,
                                        config.tensor_parallel_size, config.pipeline_parallel_size)
    try:
        blocks, error = None, None
        try:
            if worker.device is None or worker.device.type != "cuda":
                raise ModelContextError("frozen_moe_forward_requires_cuda_worker")
            blocks = _blocks(worker, stage)
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_preflight", error)
        baseline, error = None, None
        try:
            baseline = _native_outputs(worker, blocks)
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_source_baseline", error)
        candidate = VllmEPGroupCandidate(stage, config)
        record["candidate"] = candidate
        binding, error = None, None
        try:
            binding = RetainedExpertBinding(stage, candidate, model=model,
                                            metadata_factory=make_vllm_unquantized_metadata)
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_binding_prepared", error)
        record.update(phase="binding", binding=binding)
        binding.install_collective()
        error = None
        try:
            candidate.activate_local()
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_worker_groups_active", error)
        maximum, error = None, None
        try:
            if candidate.member:
                maximum = _compare(_native_outputs(worker, blocks), baseline, exact=False)
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_target_forward_verified", error)
        error = None
        try:
            _sync()
            candidate.restore_local()
            binding.rollback_local()
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_source_bindings_restored", error)
        error = None
        try:
            _compare(_native_outputs(worker, blocks), baseline, exact=True)
            current = stage.owner.inventory(model, pin["revision"], include_digests=True)
            original = pin["inventory"]
            if (any(current[k] != original[k] for k in ("owner", "device", "shards"))
                    or _metadata(model) != before
                    or (config.data_parallel_size, config.data_parallel_rank,
                        config.tensor_parallel_size, config.pipeline_parallel_size) != geometry
                    or candidate.state._DP is not candidate.old_dp
                    or candidate.state._EP is not candidate.old_ep):
                raise ModelContextError("moe_forward_original_source_not_restored")
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_source_output_weights_and_metadata_restored", error)
        error = None
        try:
            candidate.dispose()
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "moe_candidate_disposed", error)
        record["phase"] = "rolled_back"
        return {"status": "moe_forward_rolled_back", "transaction_id": transaction_id,
                "snapshot_id": snapshot_id, "owner": stage.owner.owner_id, "rank": stage.rank,
                "scope": SCOPE, "source_ep_size": 4, "candidate_ep_size": 3,
                "tokens_per_rank": TOKENS, "rtol": RTOL, "atol": ATOL,
                "candidate_moe_blocks_forwarded": candidate.member,
                "candidate_worker_groups_exercised": candidate.member,
                "compared_tensors": len(baseline) if candidate.member else 0,
                "maximum_candidate_absolute_difference": maximum,
                **dict.fromkeys(("restored_moe_outputs_exact", "source_weights_unchanged",
                    "source_metadata_restored", "source_worker_groups_restored",
                    "all_ranks_rollback_verified", "owned_pin_retained"), True),
                **dict.fromkeys(("candidate_worker_groups_active", "active_model_rebound",
                    "model_runner_executed", "full_model_forward_tested", "kv_recovery_verified",
                    "resize_committed", "formal_ready"), False)}
    except BaseException:
        record["phase"] = "reconciliation_required"
        stage.status = "runtime_reconciliation_required"
        raise
