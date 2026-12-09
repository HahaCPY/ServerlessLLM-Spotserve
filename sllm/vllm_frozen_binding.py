"""Temporary weight binding/rollback inside a frozen-source diagnostic.

Candidate worker groups are constructed but NEVER activated. No candidate
forward, EngineCore topology commit, KV handoff or source release occurs.
The original engine can resume only after verified rollback and owned discard.
"""

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _transaction
from sllm.vllm_retained_install import (
    RetainedExpertBinding, VllmEPGroupCandidate, make_vllm_unquantized_metadata,
)

FROZEN_BINDING_PROBE_ABI = 1


def _metadata(model):
    """Capture identities that a digest-only tensor inventory cannot cover."""
    modules = []
    for name, layer in model.named_modules():
        if not hasattr(layer, "moe_parallel_config"):
            continue
        modules.append((name, layer.local_num_experts, id(layer.expert_map),
                        id(layer.moe_parallel_config), id(layer.moe_config),
                        id(layer.quant_method), id(layer.batched_hidden_states),
                        id(layer.batched_router_logits)))
    return (tuple(modules), getattr(model, "num_local_physical_experts", None),
            tuple((name, id(parameter)) for name, parameter in
                  model.named_parameters(remove_duplicate=False)))


def _agree(stage, phase, error=None):
    reports = [None] * 4
    stage.dist.all_gather_object(
        reports, {"rank": stage.rank, "phase": phase, "error": error}, group=stage.group)
    if (any(not isinstance(row, dict) or row.get("phase") != phase for row in reports)
            or {row.get("rank") for row in reports} != set(range(4))
            or any(row.get("error") is not None for row in reports)):
        raise ModelContextError("frozen_binding_all_rank_agreement_failed:" + str(reports))


def probe_frozen_worker_binding(worker, transaction_id, snapshot_id):
    """Bind and roll back once, retaining pins until the ordinary discard RPC."""
    _transaction(transaction_id)
    pin = getattr(worker, "_spotserve_frozen_weight_pin", None)
    stage = getattr(worker, "_spotserve_retained_ep_stage", None)
    if (pin is None or pin["transaction_id"] != transaction_id
            or pin["snapshot_id"] != snapshot_id or pin["phase"] != "pinned"
            or pin["inventory"] is None or stage is None or stage.status != "staged"
            or stage.plan.transaction_id != transaction_id
            or stage.owner is not getattr(worker, "_spotserve_model_context", None)
            or snapshot_id not in stage.owner.pins):
        raise ModelContextError("frozen_binding_requires_owned_verified_stage_and_pin")
    previous = getattr(worker, "_spotserve_frozen_binding_probe", None)
    if previous is not None and (previous["phase"] != "rolled_back"
                                 or previous["transaction_id"] == transaction_id):
        raise ModelContextError("frozen_binding_cannot_replay_or_replace_uncertain_probe")
    if worker.device is None or worker.device.type != "cuda":
        raise ModelContextError("frozen_binding_requires_cuda_worker")
    model, config = worker.get_model(), worker.vllm_config.parallel_config
    metadata = _metadata(model)
    original_config = (config.data_parallel_size, config.data_parallel_rank,
                       config.tensor_parallel_size, config.pipeline_parallel_size)
    record = {"phase": "candidate_creation", "transaction_id": transaction_id}
    worker._spotserve_frozen_binding_probe = record
    try:
        candidate = VllmEPGroupCandidate(stage, config)
        record["candidate"] = candidate
        binding, error = None, None
        try:
            binding = RetainedExpertBinding(
                stage, candidate, model=model,
                metadata_factory=make_vllm_unquantized_metadata)
        except Exception as exc:
            error = repr(exc)
        # A local metadata failure must not strand peers in install_collective.
        _agree(stage, "binding_prepared", error)
        record.update(phase="binding_entered", binding=binding)
        binding.install_collective()
        record["phase"] = "bound_pending_rollback"
        error = None
        try:
            binding.rollback_local()
        except Exception as exc:
            error = repr(exc)
        # Every old rank, including the standby rank, confirms rollback.
        _agree(stage, "bindings_rolled_back", error)
        error = None
        try:
            current = stage.owner.inventory(model, pin["revision"], include_digests=True)
            original = pin["inventory"]
            if (current["owner"] != original["owner"]
                    or current["device"] != original["device"]
                    or current["shards"] != original["shards"]
                    or _metadata(model) != metadata
                    or (config.data_parallel_size, config.data_parallel_rank,
                        config.tensor_parallel_size, config.pipeline_parallel_size) != original_config
                    or candidate.state._DP is not candidate.old_dp
                    or candidate.state._EP is not candidate.old_ep):
                raise ModelContextError("frozen_binding_original_source_not_restored")
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "source_weights_and_metadata_restored", error)
        error = None
        try:
            candidate.dispose()
        except Exception as exc:
            error = repr(exc)
        _agree(stage, "candidate_groups_disposed", error)
        record["phase"] = "rolled_back"
        return {"status": "binding_probe_rolled_back", "transaction_id": transaction_id,
                "snapshot_id": snapshot_id, "owner": stage.owner.owner_id,
                "rank": stage.rank, "weight_bindings_exercised": candidate.member,
                "source_weights_unchanged": True, "source_metadata_restored": True,
                "source_worker_groups_unchanged": True, "all_ranks_rollback_verified": True,
                "owned_pin_retained": True, "active_model_rebound": False,
                "candidate_worker_groups_activated": False, "resize_committed": False,
                "kv_recovery_verified": False, "formal_ready": False}
    except BaseException:
        # Do not free source references or guess whether another rank is bound.
        # The diagnostic owner tears down these engines on an uncertain failure.
        record["phase"] = "reconciliation_required"
        stage.status = "runtime_reconciliation_required"
        raise
