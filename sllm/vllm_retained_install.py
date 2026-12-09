"""Reversible expert-buffer installation, below the serving/KV commit boundary.

The three-rank candidate communicator coexists with the old four-rank group.
This module does not alter vLLM's process-global groups, scheduler, frontend
engine identities or KV ownership. Those must be installed by a runtime adapter
before any serving traffic resumes. No checkpoint loader is used here.
"""

from dataclasses import replace
from datetime import timedelta

from sllm.spot.model_context import ModelContextError, residents_from_runtime_inventory


class TorchEPGroupCandidate:
    """Independent subgroup for the first retained tail-rank removal diagnostic."""

    def __init__(self, stager, *, timeout_s=30):
        dist = stager.dist
        if stager.status != "staged":
            raise ModelContextError("verified_weight_stage_required_before_new_group")
        if not 0 < timeout_s <= 3600:
            raise ValueError("finite_bounded_candidate_group_timeout_required")
        if dist.get_world_size() != 4:
            raise ModelContextError("candidate_group_requires_exclusive_four_rank_world")
        self.stager, self.dist = stager, dist
        self.ranks = [dist.get_global_rank(stager.group, rank) for rank in range(3)]
        self.group = None
        self.status = "creating"
        try:
            # All four old ranks enter in the same order, including the departing
            # rank. No old group is destroyed to construct this candidate.
            self.group = dist.new_group(
                self.ranks, backend=dist.get_backend(stager.group),
                timeout=timedelta(seconds=timeout_s), use_local_synchronization=False)
        except BaseException:
            self.status = "creation_in_doubt"
            stager.status = "runtime_reconciliation_required"
            raise
        self.member = stager.rank < 3
        self.status = "prepared"

    def dispose(self):
        if self.status != "prepared":
            raise ModelContextError("candidate_group_state_requires_reconciliation")
        if self.stager.status not in {"staged", "aborted"}:
            raise ModelContextError("cannot_dispose_communicator_of_bound_model")
        if self.member:
            self.dist.destroy_process_group(self.group)
        self.group = None
        self.status = "disposed"


class VllmEPGroupCandidate:
    """Candidate DP/EP coordinators, with reversible worker-only activation.

    EngineCore's separate DP-control group and frontend identities remain old;
    callers MUST NOT resume serving with this worker-only diagnostic scope.
    All old ranks, including the tail standby rank, create groups together.
    """

    def __init__(self, stager, parallel_config, *, parallel_state=None):
        if parallel_state is None:
            from vllm.distributed import parallel_state
        self.state, self.stager, self.config = parallel_state, stager, parallel_config
        self.old_dp, self.old_ep = parallel_state._DP, parallel_state._EP
        if (stager.status != "staged" or stager.dist.get_world_size() != 4
                or self.old_ep.device_group is not stager.group
                or self.old_dp.world_size != 4 or self.old_ep.world_size != 4
                or parallel_config.data_parallel_size != 4
                or parallel_config.data_parallel_rank != stager.rank
                or parallel_config.tensor_parallel_size != 1
                or parallel_config.pipeline_parallel_size != 1
                or parallel_config.enable_eplb
                or parallel_config.all2all_backend != "allgather_reducescatter"):
            raise ModelContextError("worker_group_candidate_requires_verified_quiescent_ag_rs_ep4")
        ranks = [stager.dist.get_global_rank(stager.group, rank) for rank in range(4)]
        self.ranks = ranks[:3]
        self.member = stager.rank < 3
        self.dp = self.ep = None
        self.status = "creating"
        layout = [self.ranks, [ranks[3]]]
        local_rank = parallel_state.get_world_group().local_rank
        backend = stager.dist.get_backend(stager.group)
        try:
            self.dp = parallel_state.init_model_parallel_group(
                layout, local_rank, backend, group_name="dp")
            # All2AllManagerBase caches get_dp_group() DURING EP construction.
            # Keeping old DP here would permanently cache world_size=4.
            parallel_state._DP = self.dp
            self.ep = parallel_state.init_model_parallel_group(
                layout, local_rank, backend, group_name="ep")
        except BaseException:
            self.status = "creation_in_doubt"
            stager.status = "runtime_reconciliation_required"
            raise
        finally:
            parallel_state._DP = self.old_dp
        self.group = self.ep.device_group
        self.status = "prepared"

    def activate_local(self):
        if (self.status != "prepared" or self.state._DP is not self.old_dp
                or self.state._EP is not self.old_ep):
            raise ModelContextError("candidate_activation_requires_unchanged_old_group_ownership")
        if self.member:
            self.state._DP, self.state._EP = self.dp, self.ep
            self.config.data_parallel_size = 3
        self.status = "worker_groups_active"

    def restore_local(self):
        if self.status != "worker_groups_active":
            raise ModelContextError("candidate_restore_requires_active_worker_groups")
        if self.member:
            if self.state._DP is not self.dp or self.state._EP is not self.ep:
                raise ModelContextError("cannot_overwrite_another_runtime_group_owner")
            self.state._DP, self.state._EP = self.old_dp, self.old_ep
            self.config.data_parallel_size = 4
        self.status = "prepared"

    def dispose(self):
        if (self.status != "prepared" or self.stager.status not in {"staged", "aborted"}
                or self.state._DP is not self.old_dp or self.state._EP is not self.old_ep):
            raise ModelContextError("candidate_disposal_requires_old_worker_groups_and_weights")
        self.ep.destroy()
        self.dp.destroy()
        self.group = None
        self.status = "disposed"


def make_vllm_unquantized_metadata(module, rank, size, count):
    """Pinned vLLM 0.11.2 scope: ordinary unquantized AG/RS, no modular caches.

    Weights are already postprocessed. Do not call create_weights or
    process_weights_after_loading again on the retained data.
    """
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    if (type(module.quant_method) is not UnquantizedFusedMoEMethod
            or module.moe_parallel_config.all2all_backend != "allgather_reducescatter"
            or not module.moe_parallel_config.use_ep
            or module.moe_parallel_config.tp_size != 1
            or module.moe_config.has_bias or module.moe_config.is_lora_enabled
            or getattr(module, "num_fused_shared_experts", 0)):
        raise ModelContextError("kernel_metadata_requires_plain_unquantized_ag_rs_tp1")
    parallel = replace(module.moe_parallel_config,
                       dp_size=size, ep_size=size, dp_rank=rank, ep_rank=rank)
    config = replace(module.moe_config, num_local_experts=count,
                     moe_parallel_config=parallel)
    method = UnquantizedFusedMoEMethod(config)
    return {"moe_parallel_config": parallel, "moe_config": config,
            "quant_method": method, "batched_hidden_states": None,
            "batched_router_logits": None}


class RetainedExpertBinding:
    """Bind verified tensors locally, retaining exact rollback references.

    A successful return means weight bindings verified, NOT inference-ready
    vLLM resize. Commit/release is intentionally absent until the runtime/KV
    transaction owns it. All ranks must remain quiescent throughout.
    """

    def __init__(self, stager, candidate, *, model, metadata_factory):
        if (stager.status != "staged" or candidate.status != "prepared"
                or candidate.stager is not stager or not callable(metadata_factory)):
            raise ModelContextError("verified_stage_and_matching_candidate_required")
        self.stager, self.candidate, self.model = stager, candidate, model
        self.factory = metadata_factory
        self.status = "prepared"
        self.saved = []
        self.model_metadata = {}
        self.modules = dict(model.named_modules())
        self.replacements = []
        for name, buffers in sorted(stager.buffers.items()):
            module = self.modules[name]
            count = buffers["w13_weight"].shape[0]
            metadata = self.factory(module, stager.rank, 3, count)
            self._check_metadata(module, metadata, count)
            self.replacements.append((name, module, buffers, metadata))
        if hasattr(model, "num_local_physical_experts") and self.replacements:
            counts = {buffers["w13_weight"].shape[0] for _, _, buffers, _ in self.replacements}
            if len(counts) != 1:
                raise ModelContextError("root_model_requires_uniform_local_expert_capacity")
            self.model_metadata["num_local_physical_experts"] = model.num_local_physical_experts

    def _check_metadata(self, module, metadata, count):
        required = {"moe_parallel_config", "moe_config", "quant_method",
                    "batched_hidden_states", "batched_router_logits"}
        if set(metadata) != required or any(not hasattr(module, key) for key in required):
            raise ModelContextError("complete_explicit_kernel_metadata_required")
        parallel, config = metadata["moe_parallel_config"], metadata["moe_config"]
        if (parallel is module.moe_parallel_config or config is module.moe_config
                or metadata["quant_method"] is module.quant_method
                or parallel.dp_size != 3 or parallel.ep_size != 3
                or parallel.dp_rank != self.stager.rank or parallel.ep_rank != self.stager.rank
                or parallel.tp_size != 1 or not parallel.use_ep
                or config.num_experts != module.global_num_experts
                or config.num_local_experts != count or config.moe_parallel_config is not parallel
                or metadata["quant_method"].moe is not config):
            raise ModelContextError("new_kernel_metadata_differs_from_target_geometry")

    def install_local(self):
        if self.status != "prepared" or self.stager.status != "staged":
            raise ModelContextError("weight_binding_cannot_be_replayed")
        torch = self.stager.torch
        self.status = "installing"
        try:
            for name, module, buffers, metadata in self.replacements:
                old = {key: getattr(module, key) for key in metadata}
                old.update(w13_data=module.w13_weight.detach(),
                           w2_data=module.w2_weight.detach(),
                           expert_map=module.expert_map, local_num_experts=module.local_num_experts)
                self.saved.append((module, old))
                with torch.no_grad():
                    # Preserve Parameter objects and their loader attributes;
                    # only data storage changes. Pinned old views stay alive.
                    module.w13_weight.data = buffers["w13_weight"]
                    module.w2_weight.data = buffers["w2_weight"]
                module.register_buffer("expert_map", buffers["expert_map"])
                module.local_num_experts = buffers["w13_weight"].shape[0]
                for key, value in metadata.items():
                    setattr(module, key, value)
            if self.model_metadata:
                self.model.num_local_physical_experts = self.replacements[0][2]["w13_weight"].shape[0]
            self.verify_local_weights()
        except BaseException:
            self.rollback_local()
            raise
        self.status = "bound_pending_commit"
        self.stager.status = "bound_pending_commit"

    def verify_local_weights(self):
        if not self.candidate.member:
            if self.replacements:
                raise ModelContextError("departing_rank_cannot_install_target_experts")
            return
        inventory = self.stager.owner.inventory(
            self.model, self.stager.plan.moves[0].target.shard.revision,
            include_digests=True, pin=False)
        rows = residents_from_runtime_inventory({"worker_count": 1, "workers": [inventory]}, 1)
        actual = {row.shard: row for row in rows}
        expected = {r.target.shard: r for r in self.stager.receipts}
        if set(actual) != set(expected):
            raise ModelContextError("installed_model_tensor_coverage_mismatch")
        for shard, receipt in expected.items():
            row = actual[shard]
            if row.digest != receipt.digest or row.allocation != receipt.target_allocation:
                raise ModelContextError("installed_model_tensor_receipt_mismatch")

    def rollback_local(self):
        if self.status in {"installation_in_doubt", "rollback_in_doubt"}:
            raise ModelContextError("ambiguous_installation_requires_explicit_reconciliation")
        if self.status == "rolled_back":
            return
        for module, old in reversed(self.saved):
            module.w13_weight.data = old["w13_data"]
            module.w2_weight.data = old["w2_data"]
            module.register_buffer("expert_map", old["expert_map"])
            module.local_num_experts = old["local_num_experts"]
            for key, value in old.items():
                if key not in {"w13_data", "w2_data", "expert_map", "local_num_experts"}:
                    setattr(module, key, value)
        for key, value in self.model_metadata.items():
            setattr(self.model, key, value)
        self.saved.clear()
        self.stager.status = "staged"
        self.status = "rolled_back"

    def install_collective(self):
        """All old ranks agree on installation; local failures roll all back."""
        error = None
        try:
            self.install_local()
        except Exception as exc:
            error = str(exc)
        reports = [None] * 4
        try:
            self.stager.dist.all_gather_object(
                reports, {"rank": self.stager.rank, "error": error}, group=self.stager.group)
        except BaseException:
            self.status = "installation_in_doubt"
            self.stager.status = "runtime_reconciliation_required"
            raise
        if any(row["error"] for row in reports):
            rollback_error = None
            try:
                self.rollback_local()
            except Exception as exc:
                rollback_error = str(exc)
            rollback_reports = [None] * 4
            try:
                # Even the worker whose rollback failed must participate; a
                # thrown local rollback must not strand peers in a barrier.
                self.stager.dist.all_gather_object(
                    rollback_reports, {"rank": self.stager.rank, "error": rollback_error},
                    group=self.stager.group)
            except BaseException:
                self.status = "rollback_in_doubt"
                self.stager.status = "runtime_reconciliation_required"
                raise
            if any(row["error"] for row in rollback_reports):
                self.status = "rollback_in_doubt"
                self.stager.status = "runtime_reconciliation_required"
                raise ModelContextError("weight_binding_rollback_failed_keep_sources:" + str(rollback_reports))
            raise ModelContextError("all_ranks_reverted_failed_installation:" + str(reports))
        return {"status": "weights_bound_pending_runtime_commit", "rank": self.stager.rank,
                "active_expert_ranks": 3, "departing_rank_standby": not self.candidate.member,
                "vllm_global_groups_switched": False, "kv_handoff_verified": False,
                "inference_ready_resize": False, "rollback_references_retained": True}
