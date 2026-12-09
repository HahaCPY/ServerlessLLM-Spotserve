"""Opt-in Qwen KV receiver: existing EP2 or full peer-loaded fresh EP4.

Normal B requests retain the native scheduler path. Imported requests use the
existing NIXL completion/hold logic, not peer-loaded-weight provenance. Every
transaction registers an exact expected export set. No source-release endpoint
exists here; receiver receipts and commit/progress evidence must be collected by
the frontend for ALL ranks before the separate router/release transaction.
EP4 uses a distinct flag/load format and binds KV exports to both source
publications; merely increasing the rank count never enables it.
"""

import copy
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import LEASE_PROTOCOL, descriptor_duration, expired, local_deadline
from sllm.vllm_model_context import allocation_identity, worker_inventory
from sllm.vllm_nixl_handoff import KEY, NixlHandoffMixin, digest, validate_descriptor, worker_identity
from sllm.vllm_context_fence import _transaction, core_frozen
from sllm.vllm_qwen4_source import OPT_IN as SOURCE_OPT_IN

OPT_IN = "spotserve_qwen4_ep2_target"
TARGET_ABI = 1


def _target_size(config):
    """The separate EP4 mode requires peer-load provenance, never just a 4."""
    flags = config.additional_config or {}
    if flags.get("spotserve_qwen_ep4_peer_target") is True:
        from sllm.vllm_qwen_peer_loader import LOAD_FORMAT
        if flags.get(OPT_IN) is True or config.load_config.load_format != LOAD_FORMAT:
            raise ModelContextError("qwen_EP4_requires_exclusive_peer_loader_target_mode")
        return 4
    if flags.get(OPT_IN) is not True:
        raise ModelContextError("qwen4_target_explicit_receiver_mode_required")
    return 2


def _model_bindings(worker, owner_id):
    """CPU pointer metadata only: no CUDA copy/synchronization during B decode."""
    model = worker.get_model()
    rows = [(name, allocation_identity(owner_id, tensor), str(tensor.dtype))
            for name, tensor in model.named_parameters(remove_duplicate=False)]
    for name, module in model.named_modules():
        transient = getattr(module, "_non_persistent_buffers_set", set())
        rows.extend((f"{name}.{key}".lstrip("."), allocation_identity(owner_id, tensor), str(tensor.dtype))
                    for key, tensor in module.named_buffers(recurse=False) if key not in transient)
    return sorted(rows)


def _worker_scope(worker):
    c, p = worker.vllm_config, worker.vllm_config.parallel_config
    size = _target_size(c)
    if ((c.additional_config or {}).get(SOURCE_OPT_IN) is True
            or (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1, 1, size)
            or type(p.data_parallel_rank) is not int or p.data_parallel_rank not in range(size)
            or type(worker.get_model()).__name__ != "Qwen2MoeForCausalLM"):
        raise ModelContextError("qwen4_target_inventory_requires_actual_Qwen_EP2_target_worker")
    fingerprint = (c.additional_config or {}).get("spotserve_checkpoint_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ModelContextError("qwen4_target_model_fingerprint_required")
    return fingerprint


def collect_target_inventory(worker, transaction_id):
    """One native content inventory, cached by its owner; no checkpoint reads."""
    _transaction(transaction_id)
    fingerprint = _worker_scope(worker)
    if _target_size(worker.vllm_config) == 4:
        from sllm.vllm_qwen_ep4_target import collect_peer_inventory
        return collect_peer_inventory(worker, transaction_id)
    if getattr(worker, "_spotserve_qwen4_target_inventory", None) is not None:
        raise ModelContextError("qwen4_target_inventory_already_owned_no_rehash_or_replay")
    inventory = worker_inventory(worker, fingerprint, include_digests=True, pin=True,
                                 snapshot_id="qwen4-target:" + transaction_id)
    worker._spotserve_qwen4_target_inventory = {
        "transaction_id": transaction_id, "inventory": copy.deepcopy(inventory),
        "model_bindings": _model_bindings(worker, inventory["owner"])}
    return copy.deepcopy(inventory)


def target_worker_identity(worker, transaction_id, expected_inventory):
    """Read back native ownership/pointers, reusing the owner's content receipt."""
    fingerprint = _worker_scope(worker)
    cached = getattr(worker, "_spotserve_qwen4_target_inventory", None)
    if (cached is None or cached["transaction_id"] != transaction_id
            or digest(cached["inventory"]) != digest(expected_inventory)):
        raise ModelContextError("qwen4_target_owner_generated_inventory_receipt_required")
    baseline = cached["inventory"]
    owner = getattr(worker, "_spotserve_model_context", None)
    if owner is None or baseline["snapshot_id"] not in owner.pins:
        raise ModelContextError("qwen4_target_model_pin_missing_keep_source")
    # No repeated tensor hashing or expert_map.cpu(): a blocking CUDA copy on
    # one active EP rank could stall the other rank's collective. Weight-changing
    # utilities are blocked while this transaction owns the target registration.
    if (owner.owner_id != baseline["owner"] or owner.device_identity != baseline["device"]
            or _model_bindings(worker, baseline["owner"]) != cached["model_bindings"]):
        raise ModelContextError("qwen4_target_live_model_allocations_changed_keep_source")
    identity = worker_identity(worker)
    if identity["gpu_uuid"] != baseline["device"]:
        raise ModelContextError("qwen4_target_native_GPU_and_weight_owner_mismatch")
    identity["existing_weights"] = {
        "status": "verified_existing_EP2_weights", "transaction_id": transaction_id,
        "owner": baseline["owner"], "snapshot_id": baseline["snapshot_id"],
        "inventory_digest": digest(baseline), "model_fingerprint": fingerprint}
    if _target_size(worker.vllm_config) == 4:
        from sllm.vllm_qwen_ep4_target import peer_weight_summary
        identity["existing_weights"].update(peer_weight_summary(worker, transaction_id))
    return identity


class Qwen4TargetMixin(NixlHandoffMixin):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.qwen4_binding = None

    def _qwen4_native_add(self, request):
        raise NotImplementedError("native_scheduler_add_request_required")

    def has_requests(self):
        held = {key for key, row in self.handoff_targets.items()
                if row["phase"] in ("received_held", "commit_prepared", "failed")}
        if self.requests and set(self.requests) <= held:
            return bool(self.has_finished_requests())
        return super().has_requests()

    def add_request(self, request):
        descriptor = (getattr(request.sampling_params, "extra_args", None) or {}).get(KEY)
        if descriptor is None:
            return super().add_request(request)  # B's ordinary admission is unchanged.
        validate_descriptor(descriptor)
        binding = self.qwen4_binding
        params = request.kv_transfer_params or {}
        key = descriptor["source_engine_id"], descriptor["source_request_id"]
        if (binding is None or binding["phase"] != "registered"
                or descriptor["transaction_id"] != binding["transaction_id"]
                or digest(descriptor) != binding["expected"].get(key)
                or key in binding["admitted"] or request.request_id in self.requests
                or request.request_id in self.handoff_targets
                or descriptor["model_fingerprint"] != self.handoff_model_fingerprint
                or params.get("do_remote_prefill") is not True
                or params.get("remote_engine_id") != descriptor["source_engine_id"]
                or params.get("remote_request_id") != descriptor["source_request_id"]
                or params.get("remote_block_ids") != descriptor["source_block_ids"]
                or params.get("remote_num_tokens") != descriptor["computed_tokens"]
                or len(request.prompt_token_ids) != descriptor["all_tokens_count"]
                or digest(list(request.prompt_token_ids)) != descriptor["all_tokens_digest"]
                or digest(list(request.prompt_token_ids[:descriptor["computed_tokens"]]))
                   != descriptor["computed_prefix_digest"]
                or self.block_size != descriptor["block_size"] or request.sampling_params.temperature != 0):
            raise ModelContextError("qwen4_target_registered_export_prefix_or_request_owner_mismatch")
        row = {"phase": "receiving", "descriptor": copy.deepcopy(descriptor), "request": request,
               "receive_deadline_monotonic_s": local_deadline(time.monotonic(), descriptor_duration(descriptor))}
        self.handoff_targets[request.request_id] = row
        binding["admitted"][key] = request.request_id
        try:
            # The EP1->peer-loaded-EP2 admission guard is intentionally not used
            # for this independent mode. Native completion/hold remains reused.
            return self._qwen4_native_add(request)
        except BaseException:
            row.update(phase="failed", error="qwen4_native_admission_outcome_unknown_no_replay")
            raise

    def _update_waiting_for_remote_kv(self, request):
        row = self.handoff_targets.get(request.request_id)
        if row is not None and row["phase"] == "commit_prepared":
            return False
        return super()._update_waiting_for_remote_kv(request)


def validate_target(core):
    c, p = core.vllm_config, core.vllm_config.parallel_config
    model, kv = c.model_config, c.kv_transfer_config
    connector = core.scheduler.get_kv_connector()
    size = _target_size(c)
    if ((c.additional_config or {}).get(SOURCE_OPT_IN) is True
            or type(p.data_parallel_size) is not int or p.data_parallel_size != size
            or type(p.data_parallel_rank) is not int or p.data_parallel_rank not in range(size)
            or (p.tensor_parallel_size, p.pipeline_parallel_size) != (1, 1)
            or not p.enable_expert_parallel or p.enable_eplb
            or p.data_parallel_external_lb or p.data_parallel_hybrid_lb
            or not core.has_coordinator or not hasattr(core, "dp_group")
            or core.dp_group.size() != size or core.dp_group.rank() != p.data_parallel_rank
            or core.dp_rank != p.data_parallel_rank or core.client_count != 1
            or core.async_scheduling or core.batch_queue is not None or core_frozen(core)
            or c.speculative_config is not None or c.lora_config is not None
            or not model.enforce_eager or model.is_encoder_decoder or model.quantization is not None
            or model.multimodal_config is not None or str(model.dtype) != "torch.bfloat16"
            or list(model.hf_config.architectures or []) != ["Qwen2MoeForCausalLM"]
            or not isinstance(core.scheduler, Qwen4TargetMixin)
            or type(connector).__name__ != "SpotServeNixlConnector"
            or kv is None or kv.kv_buffer_device != "cuda" or kv.kv_role not in ("kv_consumer", "kv_both")):
        raise ModelContextError("qwen4_target_requires_opt_in_live_BF16_Qwen_EP2_native_CUDA_NIXL")
    if not isinstance(core.scheduler.handoff_model_fingerprint, str) or not core.scheduler.handoff_model_fingerprint:
        raise ModelContextError("qwen4_target_model_fingerprint_required")


def _identity(core, transaction_id, inventory):
    size = _target_size(core.vllm_config)
    rows = core.model_executor.collective_rpc(target_worker_identity, timeout=30,
                                             args=(transaction_id, inventory))
    if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
            or rows[0].get("parallel") != {
                "ep_size": size, "ep_rank": core.dp_rank, "tp_size": 1, "pp_size": 1}):
        raise ModelContextError("qwen4_target_one_native_TP_worker_identity_per_rank_required")
    identity = rows[0]
    if any(type(v) is not int for v in identity["parallel"].values()):
        raise ModelContextError("qwen_target_native_parallel_identity_must_be_typed")
    weights = identity.get("existing_weights", {})
    expected_status = "verified_existing_EP2_weights" if size == 2 else "verified_peer_EP4_weights"
    if (weights.get("status") != expected_status
            or weights.get("transaction_id") != transaction_id
            or weights.get("inventory_digest") != digest(inventory)
            or weights.get("model_fingerprint") != core.scheduler.handoff_model_fingerprint
            or weights.get("owner") != inventory["owner"]
            or weights.get("snapshot_id") != inventory["snapshot_id"]
            or identity.get("gpu_uuid") != inventory["device"]
            or any(not isinstance(identity.get(key), str) or not identity[key]
                   for key in ("engine_id", "gpu_uuid", "KV_allocation_digest"))):
        raise ModelContextError("qwen4_target_existing_weight_owner_receipt_mismatch")
    if size == 4:
        values = weights.get("source_manifest_digests")
        if (not isinstance(values, list) or len(values) != 2 or len(set(values)) != 2
                or any(not isinstance(v, str) or len(v) != 64
                       or any(c not in "0123456789abcdef" for c in v)
                       for v in values + [weights.get("peer_receipt_digest")])):
            raise ModelContextError("qwen_EP4_complete_peer_provenance_required")
    return identity


def _binding(core, transaction_id):
    binding = core.scheduler.qwen4_binding
    if binding is None or binding["transaction_id"] != transaction_id:
        raise ModelContextError("qwen4_target_transaction_not_registered")
    return binding


def guard_utility(core, method_name):
    """Preserve normal B admission, but do not race a reload/resize utility."""
    flags = core.vllm_config.additional_config or {}
    if ((flags.get(OPT_IN) is True or flags.get("spotserve_qwen_ep4_peer_target") is True)
            and getattr(core.scheduler, "qwen4_binding", None) is not None
            and method_name != "qwen4_target_control"):
        raise ModelContextError("qwen4_target_weight_or_geometry_mutation_blocked_during_handoff")


def _local_rows(core, binding):
    return {rid: core.scheduler.handoff_targets[rid] for rid in binding["admitted"].values()}


def _held_receipts(core, binding, *, verify_identity=True, check_lease=True):
    if set(binding["admitted"]) != set(binding["expected"]):
        raise ModelContextError("qwen4_target_all_expected_exports_must_be_admitted")
    rows = _local_rows(core, binding)
    if any(row["phase"] not in ("received_held", "commit_prepared") for row in rows.values()):
        raise ModelContextError("qwen4_target_all_expected_KV_must_be_received_and_held")
    identity = (_identity(core, binding["transaction_id"], binding["inventory"])
                if verify_identity else binding["identity"])
    if identity != binding["identity"]:
        raise ModelContextError("qwen4_target_native_owner_changed_keep_source")
    receipts = {}
    for rid, row in rows.items():
        request, descriptor = row["request"], row["descriptor"]
        blocks = core.scheduler.kv_cache_manager.get_block_ids(rid)
        if (core.scheduler.requests.get(rid) is not request
                or [list(group) for group in blocks] != [row["target_block_ids"]]
                or request.num_computed_tokens != descriptor["computed_tokens"] or request.output_token_ids
                or (check_lease and expired(row["receive_deadline_monotonic_s"], time.monotonic()))):
            raise ModelContextError("qwen4_target_held_KV_allocation_or_deadline_changed_keep_source")
        receipt = {"status": "target_owned_received_held", "transaction_id": binding["transaction_id"],
            "descriptor_digest": digest(descriptor), "target_request_id": rid,
            "target_identity": copy.deepcopy(identity), "target_block_ids": list(row["target_block_ids"]),
            "computed_tokens": request.num_computed_tokens, "native_receive_success": True,
            "target_owned": True, "source_dependent_lease": False,
            "received_monotonic_s": row["received_monotonic_s"], "resumed_output_tokens": 0}
        if "receipt" in row and row["receipt"] != receipt:
            raise ModelContextError("qwen4_target_native_receipt_changed_keep_source")
        row["receipt"] = receipt
        receipts[rid] = receipt
    return receipts


def target_control(core, action, transaction_id, payload):
    _transaction(transaction_id)
    validate_target(core)
    scheduler = core.scheduler
    if action == "register":
        if scheduler.qwen4_binding is not None:
            raise ModelContextError("qwen4_target_registration_cannot_be_replayed")
        inventory = copy.deepcopy(payload["worker_inventory"])
        identity = _identity(core, transaction_id, inventory)
        size = _target_size(core.vllm_config)
        if size == 4 and payload.get("source_manifest_digests") != identity.get("existing_weights", {}).get("source_manifest_digests"):
            raise ModelContextError("qwen_EP4_registration_peer_manifests_mismatch")
        expected = {}
        for export in payload["exports"]:
            descriptor, source = export["descriptor"], export["source_identity"]
            validate_descriptor(descriptor)
            if size == 4:
                from sllm.vllm_qwen_ep4_target import validate_export_binding
                validate_export_binding(identity, export, transaction_id, scheduler.handoff_model_fingerprint)
            key = descriptor["source_engine_id"], descriptor["source_request_id"]
            if (key in expected or descriptor["transaction_id"] != transaction_id
                    or descriptor["model_fingerprint"] != scheduler.handoff_model_fingerprint
                    or source.get("engine_id") != descriptor["source_engine_id"]
                    or source.get("gpu_uuid") != descriptor["source_gpu_uuid"]
                    or source.get("parallel", {}).get("ep_size") != 2
                    or source.get("parallel", {}).get("tp_size") != 1
                    or source.get("parallel", {}).get("pp_size") != 1
                    or type(source.get("parallel", {}).get("ep_rank")) is not int
                    or source["parallel"]["ep_rank"] not in (0, 1)
                    or identity["engine_id"] == source.get("engine_id")
                    or identity["gpu_uuid"] == source.get("gpu_uuid")
                    or any(identity.get(key) is None or identity[key] != source.get(key)
                           for key in ("cache_layers", "cache_dtypes", "layout", "block_size", "physical_kernel_block_size"))):
                raise ModelContextError("qwen4_target_export_model_or_native_KV_layout_incompatible")
            expected[key] = digest(descriptor)
        scheduler.qwen4_binding = {"transaction_id": transaction_id, "inventory": inventory,
            "identity": identity, "expected": expected, "admitted": {}, "phase": "registered"}
        return {"status": "target_registered", "transaction_id": transaction_id, "dp_rank": core.dp_rank,
                "expected_requests": len(expected), "identity": copy.deepcopy(identity), "target_abi": TARGET_ABI}
    binding = _binding(core, transaction_id)
    if action == "receipts":
        rows = _local_rows(core, binding)
        ready = (set(binding["admitted"]) == set(binding["expected"])
                 and all(row["phase"] in ("received_held", "commit_prepared") for row in rows.values()))
        status = "failed" if any(row["phase"] == "failed" for row in rows.values()) else (
            "received_held" if ready else "receiving")
        return {"status": status, "transaction_id": transaction_id,
            "dp_rank": core.dp_rank, "states": {rid: row["phase"] for rid, row in rows.items()},
            "receipts": _held_receipts(core, binding) if ready else {}}
    if action == "prepare_commit":
        if binding["phase"] != "registered":
            raise ModelContextError("qwen4_target_prepare_commit_not_new")
        receipts = _held_receipts(core, binding)
        receipt_digests = {rid: digest(receipt) for rid, receipt in receipts.items()}
        if payload.get("receipt_digests") != receipt_digests:
            raise ModelContextError("qwen4_target_prepare_requires_all_native_receipt_digests")
        for row in _local_rows(core, binding).values():
            row["phase"] = "commit_prepared"
        binding.update(phase="commit_prepared", receipt_digests=receipt_digests)
        return {"status": "target_commit_prepared", "transaction_id": transaction_id,
                "dp_rank": core.dp_rank, "receipt_digests": receipt_digests}
    if action == "commit":
        if binding["phase"] != "commit_prepared" or payload.get("receipt_digests") != binding["receipt_digests"]:
            raise ModelContextError("qwen4_target_matching_prepared_commit_required")
        # Check local held allocations again before making ANY imported row runnable.
        receipts = _held_receipts(core, binding, verify_identity=False)
        if {rid: digest(receipt) for rid, receipt in receipts.items()} != binding["receipt_digests"]:
            raise ModelContextError("qwen4_target_prepared_receipts_changed_keep_source")
        for row in _local_rows(core, binding).values():
            row["phase"] = "committed"
        binding["phase"] = "committed"
        return {"status": "target_committed", "transaction_id": transaction_id,
                "dp_rank": core.dp_rank, "receipt_digests": dict(binding["receipt_digests"])}
    if action == "progress":
        if binding["phase"] != "committed":
            raise ModelContextError("qwen4_target_progress_requires_commit")
        return {"status": "target_progress", "transaction_id": transaction_id, "dp_rank": core.dp_rank,
                "receipt_digests": dict(binding["receipt_digests"]),
                "output_tokens": {rid: len(row["request"].output_token_ids)
                                  for rid, row in _local_rows(core, binding).items()},
                "source_release_authorized": False}
    if action == "identity":
        identity = _identity(core, transaction_id, binding["inventory"])
        if identity != binding["identity"]:
            raise ModelContextError("qwen4_target_native_owner_changed_keep_source")
        return {"status": "target_identity_verified", "transaction_id": transaction_id,
                "dp_rank": core.dp_rank, "identity": identity}
    if action == "abort_received":
        if binding["phase"] not in ("registered", "commit_prepared"):
            raise ModelContextError("qwen4_target_cannot_abort_committed_or_uncertain_transaction")
        receipts = _held_receipts(core, binding, check_lease=False)
        if payload.get("receipt_digests") != {rid: digest(receipt) for rid, receipt in receipts.items()}:
            raise ModelContextError("qwen4_target_abort_requires_all_received_KV_receipts")
        from vllm.v1.request import RequestStatus

        binding["phase"] = "abort_unknown"
        scheduler.finish_requests(list(receipts), RequestStatus.FINISHED_ABORTED)
        if any(rid in scheduler.requests for rid in receipts):
            raise ModelContextError("qwen4_target_received_abort_not_acknowledged_keep_source")
        for row in _local_rows(core, binding).values():
            row["phase"] = "aborted_after_receive"
        binding["phase"] = "aborted_after_receive"
        result = {"status": "target_aborted_after_native_receive", "transaction_id": transaction_id,
                "dp_rank": core.dp_rank, "receipt_digests": {rid: digest(r) for rid, r in receipts.items()},
                "target_request_freed": True, "native_receive_success": True,
                "target_committed": False, "source_release_authorized": False}
        if _target_size(core.vllm_config) == 4:
            result["identity"] = copy.deepcopy(binding["identity"])
        return result
    raise ModelContextError("qwen4_target_action_unsupported_no_source_release")
