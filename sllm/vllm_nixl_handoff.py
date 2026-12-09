"""Native NIXL transactions: EP1 sources and EP1 or peer-loaded EP2 targets.

Opt-in scheduler boundary, not a resize or formal-readiness override. Source
requests remain allocated while held. The target acknowledges only after the
native scheduler consumes a successful receive completion, and does not decode
until explicit commit. A failed/unknown receive never falls back to recompute.
"""

import hashlib
import json
import time

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import (
    LEASE_PROTOCOL, MAX_LEASE_S, LeaseError, descriptor_duration, expired,
    lease_duration, local_deadline,
)
from sllm.vllm_context_fence import _request_snapshot, _transaction

KEY = "spotserve_native_handoff"
ABI = 2


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_descriptor(value):
    if not isinstance(value, dict):
        raise ModelContextError("handoff_descriptor_required")
    _transaction(value.get("transaction_id"))
    for key in ("source_engine_id", "source_request_id", "source_gpu_uuid", "snapshot_digest",
                "all_tokens_digest", "computed_prefix_digest", "model_fingerprint"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ModelContextError("handoff_descriptor_identity_missing:" + key)
    count, length, block = (value.get(key) for key in ("computed_tokens", "all_tokens_count", "block_size"))
    try:
        descriptor_duration(value)
    except LeaseError as exc:
        raise ModelContextError("handoff_duration_lease_required") from exc
    if (any(type(v) is not int or v < 1 for v in (count, length, block))
            or count != length - 1):
        raise ModelContextError("handoff_requires_one_pending_token_and_finite_lease")
    blocks = value.get("source_block_ids")
    if (not isinstance(blocks, list) or len(blocks) != (count + block - 1) // block
            or any(type(v) is not int or v < 0 for v in blocks) or len(set(blocks)) != len(blocks)):
        raise ModelContextError("handoff_source_block_coverage_invalid:"
                                + str({"computed_tokens": count, "all_tokens": length,
                                       "logical_block_size": block, "source_blocks": blocks}))
    return value


class NixlHandoffMixin:
    def __init__(self, *args, **kwargs):
        self.handoff_config = kwargs["vllm_config"]
        self.handoff_model_fingerprint = (self.handoff_config.additional_config or {}).get("spotserve_checkpoint_fingerprint")
        self.handoff_source = None
        self.handoff_targets = {}
        self.handoff_deferred = []
        self.handoff_native_identity = None
        super().__init__(*args, **kwargs)

    def has_requests(self):
        # A successfully received, held prefix is deliberately not scheduled.
        # Other normal/receiving requests and connector cleanup keep polling.
        source_ids = ({self.handoff_source["request_id"]} if self.handoff_source else set())
        held_ids = {key for key, row in self.handoff_targets.items()
                    if row["phase"] in ("received_held", "failed")}
        if self.requests and set(self.requests) <= source_ids | held_ids:
            return bool(self.has_finished_requests())
        return super().has_requests()

    def add_request(self, request):
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        descriptor = extra.get(KEY)
        if descriptor is not None:
            validate_descriptor(descriptor)
            if self.handoff_config.parallel_config.data_parallel_size == 2:
                identity = self.handoff_native_identity or {}
                weights = identity.get("resident_weights", {})
                if (weights.get("status") != "verified_peer_model_weights"
                        or weights.get("model_fingerprint") != descriptor["model_fingerprint"]
                        or weights.get("manifest_digest") != descriptor.get("weight_manifest_digest")
                        or weights.get("source_GPU") != descriptor["source_gpu_uuid"]):
                    raise ModelContextError("handoff_EP2_target_requires_verified_peer_weights_before_admission")
            params = request.kv_transfer_params or {}
            if (request.request_id in self.handoff_targets
                    or any(row["descriptor"]["transaction_id"] == descriptor["transaction_id"]
                           for row in self.handoff_targets.values())
                    or descriptor["model_fingerprint"] != self.handoff_model_fingerprint
                    or not params.get("do_remote_prefill")
                    or params.get("remote_engine_id") != descriptor["source_engine_id"]
                    or params.get("remote_request_id") != descriptor["source_request_id"]
                    or params.get("remote_block_ids") != descriptor["source_block_ids"]
                    or params.get("remote_num_tokens") != descriptor["computed_tokens"]
                    or len(request.prompt_token_ids) != descriptor["all_tokens_count"]
                    or digest(list(request.prompt_token_ids)) != descriptor["all_tokens_digest"]
                    or digest(list(request.prompt_token_ids[:descriptor["computed_tokens"]]))
                       != descriptor["computed_prefix_digest"]
                    or self.block_size != descriptor["block_size"]
                    or request.sampling_params.temperature != 0):
                raise ModelContextError("handoff_target_identity_prefix_or_deadline_invalid")
            self.handoff_targets[request.request_id] = {
                "phase": "receiving", "descriptor": dict(descriptor), "request": request,
                "receive_deadline_monotonic_s": local_deadline(time.monotonic(), descriptor_duration(descriptor))}
        return super().add_request(request)

    def _update_waiting_for_remote_kv(self, request):
        row = self.handoff_targets.get(request.request_id)
        if row is None:
            return super()._update_waiting_for_remote_kv(request)
        if row["phase"] == "committed":
            return True  # Native completion was already consumed once.
        if row["phase"] in ("received_held", "failed"):
            return False
        if (request.request_id in self.failed_recving_kv_req_ids
                or expired(row["receive_deadline_monotonic_s"], time.monotonic())):
            row.update(phase="failed", error="handoff_receive_failed_or_deadline_no_recompute")
            return False
        if not super()._update_waiting_for_remote_kv(request):
            return False
        blocks = self.kv_cache_manager.get_block_ids(request.request_id)
        if (request.num_computed_tokens != row["descriptor"]["computed_tokens"]
                or len(request.output_token_ids) != 0 or len(blocks) != 1
                or len(blocks[0]) != len(row["descriptor"]["source_block_ids"])):
            row.update(phase="failed", error="handoff_native_received_prefix_not_exact")
            return False
        row.update(phase="received_held", target_block_ids=list(blocks[0]),
                   received_monotonic_s=time.monotonic())
        return False  # Do not execute even the first resumed token until commit.

    def spotserve_handoff_defer(self, kind, request, kinds):
        if self.handoff_source and kind in (kinds.ADD, kinds.ABORT):
            self.handoff_deferred.append((kind, request))
            return True
        return False

    def spotserve_handoff_guard(self, method):
        if self.handoff_source and method != "nixl_handoff_control":
            raise ModelContextError("handoff_source_mutating_utility_blocked")


def validate_core(core, *, allow_joining_target=False):
    c, p = core.vllm_config, core.vllm_config.parallel_config
    connector = core.scheduler.get_kv_connector()
    single = ((p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
               p.data_parallel_rank) == (1, 1, 1, 0)
              and not core.has_coordinator and not hasattr(core, "dp_group"))
    joining = (allow_joining_target and p.data_parallel_size == 2
               and (p.tensor_parallel_size, p.pipeline_parallel_size) == (1, 1)
               and p.data_parallel_rank in (0, 1)
               and core.has_coordinator and hasattr(core, "dp_group")
               and core.dp_group.size() == 2 and core.dp_group.rank() == p.data_parallel_rank
               and c.load_config.load_format == "spotserve_resident_peer"
               and c.kv_transfer_config.kv_role == "kv_consumer")
    if (not isinstance(core.scheduler, NixlHandoffMixin)
            or not (single or joining) or p.enable_eplb or core.client_count != 1
            or core.async_scheduling or core.batch_queue is not None
            or c.speculative_config is not None or c.lora_config is not None
            or not c.model_config.enforce_eager or c.model_config.is_encoder_decoder
            or c.model_config.multimodal_config is not None
            or type(connector).__name__ != "SpotServeNixlConnector"
            or c.kv_transfer_config.kv_buffer_device != "cuda"
            or not callable(getattr(connector, "export_active_request", None))):
        raise ModelContextError("handoff_requires_single_source_or_verified_native_joining_EP2_CUDA_NIXL")
    return core.scheduler, connector


def worker_identity(worker):
    import torch
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    connector = get_kv_transfer_group()
    state = connector.connector_worker
    if type(connector).__name__ != "SpotServeNixlConnector" or state.use_host_buffer:
        raise ModelContextError("handoff_requires_native_device_NIXL_not_host_buffer")
    caches = state.device_kv_caches
    if not caches or any(not torch.is_tensor(value) or value.device.type != "cuda" for value in caches.values()):
        raise ModelContextError("handoff_target_CUDA_KV_allocation_missing")
    allocation = [(name, value.data_ptr(), list(value.shape), str(value.dtype))
                  for name, value in sorted(caches.items())]
    result = {"engine_id": state.engine_id,
            "gpu_uuid": str(torch.cuda.get_device_properties(worker.device).uuid),
            "KV_allocation_digest": digest(allocation), "cache_layers": len(allocation),
            "cache_dtypes": sorted({str(value.dtype) for value in caches.values()}),
            "layout": state.kv_cache_layout,
            "block_size": state.vllm_config.cache_config.block_size,
            "physical_kernel_block_size": state.block_size,
            "host_buffer": False}
    parallel = worker.vllm_config.parallel_config
    result["parallel"] = {"ep_size": parallel.data_parallel_size, "ep_rank": parallel.data_parallel_rank,
                          "tp_size": parallel.tensor_parallel_size, "pp_size": parallel.pipeline_parallel_size}
    receipt = getattr(worker.model_runner.model, "_spotserve_resident_peer_receipt", None)
    if receipt is not None:
        keys = ("status", "transaction_id", "manifest_digest", "model_fingerprint", "source_owner",
                "source_GPU", "target_owner", "target_GPU", "ep_rank", "ep_size", "logical_shard_count")
        result["resident_weights"] = {key: receipt[key] for key in keys}
    source = getattr(worker, "_spotserve_peer_source", None)
    if source and source.get("manifest"):
        manifest = source["manifest"]
        result["resident_source"] = {
            "transaction_id": manifest["transaction_id"], "manifest_digest": manifest["manifest_digest"],
            "model_fingerprint": manifest["model_fingerprint"], "owner": manifest["inventory"]["owner"]}
    return result


class NixlHandoffWorker:
    def nixl_handoff_identity(self):
        return worker_identity(self)

    def nixl_handoff_prefix_content(self, block_ids):
        """Explicit diagnostic only: hash selected native device KV blocks."""
        import torch
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        from sllm.vllm_model_context import tensor_digest

        state = get_kv_transfer_group().connector_worker
        worker_identity(self)  # Same native device/no-host-buffer restriction.
        ids = state._logical_to_kernel_block_ids(block_ids)
        axis = 0 if state.kv_topo.is_kv_layout_blocks_first else 1
        rows = []
        for name, value in sorted(state.device_kv_caches.items()):
            indices = torch.tensor(ids, dtype=torch.int64, device=value.device)
            selected = value.index_select(axis, indices)
            rows.append({"layer": name, "dtype": str(value.dtype), "shape": list(selected.shape),
                         "nbytes": selected.numel() * selected.element_size(), "digest": tensor_digest(selected)})
        return {"scope": "explicit_KV_content_diagnostic_not_default_recovery_work",
                "layers": rows, "digest": digest(rows), "nbytes": sum(row["nbytes"] for row in rows)}

    def nixl_handoff_pin_source(self, transaction_id, request_id):
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        identity = worker_identity(self)
        ledger = getattr(self, "_spotserve_nixl_source_pin", None)
        if ledger is not None and ledger != (transaction_id, request_id):
            raise ModelContextError("handoff_worker_source_owner_conflict")
        state = get_kv_transfer_group().connector_worker
        # Equivalent to reqs_in_batch metadata publication, but without another
        # token/model step after freeze. The frozen scheduler owns the blocks.
        state._reqs_to_process.add(request_id)
        self._spotserve_nixl_source_pin = (transaction_id, request_id)
        return identity

    def nixl_handoff_unpin_source(self, transaction_id, request_id):
        from vllm.distributed.kv_transfer import get_kv_transfer_group

        if getattr(self, "_spotserve_nixl_source_pin", None) != (transaction_id, request_id):
            raise ModelContextError("handoff_source_unpin_owner_mismatch")
        state = get_kv_transfer_group().connector_worker
        state._reqs_to_process.discard(request_id)
        state._reqs_to_send.pop(request_id, None)
        self._spotserve_nixl_source_pin = None
        return {"status": "source_export_unpinned", "transaction_id": transaction_id}


def _identity(core, method="nixl_handoff_identity", args=()):
    rows = core.model_executor.collective_rpc(method, timeout=30, args=args)
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise ModelContextError("handoff_requires_one_actual_worker_identity")
    return rows[0]


def control(core, action, transaction_id, payload):
    _transaction(transaction_id)
    scheduler, connector = validate_core(core, allow_joining_target=action in (
        "capabilities", "target_receipt", "commit_target", "abort_target", "prefix_content_digest"))
    payload = dict(payload or {})
    if action == "capabilities":
        identity = _identity(core)
        if core.vllm_config.parallel_config.data_parallel_size == 2:
            weights = identity.get("resident_weights", {})
            if (weights.get("status") != "verified_peer_model_weights"
                    or weights.get("ep_rank") != core.vllm_config.parallel_config.data_parallel_rank
                    or weights.get("ep_size") != 2
                    or weights.get("model_fingerprint") != scheduler.handoff_model_fingerprint
                    or weights.get("target_GPU") != identity["gpu_uuid"]):
                raise ModelContextError("handoff_EP2_native_weight_receipt_missing")
        scheduler.handoff_native_identity = identity
        return {"transaction_id": transaction_id, "abi": ABI, "identity": identity,
                "lease_protocol": LEASE_PROTOCOL,
                "formal_ready": False}
    if action == "freeze_export":
        if scheduler.handoff_source or len(scheduler.requests) != 1:
            raise ModelContextError("handoff_source_requires_one_exclusive_live_request")
        request = next(iter(scheduler.requests.values()))
        if (request.sampling_params.temperature != 0 or request.kv_transfer_params
                or not scheduler.handoff_model_fingerprint
                or payload.get("model_fingerprint") != scheduler.handoff_model_fingerprint):
            raise ModelContextError("handoff_source_requires_greedy_locally_computed_prefix")
        snapshot, snapshot_hash = _request_snapshot(core)
        row = snapshot["requests"][0]
        if (len(row["pending_token_ids"]) != 1 or len(row["kv_block_ids"]) != 1
                or not row["output_token_ids"]):
            raise ModelContextError("handoff_source_boundary_not_supported")
        try:
            duration = lease_duration(payload.get("lease_duration_s", MAX_LEASE_S))
        except LeaseError as exc:
            raise ModelContextError("handoff_source_duration_lease_invalid") from exc
        source_deadline = local_deadline(time.monotonic(), duration)
        # After this point, any exception leaves the source held for explicit
        # reconciliation. Neither a missing reply nor a timeout releases KV.
        scheduler.handoff_source = {"transaction_id": transaction_id, "request_id": request.request_id,
                                    "snapshot": snapshot, "snapshot_digest": snapshot_hash, "phase": "held",
                                    "lease_deadline_monotonic_s": source_deadline}
        identity = _identity(core, "nixl_handoff_pin_source", (transaction_id, request.request_id))
        params = connector.export_active_request(request, row["kv_block_ids"][0])
        descriptor = validate_descriptor({
            "transaction_id": transaction_id, "source_engine_id": identity["engine_id"],
            "source_request_id": request.request_id, "source_gpu_uuid": identity["gpu_uuid"],
            "snapshot_digest": snapshot_hash, "all_tokens_digest": digest(row["all_token_ids"]),
            "computed_prefix_digest": digest(row["all_token_ids"][:row["num_computed_tokens"]]),
            "model_fingerprint": payload.get("model_fingerprint"),
            "computed_tokens": row["num_computed_tokens"], "all_tokens_count": len(row["all_token_ids"]),
            "source_block_ids": row["kv_block_ids"][0], "block_size": scheduler.block_size,
            "lease_protocol": LEASE_PROTOCOL, "lease_duration_s": duration})
        if identity.get("resident_source"):
            descriptor["weight_manifest_digest"] = identity["resident_source"]["manifest_digest"]
        scheduler.handoff_source.update(descriptor=descriptor, identity=identity)
        if expired(source_deadline, time.monotonic()):
            raise ModelContextError("handoff_source_lease_expired_during_export_keep_pins")
        return {"status": "source_held_exported", "transaction_id": transaction_id,
                "descriptor": descriptor, "kv_transfer_params": params, "snapshot": snapshot,
                "source_identity": identity, "source_release_authorized": False}
    if action == "prefix_content_digest":
        source = scheduler.handoff_source
        if source and source["transaction_id"] == transaction_id:
            snapshot, snapshot_hash = _request_snapshot(core)
            if snapshot != source["snapshot"] or snapshot_hash != source["snapshot_digest"]:
                raise ModelContextError("handoff_source_changed_before_content_diagnostic")
            blocks = source["descriptor"]["source_block_ids"]
        else:
            rows = [row for row in scheduler.handoff_targets.values()
                    if row["descriptor"]["transaction_id"] == transaction_id and row["phase"] == "received_held"]
            if len(rows) != 1:
                raise ModelContextError("handoff_content_diagnostic_requires_frozen_or_received_held")
            blocks = rows[0]["target_block_ids"]
        return _identity(core, "nixl_handoff_prefix_content", (blocks,))
    if action in ("target_receipt", "commit_target", "abort_target"):
        rows = [(key, row) for key, row in scheduler.handoff_targets.items()
                if row["descriptor"]["transaction_id"] == transaction_id]
        if len(rows) != 1:
            return {"status": "not_admitted", "transaction_id": transaction_id}
        request_id, row = rows[0]
        if row["phase"] != "received_held":
            return {"status": row["phase"], "transaction_id": transaction_id, "error": row.get("error")}
        request = row["request"]
        if (scheduler.requests.get(request_id) is not request
                or list(scheduler.kv_cache_manager.get_block_ids(request_id)[0]) != row["target_block_ids"]
                or request.num_computed_tokens != row["descriptor"]["computed_tokens"]
                or request.output_token_ids):
            raise ModelContextError("handoff_target_changed_after_receive")
        identity = _identity(core)
        if (identity["engine_id"] == row["descriptor"]["source_engine_id"]
                or identity["gpu_uuid"] == row["descriptor"]["source_gpu_uuid"]):
            raise ModelContextError("handoff_target_not_independent")
        receipt = {"status": "target_owned_received_held", "transaction_id": transaction_id,
                   "descriptor_digest": digest(row["descriptor"]), "target_request_id": request_id,
                   "target_identity": identity, "target_block_ids": row["target_block_ids"],
                   "computed_tokens": request.num_computed_tokens, "native_receive_success": True,
                   "target_owned": True, "source_dependent_lease": False,
                   "received_monotonic_s": row["received_monotonic_s"], "resumed_output_tokens": 0}
        if action == "abort_target":
            if payload.get("receipt_digest") != digest(receipt):
                raise ModelContextError("handoff_target_abort_receipt_mismatch")
            from vllm.v1.request import RequestStatus

            scheduler.finish_requests([request_id], RequestStatus.FINISHED_ABORTED)
            if request_id in scheduler.requests:
                raise ModelContextError("handoff_target_abort_not_acknowledged")
            row["phase"] = "aborted_after_receive"
            return {"status": "target_aborted_after_native_receive", "transaction_id": transaction_id,
                    "descriptor_digest": digest(row["descriptor"]), "native_receive_success": True,
                    "target_request_freed": True, "target_committed": False}
        if action == "commit_target":
            if expired(row["receive_deadline_monotonic_s"], time.monotonic()):
                raise ModelContextError("handoff_target_local_lease_expired_keep_held")
            if payload.get("receipt_digest") != digest(receipt):
                raise ModelContextError("handoff_target_commit_receipt_mismatch")
            row["phase"] = "committed"
            return {"status": "target_committed", "transaction_id": transaction_id}
        return receipt
    if action == "authorize_source_release":
        source = scheduler.handoff_source
        if not source or source["transaction_id"] != transaction_id:
            raise ModelContextError("handoff_source_transaction_mismatch")
        current, current_hash = _request_snapshot(core)
        if current_hash != source["snapshot_digest"] or current != source["snapshot"]:
            raise ModelContextError("handoff_source_changed_before_release")
        receipt = payload.get("receipt", {})
        identity = receipt.get("target_identity", {})
        if identity.get("parallel", {}).get("ep_size") == 2:
            _verify_joining_weight_coverage(source, payload.get("target_weight_identities", []), identity)
        if (receipt.get("status") != "target_owned_received_held"
                or receipt.get("transaction_id") != transaction_id
                or receipt.get("descriptor_digest") != digest(source["descriptor"])
                or receipt.get("target_owned") is not True
                or receipt.get("source_dependent_lease") is not False
                or receipt.get("native_receive_success") is not True
                or receipt.get("computed_tokens") != source["descriptor"]["computed_tokens"]
                or receipt.get("resumed_output_tokens") != 0
                or len(receipt.get("target_block_ids", [])) != len(source["descriptor"]["source_block_ids"])
                or any(not isinstance(identity.get(key), str) or not identity[key]
                       for key in ("engine_id", "gpu_uuid", "KV_allocation_digest"))
                or identity.get("cache_dtypes") != source["identity"].get("cache_dtypes")
                or identity.get("layout") != source["identity"].get("layout")
                or identity.get("block_size") != source["identity"].get("block_size")
                or identity.get("cache_layers") != source["identity"].get("cache_layers")
                or not identity.get("KV_allocation_digest")
                or identity.get("engine_id") == source["identity"]["engine_id"]
                or identity.get("gpu_uuid") == source["identity"]["gpu_uuid"]
                or expired(source["lease_deadline_monotonic_s"], time.monotonic())):
            raise ModelContextError("handoff_source_release_requires_matching_early_target_owned_ACK")
        source["phase"] = "release_authorized"
        return {"status": "source_release_authorized", "transaction_id": transaction_id,
                "receipt_digest": digest(receipt), "authorized_monotonic_s": time.monotonic()}
    if action == "resume_source_after_received_abort":
        source = scheduler.handoff_source
        abort = payload.get("abort_receipt", {})
        if (not source or source["transaction_id"] != transaction_id
                or source["phase"] not in ("held", "release_authorized")
                or abort.get("transaction_id") != transaction_id
                or abort.get("descriptor_digest") != digest(source["descriptor"])
                or abort.get("status") != "target_aborted_after_native_receive"
                or abort.get("native_receive_success") is not True
                or abort.get("target_request_freed") is not True or abort.get("target_committed") is not False):
            raise ModelContextError("handoff_source_resume_requires_certain_precommit_target_abort")
        current, current_hash = _request_snapshot(core)
        if current != source["snapshot"] or current_hash != source["snapshot_digest"]:
            raise ModelContextError("handoff_source_changed_before_abort_resume")
        result = core.model_executor.collective_rpc("nixl_handoff_unpin_source", timeout=30,
                     args=(transaction_id, source["request_id"]))
        if result != [{"status": "source_export_unpinned", "transaction_id": transaction_id}]:
            raise ModelContextError("handoff_source_worker_unpin_not_acknowledged")
        native = connector.connector_scheduler
        native._spotserve_exported_requests.discard(source["request_id"])
        native._spotserve_export_params.pop(source["request_id"], None)
        native._reqs_in_batch.discard(source["request_id"])
        deferred, scheduler.handoff_deferred = scheduler.handoff_deferred, []
        scheduler.handoff_source = None
        for kind, request in deferred:
            core._handle_client_request(kind, request)
        return {"status": "source_resumed_after_certain_abort", "transaction_id": transaction_id}
    raise ModelContextError("handoff_unknown_action")


def _verify_joining_weight_coverage(source, identities, ingress):
    pinned = source["identity"].get("resident_source", {})
    if (not pinned or len(identities) != 2
            or {row.get("parallel", {}).get("ep_rank") for row in identities} != {0, 1}
            or len({row.get("gpu_uuid") for row in identities}) != 2
            or ingress not in identities):
        raise ModelContextError("handoff_EP2_all_rank_weight_coverage_required")
    for identity in identities:
        weights = identity.get("resident_weights", {})
        parallel = identity.get("parallel", {})
        if (parallel.get("ep_size") != 2 or parallel.get("tp_size") != 1 or parallel.get("pp_size") != 1
                or identity.get("gpu_uuid") == source["identity"]["gpu_uuid"]
                or weights.get("status") != "verified_peer_model_weights"
                or weights.get("transaction_id") != pinned["transaction_id"]
                or weights.get("manifest_digest") != pinned["manifest_digest"]
                or weights.get("source_owner") != pinned["owner"]
                or weights.get("source_GPU") != source["identity"]["gpu_uuid"]
                or weights.get("target_GPU") != identity.get("gpu_uuid")
                or weights.get("ep_size") != 2 or weights.get("ep_rank") != parallel.get("ep_rank")
                or weights.get("model_fingerprint") != source["descriptor"]["model_fingerprint"]):
            raise ModelContextError("handoff_EP2_weight_transaction_or_owner_mismatch")
