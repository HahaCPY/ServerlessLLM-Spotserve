"""Opt-in pinned-vLLM loader for joining EP2 GPUs, using resident GPU weights.

Source allocations remain alive and unchanged. A new target engine is created,
but its model parameters come only from GPU READs, not checkpoint reloads. This
does not yet implement router commit, source departure, KV handoff or rollback.
"""

import base64
import hashlib
import json
from pathlib import Path
import time
import uuid

from vllm.model_executor.model_loader import register_model_loader
from vllm.model_executor.model_loader.base_loader import BaseModelLoader

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_peer_plan import EXPERT, joining_peer_plan, verify_peer_agent_identity
from sllm.vllm_model_context import WorkerModelContext, allocation_identity, tensor_digest, worker_inventory
from sllm.vllm_nixl_handoff import NixlHandoffWorker, digest


def _plain_granite(model, config, expected_ep):
    import torch
    from vllm.model_executor.layers.fused_moe import FusedMoE
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    p = config.parallel_config
    layers = [module for module in model.modules() if isinstance(module, FusedMoE)]
    if (type(model).__name__ != "GraniteMoeForCausalLM"
            or (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1, 1, expected_ep)
            or p.enable_eplb or config.quant_config is not None or config.lora_config is not None
            or config.speculative_config is not None or not config.model_config.enforce_eager
            or len(layers) != 32 or next(model.parameters()).device.type != "cuda"
            or any(type(module.quant_method) is not UnquantizedFusedMoEMethod
                   or module.global_num_experts != 40 or module.local_num_experts != 40 // expected_ep
                   or module.quant_method.flashinfer_cutlass_moe_enabled
                   or module.quant_method.rocm_aiter_moe_enabled
                   or module.w13_weight.dtype != torch.bfloat16
                   or module.w2_weight.dtype != torch.bfloat16 for module in layers)):
        raise ModelContextError("resident_peer_requires_plain_CUDA_BF16_Granite_TP1_PP1_EP1_or_EP2")


def _tensor(model, name):
    match = EXPERT.fullmatch(name)
    if match:
        module = model.get_submodule(match[1])
        expert = int(match[3])
        slot = expert if module.expert_map is None else int(module.expert_map[expert])
        if not 0 <= slot < module.local_num_experts:
            raise ModelContextError("resident_peer_expert_not_local")
        return getattr(module, match[2])[slot]
    try:
        return model.get_parameter(name)
    except AttributeError:
        return model.get_buffer(name)


def _registrations(tensors):
    # Register whole allocations once, not thousands of overlapping expert
    # views or duplicate tied embeddings. Transfers still select exact views.
    rows = set()
    for tensor in tensors:
        if tensor.device.type != "cuda" or not tensor.is_contiguous():
            raise ModelContextError("resident_peer_requires_contiguous_device_views")
        storage = tensor.untyped_storage()
        rows.add((storage.data_ptr(), storage.nbytes(), tensor.device.index, ""))
    return sorted(rows)


def _agent():
    from nixl._api import nixl_agent, nixl_agent_config
    return nixl_agent("spotserve-weights-" + uuid.uuid4().hex,
                      nixl_agent_config(backends=["UCX"], num_threads=1))


class ResidentPeerWorker(NixlHandoffWorker):
    def export_resident_peer_weights(self, transaction_id, fingerprint, config_sha256):
        import torch

        if getattr(self, "_spotserve_peer_source", None) is not None:
            raise ModelContextError("resident_peer_source_already_pinned_no_replay")
        model = self.model_runner.model
        _plain_granite(model, self.vllm_config, 1)
        inventory = worker_inventory(self, fingerprint, include_digests=True, pin=True,
                                     snapshot_id="peer-" + transaction_id)
        owner = self._spotserve_model_context
        tensors = owner.pins[inventory["snapshot_id"]]
        agent, registrations = _agent(), None
        # Publish only after registration completes. A failed export retains
        # its source pins until this owned diagnostic worker is reconciled.
        ledger = self._spotserve_peer_source = {"transaction_id": transaction_id,
            "owner": owner, "inventory": inventory, "agent": agent, "registrations": None}
        torch.cuda.synchronize(self.device)
        registrations = agent.register_memory(_registrations(tensors.values()), "VRAM", backends=["UCX"])
        ledger["registrations"] = registrations
        source_views = {name: {"address": value.data_ptr(), "nbytes": value.numel() * value.element_size(),
                               "nixl_device": value.device.index}
                        for name, value in tensors.items()}
        manifest = {"transaction_id": transaction_id, "model_fingerprint": fingerprint,
                    "config_sha256": config_sha256, "inventory": inventory, "views": source_views,
                    "agent_name": agent.name,
                    "agent_metadata_b64": base64.b64encode(agent.get_agent_metadata()).decode(),
                    "scope": "resident_EP1_source_for_new_EP2_GPUs_not_serving_commit"}
        manifest["manifest_digest"] = digest(manifest)
        ledger["manifest"] = manifest
        return manifest

    def inspect_resident_peer_source(self, transaction_id):
        ledger = getattr(self, "_spotserve_peer_source", None)
        if not ledger or ledger["transaction_id"] != transaction_id:
            raise ModelContextError("resident_peer_source_transaction_mismatch")
        before = ledger["inventory"]
        current = ledger["owner"].inventory(self.model_runner.model,
                    ledger["manifest"]["model_fingerprint"], include_digests=True)
        if current["shards"] != before["shards"]:
            raise ModelContextError("resident_peer_source_weights_or_allocations_changed")
        return {"source_weights_and_allocations_unchanged": True, "transaction_id": transaction_id,
                "source_owner": before["owner"], "source_GPU": before["device"],
                "source_pins_still_owned": before["snapshot_id"] in ledger["owner"].pins}

    def resident_peer_receipt(self):
        report = getattr(self.model_runner.model, "_spotserve_resident_peer_receipt", None)
        if report is None:
            raise ModelContextError("resident_peer_target_has_no_weight_receipt")
        return report


@register_model_loader("spotserve_resident_peer")
class ResidentPeerModelLoader(BaseModelLoader):
    def download_model(self, model_config):
        raise ModelContextError("resident_peer_download_or_checkpoint_fallback_forbidden")

    def load_model(self, vllm_config, model_config):
        # Normal native initialization, parallel groups and post-load setup.
        # Only the weight source is replaced. This narrow CUDA/Triton layout
        # performs no weight permutation in native postprocessing.
        self.peer_config = vllm_config
        return super().load_model(vllm_config, model_config)

    def load_weights(self, model, model_config):
        import torch

        started = time.monotonic()
        _plain_granite(model, self.peer_config, 2)
        config = self.load_config.model_loader_extra_config
        if set(config) != {"manifest_path", "transaction_id", "model_fingerprint"}:
            raise ModelContextError("resident_peer_explicit_manifest_identity_required")
        manifest = json.loads(Path(config["manifest_path"]).read_text())
        recorded = manifest.pop("manifest_digest", None)
        if recorded != digest(manifest):
            raise ModelContextError("resident_peer_manifest_digest_mismatch")
        manifest["manifest_digest"] = recorded
        config_path = Path(model_config.model) / "config.json"
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != manifest["config_sha256"]:
            raise ModelContextError("resident_peer_target_model_config_mismatch")
        device = next(model.parameters()).device
        identity = str(torch.cuda.get_device_properties(device).uuid)
        owner = WorkerModelContext(identity)
        target = owner.inventory(model, config["model_fingerprint"])
        target.update(data_parallel_size=2,
                      data_parallel_rank=self.peer_config.parallel_config.data_parallel_rank)
        plan = joining_peer_plan(manifest, target,
                    expected_fingerprint=config["model_fingerprint"], expected_transaction=config["transaction_id"])
        tensors = {move.target.shard.name: _tensor(model, move.target.shard.name) for move in plan.moves}
        source_by_name = {row["shard"]["name"]: row for row in manifest["inventory"]["shards"]}
        local, remote, unique = [], [], {}
        for move in plan.moves:
            name, tensor = move.target.shard.name, tensors[move.target.shard.name]
            source = manifest["views"][name]
            nbytes = tensor.numel() * tensor.element_size()
            if nbytes != source["nbytes"] or nbytes != move.target.shard.nbytes:
                raise ModelContextError("resident_peer_view_size_mismatch")
            key = (tensor.data_ptr(), nbytes, tensor.device.index)
            remote_key = (source["address"], nbytes, source["nixl_device"])
            if key in unique:
                if unique[key] != remote_key:
                    raise ModelContextError("resident_peer_tied_target_alias_source_mismatch")
                continue
            unique[key] = remote_key
            local.append(key)
            remote.append(remote_key)
        agent, registrations, handle, remote_name = _agent(), None, None, None
        try:
            registrations = agent.register_memory(_registrations(tensors.values()), "VRAM", backends=["UCX"])
            remote_name = agent.add_remote_agent(base64.b64decode(manifest["agent_metadata_b64"], validate=True))
            verify_peer_agent_identity(remote_name, manifest["agent_name"])
            handle = agent.initialize_xfer("READ", agent.get_xfer_descs(local, "VRAM"),
                        agent.get_xfer_descs(remote, "VRAM"), remote_name, backends=["UCX"])
            agent.transfer(handle)
            deadline = time.monotonic() + 60
            while True:
                status = agent.check_xfer_state(handle)
                if status == "DONE":
                    break
                if status != "PROC" or time.monotonic() >= deadline:
                    raise ModelContextError("resident_peer_transfer_failed_or_timed_out_no_checkpoint:" + status)
                time.sleep(.001)
            torch.cuda.synchronize(device)
            receipts = []
            for move in plan.moves:
                tensor = tensors[move.target.shard.name]
                actual = tensor_digest(tensor)
                if actual != move.target.digest:
                    raise ModelContextError("resident_peer_received_weight_digest_mismatch:" + move.target.shard.name)
                receipts.append({"name": move.target.shard.name, "digest": actual,
                                 "nbytes": move.target.shard.nbytes, "target_pointer": tensor.data_ptr(),
                                 "target_allocation": allocation_identity(owner.owner_id, tensor),
                                 "source_allocation": source_by_name[move.target.shard.name]["allocation"]})
            model._spotserve_resident_peer_receipt = {
                "status": "verified_peer_model_weights", "transaction_id": plan.transaction_id,
                "manifest_digest": recorded, "model_fingerprint": config["model_fingerprint"],
                "source_owner": manifest["inventory"]["owner"], "source_GPU": manifest["inventory"]["device"],
                "target_owner": owner.owner_id, "target_GPU": identity,
                "ep_rank": target["data_parallel_rank"], "ep_size": 2,
                "unique_peer_bytes": sum(row[1] for row in local), "logical_shard_count": len(receipts),
                "receipts": receipts, "weight_source": "resident_GPU_native_NIXL_READ",
                "checkpoint_fallback_allowed": False, "checkpoint_io_measured": False,
                "elapsed_load_seconds_not_recovery_latency": time.monotonic() - started,
                "new_target_engine_created": True, "source_engine_resized": False,
                "kv_recovery_verified": False, "formal_ready": False}
        finally:
            # Do not deregister or free a buffer while a READ may still own it.
            # An uncertain release must fail; owned process cleanup reconciles
            # the transport instead of reporting a safe rollback.
            if handle is not None:
                agent.release_xfer_handle(handle)
            if registrations is not None:
                agent.deregister_memory(registrations, backends=["UCX"])
            if remote_name is not None:
                agent.remove_remote_agent(remote_name)
