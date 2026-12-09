"""Inventory and pin actual loaded tensors inside a retained vLLM worker.

No engine or checkpoint is created here. Pins are references, not tensor clones.
The owner survives only as long as its worker process; this is not a separate
context daemon and is not sufficient for arbitrary worker/engine replacement.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import asdict
from typing import Any

from sllm.spot.model_context import ResidentShard, Shard


def tensor_digest(tensor):
    import torch

    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def allocation_identity(owner_id, tensor):
    shape = tuple(int(value) for value in tensor.shape)
    return (f"{owner_id}/ptr:{tensor.data_ptr()}/"
            f"offset:{tensor.storage_offset()}/shape:{shape}")


class WorkerModelContext:
    def __init__(self, device_identity: str):
        if not device_identity:
            raise ValueError("physical_gpu_identity_required")
        self.device_identity = device_identity
        self.owner_id = f"pid:{os.getpid()}/owner:{uuid.uuid4().hex}"
        self.pins: dict[str, dict[str, Any]] = {}

    def inventory(self, model, revision: str, *, include_digests=False,
                  pin=False, snapshot_id: str | None = None, digest_fn=tensor_digest):
        if not revision or model is None:
            raise ValueError("loaded_model_and_revision_required")
        if pin and not include_digests:
            raise ValueError("verified_inventory_required_before_pinning")
        if pin and not snapshot_id:
            raise ValueError("caller_snapshot_id_required_before_pinning")
        if snapshot_id in self.pins:
            raise ValueError("model_context_snapshot_already_pinned")
        tensors = {}
        excluded = set()
        topology_buffers = set()
        for name, module in model.named_modules():
            if not all(hasattr(module, field) for field in (
                "expert_map", "w13_weight", "w2_weight", "local_num_experts"
            )):
                continue
            if getattr(module, "enable_eplb", False):
                raise ValueError("eplb_inventory_requires_physical_to_logical_map")
            topology_buffers.update(f"{name}.{key}".lstrip(".")
                                    for key in ("expert_map", "expert_mask"))
            expert_map = module.expert_map
            if expert_map is None:
                # Native vLLM determine_expert_map returns None for EP1. Only
                # that explicit, complete, unsharded geometry gives an identity
                # map; a missing distributed map must still fail closed.
                parallel = getattr(module, "moe_parallel_config", None)
                count = getattr(module, "global_num_experts", None)
                if (parallel is None or type(count) is not int or count < 1
                        or type(getattr(parallel, "ep_size", None)) is not int
                        or parallel.ep_size != 1
                        or type(getattr(parallel, "ep_rank", None)) is not int
                        or parallel.ep_rank != 0
                        or type(getattr(parallel, "tp_size", None)) is not int
                        or parallel.tp_size != 1 or module.local_num_experts != count):
                    raise ValueError("runtime_expert_map_required")
                local = [(expert, expert) for expert in range(count)]
            else:
                local = [(expert, int(slot)) for expert, slot in enumerate(
                    expert_map.detach().cpu().tolist()) if int(slot) >= 0]
            if sorted(slot for _, slot in local) != list(range(module.local_num_experts)):
                raise ValueError("runtime_local_expert_coverage_invalid")
            for weight_name in ("w13_weight", "w2_weight"):
                packed = getattr(module, weight_name)
                if (str(packed.dtype) not in {"torch.bfloat16", "torch.float16", "torch.float32"}
                        or packed.shape[0] != module.local_num_experts):
                    raise ValueError("unquantized_tp1_expert_layout_required")
                excluded.add(f"{name}.{weight_name}".lstrip("."))
                for expert_id, slot in local:
                    key = f"{name}.{weight_name}/logical-expert:{expert_id}".lstrip(".")
                    tensors[key] = packed[slot]
        for name, tensor in model.named_parameters(remove_duplicate=False):
            if name not in excluded:
                tensors[name] = tensor
        # Include persistent model buffers but not transient rotary/cache buffers.
        for name, module in model.named_modules():
            transient = getattr(module, "_non_persistent_buffers_set", set())
            for buffer_name, tensor in module.named_buffers(recurse=False):
                key = f"{name}.{buffer_name}".lstrip(".")
                if buffer_name not in transient and key not in topology_buffers:
                    tensors[key] = tensor
        if not tensors:
            raise ValueError("loaded_model_has_no_parameters")

        rows = []
        for name, tensor in sorted(tensors.items()):
            if tensor.numel() <= 0 or not tensor.is_contiguous():
                raise ValueError(f"unsupported_model_tensor_layout:{name}")
            shape = tuple(int(value) for value in tensor.shape)
            spec = Shard(revision, name, shape, str(tensor.dtype), "contiguous",
                         int(tensor.numel() * tensor.element_size()))
            allocation = allocation_identity(self.owner_id, tensor)
            digest = digest_fn(tensor) if include_digests else None
            row = {"shard": asdict(spec), "owner": self.owner_id,
                   "device": self.device_identity, "allocation": allocation,
                   "digest": digest}
            if include_digests:
                # Use the same strict validation as the transport planner.
                ResidentShard(spec, self.owner_id, self.device_identity,
                              allocation, digest)
            rows.append(row)
        snapshot_id = snapshot_id or uuid.uuid4().hex
        if pin:
            self.pins[snapshot_id] = tensors
        return {"snapshot_id": snapshot_id, "owner": self.owner_id,
                "device": self.device_identity, "owner_lifetime": "worker_process",
                "inventory_kind": "loaded_tensor_views_not_checkpoint_metadata",
                "content_digests_available": include_digests,
                "pinned": pin, "shards": rows, "shard_count": len(rows),
                "gpu_migration_verified": False}

    def unpin(self, snapshot_id: str):
        # Idempotent abort after a partially completed multi-worker RPC.
        return self.pins.pop(snapshot_id, None) is not None


def worker_inventory(worker, revision: str, include_digests=False, pin=False,
                     snapshot_id=None):
    config = worker.vllm_config
    if (config.parallel_config.tensor_parallel_size != 1
            or config.parallel_config.pipeline_parallel_size != 1
            or getattr(config.model_config, "quantization", None) is not None):
        raise ValueError("model_context_inventory_requires_unquantized_tp1_pp1")
    if worker.device is None or worker.device.type != "cuda":
        raise ValueError("model_context_inventory_requires_cuda_worker")
    owner = getattr(worker, "_spotserve_model_context", None)
    if owner is None:
        import torch

        properties = torch.cuda.get_device_properties(worker.device)
        identity = str(getattr(properties, "uuid", "") or "")
        if not identity:
            raise ValueError("physical_gpu_uuid_unavailable")
        owner = WorkerModelContext(identity)
        worker._spotserve_model_context = owner
    result = owner.inventory(worker.get_model(), revision,
                             include_digests=include_digests, pin=pin,
                             snapshot_id=snapshot_id)
    result.update({"data_parallel_rank": config.parallel_config.data_parallel_rank,
                   "data_parallel_size": config.parallel_config.data_parallel_size})
    return result
