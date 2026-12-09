"""One real-checkpoint source -> one empty CUDA target; not runtime migration."""

import base64
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
import uuid

from qwen_checkpoint_tensor_plan import read_selected_payloads, validate_plan
from qwen4_weight_smoke_core import tensor_digest
from sllm.spot.model_context import (Shard, ResidentShard, RequiredShard, WeightReceipt,
    plan_model_context, validate_weight_receipt)
from sllm.spot.resident_peer_plan import verify_peer_agent_identity

TRANSPORT = "CUDA_NIXL_UCX"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def new_agent():
    from nixl._api import nixl_agent, nixl_agent_config
    return nixl_agent("qwen-real-tensor-" + uuid.uuid4().hex,
                      nixl_agent_config(backends=["UCX"], num_threads=1))


def synchronize(device):
    import torch
    torch.cuda.synchronize(device)


def allocation(owner, tensor):
    return f"{owner}:{tensor.data_ptr()}:{tensor.numel() * tensor.element_size()}"


def context_plan(plan, manifest, source, target):
    validate_plan(plan)
    if (manifest.get("plan_digest") != plan["plan_digest"]
            or manifest.get("manifest_digest") != digest({k: v for k, v in manifest.items() if k != "manifest_digest"})
            or manifest.get("source") != source or manifest.get("target") != target
            or source["actor_id"] == target["actor_id"] or source["ray_node_id"] == target["ray_node_id"]
            or source["gpu_uuid"] == target["gpu_uuid"]
            or not manifest.get("topology_epoch")
            or manifest.get("transport_scope") != TRANSPORT or not manifest.get("transaction_id")):
        raise ValueError("checkpoint_peer_manifest_or_identity_mismatch")
    expected = {r["name"]: r for r in plan["tensors"]}
    entries = manifest.get("tensors", [])
    if len(entries) != 3 or {r["name"] for r in entries} != set(expected):
        raise ValueError("checkpoint_peer_manifest_tensor_coverage_mismatch")
    residents, requirements = [], []
    for row in entries:
        spec = expected[row["name"]]
        if (row["shape"] != spec["shape"] or row["dtype"] != spec["dtype"]
                or row["nbytes"] != spec["nbytes"] or row["digest"] != row["checkpoint_digest"]
                or not isinstance(row["digest"], str) or len(row["digest"]) != 64
                or any(c not in "0123456789abcdef" for c in row["digest"])
                or type(row["address"]) is not int or row["address"] <= 0
                or type(row["nixl_device"]) is not int or row["nixl_device"] < 0
                or not row["allocation"]):
            raise ValueError("checkpoint_peer_tensor_manifest_mismatch")
        shard = Shard(plan["metadata_signature"], row["name"], tuple(row["shape"]),
                      row["dtype"], plan["tensor_layout"], row["nbytes"])
        residents.append(ResidentShard(shard, source["actor_id"], source["gpu_uuid"], row["allocation"], row["digest"]))
        requirements.append(RequiredShard(shard, target["actor_id"], target["gpu_uuid"], row["digest"]))
    result = plan_model_context(manifest["transaction_id"], residents, requirements, [source["actor_id"]])
    if result.checkpoint_bytes or result.peer_bytes != plan["selected_bytes"] or any(m.mode != "peer" for m in result.moves):
        raise ValueError("target_checkpoint_fallback_or_nonpeer_move_forbidden")
    return result


def validate_receipts(plan, manifest, receipts, source, target):
    context = context_plan(plan, manifest, source, target)
    if len(receipts) != 3:
        raise ValueError("three_real_tensor_receipts_required")
    moves = {m.target.shard.name: m for m in context.moves}
    seen, allocations = set(), set()
    for row in receipts:
        if (row.get("source") != source or row.get("target") != target
                or row.get("manifest_digest") != manifest["manifest_digest"]
                or row.get("transport_scope") != TRANSPORT or row.get("transfer_state") != "DONE"):
            raise ValueError("checkpoint_peer_receipt_transport_or_actor_mismatch")
        wire = copy.deepcopy(row["weight_receipt"])
        target_wire = wire.pop("target")
        shard = target_wire.pop("shard")
        shard["shape"] = tuple(shard["shape"])
        receipt = WeightReceipt(target=RequiredShard(shard=Shard(**shard), **target_wire), **wire)
        name = receipt.target.shard.name
        if name not in moves or name in seen or receipt.target_allocation in allocations:
            raise ValueError("duplicate_or_foreign_tensor_receipt_or_allocation")
        validate_weight_receipt(context, moves[name], receipt)
        seen.add(name)
        allocations.add(receipt.target_allocation)
    return dict(native_NIXL_DONE=True, all_three_receipts_verified=True,
                target_bytes_match_checkpoint_source=True, peer_bytes=context.peer_bytes,
                target_checkpoint_bytes=context.checkpoint_bytes)


class CheckpointTensorActor:
    def __init__(self, role):
        import torch
        if role not in ("source", "target") or not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("real_tensor_actor_requires_explicit_role_and_one_CUDA_GPU")
        self.role, self.device, self.phase = role, torch.device("cuda", torch.cuda.current_device()), "new"
        self.tensors, self.agent, self.registration = {}, None, None
        self.handles, self.manifest, self.receipts = [], None, None
        self.plan, self.epoch = None, None

    def identity(self, epoch, rank):
        import topology_evidence as topology
        if rank != (0 if self.role == "source" else 1) or (self.epoch is not None and epoch != self.epoch):
            raise RuntimeError("real_tensor_actor_role_or_epoch_mismatch")
        self.epoch = epoch
        row = topology.runtime_identity(epoch, rank, gpu=True, stage="checkpoint_tensor_actor")
        return {k: row[k] for k in ("actor_id", "ray_node_id", "gpu_uuid")}

    def inspect(self, epoch, rank, output, nonce):
        import topology_evidence as topology
        self.identity(epoch, rank)
        row = topology.runtime_identity(epoch, rank, gpu=True, stage="checkpoint_tensor_actor")
        path = Path(output) / f"tensor-worker-storage-{rank}.json"
        path.write_text(json.dumps(dict(nonce=nonce, rank=rank)))
        return row

    def publish(self, plan, transaction, epoch, target):
        import torch
        if self.role != "source" or self.phase != "new":
            raise RuntimeError("real_tensor_source_publication_single_use")
        self.phase, self.plan = "publication_in_doubt", plan
        source = self.identity(epoch, 0)
        raw = read_selected_payloads(plan)
        entries = []
        for spec in plan["tensors"]:
            name = spec["name"]
            tensor = torch.frombuffer(bytearray(raw[name]), dtype=torch.bfloat16).reshape(spec["shape"]).to(self.device)
            self.tensors[name] = tensor
            checkpoint_hash = hashlib.sha256(raw[name]).hexdigest()
            if tensor_digest(tensor) != checkpoint_hash:
                raise RuntimeError("checkpoint_CPU_to_CUDA_bytes_mismatch")
            entries.append(dict(name=name, shape=spec["shape"], dtype=spec["dtype"], nbytes=spec["nbytes"],
                digest=checkpoint_hash, checkpoint_digest=checkpoint_hash, address=tensor.data_ptr(),
                allocation=allocation(source["actor_id"], tensor), nixl_device=tensor.device.index or 0))
        synchronize(self.device)
        self.agent = new_agent()
        self.registration = self.agent.register_memory(self.regions(), "VRAM", backends=["UCX"])
        manifest = dict(plan_digest=plan["plan_digest"], transaction_id=transaction, topology_epoch=epoch,
            source=source, target=target, tensors=entries, transport_scope=TRANSPORT,
            agent_name=self.agent.name, agent_metadata_b64=base64.b64encode(self.agent.get_agent_metadata()).decode())
        manifest["manifest_digest"] = digest(manifest)
        context_plan(plan, manifest, source, target)
        self.manifest, self.phase = manifest, "published"
        return copy.deepcopy(manifest)

    def regions(self):
        return [(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(), t.device.index or 0, "")
                for t in self.tensors.values()]

    def receive(self, plan, manifest, epoch, timeout_s=30):
        import torch
        if (self.role != "target" or self.phase != "new" or not math.isfinite(timeout_s)
                or not 0 < timeout_s <= 30):
            raise RuntimeError("real_tensor_target_READ_single_use")
        target = self.identity(epoch, 1)
        if manifest.get("topology_epoch") != epoch:
            raise RuntimeError("real_tensor_manifest_epoch_mismatch")
        context = context_plan(plan, manifest, manifest["source"], target)
        self.phase, self.plan, self.manifest = "READ_in_doubt", plan, copy.deepcopy(manifest)
        # Target never opens checkpoint files. It allocates exactly the planned shapes.
        self.tensors = {r["name"]: torch.empty(r["shape"], dtype=torch.bfloat16, device=self.device)
                        for r in plan["tensors"]}
        self.agent = new_agent()
        self.registration = self.agent.register_memory(self.regions(), "VRAM", backends=["UCX"])
        remote = self.agent.add_remote_agent(base64.b64decode(manifest["agent_metadata_b64"], validate=True))
        verify_peer_agent_identity(remote, manifest["agent_name"])
        entries = {r["name"]: r for r in manifest["tensors"]}
        receipts, deadline = [], time.monotonic() + timeout_s
        for move in context.moves:
            name, nbytes = move.target.shard.name, move.target.shard.nbytes
            tensor, entry = self.tensors[name], entries[name]
            handle = self.agent.initialize_xfer("READ",
                self.agent.get_xfer_descs([(tensor.data_ptr(), nbytes, tensor.device.index or 0)], "VRAM"),
                self.agent.get_xfer_descs([(entry["address"], nbytes, entry["nixl_device"])], "VRAM"),
                remote, backends=["UCX"])
            self.handles.append(handle)  # Retain uncertain transfers until actor death.
            self.agent.transfer(handle)
            while True:
                state = self.agent.check_xfer_state(handle)
                if state == "DONE" and time.monotonic() < deadline:
                    break
                if state != "PROC" or time.monotonic() >= deadline:
                    raise RuntimeError("real_tensor_NIXL_READ_failed_or_timeout:" + str(state))
                time.sleep(.001)
            synchronize(self.device)
            receipt = WeightReceipt(manifest["transaction_id"], move.target, "peer",
                move.source.owner, move.source.allocation, allocation(target["actor_id"], tensor),
                tensor_digest(tensor), 0, True)
            receipts.append(dict(source=manifest["source"], target=target,
                manifest_digest=manifest["manifest_digest"], weight_receipt=asdict(receipt),
                transport_scope=TRANSPORT, transfer_state="DONE"))
            self.agent.release_xfer_handle(handle)
            self.handles.remove(handle)
        self.agent.remove_remote_agent(remote)
        self.receipts, self.phase = copy.deepcopy(receipts), "received"
        return receipts

    def close_after_receipts(self, receipts):
        if self.role != "source" or self.phase != "published":
            raise RuntimeError("published_real_tensor_source_required")
        if self.identity(self.epoch, 0) != self.manifest["source"]:
            raise RuntimeError("source_actor_or_GPU_changed_keep_pins")
        validate_receipts(self.plan, self.manifest, receipts, self.manifest["source"], self.manifest["target"])
        for row in self.manifest["tensors"]:
            t = self.tensors[row["name"]]
            if allocation(self.manifest["source"]["actor_id"], t) != row["allocation"] or tensor_digest(t) != row["digest"]:
                raise RuntimeError("real_checkpoint_source_changed_keep_pins")
        self.agent.deregister_memory(self.registration, backends=["UCX"])
        self.registration, self.phase = None, "closed_pins_held"
        return dict(source_contents_and_allocations_preserved=True, source_pins_held=True,
                    source_publication_closed=True, source_checkpoint_bytes=self.plan["selected_bytes"])

    def discard(self, receipts):
        if (self.role != "target" or self.phase != "received" or self.handles
                or digest(receipts) != digest(self.receipts)):
            raise RuntimeError("completed_owned_target_receipts_required_for_discard")
        if self.identity(self.epoch, 1) != self.manifest["target"]:
            raise RuntimeError("target_actor_or_GPU_changed_keep_buffers")
        validate_receipts(self.plan, self.manifest, receipts, self.manifest["source"], self.manifest["target"])
        self.agent.deregister_memory(self.registration, backends=["UCX"])
        self.registration, self.tensors, self.phase = None, {}, "discarded"
        return dict(candidate_buffers_discarded=True)
