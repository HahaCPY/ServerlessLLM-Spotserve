"""Independent four-GPU CUDA/NIXL smoke transport; not an EP resize."""

import base64
import hashlib
import time
import uuid

SHAPE = (256, 256)
DTYPE = "torch.bfloat16"
BYTES_PER_WEIGHT = 256 * 256 * 2
SOURCES = (0, 1)
TARGETS = (2, 3)
TRANSPORT = "CUDA_NIXL_UCX"


def tensor_digest(tensor):
    import torch
    raw = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy().tobytes()).hexdigest()


def validate_receipts(manifests, receipts, transaction, epoch, rows):
    """Validate exact 2x2 coverage and the data digests, not merely NIXL success."""
    if len(manifests) != 2 or len(receipts) != 4 or len(rows) != 4:
        raise RuntimeError("smoke_exact_two_source_two_target_coverage_required")
    expected = {(source, target) for source in SOURCES for target in TARGETS}
    seen = set()
    by_rank = {row["rank"]: row for row in rows}
    for receipt in receipts:
        pair = (receipt.get("source_rank"), receipt.get("target_rank"))
        if pair not in expected or pair in seen:
            raise RuntimeError("smoke_receipt_duplicate_or_unexpected_edge")
        seen.add(pair)
        source, target = by_rank[pair[0]], by_rank[pair[1]]
        manifest = manifests[pair[0]]
        checks = (
            receipt.get("transaction_id") == transaction,
            receipt.get("topology_epoch") == epoch,
            receipt.get("transport_scope") == TRANSPORT,
            receipt.get("transfer_state") == "DONE",
            receipt.get("source_actor_id") == source["actor_id"] == manifest["actor_id"],
            receipt.get("target_actor_id") == target["actor_id"],
            receipt.get("source_ray_node_id") == source["ray_node_id"] == manifest["ray_node_id"],
            receipt.get("target_ray_node_id") == target["ray_node_id"],
            receipt.get("source_gpu_uuid") == source["gpu_uuid"] == manifest["gpu_uuid"],
            receipt.get("target_gpu_uuid") == target["gpu_uuid"],
            source["gpu_uuid"] != target["gpu_uuid"],
            receipt.get("dtype") == manifest["dtype"] == DTYPE,
            receipt.get("shape") == manifest["shape"] == list(SHAPE),
            receipt.get("nbytes") == manifest["nbytes"] == BYTES_PER_WEIGHT,
            receipt.get("source_digest") == receipt.get("received_digest") == manifest["digest"],
        )
        if not all(checks):
            raise RuntimeError("smoke_weight_receipt_or_content_mismatch")
    if seen != expected:
        raise RuntimeError("smoke_receipt_edge_missing")
    return {"exact_edge_coverage": True, "all_cuda_nixl_reads_done": True,
            "all_weight_bytes_sha256_equal": True, "transferred_bytes": 4 * BYTES_PER_WEIGHT}


class WeightSmokeActor:
    """One actor owns exactly one Ray GPU; sources remain pinned through ACK."""

    def __init__(self):
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("one_visible_CUDA_GPU_per_actor_required")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.tensor = None
        self.agent = None
        self.registrations = None
        self.targets = []
        self.source_rank = None
        self.transaction = None
        self.epoch = None

    def identity(self, epoch, rank):
        import topology_evidence as topology
        return topology.runtime_identity(epoch, rank, gpu=True, stage="weight_smoke_actor")

    def publish(self, transaction, epoch, rank):
        import torch
        from nixl._api import nixl_agent, nixl_agent_config
        if self.agent is not None or rank not in SOURCES:
            raise RuntimeError("smoke_source_publication_single_use")
        self.transaction, self.epoch, self.source_rank = transaction, epoch, rank
        self.tensor = (torch.arange(SHAPE[0] * SHAPE[1], device=self.device,
            dtype=torch.int32).remainder(251).add_(rank * 300).to(torch.bfloat16).reshape(SHAPE))
        torch.cuda.synchronize(self.device)
        digest = tensor_digest(self.tensor)
        self.agent = nixl_agent("smoke-src-" + uuid.uuid4().hex,
                                nixl_agent_config(backends=["UCX"], num_threads=1))
        self.registrations = self.agent.register_memory([(
            self.tensor.untyped_storage().data_ptr(), self.tensor.untyped_storage().nbytes(),
            self.tensor.device.index or 0, "")], "VRAM", backends=["UCX"])
        row = self.identity(epoch, rank)
        return dict(transaction_id=transaction, topology_epoch=epoch, source_rank=rank,
            actor_id=row["actor_id"], ray_node_id=row["ray_node_id"], gpu_uuid=row["gpu_uuid"],
            dtype=DTYPE, shape=list(SHAPE), nbytes=BYTES_PER_WEIGHT, digest=digest,
            agent_name=self.agent.name,
            agent_metadata_b64=base64.b64encode(self.agent.get_agent_metadata()).decode(),
            address=self.tensor.data_ptr(), nixl_device=self.tensor.device.index or 0,
            transport_scope=TRANSPORT, synthetic_source="rank_offset_arange_mod_251")

    def receive(self, transaction, epoch, rank, manifests, deadline_s=30):
        import torch
        from nixl._api import nixl_agent, nixl_agent_config
        if self.agent is not None or rank not in TARGETS or set(manifests) != set(SOURCES):
            raise RuntimeError("smoke_target_requires_two_sources_single_use")
        self.agent = nixl_agent("smoke-dst-" + uuid.uuid4().hex,
                                nixl_agent_config(backends=["UCX"], num_threads=1))
        self.targets = [torch.empty(SHAPE, dtype=torch.bfloat16, device=self.device) for _ in SOURCES]
        registrations = [(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(),
                          t.device.index or 0, "") for t in self.targets]
        self.registrations = self.agent.register_memory(registrations, "VRAM", backends=["UCX"])
        target = self.identity(epoch, rank)
        receipts = []
        deadline = time.monotonic() + deadline_s
        for source_rank, buffer in zip(SOURCES, self.targets):
            manifest = manifests[source_rank]
            if (manifest["transaction_id"] != transaction or manifest["topology_epoch"] != epoch
                    or manifest["source_rank"] != source_rank or manifest["dtype"] != DTYPE
                    or manifest["shape"] != list(SHAPE) or manifest["nbytes"] != BYTES_PER_WEIGHT
                    or manifest["gpu_uuid"] == target["gpu_uuid"]):
                raise RuntimeError("smoke_manifest_or_GPU_scope_mismatch")
            remote = self.agent.add_remote_agent(base64.b64decode(
                manifest["agent_metadata_b64"], validate=True))
            remote_identity = remote.decode("utf-8") if isinstance(remote, bytes) else remote
            if remote_identity != manifest["agent_name"]:
                raise RuntimeError("smoke_remote_agent_identity_mismatch")
            handle = None
            transfer_done = False
            try:
                local = [(buffer.data_ptr(), BYTES_PER_WEIGHT, buffer.device.index or 0)]
                source = [(manifest["address"], BYTES_PER_WEIGHT, manifest["nixl_device"])]
                handle = self.agent.initialize_xfer("READ", self.agent.get_xfer_descs(local, "VRAM"),
                    self.agent.get_xfer_descs(source, "VRAM"), remote, backends=["UCX"])
                self.agent.transfer(handle)
                while True:
                    state = self.agent.check_xfer_state(handle)
                    if state == "DONE" and time.monotonic() < deadline:
                        transfer_done = True
                        break
                    if state != "PROC" or time.monotonic() >= deadline:
                        raise RuntimeError("smoke_NIXL_READ_not_completed:" + str(state))
                    time.sleep(.001)
                torch.cuda.synchronize(self.device)
                received = tensor_digest(buffer)
                # Return the observed digest even on mismatch. The driver
                # performs the authoritative 2x2 receipt audit and marks a
                # content mismatch as failed, not as a transport timeout.
                receipts.append(dict(transaction_id=transaction, topology_epoch=epoch,
                    source_rank=source_rank, target_rank=rank, source_actor_id=manifest["actor_id"],
                    target_actor_id=target["actor_id"], source_ray_node_id=manifest["ray_node_id"],
                    target_ray_node_id=target["ray_node_id"], source_gpu_uuid=manifest["gpu_uuid"],
                    target_gpu_uuid=target["gpu_uuid"], dtype=DTYPE, shape=list(SHAPE),
                    nbytes=BYTES_PER_WEIGHT, source_digest=manifest["digest"],
                    received_digest=received, transfer_state="DONE", transport_scope=TRANSPORT))
            finally:
                # An in-flight or uncertain READ must not release registered GPU
                # storage. The owned actor is terminated by driver cleanup.
                if handle is not None and transfer_done:
                    self.agent.release_xfer_handle(handle)
                if transfer_done:
                    self.agent.remove_remote_agent(remote)
        return receipts

    def close_after_receipts(self, receipts):
        if self.source_rank not in SOURCES or self.registrations is None:
            raise RuntimeError("smoke_source_not_published")
        if {r.get("target_rank") for r in receipts if r.get("source_rank") == self.source_rank
                and r.get("received_digest") == r.get("source_digest")} != set(TARGETS):
            raise RuntimeError("smoke_source_requires_both_target_ACKs")
        self.agent.deregister_memory(self.registrations, backends=["UCX"])
        self.registrations = None
        return {"source_rank": self.source_rank, "publication_closed": True,
                "source_buffer_still_pinned": self.tensor is not None}

    def discard(self):
        if self.source_rank is not None:
            raise RuntimeError("smoke_source_pin_must_remain")
        if self.registrations is not None:
            self.agent.deregister_memory(self.registrations, backends=["UCX"])
            self.registrations = None
        self.targets = []
        return {"candidate_buffers_discarded": True}

    def ping(self):
        return True
