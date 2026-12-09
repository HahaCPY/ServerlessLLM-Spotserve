"""Selected model-owned CUDA views -> independent target; no model rebinding.

Endpoint objects live inside the TWO existing EP2 GPU workers, not new Actors.
Only a private fresh idle diagnostic engine is supported, never live serving.
Transport/receipt handling reuses the exercised checkpoint tensor core; source
publication below NEVER reads or reconstructs checkpoint tensor payloads.
"""

import base64
import copy

import qwen_checkpoint_tensor_core as transport
import qwen_ep2_layout_rpc as layout

REVISION = "qwen_EP2_model_owned_expert_NIXL_candidate_r1"
ORIGIN = "actual_model_owned_CUDA_projection_views_no_checkpoint_reconstruction"
MAX_BYTES = 64 * 1024**2


def validate_manifest(plan, manifest, expected, source, target):
    result = transport.context_plan(plan, manifest, source, target)
    if (manifest.get("source_origin") != ORIGIN
            or type(manifest.get("source_checkpoint_payload_bytes")) is not int
            or manifest.get("source_checkpoint_payload_bytes") != 0
            or {r["name"]: r["digest"] for r in manifest["tensors"]} != expected):
        raise RuntimeError("model_owned_source_origin_or_independent_digest_mismatch")
    return result


class LoadedTensorEndpoint(transport.CheckpointTensorActor):
    def __init__(self, worker, rank, epoch):
        if type(rank) is not int or rank not in (0, 1):
            raise ValueError("exact_EP2_rank_required")
        super().__init__("source" if rank == 0 else "target")  # CUDA only, no fallback.
        self.worker, self.rank, self.epoch = worker, rank, epoch
        self.model_owner, self.module_owner, self.source_owners = None, None, ()
        self.source_snapshot, self.expected = None, None

    def identity(self, epoch, rank):
        from topology_evidence import engine_rank_identity
        if epoch != self.epoch or rank != self.rank:
            raise RuntimeError("model_owned_endpoint_rank_or_epoch_changed")
        row = engine_rank_identity(self.worker, epoch)
        if row["rank"] != rank:
            raise RuntimeError("actual_model_worker_rank_changed")
        return {k: row[k] for k in ("actor_id", "ray_node_id", "gpu_uuid")}

    def _views_and_snapshot(self, plan, expected):
        transport.validate_plan(plan)
        if self.role != "source" or plan["expert"] != 0 or plan["selected_bytes"] > MAX_BYTES:
            raise RuntimeError("bounded_rank0_expert0_model_source_required")
        model = self.worker.get_model()
        if type(model).__name__ != "Qwen2MoeForCausalLM":
            raise RuntimeError("actual_Qwen2Moe_source_required")
        module = dict(model.named_modules())[f"model.layers.{plan['layer']}.mlp.experts"]
        layout._backend(module, 0)
        checked = layout.inspect_buffers(module, plan, expected)
        tensors = tuple(getattr(module, key) for key in ("w13_weight", "w2_weight", "expert_map"))
        if any(t.device != self.device for t in tensors):
            raise RuntimeError("source_model_buffers_not_on_owned_device")
        slot, m = checked["local_slot"], plan["moe_intermediate_size"]
        prefix = f"model.layers.{plan['layer']}.mlp.experts.0."
        views = {prefix + "gate_proj.weight": tensors[0][slot, :m],
                 prefix + "up_proj.weight": tensors[0][slot, m:],
                 prefix + "down_proj.weight": tensors[1][slot]}
        if any(not v.is_contiguous() or v.requires_grad for v in views.values()):
            raise RuntimeError("contiguous_frozen_model_owned_views_required")
        snapshot = dict(model_id=id(model), module_id=id(module),
            tensor_ids=[id(t) for t in tensors], allocations=checked["allocations_before"],
            expert_map=checked["expert_map"], digests=checked["projection_digests"])
        return model, module, tensors, views, snapshot

    def audit_source(self):
        if not self.source_owners or not self.plan or self.expected is None:
            raise RuntimeError("model_owned_source_owner_not_captured")
        _, _, tensors, views, current = self._views_and_snapshot(self.plan, self.expected)
        if (current != self.source_snapshot
                or any(t is not owner for t, owner in zip(tensors, self.source_owners))
                or any(transport.allocation(self.manifest["source"]["actor_id"], views[name])
                       != transport.allocation(self.manifest["source"]["actor_id"], old)
                       for name, old in self.tensors.items())):
            raise RuntimeError("model_owned_source_Parameter_or_allocation_changed_keep_pins")
        return dict(selected_source_contents_and_owners_preserved=True,
                    source_model_and_buffer_owners_held=True,
                    full_model_contents_verified=False, active_model_rebound=False)

    def publish(self, *args, **kwargs):
        raise RuntimeError("checkpoint_reconstruction_for_model_source_forbidden")

    def regions(self):
        # gate/up share one full model-owned w13 storage: register it only once.
        return sorted(set(super().regions()))

    def publish_loaded(self, plan, expected, transaction, epoch, target):
        if self.role != "source" or self.phase != "new":
            raise RuntimeError("model_owned_source_publication_single_use")
        self.phase, self.plan, self.expected = "publication_in_doubt", copy.deepcopy(plan), dict(expected)
        source = self.identity(epoch, 0)
        model, module, owners, views, snapshot = self._views_and_snapshot(plan, expected)
        self.model_owner, self.module_owner, self.source_owners = model, module, owners
        self.source_snapshot, self.tensors = snapshot, views
        entries = []
        for spec in plan["tensors"]:
            name, tensor = spec["name"], views[spec["name"]]
            entries.append(dict(name=name, shape=spec["shape"], dtype=spec["dtype"],
                nbytes=spec["nbytes"], digest=expected[name], checkpoint_digest=expected[name],
                address=tensor.data_ptr(), allocation=transport.allocation(source["actor_id"], tensor),
                nixl_device=tensor.device.index or 0))
        transport.synchronize(self.device)
        self.agent = transport.new_agent()
        self.registration = self.agent.register_memory(self.regions(), "VRAM", backends=["UCX"])
        manifest = dict(plan_digest=plan["plan_digest"], transaction_id=transaction, topology_epoch=epoch,
            source=source, target=target, tensors=entries, transport_scope=transport.TRANSPORT,
            source_origin=ORIGIN, source_checkpoint_payload_bytes=0,
            registered_source_storage_bytes=sum(r[1] for r in self.regions()),
            agent_name=self.agent.name,
            agent_metadata_b64=base64.b64encode(self.agent.get_agent_metadata()).decode())
        manifest["manifest_digest"] = transport.digest(manifest)
        validate_manifest(plan, manifest, expected, source, target)
        self.manifest = manifest
        self.audit_source()
        self.phase = "published"
        return copy.deepcopy(manifest)

    def receive_loaded(self, plan, manifest, expected, epoch):
        validate_manifest(plan, manifest, expected, manifest["source"], self.identity(epoch, 1))
        return super().receive(plan, manifest, epoch, timeout_s=30)

    def close_after_receipts(self, receipts):
        self.audit_source()  # Reject stale module owners BEFORE deregistration.
        result = super().close_after_receipts(receipts)
        result["source_checkpoint_bytes"] = 0  # Native model cold loading is separate.
        result.update(self.audit_source(), source_origin=ORIGIN)
        return result
