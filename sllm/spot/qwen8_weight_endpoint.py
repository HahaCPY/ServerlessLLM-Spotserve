"""Actor/worker-local ownership for the opt-in weight staging transport.

This is a transport endpoint, not permission to freeze or resize an engine.
The serving adapter must first prove native source quiescence and retain it
through KV commit. The synthetic Ray canary has immutable tensors, no engine.
Only ordinary bindings/manifests/receipts cross the actor boundary.
"""

import copy
import os
import uuid

from sllm.spot.model_context import ModelContextError, RequiredShard, Shard, WeightReceipt
from sllm.vllm_qwen8_weight_stage import Qwen8WeightPublisher, Qwen8WeightReceiver, _plan_digest


def native_identity(owner, device):
    import ray
    import torch

    if not ray.is_initialized():
        raise ModelContextError("weight_endpoint_requires_existing_Ray_actor_no_auto_init")
    context = ray.get_runtime_context()
    actor, node = str(context.get_actor_id() or ""), str(context.get_node_id() or "")
    if (not actor or not node or context.get_assigned_resources().get("GPU") != 1
            or torch.cuda.device_count() != 1
            or str(torch.cuda.get_device_properties(device).uuid) != owner.device_identity):
        raise ModelContextError("weight_endpoint_requires_actual_one_GPU_actor_identity")
    return {"actor_id": actor, "ray_node_id": node, "pid": os.getpid(),
            "owner": owner.owner_id, "gpu_uuid": owner.device_identity}


def receipt_from_wire(value):
    try:
        value = copy.deepcopy(value)
        target = value.pop("target")
        spec = target.pop("shard")
        spec["shape"] = tuple(spec["shape"])
        return WeightReceipt(target=RequiredShard(shard=Shard(**spec), **target), **value)
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelContextError("weight_endpoint_invalid_serialized_weight_receipt") from exc


class Qwen8WeightEndpoint:
    """Single-use transaction binding; uncertain results never become retries."""

    def __init__(self, owner, device, role, *, _identity=native_identity,
                 _publisher=Qwen8WeightPublisher, _receiver=Qwen8WeightReceiver):
        if role not in ("source", "target"):
            raise ModelContextError("weight_endpoint_explicit_role_required")
        self.owner, self.device, self.role = owner, device, role
        self.identity_fn, self.publisher_factory, self.receiver_factory = _identity, _publisher, _receiver
        self.actor = copy.deepcopy(_identity(owner, device))
        self.binding, self.transport, self.transition = None, None, None
        self.phase, self.candidate_signature = "new", None

    def _current(self, binding=None):
        if self.identity_fn(self.owner, self.device) != self.actor:
            raise ModelContextError("weight_endpoint_native_actor_owner_or_GPU_replaced")
        if binding is not None and (self.binding is None or binding != self.binding):
            raise ModelContextError("weight_endpoint_foreign_transaction_binding")

    def bind(self, transition, evidence, report):
        self._current()
        if self.phase != "new":
            raise ModelContextError("weight_endpoint_bind_cannot_be_replayed")
        transition.verify_before_staging(evidence, report)
        actor = self.actor
        match = next((row for row in evidence["workers"] if row["owner"] == self.owner.owner_id), None)
        if match is None or (match["ray_node_id"], match["gpu_uuid"]) != (actor["ray_node_id"], actor["gpu_uuid"]):
            raise ModelContextError("weight_endpoint_evidence_does_not_match_native_actor")
        allowed = ({row[1] for row in transition.source_bindings} if self.role == "source"
                   else {owner for _, owner in transition.target_assignment})
        if self.owner.owner_id not in allowed:
            raise ModelContextError("weight_endpoint_cannot_claim_unaffected_instance_or_unselected_worker")
        self.transition = transition
        self.binding = {**actor, "session_id": uuid.uuid4().hex, "role": self.role,
            "transaction_id": transition.plan.transaction_id, "topology_epoch": transition.topology_epoch,
            "plan_digest": _plan_digest(transition)}
        self.phase = "bound"
        return copy.deepcopy(self.binding)

    def _observed(self, evidence, report):
        self.transition.verify_before_staging(evidence, report)

    def publish(self, binding, evidence, report):
        self._current(binding)
        if self.role != "source" or self.phase != "bound":
            raise ModelContextError("weight_endpoint_source_publication_requires_new_owned_binding")
        self._observed(evidence, report)
        self.phase = "publishing_unknown"
        try:
            # Retain the object before registration can partially succeed.
            self.transport = self.publisher_factory(self.transition, evidence, report, self.owner,
                                                    self.actor["ray_node_id"], self.device)
            value = self.transport.publish()
            self._current(binding)
            self.phase = "published"
            return value
        except BaseException:
            self.phase = "reconciliation_required"
            raise

    def _candidate_storages(self):
        if self.transport is None or self.role != "target":
            return ()
        rows = {}
        tensors = [self.transport.targets[m.target.shard.name] for m in self.transport.moves if m.mode != "retain"]
        tensors += [buffers["expert_map"] for buffers in self.transport.buffers.values()]
        for tensor in tensors:
            storage = tensor.untyped_storage()
            rows[storage.data_ptr()] = (storage.data_ptr(), storage.nbytes(), str(tensor.device))
        return tuple(sorted(rows.values()))

    def owned_candidate_bytes(self):
        if self.phase in ("prepared", "staging_unknown", "staged", "reconciliation_required") and self.role == "target":
            current = self._candidate_storages()
            if current != self.candidate_signature:
                raise ModelContextError("weight_endpoint_owned_candidate_storage_changed")
            return sum(row[1] for row in current)
        return 0

    def prepare(self, binding, evidence, report):
        self._current(binding)
        if self.role != "target" or self.phase != "bound":
            raise ModelContextError("weight_endpoint_target_prepare_requires_new_owned_binding")
        self._observed(evidence, report)
        self.phase = "preparing_unknown"
        try:
            self.transport = self.receiver_factory(self.transition, evidence, report, self.owner,
                                                   self.actor["ray_node_id"], self.device)
            value = self.transport.prepare()
            self.candidate_signature = self._candidate_storages()
            self._current(binding)
            self.phase = "prepared"
            return dict(value, binding=copy.deepcopy(self.binding), owned_candidate_bytes=self.owned_candidate_bytes())
        except BaseException:
            self.phase = "reconciliation_required"
            raise

    def stage(self, binding, evidence, report, manifests, remaining_s):
        self._current(binding)
        if self.role != "target" or self.phase != "prepared":
            raise ModelContextError("weight_endpoint_stage_requires_owned_prepared_target_no_replay")
        # Evidence budgets include only verified candidate storage already owned
        # by each endpoint, avoiding a second charge for the same allocation.
        self.owned_candidate_bytes()
        self._observed(evidence, report)
        self.phase = "staging_unknown"
        try:
            result = self.transport.stage(manifests, timeout_s=remaining_s)
            self._current(binding)
            if result.get("status") != "staged" or result.get("owner") != self.owner.owner_id:
                raise ModelContextError("weight_endpoint_native_stage_not_acknowledged")
            self.phase = "staged"
            return dict(result, binding=copy.deepcopy(self.binding))
        except BaseException:
            self.phase = "reconciliation_required"
            raise

    def close_publication(self, binding, wire_receipts):
        self._current(binding)
        if self.role != "source" or self.phase != "published":
            raise ModelContextError("weight_endpoint_close_requires_published_source")
        receipts = [receipt_from_wire(row) for row in wire_receipts]
        self.phase = "closing_unknown"
        try:
            result = self.transport.close_after_peer_receipts(receipts)
            self._current(binding)
            self.phase = "closed_source_still_pinned"
            return result
        except BaseException:
            self.phase = "reconciliation_required"
            raise

    def discard(self, binding):
        self._current(binding)
        if self.role != "target" or self.phase not in ("prepared", "staged"):
            raise ModelContextError("weight_endpoint_cannot_discard_unknown_or_unowned_transfer")
        self.owned_candidate_bytes()
        self.phase = "discarding_unknown"
        try:
            result = self.transport.discard()
            self._current(binding)
            self.phase = "discarded"
            return result
        except BaseException:
            self.phase = "reconciliation_required"
            raise
