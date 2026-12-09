"""Serializable, actor-bound proxies for an explicitly prepared resident pilot.

No automatic planner invocation, actor kill or scheduler resource release.
Native ABI 2 transmits durations, never foreign absolute-monotonic timestamps.
"""

import asyncio
import copy
import math

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import LeaseError, require_duration_bindings
from sllm.spot.resident_handoff_adapter import ResidentHandoffAdapter
from sllm.vllm_nixl_handoff import ABI, digest


def _actor_id(actor):
    identity = getattr(actor, "_actor_id", None)
    if identity is None or not callable(getattr(identity, "hex", None)):
        raise ModelContextError("resident_proxy_actual_actor_handle_identity_required")
    return identity.hex()


class ResidentRayClient:
    def __init__(self, actor, binding):
        self.actor, self.binding = actor, copy.deepcopy(binding)
        self.role = binding["role"]
        self.client_count = 1
        self.engine_ranks_managed = list(range(len(binding["native_identities"])))
        # Local rank tokens only: native engine/socket objects never cross Ray.
        self.core_engines = list(self.engine_ranks_managed)

    async def call_utility_async(self, method, action, transaction_id, payload):
        if self.role != "source":
            raise ModelContextError("resident_proxy_single_source_rpc_only")
        return await self._call_utility_async(method, action, transaction_id, payload, engine=0)

    async def _call_utility_async(self, method, *args, engine):
        if type(engine) is not int or engine not in self.core_engines:
            raise ModelContextError("resident_proxy_rank_not_owned")
        if method == "nixl_handoff_control" and len(args) == 3:
            action, transaction, payload = args
            if transaction != self.binding["transaction_id"]:
                raise ModelContextError("resident_proxy_foreign_transaction")
            return await self.actor.resident_context_control.remote(self.binding, engine, action, payload)
        if (self.role == "target" and method == "collective_rpc"
                and args == ("resident_peer_receipt", 30, (), None)):
            return await self.actor.resident_context_weights.remote(self.binding, engine)
        raise ModelContextError("resident_proxy_generic_native_RPC_not_allowed")

    def admit(self, request, rank):
        if self.role != "target" or type(rank) is not int or rank not in self.core_engines:
            raise ModelContextError("resident_proxy_target_rank_required")
        async def call():
            return await self.actor.resident_context_admit.remote(self.binding, rank, request)
        return asyncio.create_task(call())

    async def release_native_engine(self, handoff):
        if (self.role != "source" or handoff.source is not self
                or handoff.transaction_id != self.binding["transaction_id"]
                or handoff.transaction is None or handoff.transaction.status != "committed"
                or not handoff.receipt_verified or not handoff.commit_sent):
            raise ModelContextError("resident_proxy_committed_release_owner_required")
        proof = {"receipt": handoff.receipt, "authorization": handoff.authorization,
                 "commit_ack": handoff.commit_ack, "target_weight_identities": handoff.target_weight_identities}
        # Intentionally returns source_engine_released, NOT source_released.
        # The caller still needs actual Ray actor and reservation retirement.
        return await self.actor.resident_context_release_engine.remote(self.binding, proof)


async def bind_resident_ray_handoff(source_actor, target_actor, manifest, *,
                                   source_frontend_node_id, target_frontend_node_id,
                                   model_name, timeout_s=30.0, ingress_rank=0):
    if (type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0
            or ingress_rank not in (0, 1) or type(ingress_rank) is not int
            or not source_frontend_node_id or not target_frontend_node_id):
        raise ModelContextError("resident_proxy_explicit_nodes_deadline_and_rank_required")
    actors = source_actor, target_actor
    expected_ids = [_actor_id(actor) for actor in actors]
    if expected_ids[0] == expected_ids[1]:
        raise ModelContextError("resident_proxy_source_and_target_actor_must_differ")
    replies = await asyncio.gather(*(asyncio.wait_for(actor.resident_context_open.remote(
        manifest["transaction_id"], role, manifest["model_fingerprint"], manifest["manifest_digest"]), timeout_s)
        for actor, role in zip(actors, ("source", "target"))), return_exceptions=True)
    try:
        for index, (binding, role, node) in enumerate(zip(replies, ("source", "target"),
                (source_frontend_node_id, target_frontend_node_id))):
            if isinstance(binding, BaseException):
                raise ModelContextError("resident_proxy_open_failed_no_freeze") from binding
            if (not isinstance(binding, dict) or binding.get("actor_id") != expected_ids[index]
                    or binding.get("node_id") != node or binding.get("role") != role
                    or binding.get("model_name") != model_name or binding.get("abi") != ABI
                    or binding.get("transaction_id") != manifest["transaction_id"]
                    or binding.get("manifest_digest") != manifest["manifest_digest"]
                    or binding.get("model_fingerprint") != manifest["model_fingerprint"]
                    or len(binding.get("native_identities", [])) != index + 1):
                raise ModelContextError("resident_proxy_actor_node_manifest_binding_mismatch")
        identities = [row for binding in replies for row in binding["native_identities"]]
        if len({row["gpu_uuid"] for row in identities}) != 3:
            raise ModelContextError("resident_proxy_source_target_GPU_ownership_overlaps")
        try:
            require_duration_bindings(replies)
        except LeaseError as exc:
            raise ModelContextError("resident_proxy_duration_protocol_required_before_freeze") from exc
        peer = await asyncio.wait_for(source_actor.resident_context_bind_target.remote(
            replies[0], target_actor, replies[1]), timeout_s)
        if peer != {"status": "source_target_bound", "transaction_id": manifest["transaction_id"],
                    "target_binding_digest": digest(replies[1])}:
            raise ModelContextError("resident_proxy_target_peer_not_acknowledged")
        source, target = [ResidentRayClient(actor, binding) for actor, binding in zip(actors, replies)]
        return ResidentHandoffAdapter(source, target, manifest, ingress_rank=ingress_rank)
    except BaseException as original:
        # Only discard returned, unmutated bindings. An unknown open RPC is
        # not retried and a mutated/unknown session must refuse this cleanup.
        cleanup_errors = []
        for actor, binding in zip(actors, replies):
            if isinstance(binding, dict):
                try:
                    await asyncio.wait_for(actor.resident_context_close_unmutated.remote(binding), timeout_s)
                except Exception as exc:
                    cleanup_errors.append(type(exc).__name__)
        if cleanup_errors:
            raise ModelContextError("resident_proxy_bind_failed_unmutated_cleanup_unconfirmed:"
                                    + ",".join(cleanup_errors)) from original
        raise
