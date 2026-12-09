"""Actor-local, pinned native handoff endpoints. Never a formal-ready override.

Only serializable bindings cross the Ray boundary. Engine/Core objects and the
actual source admission fence remain owned by the backend actor. Native child
shutdown is deliberately NOT acknowledged as Ray actor/resource retirement.
"""

import asyncio
import copy
import os
import uuid
from importlib.metadata import version
from types import SimpleNamespace

from sllm.backends.backend_utils import BackendStatus
from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_source_release import NativeResidentSourceRelease
from sllm.spot.resident_lease import LEASE_PROTOCOL, MAX_LEASE_S, lease_duration
from sllm.vllm_context_fence import _transaction
from sllm.vllm_nixl_handoff import ABI, KEY, digest, validate_descriptor


def actor_identity():
    import ray
    context = ray.get_runtime_context()
    actor, node = context.get_actor_id(), context.get_node_id()
    if not actor or not node:
        raise ModelContextError("resident_endpoint_requires_actual_Ray_actor_context")
    return {"actor_id": str(actor), "node_id": str(node), "pid": os.getpid()}


class ResidentBackendSession:
    def __init__(self, backend, transaction_id, role, fingerprint, manifest_digest):
        _transaction(transaction_id)
        if role not in ("source", "target") or not fingerprint or not manifest_digest:
            raise ModelContextError("resident_endpoint_explicit_role_and_manifest_required")
        if version("vllm") != "0.11.2":
            raise ModelContextError("resident_endpoint_requires_pinned_vllm_0_11_2")
        self.backend, self.engine = backend, backend.engine
        self.core = self.engine.engine_core
        self.transaction_id, self.role = transaction_id, role
        self.fingerprint, self.manifest_digest = fingerprint, manifest_digest
        self.actor = actor_identity()
        self.lock = asyncio.Lock()
        self.phase, self.binding = "opening", None
        self.export = self.authorization = self.receipt = self.commit_ack = None
        self.admitted_request = None
        self.admitted_descriptor = None
        self._release = None
        self.peer = None
        self.size = 1 if role == "source" else 2
        p = self.engine.vllm_config.parallel_config
        self.engines = tuple(self.core.core_engines)
        if ((p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1, 1, self.size)
                or self.core.client_count != 1 or len(self.engines) != self.size
                or list(self.core.engine_ranks_managed) != list(range(self.size))
                or (role == "source" and p.distributed_executor_backend != "uni")):
            raise ModelContextError("resident_endpoint_requires_local_UniProc_EP1_or_all_core_EP2")

    def _current(self, binding=None):
        p = self.engine.vllm_config.parallel_config
        if (self.backend.status != BackendStatus.RUNNING or self.backend.engine is not self.engine
                or self.engine.engine_core is not self.core or tuple(self.core.core_engines) != self.engines
                or list(self.core.engine_ranks_managed) != list(range(self.size))
                or self.core.client_count != 1
                or (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) != (1, 1, self.size)
                or actor_identity() != self.actor
                or (binding is not None and (self.binding is None or binding != self.binding))):
            raise ModelContextError("resident_endpoint_actor_engine_or_binding_changed")

    async def _native(self, rank, action, payload=None):
        return await self.core._call_utility_async("nixl_handoff_control", action,
            self.transaction_id, payload or {}, engine=self.engines[rank])

    async def open(self):
        self._current()
        rows = await asyncio.gather(*(self._native(rank, "capabilities") for rank in range(self.size)))
        self._current()
        identities = []
        for rank, row in enumerate(rows):
            if (not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id
                    or row.get("abi") != ABI or row.get("lease_protocol") != LEASE_PROTOCOL):
                raise ModelContextError("resident_endpoint_native_ABI_or_transaction_mismatch")
            identity = row.get("identity", {})
            weights = identity.get("resident_source" if self.role == "source" else "resident_weights", {})
            if (identity.get("parallel") != {"ep_size": self.size, "ep_rank": rank, "tp_size": 1, "pp_size": 1}
                    or not identity.get("engine_id") or not identity.get("gpu_uuid")
                    or weights.get("transaction_id") != self.transaction_id
                    or weights.get("model_fingerprint") != self.fingerprint
                    or weights.get("manifest_digest") != self.manifest_digest):
                raise ModelContextError("resident_endpoint_native_owner_manifest_or_geometry_mismatch")
            identities.append(copy.deepcopy(identity))
        if len({row["gpu_uuid"] for row in identities}) != self.size:
            raise ModelContextError("resident_endpoint_distinct_native_GPU_owners_required")
        self.binding = {"session_id": uuid.uuid4().hex, **self.actor, "transaction_id": self.transaction_id,
            "role": self.role, "model_name": self.backend.model_name, "model_fingerprint": self.fingerprint,
            "manifest_digest": self.manifest_digest, "native_identities": identities, "abi": ABI,
            "native_clock_domains": [copy.deepcopy(row.get("clock_domain")) for row in rows],
            "native_lease_protocols": [row["lease_protocol"] for row in rows]}
        self.phase = "bound"
        return copy.deepcopy(self.binding)

    def _rank(self, rank):
        if type(rank) is not int or not 0 <= rank < self.size:
            raise ModelContextError("resident_endpoint_rank_not_owned")

    async def control(self, binding, rank, action, payload=None):
        self._rank(rank)
        async with self.lock:
            self._current(binding)
            source_actions = {"capabilities", "freeze_export", "authorize_source_release",
                              "resume_source_after_received_abort", "prefix_content_digest"}
            target_actions = {"capabilities", "target_receipt", "commit_target", "abort_target", "prefix_content_digest"}
            if action not in (source_actions if self.role == "source" else target_actions):
                raise ModelContextError("resident_endpoint_control_not_allowed_for_role")
            if action == "freeze_export":
                lease_duration((payload or {}).get("lease_duration_s", MAX_LEASE_S))
                if self.phase != "bound":
                    raise ModelContextError("resident_endpoint_freeze_cannot_be_replayed")
                fence = admission_fence(self.core)
                async with fence.lock:
                    if fence.transaction is not None:
                        raise ModelContextError("resident_endpoint_native_source_admission_already_owned")
                    fence.transaction, fence.phase = self.transaction_id, "quiescing"
                    fence.gate.clear()
                    self.phase = "freeze_unknown"
                    result = await self._native(rank, action, payload)
                self._current(binding)
                if (result.get("status") != "source_held_exported"
                        or result.get("transaction_id") != self.transaction_id):
                    raise ModelContextError("resident_endpoint_freeze_not_acknowledged")
                self.export, self.phase, fence.phase = copy.deepcopy(result), "frozen", "frozen"
                return result
            if action == "authorize_source_release" and self.phase not in ("frozen", "authorized"):
                raise ModelContextError("resident_endpoint_source_not_frozen")
            if (action in ("commit_target", "abort_target", "target_receipt")
                    and self.admitted_request is not None and rank != self.admitted_request[0]):
                raise ModelContextError("resident_endpoint_admitted_rank_mismatch")
            if action in ("commit_target", "abort_target"):
                if (self.phase != "admitted" or self.receipt is None
                        or self.receipt.get("status") != "target_owned_received_held"
                        or (payload or {}).get("receipt_digest") != digest(self.receipt)):
                    raise ModelContextError("resident_endpoint_matching_held_receipt_required")
                self.phase = "commit_unknown" if action == "commit_target" else "abort_unknown"
            result = await self._native(rank, action, payload)
            self._current(binding)
            if action == "target_receipt":
                if result.get("status") == "target_owned_received_held" and (
                    self.admitted_descriptor is None
                    or result.get("transaction_id") != self.transaction_id
                    or result.get("descriptor_digest") != digest(self.admitted_descriptor)
                    or result.get("target_identity") != self.binding["native_identities"][rank]
                    or result.get("native_receive_success") is not True
                    or result.get("target_owned") is not True
                    or result.get("source_dependent_lease") is not False
                    or result.get("resumed_output_tokens") != 0
                ):
                    self.phase = "reconciliation_required"
                    raise ModelContextError("resident_endpoint_native_KV_receipt_not_owned")
                self.receipt = copy.deepcopy(result)
            elif action == "commit_target":
                if result != {"status": "target_committed", "transaction_id": self.transaction_id}:
                    raise ModelContextError("resident_endpoint_commit_not_acknowledged")
                self.phase, self.commit_ack = "committed", copy.deepcopy(result)
            elif action == "abort_target":
                if (result.get("status") != "target_aborted_after_native_receive"
                        or result.get("transaction_id") != self.transaction_id
                        or result.get("target_request_freed") is not True
                        or result.get("native_receive_success") is not True
                        or result.get("target_committed") is not False):
                    raise ModelContextError("resident_endpoint_abort_not_acknowledged")
                self.phase = "aborted"
            elif action == "authorize_source_release":
                if (result.get("transaction_id") != self.transaction_id
                        or result.get("status") != "source_release_authorized"
                        or result.get("receipt_digest") != digest((payload or {}).get("receipt"))):
                    raise ModelContextError("resident_endpoint_source_authorization_not_acknowledged")
                self.phase, self.authorization = "authorized", copy.deepcopy(result)
            elif action == "resume_source_after_received_abort":
                if (result.get("transaction_id") != self.transaction_id
                        or result.get("status") != "source_resumed_after_certain_abort"):
                    raise ModelContextError("resident_endpoint_resume_not_acknowledged")
                fence = admission_fence(self.core)
                fence.transaction, fence.phase = None, "open"
                fence.gate.set()
                self.phase = "aborted"
            return result

    async def weights(self, binding, rank):
        self._current(binding)
        self._rank(rank)
        if self.role != "target":
            raise ModelContextError("resident_endpoint_target_weight_query_only")
        result = await self.core._call_utility_async("collective_rpc", "resident_peer_receipt", 30, (), None,
                                                   engine=self.engines[rank])
        self._current(binding)
        return result

    def generation_kwargs(self, context, rank, request):
        self._current(self.binding)
        self._rank(rank)
        if (context is not self or self.role != "target" or self.phase not in ("admitted", "committed")
                or self.admitted_request != (rank, digest(request))):
            raise ModelContextError("resident_endpoint_generation_not_owned_by_admission")
        return {"data_parallel_rank": rank}

    async def admit(self, binding, rank, request):
        async with self.lock:
            self._current(binding)
            self._rank(rank)
            if self.role != "target" or self.phase != "bound":
                raise ModelContextError("resident_endpoint_single_target_admission_required")
            request = copy.deepcopy(request)
            descriptor = validate_descriptor(request.get("extra_args", {}).get(KEY))
            if (descriptor["transaction_id"] != self.transaction_id
                    or descriptor["model_fingerprint"] != self.fingerprint
                    or descriptor.get("weight_manifest_digest") != self.manifest_digest
                    or request.get("request_id") != descriptor["source_request_id"] + ":resident:" + self.transaction_id
                    or digest(request.get("input_tokens")) != descriptor["all_tokens_digest"]
                    or request.get("temperature") != 0 or request.get("ignore_eos") is not True
                    or not isinstance(request.get("extra_args", {}).get("kv_transfer_params"), dict)
                    or not request.get("_spotserve_committed_output_tokens")
                    or request.get("_spotserve_return_token_ids") is not True):
                raise ModelContextError("resident_endpoint_target_request_descriptor_mismatch")
            self.admitted_request = rank, digest(request)
            self.admitted_descriptor = copy.deepcopy(descriptor)
            self.phase = "admitted"
        # Do not hold the control lock while decoding: commit/abort RPCs must
        # still run concurrently in the async Ray actor.
        return await self.backend.generate(request, _resident_context=self, _resident_rank=rank)

    async def close_unmutated(self, binding):
        async with self.lock:
            self._current(binding)
            if self.phase != "bound" or self.admitted_request is not None:
                raise ModelContextError("resident_endpoint_cannot_close_mutated_session")
            if self.role == "source" and admission_fence(self.core).transaction is not None:
                raise ModelContextError("resident_endpoint_source_fence_owned_keep_session")
            self.phase = "closed_without_native_mutation"
            self.backend._resident_context_session = None
            return {"status": "unmutated_binding_closed", "transaction_id": self.transaction_id}

    async def bind_target(self, binding, target_actor, target_binding):
        async with self.lock:
            self._current(binding)
            actor_id = getattr(target_actor, "_actor_id", None)
            if (self.role != "source" or self.phase != "bound" or self.peer is not None
                    or actor_id is None or actor_id.hex() != target_binding.get("actor_id")
                    or target_binding.get("role") != "target"
                    or target_binding.get("transaction_id") != self.transaction_id
                    or target_binding.get("model_fingerprint") != self.fingerprint
                    or target_binding.get("manifest_digest") != self.manifest_digest
                    or len(target_binding.get("native_identities", [])) != 2):
                raise ModelContextError("resident_endpoint_target_peer_binding_invalid")
            self.peer = target_actor, copy.deepcopy(target_binding)
            return {"status": "source_target_bound", "transaction_id": self.transaction_id,
                    "target_binding_digest": digest(target_binding)}

    async def commit_proof(self, binding, receipt_digest):
        async with self.lock:
            self._current(binding)
            if (self.role != "target" or self.phase != "committed" or self.commit_ack is None
                    or self.receipt is None or digest(self.receipt) != receipt_digest):
                raise ModelContextError("resident_endpoint_target_commit_not_observed")
            rank = self.admitted_request[0]
            native = await self._native(rank, "capabilities")
            self._current(binding)
            if (native.get("transaction_id") != self.transaction_id or native.get("abi") != ABI
                    or native.get("identity") != self.binding["native_identities"][rank]):
                raise ModelContextError("resident_endpoint_target_native_owner_changed_after_commit")
            return {"status": "target_commit_observed", "transaction_id": self.transaction_id,
                    "binding_digest": digest(self.binding), "receipt_digest": receipt_digest,
                    "commit_ack": copy.deepcopy(self.commit_ack)}

    async def release_engine(self, binding, proof):
        async with self.lock:
            self._current(binding)
            if self.role != "source" or self.phase != "authorized" or self._release is not None:
                raise ModelContextError("resident_endpoint_source_release_not_owned")
            receipt = proof.get("receipt")
            if (proof.get("commit_ack") != {"status": "target_committed", "transaction_id": self.transaction_id}
                    or proof.get("authorization") != self.authorization
                    or self.authorization.get("receipt_digest") != digest(receipt)
                    or self.peer is None
                    or proof.get("target_weight_identities") != self.peer[1]["native_identities"]):
                raise ModelContextError("resident_endpoint_committed_release_proof_required")
            self.phase = "engine_release_unknown"
            target_actor, target_binding = self.peer
            observed = await target_actor.resident_context_commit_proof.remote(target_binding, digest(receipt))
            self._current(binding)
            if observed != {"status": "target_commit_observed", "transaction_id": self.transaction_id,
                            "binding_digest": digest(target_binding), "receipt_digest": digest(receipt),
                            "commit_ack": proof["commit_ack"]}:
                raise ModelContextError("resident_endpoint_target_commit_readback_not_acknowledged")
            handoff = SimpleNamespace(transaction_id=self.transaction_id, source=self.core,
                receipt_verified=True, commit_sent=True, transaction=SimpleNamespace(status="committed"),
                receipt=receipt, authorization=self.authorization, commit_ack=proof["commit_ack"],
                target_weight_identities=proof.get("target_weight_identities"))
            async def source_control(action, payload):
                return await self._native(0, action, payload)
            handoff.source_control = source_control
            self._release = NativeResidentSourceRelease(self.engine, handoff)
            await self._release.release(self.transaction_id)
            self.backend.status = BackendStatus.DELETING
            self.phase = "engine_released_actor_still_owned"
            return {"status": "source_engine_released", "transaction_id": self.transaction_id,
                    "binding_digest": digest(self.binding), "owned_native_process_exit_observed": True,
                    "ray_actor_retired": False, "formal_ready": False}
