"""Actor-local Qwen EP2/peer-EP4 serving endpoints; no engine objects on wire.

The frontend owns the native fence, registration, admissions and commit client.
RPC callers receive duration budgets, never another process's monotonic clock.
No endpoint retries a mutating operation or resumes an uncertain source.
"""

import asyncio
import copy
from importlib.metadata import version
import time
import uuid

from sllm.backends.backend_utils import BackendStatus
from sllm.backends.resident_context import actor_identity
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen4_source_fence import Qwen4SourceFence
from sllm.spot.qwen4_target_client import Qwen4TargetClient
from sllm.vllm_context_fence import _transaction
from sllm.vllm_nixl_handoff import KEY, digest, validate_descriptor


def require(condition, reason):
    if not condition:
        raise ModelContextError("qwen_backend_" + reason)


def worker_resources(worker):
    """Called in the actual GPU actor, not reconstructed from names/IPs."""
    import ray
    from sllm.vllm_nixl_handoff import worker_identity
    context = ray.get_runtime_context()
    return dict(actor=context.current_actor, actor_id=str(context.get_actor_id()),
                ray_node_id=str(context.get_node_id()), identity=worker_identity(worker),
                pg=worker.vllm_config.parallel_config.placement_group)


def collect_KV_inventory(worker, transaction):
    from sllm.vllm_qwen4_target import collect_target_inventory
    return collect_target_inventory(worker, transaction)


class QwenBackendSession:
    def __init__(self, backend, transaction, role):
        _transaction(transaction)
        require(version("vllm") == "0.11.2", "pinned_vllm_required")
        require(role in ("source", "target"), "explicit_role_required")
        self.backend, self.engine = backend, backend.engine
        self.core = self.engine.engine_core
        self.transaction, self.role = transaction, role
        self.size = 2 if role == "source" else 4
        self.actor, self.engines = actor_identity(), tuple(self.core.core_engines)
        self.binding = dict(session_id=uuid.uuid4().hex, **self.actor,
                            transaction_id=transaction, role=role, size=self.size,
                            model_name=backend.model_name,
                            batch_size=self.engine.vllm_config.scheduler_config.max_num_seqs)
        self.phase, self.tasks, self.admissions = "bound", {}, {}
        self.lock = asyncio.Lock()
        self._current()

    def _current(self, binding=None):
        p = self.engine.vllm_config.parallel_config
        flags = self.engine.vllm_config.additional_config or {}
        flag = "spotserve_qwen4_ep2_source" if self.role == "source" else "spotserve_qwen_ep4_peer_target"
        require(self.backend.status == BackendStatus.RUNNING and self.backend.engine is self.engine
                and self.engine.engine_core is self.core and actor_identity() == self.actor
                and (binding is None or binding == self.binding)
                and tuple(self.core.core_engines) == self.engines
                and self.core.client_count == 1 and len(self.engines) == self.size
                and list(self.core.engine_ranks_managed) == list(range(self.size))
                and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) == (1, 1, self.size)
                and flags.get(flag) is True, "actor_engine_geometry_or_binding_changed")

    async def _all(self, method, *args):
        self._current()
        rows = await asyncio.gather(*(self.core._call_utility_async(method, *args, engine=engine)
                                      for engine in self.engines))
        self._current()
        return rows

    async def workers(self, method, *args):
        rows = await self._all("collective_rpc", method, 30, args, {})
        require(all(isinstance(row, list) and len(row) == 1 for row in rows), "one_GPU_actor_per_core_required")
        return [row[0] for row in rows]

    async def resources(self):
        self._current()
        manager = self.core.resources.engine_manager
        actors = tuple(manager.local_engine_actors) + tuple(manager.remote_engine_actors)
        groups = tuple(manager.created_placement_groups)
        require(len(actors) == len(groups) == self.size, "owned_core_manager_inventory_required")
        rows = await self.workers(worker_resources)
        require(all(row["identity"]["parallel"] == dict(ep_size=self.size, ep_rank=rank, tp_size=1, pp_size=1)
                    and row["pg"].id.hex() == groups[rank].id.hex()
                    and row["actor"]._actor_id.hex() == row["actor_id"]
                    for rank, row in enumerate(rows))
                and len({row["actor_id"] for row in rows}) == self.size
                and len({row["identity"]["gpu_uuid"] for row in rows}) == self.size,
                "GPU_actor_rank_or_PG_ownership_mismatch")
        return dict(binding=copy.deepcopy(self.binding), cores=actors, groups=groups, workers=rows)

    async def controls(self, action, payloads):
        method = "qwen4_source_control" if self.role == "source" else "qwen4_target_control"
        require(len(payloads) == self.size, "all_rank_payloads_required")
        rows = await asyncio.gather(*(self.core._call_utility_async(method, action, self.transaction,
            payloads[rank], engine=engine) for rank, engine in enumerate(self.engines)))
        self._current()
        require(all(row.get("transaction_id") == self.transaction and type(row.get("dp_rank")) is int
                    and row["dp_rank"] == rank for rank, row in enumerate(rows)), "native_rank_or_transaction_changed")
        return rows

    async def command(self, binding, action, payload, duration_s):
        require(type(duration_s) in (int, float) and 0 < duration_s <= 30, "bounded_duration_required")
        async with self.lock:
            self._current(binding)
            return await asyncio.wait_for(self._command(action, copy.deepcopy(payload), duration_s), duration_s)

    async def _command(self, action, payload, duration):
        # Mark uncertainty BEFORE each mutating await. A lost reply is not a retry permit.
        if action == "inventory" and self.phase == "bound":
            return await self.resources()
        if action == "close_unmutated" and self.phase == "bound":
            self.phase = "closed"
            self.backend._qwen_recovery_session = None
            return dict(status="unmutated_binding_closed", transaction_id=self.transaction)
        if self.role == "source":
            if action == "pause" and self.phase == "bound":
                self.phase = "pause_unknown"
                self.source_deadline = time.monotonic() + duration
                self.fence = Qwen4SourceFence(self.core, self.transaction, timeout_s=duration)
                result = await self.fence.pause()
                self.phase = "paused"
                return result
            if action == "publish" and self.phase == "paused":
                self.phase = "publication_unknown"
                # A frozen core permits only named source controls. Publication
                # runs inside that control, never a generic frozen utility RPC.
                rows = await self.controls("publish_weights", [payload] * 2)
                self.manifests = [row["manifest"] for row in rows]
                identities = await self.controls("peer_identity", [{}, {}])
                self.phase = "published"
                return dict(manifests=self.manifests, identities=[row["identity"] for row in identities])
            if action == "freeze" and self.phase == "published":
                self.phase = "freeze_unknown"
                left = min(duration, self.source_deadline - time.monotonic())
                require(left > 0, "freeze_deadline_expired")
                self.reports = await self.controls("export_requests", [dict(lease_duration_s=left)] * 2)
                self.phase = "frozen"
                return copy.deepcopy(self.reports)
            if action == "authorize" and self.phase == "frozen":
                require(payload["source_reports"] == self.reports, "source_export_ownership_changed")
                self.phase = "permit_unknown"
                result = await self.controls("authorize_EP4_received_retirement", [payload] * 2)
                self.phase = "permitted"
                return result
        else:
            if action == "register" and self.phase == "bound":
                self.phase = "registration_unknown"
                inventories = await self.workers(collect_KV_inventory, self.transaction)
                exports = [export for report in payload["source_reports"] for export in report["exports"]]
                # Stable assignment, exact coverage; all ranks participate even when empty.
                self.exports = {digest(row["descriptor"]): (row["source_identity"]["parallel"]["ep_rank"], row)
                                for row in exports}
                require(len(self.exports) == len(exports), "duplicate_exports")
                rows = await self.controls("register", [dict(worker_inventory=inventories[rank],
                    source_manifest_digests=payload["source_manifest_digests"],
                    exports=[row for assigned, row in self.exports.values() if assigned == rank]) for rank in range(4)])
                require(all(row.get("status") == "target_registered" for row in rows), "registration_ACK_required")
                self.phase = "registered"
                return [row["identity"] for row in rows]
            if action == "receipts" and self.phase == "registered":
                return await self.controls("receipts", [{} for _ in range(4)])
            if action == "commit" and self.phase == "registered":
                require(set(self.admissions) == set(self.exports), "all_export_admissions_required")
                self.phase = "commit_unknown"
                self.target_client = Qwen4TargetClient(self.core, self.transaction, ep_size=4)
                result = await self.target_client.commit_and_observe(payload["receipts_by_rank"], timeout_s=duration)
                self.phase = "committed"
                return result
        raise ModelContextError("qwen_backend_action_or_phase_not_allowed_no_retry")

    async def admit(self, binding, request):
        async with self.lock:
            self._current(binding)
            descriptor = validate_descriptor(request.get("extra_args", {}).get(KEY))
            key = digest(descriptor)
            require(self.role == "target" and self.phase == "registered" and key in self.exports
                    and key not in self.admissions and descriptor["transaction_id"] == self.transaction,
                    "exact_single_registered_admission_required")
            rank, export = self.exports[key]
            require(descriptor == export["descriptor"]
                    and request["extra_args"]["kv_transfer_params"] == export["kv_transfer_params"],
                    "registered_descriptor_or_transport_changed")
            self.admissions[key] = rank, digest(request)
        return await self.backend.generate(copy.deepcopy(request), _qwen_context=self, _qwen_rank=rank)

    def generation_kwargs(self, request, rank):
        self._current()
        key = digest(request.get("extra_args", {}).get(KEY))
        require(self.admissions.get(key) == (rank, digest(request)), "generation_not_owned_by_admission")
        return dict(data_parallel_rank=rank)
