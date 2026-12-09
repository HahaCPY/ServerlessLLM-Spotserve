"""Actual endpoints/controller/accounting; injected native and Ray execution.

No cluster, CUDA, timing/performance or remote-image compatibility claim.
"""

import ast
import asyncio
import contextvars
import copy
from pathlib import Path
import time
from types import SimpleNamespace as NS

import pytest

import sllm.backends.qwen_recovery as native
import sllm.spot.qwen_recovery_runtime as runtime
from sllm.backends.backend_utils import BackendStatus
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_recovery_accounting import prepare, release
from sllm.spot.qwen_recovery_config import configure
from sllm.vllm_nixl_handoff import digest
from test_qwen_recovery_transaction import Pilot as TransactionPilot, Actor
from test_qwen_request_batch import FINGERPRINT, MANIFESTS
from test_resident_transition_planner import profile


ROOT = Path(__file__).resolve().parents[2]
CURRENT = contextvars.ContextVar("injected_native_actor")


def backend_class():
    tree = ast.parse((ROOT / "sllm/backends/vllm_backend.py").read_text())
    backend = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "VllmBackend")
    methods = [node for node in backend.body if isinstance(node, ast.AsyncFunctionDef)
               and node.name.startswith("qwen_recovery_")]
    tree = ast.Module(body=[ast.ClassDef(name="Backend", bases=[], keywords=[],
                                       body=methods, decorator_list=[])], type_ignores=[])
    namespace = dict(asyncio=asyncio, BackendStatus=BackendStatus)
    exec(compile(ast.fix_missing_locations(tree), "<actual backend endpoints>", "exec"), namespace)
    return namespace["Backend"]


Backend = backend_class()


class WireActor(Actor):
    def __init__(self, identity, backend, node):
        super().__init__(identity)
        self.backend, self.node = backend, node

    def __getattr__(self, method):
        async def remote(*args):
            token = CURRENT.set(dict(actor_id=self.identity, node_id=self.node, pid=10))
            try:
                return await getattr(self.backend, method)(*args)
            finally:
                CURRENT.reset(token)
        return NS(remote=remote)


class BindingPilot:
    async def start(self, monkeypatch, tmp_path, fault=None):
        self.pilot = TransactionPilot()
        await self.pilot.start(claim_requests=False)
        old, self.events = self.pilot, self.pilot.events
        p = old.base
        # All original HTTP coroutines are unclaimed until the runtime binds
        # its exact native target; the older pilot supplies only receipt data.
        p.source.node_allocations = {node: 1 for node in p.source.worker_node_ids()}
        p.healthy.node_allocations = {node: 1 for node in p.healthy.worker_node_ids()}
        self.workers = {f"worker-{rank}": dict(total_gpu=1, free_gpu=int(rank >= 4),
            state="preempting" if rank == 0 else "ready", ray_node_id=f"worker-{rank}") for rank in range(8)}
        self.scheduler = NS(metadata_lock=asyncio.Lock(), worker_nodes=self.workers,
            model_instance={"m": {}}, model_instance_resources={"m": {}}, _get_worker_nodes=True)
        self.reservation("source", ["worker-0", "worker-1"])
        self.reservation("healthy", ["worker-2", "worker-3"])
        monkeypatch.setattr(native, "actor_identity", lambda: dict(CURRENT.get()))
        monkeypatch.setattr(native, "version", lambda package: "0.11.2")
        class Fence:
            def __init__(self, core, transaction, timeout_s): self.core = core
            async def pause(inner):
                self.events.append("native_pause")
                self.paused = True
                return dict(status="source_frozen")
        monkeypatch.setattr(native, "Qwen4SourceFence", Fence)
        self.paused = False
        self.actors = {}
        for role, size, start in (("source", 2, 0), ("healthy", 2, 2), ("target", 4, 4)):
            backend = Backend()
            backend.status, backend.model_name = BackendStatus.RUNNING, "m"
            backend._qwen_recovery_session, backend._qwen_recovery_lock = None, asyncio.Lock()
            cores = [Actor(f"{role}-core-{rank}") for rank in range(size)]
            gpus = [Actor(f"{role}-gpu-{rank}") for rank in range(size)]
            groups = [NS(id=NS(hex=lambda role=role, rank=rank: f"{role}-PG-{rank}")) for rank in range(size)]
            flag = "spotserve_qwen_ep4_peer_target" if role == "target" else "spotserve_qwen4_ep2_source"
            identities = (p.identities if role == "source" else old.payload["target_identities"] if role == "target"
                          else [dict(parallel=dict(ep_size=2, ep_rank=rank, tp_size=1, pp_size=1),
                                     gpu_uuid=f"healthy-GPU-{rank}") for rank in range(2)])
            async def rpc(method, *args, engine, role=role, size=size, start=start, cores=cores,
                          gpus=gpus, groups=groups, identities=identities):
                rank = engine
                if method == "collective_rpc":
                    function = args[0]
                    if function is native.worker_resources:
                        return [dict(actor=gpus[rank], actor_id=gpus[rank].identity,
                            ray_node_id=f"worker-{start+rank}", identity=copy.deepcopy(identities[rank]), pg=groups[rank])]
                    assert function is native.collect_KV_inventory
                    return [dict(rank=rank)]
                action, tx, payload = args
                self.events.append(f"{role}:{action}:{rank}")
                if role == "source":
                    if action == "publish_weights":
                        assert self.paused
                        return dict(transaction_id=tx, dp_rank=rank, manifest=dict(manifest_digest=MANIFESTS[rank]))
                    if action == "peer_identity":
                        return dict(transaction_id=tx, dp_rank=rank, identity=copy.deepcopy(p.identities[rank]))
                    if action == "export_requests": return copy.deepcopy(p.reports[rank])
                    assert action == "authorize_EP4_received_retirement"
                    return dict(transaction_id=tx, dp_rank=rank, status="source_retirement_permitted",
                        receipt_set_digest=old.proof, source_snapshot_digest=p.reports[rank]["snapshot_digest"],
                        actor_death_verified=False)
                assert role == "target"
                if action == "register":
                    return dict(transaction_id=tx, dp_rank=rank, status="target_registered",
                                identity=copy.deepcopy(identities[rank]))
                rows = old.payload["receipts_by_rank"][rank]
                if action == "receipts":
                    if fault == "receive_timeout": await asyncio.Event().wait()
                    return dict(transaction_id=tx, dp_rank=rank, status="received_held", receipts=rows)
                result = dict(transaction_id=tx, dp_rank=rank,
                    receipt_digests={rid: digest(receipt) for rid, receipt in rows.items()})
                result["status"] = {"prepare_commit": "target_commit_prepared", "commit": "target_committed",
                                    "progress": "target_progress"}[action]
                if action == "progress": result["output_tokens"] = {rid: 1 for rid in rows}
                return result
            async def wake(data): self.events.append("native_wake")
            stats = asyncio.create_task(asyncio.Event().wait())
            p.tasks.append(stats)
            core = NS(client_count=1, core_engines=list(range(size)), engine_ranks_managed=list(range(size)),
                resources=NS(engine_manager=NS(local_engine_actors=cores[:1], remote_engine_actors=cores[1:],
                    created_placement_groups=groups), stats_update_task=stats),
                _call_utility_async=rpc, _ensure_stats_update_task=lambda: None,
                first_req_send_socket=NS(send=wake))
            backend.engine = NS(engine_core=core, vllm_config=NS(additional_config={flag: True},
                parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=size),
                scheduler_config=NS(max_num_seqs=16)))
            async def generate(request, *, _qwen_context, _qwen_rank):
                assert _qwen_context.generation_kwargs(request, _qwen_rank) == dict(data_parallel_rank=_qwen_rank)
                await old.decode.wait()
                rid = request["request_id"].split(":resident:")[0]
                return p.response(request, rid)
            backend.generate = generate
            self.actors[role] = WireActor(role + "-frontend", backend, f"worker-{start}")
        p.source.backend_instance, p.healthy.backend_instance = self.actors["source"], self.actors["healthy"]
        # FakeRay preserves the existing CPU retirement/decode semantics.
        monkeypatch.setattr(runtime, "__import__", lambda name: old.ray, raising=False)
        monkeypatch.setattr(runtime, "worker_placement_options", lambda node: {})
        class Start:
            def options(inner, **options): return inner
            async def remote(inner, identity, backend, model, config, startup):
                assert config["spotserve_qwen_recovery"]["role"] == "target"
                async def initialized(): return None
                self.actors["target"].backend.init_backend = initialized
                return self.actors["target"]
        monkeypatch.setattr(runtime, "start_instance", Start())
        async def scheduler_call(scheduler, method, *args, **kwargs):
            if method == "_get_worker_nodes": return copy.deepcopy(self.workers)
            if method == "allocate_distributed_resource":
                model, instance, resources, nodes, exact = args
                assert exact
                self.reservation(instance, nodes)
                for node in nodes: self.workers[node]["free_gpu"] = 0
                return dict(node_id=nodes[0], target_node_ids=nodes, node_allocations={node: 1 for node in nodes})
            if method == "prepare_qwen_recovery_reservation": return await prepare(scheduler, *args)
            assert method == "release_qwen_recovery_reservation"
            if fault == "release_ACK_lost":
                await release(scheduler, *args)
                raise TimeoutError("release_ACK_lost")
            return await release(scheduler, *args)
        p.router.model_loading_scheduler = self.scheduler
        p.router._call_backend_method = scheduler_call
        self.policy = dict(fingerprint=FINGERPRINT, config_sha256="d"*64, evidence_dir=str(tmp_path))
        self.deadline = time.monotonic() + (.15 if fault == "receive_timeout" else 2)
        self.runtime = None
        # Round-robin rank assignment must match the held native receipts.
        p.request_ids[:] = sorted(p.request_ids)

    def reservation(self, instance, nodes):
        self.scheduler.model_instance["m"][instance] = nodes[0]
        self.scheduler.model_instance_resources["m"][instance] = dict(node_id=nodes[0],
            num_gpus=len(nodes), distributed=True, node_allocations={node: 1 for node in nodes})

    async def run(self):
        self.runtime = runtime.QwenRecoveryRuntime(self.pilot.base.router, self.pilot.base.source,
                                                   self.policy, "tx", self.deadline)
        return await self.runtime.run(self.workers, dict(selection_policy="spotserve_algorithm1",
            arrival_rate_req_s=1, disable_logical_expert_placement=True), dict(backend="vllm",
            backend_capability={"supported_configs": [profile(3), profile(4)]}), "tx")

    async def via_router(self):
        p = self.pilot.base
        p.source._qwen_notice_deadline = self.deadline
        p.router.enable_reparallelization = True
        p.router.backend_config.update(spotserve_qwen_recovery=self.policy,
            spotserve_backend_capability={"supported_configs": [profile(3), profile(4)]})
        p.router.reparallelization_config.update(selection_policy="spotserve_algorithm1",
            arrival_rate_req_s=1, disable_logical_expert_placement=True)
        async def snapshot(): return copy.deepcopy(self.workers)
        async def metadata(matches): return {}
        p.router._snapshot_reparallelization_worker_nodes = snapshot
        p.router._reparallelization_runtime_metadata_snapshot = metadata
        try:
            return await p.router._replan_after_spot_event_serialized("preempt", "worker-0", "source",
                [p.source], spot_event_id="tx")
        finally:
            self.runtime = p.router._last_qwen_recovery

    async def cleanup(self):
        self.pilot.decode.set()
        if self.runtime is not None and self.runtime.tx is not None and self.runtime.tx.result_task is not None:
            await asyncio.gather(self.runtime.tx.result_task, return_exceptions=True)
        tasks = {} if self.runtime is None else self.runtime.target_tasks
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
        await self.pilot.cleanup()


@pytest.mark.asyncio
async def test_actual_endpoints_planner_native_control_route_and_scheduler_release(monkeypatch, tmp_path):
    pilot = BindingPilot()
    await pilot.start(monkeypatch, tmp_path)
    try:
        result = await pilot.via_router()
        assert result["execution"]["scheduler_reservation_release_verified"] is True
        assert result["execution"]["formal_ready"] is False
        assert set(pilot.scheduler.model_instance["m"]) == {"healthy", "qwen-recovery-tx"}
        assert pilot.workers["worker-0"]["state"] == "preempting"
        assert pilot.workers["worker-0"]["free_gpu"] == 1
        assert pilot.workers["worker-2"]["free_gpu"] == 0
        assert pilot.events.index("native_pause") < pilot.events.index("source:publish_weights:0")
        assert all(row["success"] for row in await pilot.runtime.tx.wait_results(timeout_s=1))
        for rid in pilot.pilot.base.request_ids:
            response = await asyncio.wait_for(pilot.pilot.base.http[rid], .2)
            assert response["id"] == rid and "error" not in response
        assert not pilot.pilot.base.http["unaffected"].done()
        assert len(pilot.pilot.base.calls) == 4
        assert pilot.actors["healthy"].backend._qwen_recovery_session is None
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("fault", ["receive_timeout", "release_ACK_lost"])
@pytest.mark.asyncio
async def test_uncertain_native_or_scheduler_ACK_never_retries_or_replays(monkeypatch, tmp_path, fault):
    pilot = BindingPilot()
    await pilot.start(monkeypatch, tmp_path, fault)
    try:
        with pytest.raises((TimeoutError, ModelContextError)): await pilot.run()
        assert pilot.runtime.phase == "reconciliation_required_no_retry_keep_ownership"
        assert pilot.pilot.base.router._qwen_recovery_owner is pilot.runtime
        if fault == "receive_timeout":
            assert not pilot.pilot.ray.killed
            assert "source" in pilot.scheduler.model_instance["m"]
        else:
            assert len(pilot.pilot.ray.killed) == 5
        assert all(not task.cancelled() for task in pilot.runtime.target_tasks.values())
    finally:
        await pilot.cleanup()


def test_configuration_does_not_opt_in_existing_treatments(tmp_path):
    assert configure({"data_parallel_size": 2}) == {"data_parallel_size": 2}
    policy = dict(fingerprint=FINGERPRINT, config_sha256="d"*64, evidence_dir=str(tmp_path))
    base = dict(spotserve_qwen_recovery=policy, data_parallel_backend="ray", data_parallel_size=2,
                enable_expert_parallel=True, enforce_eager=True)
    config = configure(base)
    assert config["kv_transfer_config"]["kv_connector"] == "SpotServeNixlConnector"
    assert config["additional_config"]["spotserve_qwen4_ep2_source"] is True
    with pytest.raises(ModelContextError): configure(dict(base, data_parallel_size=3))
