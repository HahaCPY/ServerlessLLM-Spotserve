"""Real router + target-client control flow; injected Ray/native responses only."""

import asyncio
import copy
import time
from types import SimpleNamespace as NS

import pytest

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_kv_release import validate_receipts
from sllm.spot.qwen_recovery_transaction import QwenRecoveryTransaction
from sllm.spot.qwen_source_retirement import QwenRaySourceRetirement
from sllm.spot.qwen4_target_client import Qwen4TargetClient
from sllm.utils import InstanceState
from sllm.vllm_nixl_handoff import digest
from test_qwen_request_batch import Pilot as BatchPilot, FINGERPRINT, MANIFESTS


class Actor:
    def __init__(self, identity):
        self.identity = identity
        self._actor_id = NS(hex=lambda: identity)
        self.ray = None
        self.__ray_ready__ = NS(remote=self.ready)

    async def ready(self):
        if self.ray is not None:
            self.ray.get(self, timeout=.1)


class FakeRay:
    class ActorError(Exception): pass
    class GetTimeout(Exception): pass

    def __init__(self, events, pilot, decode, fault):
        self.events, self.pilot, self.decode, self.fault = events, pilot, decode, fault
        self.killed, self.removed = set(), set()
        self.exceptions = NS(RayActorError=self.ActorError, GetTimeoutError=self.GetTimeout)
        self.util = NS(remove_placement_group=self.remove, placement_group_table=self.table)

    def kill(self, actor, *, no_restart):
        assert no_restart and actor.identity not in self.killed
        self.events.append("kill:" + actor.identity)
        self.killed.add(actor.identity)
        actor.ray = self
        if actor.identity == "source-frontend":
            for rid in self.pilot.request_ids:
                self.pilot.ends[rid].set()

    def get(self, actor, *, timeout):
        if actor.identity in self.killed and self.fault != "actor_alive":
            raise self.ActorError()

    def remote(self, **options):
        assert options == dict(num_cpus=0, max_retries=0, scheduling_strategy="DEFAULT")
        async def read(group):
            await asyncio.sleep(0)
            return self.table(group)
        return lambda function: NS(remote=read)

    def remove(self, group):
        identity = group.id.hex()
        assert identity not in self.removed
        self.events.append("remove:" + identity)
        self.removed.add(identity)

    def table(self, group):
        removed = group.id.hex() in self.removed and self.fault != "PG_unknown"
        if removed and len(self.removed) == 2 and self.fault != "hold_decode":
            self.decode.set()
        return {"state": "REMOVED" if removed else "CREATED"}


class Pilot:
    async def start(self, fault=None, *, claim_requests=True):
        self.base = BatchPilot()
        await self.base.start()
        p, self.events, self.saved = self.base, [], []
        self.decode = asyncio.Event()
        actors = [Actor(name) for name in ("source-frontend", "source-core-0", "source-core-1",
                                          "source-gpu-0", "source-gpu-1")]
        p.source.backend_instance = actors[0]
        p.healthy.backend_instance, p.target.backend_instance = Actor("healthy"), Actor("target")
        if claim_requests:
            self.batch = await p.claim()
        else:
            # Construct export/admission fixture data without publishing any
            # ownership signal to the real HTTP coroutines.
            from sllm.spot.qwen_request_batch import QwenRequestBatch
            from sllm.spot.resident_request_result import ResidentRequestResult
            self.batch = QwenRequestBatch(p.router, p.source, p.target, "tx", {
                rid: ResidentRequestResult(p.router, p.router.inflight_requests[rid], p.source, p.target, "tx")
                for rid in p.request_ids})
        layout = dict(cache_layers=24, cache_dtypes=["torch.bfloat16"], layout="HND",
                      block_size=2, physical_kernel_block_size=2)
        for rank, identity in enumerate(p.identities):
            identity.update(layout)
            for export in p.reports[rank]["exports"]:
                export["source_identity"] = copy.deepcopy(identity)
        self.admissions = p.prepare(self.batch)
        identities, receipts = [], [{} for _ in range(4)]
        for rank in range(4):
            identities.append(dict(layout, engine_id=f"target-engine-{rank}", gpu_uuid=f"target-GPU-{rank}",
                parallel=dict(ep_size=4, ep_rank=rank, tp_size=1, pp_size=1), existing_weights=dict(
                    status="verified_peer_EP4_weights", transaction_id="tx", model_fingerprint=FINGERPRINT,
                    source_manifest_digests=MANIFESTS[:], peer_receipt_digest="f" * 64)))
        for rank, report in enumerate(p.reports):
            for export in report["exports"]:
                d = export["descriptor"]
                rid = self.batch.owners[d["source_request_id"]].target_request_id
                receipts[rank][rid] = dict(status="target_owned_received_held", transaction_id="tx",
                    descriptor_digest=digest(d), target_request_id=rid, target_identity=identities[rank],
                    native_receive_success=True, target_owned=True, source_dependent_lease=False,
                    resumed_output_tokens=0, computed_tokens=d["computed_tokens"],
                    target_block_ids=[1000 + b for b in d["source_block_ids"]])
        self.payload = dict(source_reports=p.reports, target_identities=identities,
                            receipts_by_rank=receipts, model_fingerprint=FINGERPRINT)
        self.proof = validate_receipts(p.reports, identities, receipts, "tx", FINGERPRINT)
        self.tasks = {}
        for rid in p.request_ids:
            async def complete(rid=rid):
                await self.decode.wait()
                return p.response(self.admissions[rid], rid)
            self.tasks[rid] = asyncio.create_task(complete())
            p.tasks.append(self.tasks[rid])
        async def rpc(method, action, transaction, payload, *, engine):
            self.events.append(f"{action}:{engine}")
            if action == "commit" and engine == 2 and fault == "commit_unknown":
                raise TimeoutError("native_commit_ACK_lost")
            status = {"prepare_commit": "target_commit_prepared", "commit": "target_committed",
                      "progress": "target_progress"}[action]
            result = dict(status=status, transaction_id=transaction, dp_rank=engine,
                          receipt_digests={rid: digest(row) for rid, row in receipts[engine].items()})
            if action == "progress":
                result["output_tokens"] = {rid: 1 for rid in receipts[engine]}
            return result
        async def wake(data): self.events.append("native_wake")
        stats = asyncio.create_task(asyncio.Event().wait())
        p.tasks.append(stats)
        client = NS(client_count=1, engine_ranks_managed=list(range(4)), core_engines=list(range(4)),
                    _call_utility_async=rpc, _ensure_stats_update_task=lambda: None,
                    resources=NS(stats_update_task=stats), first_req_send_socket=NS(send=wake))
        self.target = Qwen4TargetClient(client, "tx", ep_size=4)
        self.ray = FakeRay(self.events, p, self.decode, fault)
        groups = [NS(id=NS(hex=lambda rank=rank: f"source-PG-{rank}")) for rank in range(2)]
        self.retirement = QwenRaySourceRetirement(self.ray, actors[0], actors, groups,
            gpu_actor_ids=["source-gpu-0", "source-gpu-1"], core_actor_ids=["source-core-0", "source-core-1"],
            protected_actor_ids=["healthy", "target"], protected_pg_ids=["healthy-PG", "target-PG"])
        p.router.model_loading_scheduler = NS(_get_worker_nodes=True)
        async def workers(*args):
            if fault == "route_epoch": p.router._resident_route_epoch = 9
            if fault == "target_replaced": p.target.backend_instance = Actor("replacement")
            return {f"worker-{rank}": {"state": "ready"} for rank in range(8)}
        p.router._call_backend_method = workers
        original = p.router._publish_qwen_recovery_target
        async def publish(*args, **kwargs):
            result = await original(*args, **kwargs)
            self.events.append("router_published")
            return result
        p.router._publish_qwen_recovery_target = publish
        async def authorize(payload):
            self.events.append("source_permits")
            return [dict(status="source_retirement_permitted", transaction_id="tx", dp_rank=rank,
                         receipt_set_digest=self.proof, source_snapshot_digest=p.reports[rank]["snapshot_digest"],
                         actor_death_verified=False) for rank in range(1 if fault == "permit_missing" else 2)]
        def save(row):
            self.saved.append(copy.deepcopy(row))
            if fault == "journal" and row["phase"] == "target_commit_unknown":
                raise OSError("phase_journal_unavailable")
        self.tx = QwenRecoveryTransaction(p.router, self.batch, self.target, self.retirement,
                                          authorize_source=authorize, save=save)

    async def run(self, timeout=2):
        return await self.tx.run(self.payload, self.tasks, notice_deadline=time.monotonic() + timeout)

    async def cleanup(self):
        self.decode.set()
        if self.tx.result_task is not None:
            await asyncio.gather(self.tx.result_task, return_exceptions=True)
        await self.base.cleanup()


@pytest.fixture
def pilot(): return Pilot()


@pytest.mark.asyncio
async def test_ACK_commit_local_route_actor_PG_retirement_and_original_HTTP(pilot):
    await pilot.start()
    try:
        p = pilot.base
        backend_config, resources = copy.deepcopy(p.router.backend_config), copy.deepcopy(p.router.resource_requirements)
        result = await pilot.run()
        assert result["status"] == "source_retired" and result["formal_ready"] is False
        assert pilot.events.index("source_permits") < pilot.events.index("commit:0")
        assert pilot.events.index("commit:3") < pilot.events.index("router_published")
        assert pilot.events.index("router_published") < pilot.events.index("kill:source-frontend")
        assert pilot.events.index("kill:source-gpu-1") < pilot.events.index("remove:source-PG-0")
        assert set(p.router.ready_inference_instances) == {"healthy", "target"}
        assert p.router.ready_inference_instances["healthy"] is p.healthy and p.healthy.ready
        assert p.router.backend_config == backend_config and p.router.resource_requirements == resources
        assert p.source.state == InstanceState.DEAD and not p.router.deleting_inference_instances
        assert not p.router._reparallelization_execution_active
        assert all(row["success"] for row in await pilot.tx.wait_results(timeout_s=1))
        for rid in p.request_ids: assert (await p.http[rid])["id"] == rid
        assert p.target.concurrency == 0 and p.healthy.concurrency == 1
        assert not p.http["unaffected"].done() and len(p.calls) == 4
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("fault", ["permit_missing", "commit_unknown", "route_epoch", "journal", "target_replaced"])
@pytest.mark.asyncio
async def test_missing_unknown_or_unrecorded_ACK_never_kills_source(pilot, fault):
    await pilot.start(fault)
    try:
        with pytest.raises((ModelContextError, TimeoutError, OSError, ValueError)):
            await pilot.run()
        assert not pilot.ray.killed and not pilot.ray.removed
        assert pilot.tx.phase == "reconciliation_required_no_retry_keep_ownership"
        assert pilot.base.healthy.ready and not pilot.base.source.ready
        assert all(not task.cancelled() for task in pilot.tasks.values())
        for rid in pilot.base.request_ids:
            assert "no_replay" in (await asyncio.wait_for(pilot.base.http[rid], 1))["error"]
        if fault in ("permit_missing", "journal"):
            assert not pilot.target.commit_dispatched
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("fault", ["actor_alive", "PG_unknown"])
@pytest.mark.asyncio
async def test_destructive_requests_are_once_and_unobserved_death_is_not_success(pilot, fault):
    await pilot.start(fault)
    try:
        with pytest.raises(TimeoutError): await pilot.run(.1)
        assert len(pilot.ray.killed) == 5
        assert len([event for event in pilot.events if event.startswith("kill:")]) == 5
        assert pilot.base.router.deleting_inference_instances["source"] is pilot.base.source
        assert pilot.base.source.state != InstanceState.DEAD
        assert pilot.base.healthy.ready and "target" in pilot.base.router.ready_inference_instances
        if fault == "actor_alive": assert not pilot.ray.removed
        with pytest.raises(ModelContextError, match="single_use"):
            await pilot.retirement.run("tx", deadline=time.monotonic()+1, receipt_set_digest=pilot.proof)
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_bad_held_receipt_stops_before_any_commit_or_retirement(pilot):
    await pilot.start()
    try:
        row = next(iter(pilot.payload["receipts_by_rank"][0].values()))
        row["source_dependent_lease"] = True
        with pytest.raises(ModelContextError): await pilot.run()
        assert not pilot.events and not pilot.ray.killed
        assert pilot.base.healthy.ready
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_decode_timeout_never_cancels_committed_target_or_refunds_live_slots(pilot):
    await pilot.start("hold_decode")
    try:
        await pilot.run()
        with pytest.raises(TimeoutError): await pilot.tx.wait_results(timeout_s=.01)
        assert pilot.base.target.concurrency == 3
        assert all(not task.done() for task in pilot.tasks.values())
        pilot.decode.set()
        assert all(row["success"] for row in await pilot.tx.wait_results(timeout_s=1))
        assert pilot.base.target.concurrency == 0
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_original_notice_deadline_is_not_restarted(pilot):
    await pilot.start()
    try:
        with pytest.raises(ModelContextError, match="original_30s_deadline"):
            await pilot.tx.run(pilot.payload, pilot.tasks, notice_deadline=time.monotonic() - .1)
        assert not pilot.events and not pilot.ray.killed
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_source_inventory_cannot_include_protected_or_missing_owned_resources(pilot):
    await pilot.start()
    try:
        original = pilot.retirement
        for fault in ("protected_actor", "protected_PG", "missing_core"):
            actors = original.actors if fault != "missing_core" else original.actors[:-1]
            protected_actors = ["healthy", "target", "source-gpu-0"] if fault == "protected_actor" else ["healthy", "target"]
            protected_groups = ["source-PG-0"] if fault == "protected_PG" else ["healthy-PG"]
            with pytest.raises(ModelContextError, match="disjoint_source_ownership"):
                QwenRaySourceRetirement(pilot.ray, original.source_actor, actors, original.groups,
                    gpu_actor_ids=original.gpu_actor_ids, core_actor_ids=original.core_actor_ids,
                    protected_actor_ids=protected_actors, protected_pg_ids=protected_groups)
        assert not pilot.ray.killed and not pilot.ray.removed
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_incomplete_retirement_receipt_does_not_mark_source_dead(pilot):
    await pilot.start()
    try:
        original = pilot.retirement.run
        async def incomplete(*args, **kwargs):
            report = await original(*args, **kwargs)
            report["removed_pg_ids"].pop()
            return report
        pilot.retirement.run = incomplete
        with pytest.raises(ModelContextError, match="exact_source_actor_PG_death_proof"):
            await pilot.run()
        assert pilot.base.source.state != InstanceState.DEAD
        assert pilot.base.router.deleting_inference_instances["source"] is pilot.base.source
        assert pilot.base.healthy.ready
    finally:
        await pilot.cleanup()
