"""Actual router HTTP coroutines, injected backend replies; no native/GPU pass."""

import asyncio
import copy

import pytest

from sllm.routers.roundrobin_router import RoundRobinRouter
from sllm.spot.resident_request_result import ResidentRequestError
from sllm.spot.resident_lease import LEASE_PROTOCOL
from sllm.utils import InstanceHandle, InstanceState
from sllm.vllm_nixl_handoff import KEY, digest


FINGERPRINT = "c" * 64
MANIFESTS = ["a" * 64, "b" * 64]


class Pilot:
    async def start(self, count=3, changes=None, ranks=None):
        self.router = RoundRobinRouter("m", {"num_gpus": 2}, "vllm", {},
            {"recovery_policy": "generated_token_replay", "max_retries": 3})
        self.router.running = True
        self.metrics, self.calls, self.tasks, self.ends, self.started = [], [], [], {}, {}
        self.router._emit_metric = self.metrics.append
        def handle(name, nodes):
            return InstanceHandle(name, 16, len(nodes), node_id=nodes[0], member_node_ids=nodes,
                backend_instance=object(), ready=True, state=InstanceState.READY)
        self.source = handle("source", ["worker-0", "worker-1"])
        self.healthy = handle("healthy", ["worker-2", "worker-3"])
        self.target = handle("target", ["worker-4", "worker-5", "worker-6", "worker-7"])
        self.router.ready_inference_instances = {"source": self.source, "healthy": self.healthy}
        allocation = 0
        async def allocate():
            nonlocal allocation
            target = self.source if allocation < count else self.healthy
            allocation += 1
            assert await target.add_requests(1)
            return target.instance_id, target
        async def backend(instance, request, action, **kwargs):
            rid = request["request_id"]
            self.calls.append((instance.instance_id, rid))
            self.started[rid].set()
            await self.ends[rid].wait()
            entry = self.router.inflight_requests.get(rid, {})
            if instance is self.source and entry.get("resident_result_owner") is not None:
                raise RuntimeError("source_teardown_must_not_escape_to_original_HTTP")
            return {"id": rid, "ordinary_source_result": True}
        self.router._allocate_instance_for_request = allocate
        self.router._call_backend = backend
        self.request_ids = [f"request-{i}" for i in range(count)]
        self.http = {}
        for rid in [*self.request_ids, "unaffected"]:
            self.started[rid], self.ends[rid] = asyncio.Event(), asyncio.Event()
            request = dict(request_id=rid, model="m", messages=[{"role": "user", "content": rid}],
                           temperature=0.0, ignore_eos=True, max_tokens=5,
                           _spotserve_return_token_ids=True)
            request.update((changes or {}).get(rid, {}))
            task = asyncio.create_task(self.router.inference(request, "generate"))
            self.http[rid] = task
            self.tasks.append(task)
            await asyncio.wait_for(self.started[rid].wait(), 1)
        self.identities = [{"engine_id": f"source-engine-{rank}", "gpu_uuid": f"source-GPU-{rank}",
            "parallel": dict(ep_size=2, ep_rank=rank, tp_size=1, pp_size=1),
            "qwen_peer_source": dict(transaction_id="tx", model_fingerprint=FINGERPRINT,
                manifest_digest=MANIFESTS[rank], owner=f"source-owner-{rank}",
                gpu_uuid=f"source-GPU-{rank}", ep_rank=rank)} for rank in range(2)]
        self.prompts, self.prefixes = {}, {}
        snapshots = [[], []]
        for index, rid in enumerate(self.request_ids):
            self.prompts[rid], self.prefixes[rid] = [10 + index, 20 + index], list(range(30, 31 + index % 3))
            tokens = self.prompts[rid] + self.prefixes[rid]
            computed = len(tokens) - 1
            blocks = list(range(100 * index, 100 * index + (computed + 1) // 2))
            snapshots[(ranks or {}).get(rid, index % 2)].append(dict(
                request_id=rid, all_token_ids=tokens, output_token_ids=self.prefixes[rid],
                num_computed_tokens=computed, pending_token_ids=tokens[computed:], kv_block_ids=[blocks]))
        self.reports = []
        for rank, rows in enumerate(snapshots):
            snapshot_hash = digest({"requests": rows, "fixture_rank": rank})
            exports = []
            for row in rows:
                tokens, computed = row["all_token_ids"], row["num_computed_tokens"]
                descriptor = dict(transaction_id="tx", source_engine_id=self.identities[rank]["engine_id"],
                    source_request_id=row["request_id"], source_gpu_uuid=self.identities[rank]["gpu_uuid"],
                    snapshot_digest=snapshot_hash, all_tokens_digest=digest(tokens),
                    computed_prefix_digest=digest(tokens[:computed]), model_fingerprint=FINGERPRINT,
                    computed_tokens=computed, all_tokens_count=len(tokens),
                    source_block_ids=row["kv_block_ids"][0], block_size=2,
                    lease_protocol=LEASE_PROTOCOL, lease_duration_s=30.0,
                    weight_manifest_digest=MANIFESTS[rank])
                exports.append(dict(descriptor=descriptor, source_identity=copy.deepcopy(self.identities[rank]),
                    request_snapshot=copy.deepcopy(row), kv_transfer_params=dict(do_remote_prefill=True,
                        remote_engine_id=descriptor["source_engine_id"], remote_request_id=row["request_id"],
                        remote_block_ids=row["kv_block_ids"][0], remote_num_tokens=computed)))
            self.reports.append(dict(status="source_held_exported", transaction_id="tx", ep_size=2,
                dp_rank=rank, snapshot_digest=snapshot_hash, request_count=len(exports), exports=exports))
        self.source.ready = False
        # The real controller must keep this lock throughout the transaction.
        await self.router._reparallelization_lock.acquire()

    async def claim(self, ids=None):
        return await self.router._claim_qwen_recovery_requests(
            self.source, self.target, "tx", self.request_ids if ids is None else ids)

    def prepare(self, batch, reports=None):
        return batch.prepare_admissions(self.reports if reports is None else reports,
            source_identities=self.identities, source_manifest_digests=MANIFESTS,
            model_fingerprint=FINGERPRINT)

    def response(self, admission, rid):
        tokens = self.prefixes[rid] + list(range(50, 50 + admission["max_tokens"]))
        return {"id": admission["request_id"], "model": "m", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "decoded full output"},
                         "finish_reason": "length", "logprobs": None}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7},
            "_spotserve_token_ids": tokens, "_spotserve_prompt_token_ids": self.prompts[rid]}

    async def cleanup(self):
        for event in self.ends.values():
            event.set()
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await asyncio.gather(*list(getattr(self.router, "_resident_pending_source_calls", set())),
                             return_exceptions=True)
        if self.router._reparallelization_lock.locked():
            self.router._reparallelization_lock.release()


@pytest.fixture
def pilot():
    return Pilot()


@pytest.mark.asyncio
async def test_concurrent_original_chat_HTTP_returns_target_once_healthy_EP2_untouched(pilot):
    await pilot.start()
    try:
        originals = {rid: copy.deepcopy(pilot.router.inflight_requests[rid]["request_data"])
                     for rid in pilot.request_ids}
        healthy_entry = pilot.router.inflight_requests["unaffected"]
        batch = await pilot.claim()
        admissions = pilot.prepare(batch)
        for rid in reversed(pilot.request_ids):
            request = admissions[rid]
            assert "messages" not in request
            assert request["input_tokens"] == pilot.prompts[rid] + pilot.prefixes[rid]
            assert request["max_tokens"] == 5 - len(pilot.prefixes[rid])
            assert request["extra_args"][KEY]["source_request_id"] == rid
            assert batch.owners[rid].entry["request_data"] == originals[rid]
            # Outer native commit/publication are deliberately NOT simulated as
            # GPU success. Test only the frontend result delivery after them.
            pilot.ends[rid].set()
            batch.complete(rid, pilot.response(request, rid))
            result = await asyncio.wait_for(pilot.http[rid], 1)
            assert result["id"] == rid and result["usage"]["completion_tokens"] == 5
        assert len(pilot.calls) == 4  # Three source calls and one healthy, no retry.
        assert pilot.source.concurrency == 0 and pilot.target.concurrency == 0
        assert pilot.healthy.concurrency == pilot.router.request_count == 1
        assert pilot.router.inflight_requests["unaffected"] is healthy_entry
        assert healthy_entry.get("resident_result_owner") is None and pilot.healthy.ready
        assert not pilot.http["unaffected"].done()
        pilot.ends["unaffected"].set()
        assert (await pilot.http["unaffected"])["ordinary_source_result"] is True
        assert pilot.router.inflight_requests == {} and pilot.router.request_count == 0
        assert all(row.get("retry_count", 0) == 0 for row in pilot.metrics)
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("changes", [{"stream": True}, {"n": 2}, {"temperature": 1},
    {"messages": [{"role": "user", "content": ["multimodal"]}]},
    {"extra_args": {"foreign": True}}, {"input_tokens": [1, 2]}])
@pytest.mark.asyncio
async def test_one_unsupported_request_cannot_partially_claim_the_batch(pilot, changes):
    await pilot.start(changes={"request-1": changes})
    try:
        with pytest.raises(ResidentRequestError, match="greedy_nonstream"):
            await pilot.claim()
        for rid in pilot.request_ids:
            entry = pilot.router.inflight_requests[rid]
            assert entry.get("resident_result_owner") is None
            assert not entry["resident_claim_signal"].is_set()
        assert pilot.healthy.ready and not pilot.source.ready
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("ids", [["request-0"], ["request-0", "request-0"],
                               ["request-0", "request-1", "unaffected"]])
@pytest.mark.asyncio
async def test_only_the_exact_affected_instance_request_set_can_be_claimed(pilot, ids):
    await pilot.start()
    try:
        with pytest.raises(ResidentRequestError):
            await pilot.claim(ids)
        assert all(entry.get("resident_result_owner") is None
                   for entry in pilot.router.inflight_requests.values())
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "prefix", "provenance", "transaction",
                                     "blocks", "params", "empty_rank"])
@pytest.mark.asyncio
async def test_invalid_export_set_never_partially_prepares_or_recomputes(pilot, mutation):
    await pilot.start()
    try:
        batch = await pilot.claim()
        reports = copy.deepcopy(pilot.reports)
        export = reports[1]["exports"][0]  # Other rank validates first.
        if mutation == "missing":
            reports[1]["exports"].clear()
            reports[1]["request_count"] = 0
        if mutation == "duplicate":
            reports[1]["exports"] = [copy.deepcopy(reports[0]["exports"][0])]
        if mutation == "prefix": export["request_snapshot"]["output_token_ids"] = [999]
        if mutation == "provenance": export["descriptor"]["weight_manifest_digest"] = "d" * 64
        if mutation == "transaction": export["descriptor"]["transaction_id"] = "other-tx"
        if mutation == "blocks": export["request_snapshot"]["kv_block_ids"] = [[999]]
        if mutation == "params": export["kv_transfer_params"]["do_remote_prefill"] = False
        if mutation == "empty_rank": reports = reports[:1]
        with pytest.raises(ResidentRequestError):
            pilot.prepare(batch, reports)
        assert batch.phase == "claimed"
        assert all(owner.prefix is None and owner.export_digest is None for owner in batch.owners.values())
        assert not pilot.source.ready and pilot.healthy.ready
        assert len(pilot.calls) == 4
        batch.fail("unknown_export_outcome")
        for rid in pilot.request_ids:
            assert "no_replay" in (await asyncio.wait_for(pilot.http[rid], 1))["error"]
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_idle_source_rank_still_reports_and_prompt_is_not_retokenized(pilot):
    await pilot.start(ranks={f"request-{i}": 0 for i in range(3)})
    try:
        assert pilot.reports[1]["request_count"] == 0
        batch = await pilot.claim()
        admissions = pilot.prepare(batch)
        assert set(admissions) == set(pilot.request_ids)
        assert [batch.owners[rid].request["input_tokens"] for rid in pilot.request_ids] == [
            pilot.prompts[rid] for rid in pilot.request_ids]
        batch.fail("test_ends_without_native_commit")
        for rid in pilot.request_ids:
            assert "no_replay" in (await pilot.http[rid])["error"]
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_failure_is_terminal_no_source_or_target_cancellation_and_no_healthy_claim(pilot):
    await pilot.start()
    try:
        batch = await pilot.claim()
        tasks = [pilot.router.inflight_requests[rid]["backend_task"] for rid in pilot.request_ids]
        batch.fail("native_commit_reply_unknown")
        for rid in pilot.request_ids:
            assert "no_replay" in (await asyncio.wait_for(pilot.http[rid], 1))["error"]
        assert all(not task.done() and not task.cancelled() for task in tasks)
        assert not pilot.source.ready and pilot.healthy.ready
        assert len(pilot.router._resident_pending_source_calls) == 3
        assert not pilot.http["unaffected"].done() and len(pilot.calls) == 4
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_bad_response_fails_only_its_HTTP_no_retry_or_double_delivery(pilot):
    await pilot.start()
    try:
        batch = await pilot.claim()
        admissions = pilot.prepare(batch)
        bad = pilot.response(admissions["request-0"], "request-0")
        bad["_spotserve_token_ids"][0] = 999
        with pytest.raises(ResidentRequestError, match="identity_prefix_completion"):
            batch.complete("request-0", bad)
        assert "no_replay" in (await asyncio.wait_for(pilot.http["request-0"], 1))["error"]
        for rid in pilot.request_ids[1:]:
            good = pilot.response(admissions[rid], rid)
            batch.complete(rid, good)
            assert (await pilot.http[rid])["id"] == rid
            with pytest.raises(ResidentRequestError, match="already_resolved"):
                batch.complete(rid, good)
        assert len(pilot.calls) == 4
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_client_disconnect_does_not_cancel_other_owners_or_detached_source(pilot):
    await pilot.start()
    try:
        batch = await pilot.claim()
        source_task = batch.owners["request-0"].entry["backend_task"]
        pilot.http["request-0"].cancel()
        with pytest.raises(asyncio.CancelledError):
            await pilot.http["request-0"]
        assert batch.owners["request-0"].client_detached
        assert not source_task.done()
        admissions = pilot.prepare(batch)
        for rid in pilot.request_ids:
            batch.complete(rid, pilot.response(admissions[rid], rid))
        for rid in pilot.request_ids[1:]:
            assert (await pilot.http[rid])["id"] == rid
        assert pilot.healthy.ready and len(pilot.calls) == 4
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_claim_and_preparation_are_single_use(pilot):
    await pilot.start()
    try:
        batch = await pilot.claim()
        with pytest.raises(ResidentRequestError, match="claimed"):
            await pilot.claim()
        pilot.prepare(batch)
        with pytest.raises(ResidentRequestError, match="single_use"):
            pilot.prepare(batch)
        batch.fail("end_without_native_transaction")
        for rid in pilot.request_ids:
            await pilot.http[rid]
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("invalid", ["source_open", "target_routed", "planner_unlocked", "overlap"])
@pytest.mark.asyncio
async def test_router_rejects_unowned_or_nonisolated_prepared_transaction(pilot, invalid):
    await pilot.start()
    try:
        if invalid == "source_open": pilot.source.ready = True
        if invalid == "target_routed": pilot.router.ready_inference_instances["target"] = pilot.target
        if invalid == "planner_unlocked": pilot.router._reparallelization_lock.release()
        if invalid == "overlap": pilot.target.member_node_ids[0] = "worker-0"
        with pytest.raises(ResidentRequestError, match="prepared_unrouted_EP4"):
            await pilot.claim()
        assert all(entry.get("resident_result_owner") is None
                   for entry in pilot.router.inflight_requests.values())
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_malformed_target_message_does_not_leave_original_HTTP_hanging(pilot):
    await pilot.start()
    try:
        batch = await pilot.claim()
        admissions = pilot.prepare(batch)
        response = pilot.response(admissions["request-0"], "request-0")
        response["choices"][0]["message"] = None
        with pytest.raises(ResidentRequestError, match="malformed_target_response"):
            batch.complete("request-0", response)
        assert "no_replay" in (await asyncio.wait_for(pilot.http["request-0"], 1))["error"]
        batch.fail("end_without_native_transaction")
        for rid in pilot.request_ids[1:]:
            await pilot.http[rid]
        assert len(pilot.calls) == 4
    finally:
        await pilot.cleanup()
