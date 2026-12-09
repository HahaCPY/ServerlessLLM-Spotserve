"""Real router HTTP coroutine + fake native transport. No GPU/Ray cluster."""

import asyncio
import copy
from contextlib import suppress
from types import SimpleNamespace as NS

import pytest

from sllm.routers.roundrobin_router import RoundRobinRouter
from sllm.spot.resident_request_result import ResidentRequestError
from sllm.spot.resident_router_transaction import ResidentRouterTransaction
from sllm.spot.reparallelization import ParallelPlan
from sllm.spot.vllm_deployment_adapter import VllmDeployment
from sllm.utils import InstanceHandle, InstanceState
from sllm.vllm_nixl_handoff import KEY, digest
from test_resident_handoff_adapter import ResidentHandoffAdapterTests


class Pilot:
    async def setup(self, *, failure=None, deferred_decode=False, source_finishes=False):
        helper, self.cleanups = ResidentHandoffAdapterTests(), []
        helper.addAsyncCleanup = self.cleanups.append
        self.handoff, _, self.events, native = await helper.build(failure)
        self.native = native
        self.started, self.source_end, self.decode_end = (asyncio.Event() for _ in range(3))
        self.tasks, self.calls, self.admissions, self.metrics = [], [], [], []
        self.router = RoundRobinRouter("m", {"num_gpus": 1}, "vllm", {},
                                       {"recovery_policy": "generated_token_replay", "max_retries": 3})
        self.router.running = True
        self.router._emit_metric = self.metrics.append
        self.source = InstanceHandle("source", 4, 1, node_id="node-0", backend_instance=object(),
                                     ready=True, state=InstanceState.READY, concurrency=1)
        self.target = InstanceHandle("target", 4, 2, node_id="node-2", member_node_ids=["node-2", "node-3"],
                                     backend_instance=object(), ready=True, state=InstanceState.READY)
        old = ParallelPlan("m", "vllm", 1, num_gpus=1, data_parallel_size=1,
                           enable_expert_parallel=True, target_nodes=["node-0"])
        new = ParallelPlan("m", "vllm", 1, num_gpus=2, data_parallel_size=2,
                           enable_expert_parallel=True, target_nodes=["node-2", "node-3"])
        a = VllmDeployment(old, {"source": self.source}, {}, {"num_gpus": 1})
        b = VllmDeployment(new, {"target": self.target},
                           {"load_format": "spotserve_resident_peer"}, {"num_gpus": 2})
        self.route = ResidentRouterTransaction(self.router, a, b, self.handoff)
        self.router.ready_inference_instances = {"source": self.source}
        self.router.vllm_deployment_adapter = NS()
        async def workers():
            return {node: {"state": "ready"} for node in new.target_nodes}
        self.router.model_loading_scheduler = NS(_get_worker_nodes=NS(remote=workers))

        async def allocate():
            if self.calls:
                assert await self.source.add_requests(1)
            self.calls.append("allocate")
            return "source", self.source
        async def backend(*args, **kwargs):
            self.calls.append("source_generate")
            self.started.set()
            await self.source_end.wait()
            if source_finishes:
                return {"id": "http-r", "ordinary_source_result": True}
            raise RuntimeError("source_engine_closed_after_native_handoff")
        self.router._allocate_instance_for_request = allocate
        self.router._call_backend = backend
        source_rpc, target_rpc = self.handoff.source.call_utility_async, self.handoff.target._call_utility_async
        self.descriptor = None
        async def source_control(method, action, tx, payload):
            if action == "authorize_source_release":
                self.events.append(action)
                return {"status": "source_release_authorized", "transaction_id": tx,
                        "receipt_digest": digest(self.handoff.receipt)}
            result = await source_rpc(method, action, tx, payload)
            if action == "freeze_export":
                self.descriptor = result["descriptor"]
                self.descriptor.update(source_request_id="http-r", all_tokens_count=3, computed_tokens=2,
                    all_tokens_digest=digest([1, 2, 9]), computed_prefix_digest=digest([1, 2]))
                result.update(snapshot={"requests": [{"request_id": "http-r",
                    "all_token_ids": [1, 2, 9], "output_token_ids": [9],
                    "num_computed_tokens": 2, "pending_token_ids": [9]}]}, kv_transfer_params={"native": True})
                self.descriptor["snapshot_digest"] = digest(result["snapshot"])
            return result
        async def target_control(method, *args, engine):
            result = await target_rpc(method, *args, engine=engine)
            if method == "nixl_handoff_control" and args[0] == "target_receipt":
                result["descriptor_digest"] = digest(self.descriptor)
                result["computed_tokens"] = 2
            return result
        self.handoff.source.call_utility_async = source_control
        self.handoff.target._call_utility_async = target_control

        async def release(tx):
            self.source_end.set()
            if not deferred_decode:
                self.decode_end.set()
            return await native["release_source"](tx)
        self.release = release

    def admit(self, request, rank):
        self.admissions.append(copy.deepcopy(request))
        async def complete():
            await self.decode_end.wait()
            tokens = request["_spotserve_committed_output_tokens"] + [10, 11, 12]
            return {"id": request["request_id"], "model": "m", "object": "chat.completion", "created": 1,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "decoded full tokens"},
                             "finish_reason": "length", "logprobs": None}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
                "_spotserve_token_ids": tokens, "_spotserve_prompt_token_ids": [1, 2]}
        task = asyncio.create_task(complete())
        self.tasks.append(task)
        return task

    async def start_http(self, **changes):
        request = dict(request_id="http-r", model="m", input_tokens=[1, 2], max_tokens=4,
                       temperature=0, ignore_eos=True)
        request.update(changes)
        self.http = asyncio.create_task(self.router.inference(request, "generate"))
        self.tasks.append(self.http)
        await self.started.wait()
        return self.http

    async def run(self, **changes):
        kwargs = dict(request_id="http-r", result_timeout_s=1,
                      notice_deadline=self.native["notice_deadline"], admit_target=self.admit,
                      physical_release=self.release)
        kwargs.update(changes)
        return await self.route.run_for_request(**kwargs)

    async def cleanup(self):
        self.source_end.set()
        self.decode_end.set()
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for cleanup in reversed(self.cleanups):
            await cleanup()
        pending = self.router._resident_pending_source_calls if hasattr(self.router, "_resident_pending_source_calls") else set()
        await asyncio.gather(*list(pending), return_exceptions=True)
        task = getattr(self.route, "_slot_cleanup_task", None)
        if task is not None:
            await task


@pytest.fixture
def pilot():
    return Pilot()


@pytest.mark.asyncio
async def test_original_http_returns_target_once_no_source_error_or_replay(pilot):
    await pilot.setup()
    try:
        http = await pilot.start_http()
        result = await pilot.run()
        response = await http
        assert response["id"] == "http-r"
        assert response["choices"][0]["message"]["content"] == "decoded full tokens"
        assert "_spotserve_token_ids" not in response
        assert response["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}
        assert pilot.calls == ["allocate", "source_generate"]
        request = pilot.admissions[0]
        assert request["input_tokens"] == [1, 2, 9]
        assert request["max_tokens"] == 3
        assert request["_spotserve_committed_output_tokens"] == [9]
        assert request["extra_args"][KEY] == pilot.descriptor
        assert result["request_result"] == "target_completed_original_HTTP_owned"
        assert result["formal_ready"] is False
        assert pilot.source.concurrency == pilot.target.concurrency == pilot.router.request_count == 0
        assert pilot.router.inflight_requests == {}
        event = next(row for row in pilot.metrics if row.get("type") == "request")
        assert event["retry_count"] == event["failed_attempts"] == 0
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_commit_unknown_http_fails_without_waiting_for_source_or_retry(pilot):
    await pilot.setup(failure="commit_timeout")
    try:
        http = await pilot.start_http()
        with pytest.raises(TimeoutError, match="sent_but_reply_unknown"):
            await pilot.run()
        assert await asyncio.wait_for(http, 1) == {"error": "resident_request_handoff_failed_no_replay"}
        assert pilot.calls == ["allocate", "source_generate"]
        assert not pilot.source_end.is_set()
        assert pilot.target.concurrency == 1  # unknown native owner: do not free capacity
        assert not pilot.source.ready
        assert pilot.router._resident_pending_source_calls
        assert pilot.route.phase == "reconciliation_required"
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("mutation", ["id", "prefix", "usage", "budget", "error", "partial"])
@pytest.mark.asyncio
async def test_bad_target_response_is_terminal_no_replay(pilot, mutation):
    await pilot.setup()
    ordinary = pilot.admit
    def bad(request, rank):
        task = ordinary(request, rank)
        async def changed():
            result = await task
            if mutation == "id": result["id"] = "foreign"
            if mutation == "prefix": result["_spotserve_token_ids"][0] = 99
            if mutation == "usage": result["usage"]["completion_tokens"] = 3
            if mutation == "budget": result["_spotserve_token_ids"].append(13)
            if mutation == "error": result["error"] = "target failed"
            if mutation == "partial": result["choices"][0]["finish_reason"] = None
            return result
        wrapped = asyncio.create_task(changed())
        pilot.tasks.append(wrapped)
        return wrapped
    try:
        http = await pilot.start_http()
        with pytest.raises(ResidentRequestError, match="identity_prefix_completion"):
            await pilot.run(admit_target=bad)
        assert "no_replay" in (await http)["error"]
        assert pilot.calls == ["allocate", "source_generate"]
        assert pilot.target.concurrency == 0
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("changes", [{"stream": True}, {"n": 2}, {"temperature": 1},
                                     {"input_tokens": None}, {"messages": []}])
@pytest.mark.asyncio
async def test_unsupported_http_unchanged_before_freeze(pilot, changes):
    await pilot.setup(source_finishes=True)
    try:
        http = await pilot.start_http(**changes)
        with pytest.raises(ResidentRequestError, match="only_explicit_token"):
            await pilot.run()
        assert pilot.route.phase == "new"
        assert pilot.source.ready and pilot.target.concurrency == 0
        assert "freeze_export" not in pilot.events
        pilot.source_end.set()
        assert (await http)["ordinary_source_result"] is True
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_result_timeout_does_not_cancel_native_decode_or_free_live_slot(pilot):
    await pilot.setup(deferred_decode=True)
    try:
        http = await pilot.start_http()
        with pytest.raises(TimeoutError):
            await pilot.run(result_timeout_s=.01)
        assert "no_replay" in (await http)["error"]
        assert pilot.target.concurrency == 1
        assert not pilot.handoff.target_task.cancelled()
        pilot.decode_end.set()
        await pilot.route._slot_cleanup_task
        assert pilot.target.concurrency == 0
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_client_disconnect_does_not_cancel_claim_or_transaction(pilot):
    await pilot.setup(deferred_decode=True)
    try:
        http = await pilot.start_http()
        run = asyncio.create_task(pilot.run())
        pilot.tasks.append(run)
        async with asyncio.timeout(1):
            while pilot.route.phase != "released":
                await asyncio.sleep(0)
        http.cancel()
        with suppress(asyncio.CancelledError):
            await http
        assert not pilot.route.request_result.outcome.cancelled()
        assert pilot.target.concurrency == 1
        pilot.decode_end.set()
        assert (await run)["request_result"] == "target_completed_original_HTTP_owned"
        assert pilot.target.concurrency == 0
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_completed_request_cannot_be_claimed_or_duplicate_steal_entry(pilot):
    await pilot.setup(source_finishes=True)
    try:
        http = await pilot.start_http()
        entry = pilot.router.inflight_requests["http-r"]
        duplicate = asyncio.create_task(pilot.router.inference(copy.deepcopy(entry["request_data"]), "generate"))
        pilot.tasks.append(duplicate)
        assert "already_has_live" in (await duplicate)["error"]
        assert pilot.router.inflight_requests["http-r"] is entry
        pilot.source_end.set()
        await http
        assert pilot.source.concurrency == 0
        with pytest.raises(ResidentRequestError, match="one_owned_live"):
            await pilot.run()
        assert "freeze_export" not in pilot.events
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_preflight_failure_returns_original_source_result_without_freeze(pilot):
    await pilot.setup(source_finishes=True)
    original = pilot.handoff.target._call_utility_async
    async def bad_capabilities(method, *args, engine):
        result = await original(method, *args, engine=engine)
        if args[0] == "capabilities":
            result["transaction_id"] = "foreign"
        return result
    pilot.handoff.target._call_utility_async = bad_capabilities
    try:
        http = await pilot.start_http()
        with pytest.raises(RuntimeError, match="capability_transaction"):
            await pilot.run()
        assert pilot.route.phase == "aborted_source_route_restored"
        assert pilot.source.ready and pilot.target.concurrency == 0
        assert "freeze_export" not in pilot.events
        pilot.source_end.set()
        assert (await http)["ordinary_source_result"] is True
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_certain_abort_uses_original_source_and_releases_target_slot(pilot):
    await pilot.setup(source_finishes=True)
    srpc, trpc = pilot.handoff.source.call_utility_async, pilot.handoff.target._call_utility_async
    async def source_rpc(method, action, tx, payload):
        if action == "resume_source_after_received_abort":
            return {"status": "source_resumed_after_certain_abort", "transaction_id": tx}
        return await srpc(method, action, tx, payload)
    async def target_rpc(method, *args, engine):
        if method == "nixl_handoff_control" and args[0] == "abort_target":
            return {"status": "target_aborted_after_native_receive", "transaction_id": "txn",
                    "descriptor_digest": digest(pilot.descriptor), "native_receive_success": True,
                    "target_request_freed": True, "target_committed": False}
        return await trpc(method, *args, engine=engine)
    async def audit(_handoff):
        raise ValueError("injected_content_failure")
    pilot.handoff.source.call_utility_async = source_rpc
    pilot.handoff.target._call_utility_async = target_rpc
    try:
        http = await pilot.start_http()
        with pytest.raises(ValueError, match="injected_content_failure"):
            await pilot.run(audit_KV_content=audit)
        assert pilot.route.phase == "aborted_source_route_restored"
        assert pilot.source.ready and pilot.target.concurrency == 0
        assert pilot.handoff.target_task.cancelled()
        assert "release_source" not in pilot.events
        pilot.source_end.set()
        assert (await http)["ordinary_source_result"] is True
    finally:
        await pilot.cleanup()


@pytest.mark.parametrize("changed", ["source_id", "prefix", "budget", "computed_prefix", "pending"])
@pytest.mark.asyncio
async def test_bad_export_never_admits_target_or_falls_back_to_recompute(pilot, changed):
    await pilot.setup()
    original = pilot.handoff.source.call_utility_async
    async def source_rpc(method, action, tx, payload):
        result = await original(method, action, tx, payload)
        if action == "freeze_export":
            row = result["snapshot"]["requests"][0]
            if changed == "source_id": row["request_id"] = "other-http"
            if changed == "prefix": row["all_token_ids"] = [1, 2, 99]
            if changed == "budget": row["output_token_ids"] = [9, 10, 11, 12]
            if changed == "computed_prefix": result["descriptor"]["computed_prefix_digest"] = "foreign"
            if changed == "pending": row["pending_token_ids"] = []
        return result
    pilot.handoff.source.call_utility_async = source_rpc
    try:
        http = await pilot.start_http()
        with pytest.raises(RuntimeError):
            await pilot.run()
        assert "no_replay" in (await asyncio.wait_for(http, 1))["error"]
        assert not pilot.admissions
        assert "release_source" not in pilot.events
        assert not pilot.source_end.is_set()
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_cancelling_response_wait_does_not_cancel_committed_target(pilot):
    await pilot.setup(deferred_decode=True)
    try:
        http = await pilot.start_http()
        run = asyncio.create_task(pilot.run())
        pilot.tasks.append(run)
        async with asyncio.timeout(1):
            while pilot.route.phase != "released":
                await asyncio.sleep(0)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        assert "no_replay" in (await http)["error"]
        assert not pilot.handoff.target_task.cancelled()
        assert pilot.target.concurrency == 1
        pilot.decode_end.set()
        await pilot.route._slot_cleanup_task
        assert pilot.target.concurrency == 0
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_ordinary_client_cancellation_still_cancels_unclaimed_backend(pilot):
    await pilot.setup()
    try:
        http = await pilot.start_http()
        backend_task = pilot.router.inflight_requests["http-r"]["backend_task"]
        http.cancel()
        with pytest.raises(asyncio.CancelledError):
            await http
        assert backend_task.cancelled()
        assert pilot.source.concurrency == pilot.router.request_count == 0
        assert not pilot.router._resident_pending_source_calls
    finally:
        await pilot.cleanup()


@pytest.mark.asyncio
async def test_precommit_client_disconnect_cannot_reopen_orphan_source_admission(pilot):
    await pilot.setup(source_finishes=True)
    original = pilot.handoff.target._call_utility_async
    async def failed_preflight_after_disconnect(method, *args, engine):
        result = await original(method, *args, engine=engine)
        if args[0] == "capabilities":
            pilot.http.cancel()
            with suppress(asyncio.CancelledError):
                await pilot.http
            result["transaction_id"] = "foreign"
        return result
    pilot.handoff.target._call_utility_async = failed_preflight_after_disconnect
    try:
        await pilot.start_http()
        with pytest.raises(RuntimeError, match="capability_transaction"):
            await pilot.run()
        assert pilot.http.cancelled()
        assert not pilot.source.ready
        assert pilot.route.phase == "reconciliation_required"
        assert pilot.router._reparallelization_execution_active
        assert "freeze_export" not in pilot.events
    finally:
        await pilot.cleanup()
