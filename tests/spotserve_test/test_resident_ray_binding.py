"""Actual backend method bodies over serialized actor doubles, not a Ray cluster.

Core RPCs, CUDA tensors, processes and actor retirement are explicit CPU doubles.
The process-local vLLM 0.11.2 generate signature is checked separately from this
test; importing the machine's different vLLM wheel would not test CSCC's stack.
"""

import ast
import asyncio
import copy
import contextvars
import logging
import pickle
import time
import uuid
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

import sllm.backends.resident_context as endpoint
from sllm.backends.backend_utils import BackendStatus
from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_clock import clock_domain
from sllm.spot.resident_lease import LEASE_PROTOCOL
from sllm.spot.resident_ray_client import bind_resident_ray_handoff
from sllm.vllm_nixl_handoff import ABI, KEY, digest
from test_resident_request_result import Pilot

ROOT = Path(__file__).resolve().parents[2]
ACTOR = contextvars.ContextVar("CPU_fake_actor_identity")
ACTOR_REGISTRY = {}


def resolve_fake_actor(actor_id):
    return ACTOR_REGISTRY[actor_id]


def actual_backend_methods():
    tree = ast.parse((ROOT / "sllm/backends/vllm_backend.py").read_text())
    cls = next(row for row in tree.body if isinstance(row, ast.ClassDef) and row.name == "VllmBackend")
    methods = [row for row in cls.body if isinstance(row, (ast.FunctionDef, ast.AsyncFunctionDef))
               and (row.name.startswith("resident_context_") or row.name in (
                   "generate", "_owned_resident_context", "_decode_output_token_ids"))]
    output = next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == "process_output")
    class Params:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self.skip_special_tokens = kwargs.get("skip_special_tokens", True)
    async def maybe_await(value):
        return await value if hasattr(value, "__await__") else value
    ns = dict(asyncio=asyncio, time=time, uuid=uuid, logger=logging.getLogger(__name__),
              BackendStatus=BackendStatus, SamplingParams=Params, RequestOutputKind=None,
              TokensPrompt=lambda **kwargs: kwargs, _maybe_await=maybe_await)
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                           output, ast.ClassDef(name="Backend", bases=[], keywords=[], body=methods, decorator_list=[])],
                      type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(ROOT / "sllm/backends/vllm_backend.py"), "exec"), ns)
    return ns["Backend"]


Backend = actual_backend_methods()


class WireActor:
    def __init__(self, backend, actor_id, node_id):
        self.backend, self.calls = backend, []
        self.identity = {"actor_id": actor_id, "node_id": node_id, "pid": 10 if actor_id == "source-actor" else 20}
        self._actor_id = NS(hex=lambda: actor_id)
        ACTOR_REGISTRY[actor_id] = self
        self.mutate_reply = lambda method, value: value

    def __reduce__(self):
        # Simulate an actor-handle reference, not serialization of its backend
        # object, native engine, locks, sockets or CUDA allocations.
        return resolve_fake_actor, (self.identity["actor_id"],)

    def __getattr__(self, name):
        async def remote(*args, **kwargs):
            args, kwargs = pickle.loads(pickle.dumps((args, kwargs)))
            token = ACTOR.set(self.identity)
            self.calls.append(name)
            try:
                result = await getattr(self.backend, name)(*args, **kwargs)
                return self.mutate_reply(name, pickle.loads(pickle.dumps(result)))
            finally:
                ACTOR.reset(token)
        return NS(remote=remote)


class RayPilot(Pilot):
    async def wire(self):
        await self.setup()
        self.patches = [patch.object(endpoint, "version", return_value="0.11.2"),
                        patch.object(endpoint, "actor_identity", side_effect=lambda: dict(ACTOR.get()))]
        for item in self.patches:
            item.start()
        self.backend_generations = []
        self.native_target_identities = {}
        source_rpc, target_rpc = self.handoff.source.call_utility_async, self.handoff.target._call_utility_async
        domain = clock_domain()
        source_identity = {"engine_id": "source-engine", "gpu_uuid": "gpu0", "KV_allocation_digest": "cache-source",
            "parallel": {"ep_size": 1, "ep_rank": 0, "tp_size": 1, "pp_size": 1},
            "resident_source": {"transaction_id": "txn", "model_fingerprint": "fingerprint",
                                "manifest_digest": "manifest", "owner": "source"}}
        self.commit = asyncio.Event()
        async def srpc(method, *args, engine):
            action, tx, payload = args
            if action == "capabilities":
                return {"transaction_id": tx, "abi": ABI, "identity": copy.deepcopy(source_identity),
                        "clock_domain": domain, "lease_protocol": LEASE_PROTOCOL}
            if action == "authorize_source_release":
                return {"status": "source_release_authorized", "transaction_id": tx,
                        "receipt_digest": digest(payload["receipt"])}
            result = await source_rpc(method, action, tx, payload)
            if action == "freeze_export":
                result["descriptor"].update(source_engine_id="source-engine", source_gpu_uuid="gpu0",
                    model_fingerprint="fingerprint", source_block_ids=[0], block_size=2)
                result["kv_transfer_params"] = {"do_remote_prefill": True, "remote_engine_id": "source-engine",
                    "remote_request_id": "http-r", "remote_block_ids": [0], "remote_num_tokens": 2}
            return result
        async def trpc(method, *args, engine):
            if (method == "nixl_handoff_control" and args[0] == "target_receipt"
                    and not self.backend_generations):
                return {"status": "not_admitted", "transaction_id": "txn"}
            result = await target_rpc(method, *args, engine=engine)
            if method == "nixl_handoff_control":
                if args[0] == "capabilities":
                    result["clock_domain"] = domain
                    self.native_target_identities[int(engine)] = copy.deepcopy(result["identity"])
                if args[0] == "target_receipt" and int(engine) == 1:
                    result["target_identity"] = copy.deepcopy(self.native_target_identities[1])
                if args[0] == "commit_target":
                    self.commit.set()
            return result

        def backend(size, rpc):
            obj = Backend()
            obj.model_name, obj.status, obj.status_lock = "m", BackendStatus.RUNNING, asyncio.Lock()
            obj._resident_context_session, obj._resident_context_lock = None, asyncio.Lock()
            core = NS(core_engines=[str(i) for i in range(size)], engine_ranks_managed=list(range(size)),
                      client_count=1, _call_utility_async=rpc)
            core.call_utility_async = lambda method, *args: rpc(method, *args, engine="0")
            process = NS(pid=1234, alive=True)
            process.is_alive = lambda: process.alive
            core.resources = NS(engine_manager=NS(processes=[process]))
            parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=size,
                          data_parallel_rank=0, distributed_executor_backend="uni" if size == 1 else "ray")
            async def generate(inputs, params, request_id, **kwargs):
                self.backend_generations.append((inputs, params, request_id, kwargs))
                await self.commit.wait()
                yield NS(request_id=request_id, prompt_token_ids=inputs["prompt_token_ids"], metrics=None,
                    outputs=[NS(text="suffix only", token_ids=[10, 11, 12], logprobs=None, finish_reason="length")])
            loop = asyncio.get_running_loop()
            def shutdown():
                process.alive = False
                loop.call_soon_threadsafe(self.source_end.set)
            obj.engine = NS(engine_core=core, vllm_config=NS(parallel_config=parallel), generate=generate,
                shutdown=shutdown, get_tokenizer=lambda: NS(decode=lambda tokens, **kw: ":".join(map(str, tokens))))
            async def trace(*args):
                return None
            obj.request_trace = NS(update_status=trace, delete_request=trace)
            obj._pop_request_expert_route_histogram = lambda *args: None
            obj._clear_request_expert_route_histogram = lambda *args: None
            obj._pop_spotserve_request_controls = lambda *args, **kwargs: None
            obj._forced_failure_ready = lambda *args: False
            obj.test_token_delay_s, obj.trace_debug = 0, False
            obj.abort_reasons, obj.pending_kv_restores = {}, {}
            return obj
        self.source_backend, self.target_backend = backend(1, srpc), backend(2, trpc)
        self.source_actor = WireActor(self.source_backend, "source-actor", "node-0")
        self.target_actor = WireActor(self.target_backend, "target-actor", "node-2")
        self.source.backend_instance, self.target.backend_instance = self.source_actor, self.target_actor
        self.manifest = copy.deepcopy(self.handoff.manifest)

    async def bind(self, **changes):
        kwargs = dict(source_frontend_node_id="node-0", target_frontend_node_id="node-2", model_name="m")
        kwargs.update(changes)
        result = await bind_resident_ray_handoff(self.source_actor, self.target_actor, self.manifest, **kwargs)
        self.handoff = self.route.handoff = result
        return result

    async def cleanup(self):
        if self.handoff.target_task is not None:
            self.tasks.append(self.handoff.target_task)
        await super().cleanup()
        for item in reversed(self.patches):
            item.stop()
        ACTOR_REGISTRY.clear()


@pytest.fixture
def wire():
    return RayPilot()


@pytest.mark.asyncio
@pytest.mark.parametrize("rank", [0, 1])
async def test_wire_binding_real_backend_generate_rank_and_full_HTTP_response(wire, rank):
    await wire.wire()
    try:
        handoff = await wire.bind(ingress_rank=rank)
        http = await wire.start_http()
        async def fake_retirement_after_native_release(tx):
            ack = await handoff.source.release_native_engine(handoff)
            assert ack["status"] == "source_engine_released"
            assert ack["ray_actor_retired"] is False
            # Explicit CPU retirement double, NOT production Ray termination.
            wire.fake_actor_retired = True
            return {"status": "source_released", "transaction_id": tx}
        result = await wire.run(admit_target=handoff.target.admit,
                                physical_release=fake_retirement_after_native_release)
        response = await http
        assert response["id"] == "http-r"
        assert response["choices"][0]["message"]["content"] == "9:10:11:12"
        assert response["usage"] == {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6}
        assert wire.backend_generations[0][3] == {"data_parallel_rank": rank}
        assert wire.backend_generations[0][1].max_tokens == 3
        assert wire.source_backend.status == BackendStatus.DELETING
        assert not wire.source_backend.engine.engine_core.resources.engine_manager.processes[0].is_alive()
        assert wire.source.concurrency == wire.target.concurrency == 0
        assert admission_fence(wire.source_backend.engine.engine_core).gate.is_set() is False
        assert result["formal_ready"] is False
    finally:
        await wire.cleanup()


@pytest.mark.parametrize("fault", ["actor", "node", "manifest", "legacy_abi", "missing_lease_protocol"])
@pytest.mark.asyncio
async def test_bad_wire_binding_rejected_before_any_native_freeze(wire, fault):
    await wire.wire()
    def mutate(method, result):
        if method == "resident_context_open":
            if fault == "actor": result["actor_id"] = "foreign"
            if fault == "node": result["node_id"] = "other-node"
            if fault == "manifest": result["manifest_digest"] = "foreign"
            if fault == "legacy_abi": result["abi"] = 1
            if fault == "missing_lease_protocol": result.pop("native_lease_protocols")
        return result
    wire.target_actor.mutate_reply = mutate
    try:
        with pytest.raises(ModelContextError):
            await wire.bind()
        assert "freeze_export" not in wire.events
        assert wire.source.ready
        assert admission_fence(wire.source_backend.engine.engine_core).gate.is_set()
    finally:
        await wire.cleanup()


@pytest.mark.asyncio
async def test_duration_protocol_accepts_different_or_unavailable_clock_origins(wire):
    await wire.wire()
    def mutate(method, result):
        if method == "resident_context_open":
            result["native_clock_domains"] = [{"linux_boot_id": "different-physical-host"}, None]
        return result
    wire.target_actor.mutate_reply = mutate
    try:
        handoff = await wire.bind()
        assert handoff.source.binding["abi"] == handoff.target.binding["abi"] == 2
        assert "freeze_export" not in wire.events
    finally:
        await wire.cleanup()


@pytest.mark.parametrize("fault", ["engine", "role", "transaction", "rank", "negative_rank", "bool_rank", "arbitrary_rpc"])
@pytest.mark.asyncio
async def test_stale_or_unowned_proxy_operations_fail_closed(wire, fault):
    await wire.wire()
    try:
        handoff = await wire.bind()
        if fault == "engine":
            wire.target_backend.engine = object()
            call = handoff.target_control(0, "capabilities")
        elif fault == "role":
            call = handoff.target_control(0, "freeze_export")
        elif fault == "transaction":
            call = handoff.target._call_utility_async("nixl_handoff_control", "capabilities", "foreign", {}, engine=0)
        elif fault in ("rank", "negative_rank", "bool_rank"):
            call = handoff.target_control({"rank": 2, "negative_rank": -1, "bool_rank": True}[fault], "capabilities")
        else:
            call = handoff.target._call_utility_async("collective_rpc", "shutdown", 30, (), None, engine=0)
        with pytest.raises(ModelContextError):
            await call
        assert "freeze_export" not in wire.events
    finally:
        await wire.cleanup()


@pytest.mark.asyncio
async def test_native_engine_release_ACK_is_not_Ray_resource_release_ACK(wire):
    await wire.wire()
    try:
        handoff = await wire.bind()
        http = await wire.start_http()
        async def incomplete_release(tx):
            return await handoff.source.release_native_engine(handoff)
        with pytest.raises(ModelContextError, match="physical_source_release_not_acknowledged"):
            await wire.run(admit_target=handoff.target.admit, physical_release=incomplete_release)
        assert "no_replay" in (await http)["error"]
        assert wire.route.phase == "reconciliation_required"
        assert wire.source.state.value != "dead"
        assert "source" in wire.router.deleting_inference_instances
    finally:
        await wire.cleanup()


@pytest.mark.asyncio
async def test_private_rank_cannot_bypass_actor_owned_admission(wire):
    await wire.wire()
    try:
        request = {"input_tokens": [1, 2], "max_tokens": 1}
        with pytest.raises(ValueError, match="requires_owned_admission"):
            await wire.target_backend.generate(request, _resident_rank=0)
        assert not wire.backend_generations
    finally:
        await wire.cleanup()


@pytest.mark.asyncio
async def test_client_supplied_commit_string_cannot_release_uncommitted_target(wire):
    await wire.wire()
    try:
        handoff = await wire.bind()
        export = await handoff.source_control("freeze_export", {"model_fingerprint": "fingerprint"})
        descriptor = export["descriptor"]
        request = {"request_id": "http-r:resident:txn", "model": "m", "input_tokens": [1, 2, 9],
            "max_tokens": 3, "temperature": 0, "ignore_eos": True,
            "_spotserve_return_token_ids": True, "_spotserve_original_prompt_tokens": 2,
            "_spotserve_committed_output_tokens": [9],
            "extra_args": {KEY: descriptor, "kv_transfer_params": export["kv_transfer_params"]}}
        handoff.target_task = handoff.target.admit(request, 0)
        async with asyncio.timeout(1):
            while not wire.backend_generations:
                await asyncio.sleep(0)
        receipt = await handoff.target_control(0, "target_receipt")
        identities = handoff.target.binding["native_identities"]
        authorization = await handoff.source_control("authorize_source_release",
            {"receipt": receipt, "target_weight_identities": identities})
        proof = {"receipt": receipt, "authorization": authorization,
                 "target_weight_identities": identities,
                 "commit_ack": {"status": "target_committed", "transaction_id": "txn"}}
        # No commit RPC has been issued. A caller merely spelling an ACK must
        # not be sufficient to kill the source's real native child process.
        with pytest.raises(ModelContextError):
            await wire.source_actor.resident_context_release_engine.remote(handoff.source.binding, proof)
        assert wire.source_backend.engine.engine_core.resources.engine_manager.processes[0].is_alive()
        assert not wire.commit.is_set()
    finally:
        await wire.cleanup()


def test_pinned_0_11_2_native_generate_supports_rank_keyword():
    path = Path("/tmp/spotserve-pinned-stage.yXDTbD/async_llm.py")
    if not path.is_file():
        pytest.skip("pinned native source fixture not installed; wire doubles are not that proof")
    tree = ast.parse(path.read_text())
    cls = next(row for row in tree.body if isinstance(row, ast.ClassDef) and row.name == "AsyncLLM")
    method = next(row for row in cls.body if isinstance(row, ast.AsyncFunctionDef) and row.name == "generate")
    assert "data_parallel_rank" in [arg.arg for arg in method.args.kwonlyargs]
