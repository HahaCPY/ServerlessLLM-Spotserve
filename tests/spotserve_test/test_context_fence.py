"""Source-preserving fence tests; fixtures are not vLLM inference evidence."""

import ast
import asyncio
import enum
import logging
import multiprocessing
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sllm.spot.context_fence_adapter import (
    SourceContextFence, admission_fence, fenced_add_request,
)
from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import (
    CONTROL_MARKER, CoordinatorContextFence, core_fence_control, core_fence_state,
    core_frozen, defer_core_message, guard_core_utility, prepare_core_fence,
    prepare_core_resume,
)

try:
    import msgspec
    import zmq
except ImportError:
    msgspec = zmq = None

try:
    import torch
    import torch.distributed as dist
except ImportError:
    torch = dist = None

ROOT = Path(__file__).resolve().parents[2]
PATCHES = ROOT / "sllm_store/vllm_patch"


class Kind(enum.Enum):
    ADD = b"\x00"
    ABORT = b"\x01"
    START_DP_WAVE = b"\x02"
    UTILITY = b"\x03"
    SPOTSERVE_CONTEXT_CONTROL = b"\x05"


def make_core(rank=0):
    request = SimpleNamespace(
        all_token_ids=[3, 4, 5, 6], output_token_ids=[5, 6], num_computed_tokens=3,
        num_output_placeholders=0, spec_token_ids=[], status="RUNNING",
        sampling_params=SimpleNamespace(temperature=0.0))
    core = SimpleNamespace(
        dp_rank=rank, dp_group=object(), has_coordinator=True,
        current_wave=0, engines_running=True, async_scheduling=False, batch_queue=None,
        vllm_config=SimpleNamespace(speculative_config=None, lora_config=None,
                                   model_config=SimpleNamespace(enforce_eager=True,
                                                                is_encoder_decoder=False,
                                                                multimodal_config=None),
                                   parallel_config=SimpleNamespace(
            data_parallel_size=4, tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_rank=rank, enable_eplb=False,
            data_parallel_external_lb=False, data_parallel_hybrid_lb=False)),
        scheduler=SimpleNamespace(requests={"request": request},
                                  get_kv_connector=lambda: None,
                                  kv_cache_manager=SimpleNamespace(
                                      get_block_ids=lambda _: ([7, 8],))),
        model_executor=object(), delivered=[])
    core._handle_client_request = lambda kind, row: core.delivered.append((kind, row))
    return core


class CoordinatorFenceTests(unittest.TestCase):
    def test_ordered_controls_deduplicate_and_prevent_transaction_reuse(self):
        fence, messages = CoordinatorContextFence(), []
        send = lambda value: messages.append(("control", value))
        wave = lambda: messages.append(("wave", None))
        self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", "tx"), send, wave), "freeze")
        self.assertEqual(fence.active, "tx")
        self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", "tx"), send, wave), "duplicate")
        self.assertEqual(messages, [("control", ("freeze", "tx"))])
        self.assertEqual(fence.handle((CONTROL_MARKER, "resume", "tx"), send, wave), "resume")
        self.assertEqual(messages[-2:], [("control", ("resume", "tx")), ("wave", None)])
        self.assertIsNone(fence.active)
        self.assertEqual(fence.handle((CONTROL_MARKER, "resume", "tx"), send, wave), "duplicate")
        self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", "tx"), send, wave), "error")

    def test_conflicting_control_never_releases_active_fence(self):
        fence = CoordinatorContextFence()
        fence.handle((CONTROL_MARKER, "freeze", "tx"), lambda _: None, lambda: None)
        for action in ("freeze", "resume", "unknown"):
            self.assertEqual(fence.handle((CONTROL_MARKER, action, "other"),
                                         lambda _: self.fail("must not publish"), lambda: None), "error")
            self.assertEqual(fence.active, "tx")

    def test_uncertain_send_keeps_coordinator_closed(self):
        fence = CoordinatorContextFence()

        def failed(_):
            raise OSError("injected publish error")

        self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", "tx"), failed, lambda: None), "error")
        self.assertEqual(fence.active, "tx")
        self.assertIn("publish error", fence.capabilities()["error"])

    def test_old_transaction_cannot_be_reused_after_another_completed_fence(self):
        fence = CoordinatorContextFence()
        for txn in ("tx1", "tx2"):
            self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", txn), lambda _: None, lambda: None), "freeze")
            self.assertEqual(fence.handle((CONTROL_MARKER, "resume", txn), lambda _: None, lambda: None), "resume")
        self.assertEqual(fence.handle((CONTROL_MARKER, "freeze", "tx1"), lambda _: None, lambda: None), "error")


class CoreFenceTests(unittest.TestCase):
    def test_freeze_retains_requests_and_waits_for_native_idle_reduction(self):
        core = make_core()
        original = core.scheduler.requests["request"]
        core_fence_control(core, ("freeze", "tx"))
        self.assertTrue(core_frozen(core))
        self.assertTrue(core.engines_running)
        self.assertEqual(core_fence_state(core, "tx")["status"], "quiescing")
        self.assertNotIn("source_snapshot", core_fence_state(core, "tx"))
        core.engines_running = False  # Native DP all-reduce completion.
        state = core_fence_state(core, "tx")
        self.assertEqual(state["status"], "frozen")
        row = state["source_snapshot"]["requests"][0]
        self.assertEqual(row["num_computed_tokens"], 3)
        self.assertEqual(row["pending_token_ids"], [6])
        self.assertEqual(row["kv_block_ids"], [[7, 8]])
        self.assertIs(core.scheduler.requests["request"], original)
        self.assertFalse(state["target_owned_kv_ack"])
        self.assertFalse(state["resize_committed"])

    def test_resume_requires_snapshot_and_replays_cancellation_in_order(self):
        core = make_core()
        core_fence_control(core, ("freeze", "tx"))
        for kind in (Kind.ADD, Kind.ABORT):
            self.assertTrue(defer_core_message(core, kind, "queued", Kind))
        with self.assertRaisesRegex(ModelContextError, "not_safe"):
            prepare_core_resume(core, "tx")
        core.engines_running = False
        prepare_core_resume(core, "tx")
        core_fence_control(core, ("resume", "tx"))
        self.assertFalse(core_frozen(core))
        self.assertTrue(core.engines_running)
        self.assertEqual(core.delivered, [(Kind.ADD, "queued"), (Kind.ABORT, "queued")])

    def test_changed_prefix_or_blocktable_cannot_resume_source(self):
        for change in ("token", "block", "executor"):
            core = make_core()
            core_fence_control(core, ("freeze", "tx"))
            core.engines_running = False
            core_fence_state(core, "tx")
            if change == "token":
                core.scheduler.requests["request"].all_token_ids[-1] = 999
            elif change == "block":
                core.scheduler.kv_cache_manager.get_block_ids = lambda _: ([9, 10],)
            else:
                core.model_executor = object()
            with self.assertRaisesRegex(ModelContextError, "source_changed"):
                prepare_core_resume(core, "tx")
            self.assertTrue(core_frozen(core))

    def test_unsupported_modes_and_existing_weight_transaction_rejected_before_freeze(self):
        for field, value in (("async_scheduling", True), ("batch_queue", []),
                             ("has_coordinator", False), ("_spotserve_weight_stage_txn", "weight-tx")):
            core = make_core()
            setattr(core, field, value)
            with self.assertRaises(ModelContextError):
                prepare_core_fence(core, "tx")
            self.assertFalse(core_frozen(core))
        core = make_core()
        core.scheduler.get_kv_connector = lambda: object()
        with self.assertRaises(ModelContextError):
            prepare_core_fence(core, "tx")

    def test_unexpected_wave_and_mutating_utilities_fail_closed_without_throwing_dispatch(self):
        core = make_core()
        core_fence_control(core, ("freeze", "tx"))
        guard_core_utility(core, "get_context_fence_state")
        for method in ("reinitialize_distributed", "collective_rpc", "restore_inference_state"):
            with self.assertRaisesRegex(ModelContextError, "mutating_utility_blocked"):
                guard_core_utility(core, method)
        self.assertTrue(defer_core_message(core, Kind.START_DP_WAVE, (1, None), Kind))
        self.assertEqual(core._spotserve_context_phase, "reconciliation_required")
        core.engines_running = False
        with self.assertRaisesRegex(ModelContextError, "unexpected_start_wave"):
            core_fence_state(core, "tx")
        core_fence_control(core, ("resume", "wrong"))
        self.assertTrue(core_frozen(core))

    def test_dummy_attention_lora_or_unseeded_sampling_are_not_claimed_safe(self):
        for name, value in (("enforce_eager", False), ("is_encoder_decoder", True),
                            ("multimodal_config", object())):
            core = make_core()
            setattr(core.vllm_config.model_config, name, value)
            with self.assertRaises(ModelContextError):
                prepare_core_fence(core, "tx")
        core = make_core()
        core.vllm_config.lora_config = object()
        with self.assertRaises(ModelContextError):
            prepare_core_fence(core, "tx")
        core = make_core()
        core.scheduler.requests["request"].sampling_params.temperature = 1.0
        with self.assertRaisesRegex(ModelContextError, "greedy"):
            prepare_core_fence(core, "tx")


class ClientFenceTests(unittest.IsolatedAsyncioTestCase):
    def client(self, *, failure=None):
        cores = [make_core(rank) for rank in range(4)]
        coordinator = CoordinatorContextFence()
        sent, delivered = [], []
        client = SimpleNamespace(
            client_count=1, engine_ranks_managed=list(range(4)), core_engines=list(range(4)),
            current_wave=0, engines_running=True,
            resources=SimpleNamespace(stats_update_task=None),
            _ensure_stats_update_task=lambda: None,
            _spotserve_context_capabilities=coordinator.capabilities())

        async def call(method, tx, *, engine):
            if failure == "preflight" and method == "prepare_context_fence" and engine == 1:
                raise RuntimeError("injected preflight failure")
            if failure == "coverage" and method == "prepare_context_fence":
                return {"status": "eligible", "transaction_id": tx, "dp_rank": 0, "fence_abi": 1}
            if failure == "quiescence_timeout" and method == "get_context_fence_state":
                await asyncio.Event().wait()
            return {"prepare_context_fence": prepare_core_fence,
                    "get_context_fence_state": core_fence_state,
                    "prepare_context_fence_resume": prepare_core_resume}[method](cores[engine], tx)

        async def send(buffer):
            message = msgspec.msgpack.decode(buffer)
            sent.append(message)
            if failure == "send_uncertain":
                raise OSError("send may have been accepted")
            action = coordinator.handle(message,
                                        lambda value: [core_fence_control(core, value) for core in cores],
                                        lambda: None)
            if action == "freeze":
                for core in cores:
                    core.engines_running = False
                    core.current_wave = 1
                client.current_wave = 1
                client.engines_running = False
            if action == "resume":
                client.engines_running = True
            client._spotserve_context_capabilities = coordinator.capabilities()

        async def add(request):
            delivered.append(request)

        client.first_req_send_socket = SimpleNamespace(send=send)
        client._call_utility_async = call
        client._spotserve_add_request_unfenced_async = add
        return client, cores, sent, delivered

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_pause_gates_new_adds_and_reopens_only_after_all_resume_acks(self):
        client, cores, sent, delivered = self.client()
        fence = SourceContextFence(client, "tx", timeout_s=1)
        result = await fence.pause()
        self.assertEqual(result["status"], "source_frozen")
        pending = asyncio.create_task(fenced_add_request(client, "new request"))
        await asyncio.sleep(.01)
        self.assertFalse(pending.done())
        self.assertEqual(delivered, [])
        await fence.resume_source()
        await asyncio.wait_for(pending, 1)
        self.assertEqual(delivered, ["new request"])
        self.assertEqual(len(sent), 2)
        self.assertTrue(all(not core_frozen(core) for core in cores))

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_inflight_add_finishes_before_freeze_and_lock_wait_is_bounded(self):
        client, _, sent, _ = self.client()
        entered, release = asyncio.Event(), asyncio.Event()

        async def add(_):
            entered.set()
            await release.wait()

        client._spotserve_add_request_unfenced_async = add
        task = asyncio.create_task(fenced_add_request(client, "old add"))
        await entered.wait()
        fence = SourceContextFence(client, "tx", timeout_s=.05)
        with self.assertRaises(asyncio.TimeoutError):
            await fence.pause()
        self.assertEqual(sent, [])
        self.assertTrue(admission_fence(client).gate.is_set())
        release.set()
        await task

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_preflight_failure_or_missing_rank_reopens_without_sending_control(self):
        for failure in ("preflight", "coverage"):
            client, _, sent, _ = self.client(failure=failure)
            fence = SourceContextFence(client, "tx", timeout_s=1)
            with self.assertRaises(ModelContextError):
                await fence.pause()
            self.assertEqual(sent, [])
            self.assertEqual(fence.status, "preflight_failed")
            self.assertTrue(admission_fence(client).gate.is_set())

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_uncertain_send_or_quiescence_timeout_keeps_admission_closed(self):
        for failure in ("send_uncertain", "quiescence_timeout"):
            client, _, _, _ = self.client(failure=failure)
            fence = SourceContextFence(client, "tx", timeout_s=.05)
            with self.assertRaises((OSError, asyncio.TimeoutError)):
                await fence.pause()
            self.assertEqual(fence.status, "reconciliation_required")
            self.assertFalse(admission_fence(client).gate.is_set())

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_missing_coordinator_abi_never_sends_new_control_to_old_coordinator(self):
        client, _, sent, _ = self.client()
        client._spotserve_context_capabilities = {}
        with self.assertRaisesRegex(ModelContextError, "deadline_exceeded"):
            await SourceContextFence(client, "tx", timeout_s=.03).pause()
        self.assertEqual(sent, [])
        self.assertTrue(admission_fence(client).gate.is_set())

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_one_changed_source_prevents_resume_control_and_admission_reopen(self):
        client, cores, sent, _ = self.client()
        fence = SourceContextFence(client, "tx", timeout_s=1)
        await fence.pause()
        cores[2].scheduler.requests["request"].all_token_ids[-1] = 999
        with self.assertRaisesRegex(ModelContextError, "rpc_failed"):
            await fence.resume_source()
        self.assertEqual(len(sent), 1)
        self.assertFalse(admission_fence(client).gate.is_set())
        self.assertTrue(all(core_frozen(core) for core in cores))

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_second_adapter_cannot_reopen_existing_fence_even_with_same_id(self):
        for txn in ("tx", "other"):
            client, _, sent, _ = self.client()
            first = SourceContextFence(client, "tx", timeout_s=1)
            await first.pause()
            second = SourceContextFence(client, txn, timeout_s=1)
            with self.assertRaisesRegex(ModelContextError, "already_closed"):
                await second.pause()
            self.assertFalse(admission_fence(client).gate.is_set())
            self.assertEqual(admission_fence(client).transaction, "tx")
            self.assertEqual(len(sent), 1)
            await first.resume_source()

    @unittest.skipUnless(msgspec, "requires optional msgspec")
    async def test_cancellation_after_control_does_not_reopen_or_auto_resume(self):
        client, _, sent, _ = self.client(failure="quiescence_timeout")
        fence = SourceContextFence(client, "tx", timeout_s=1)
        task = asyncio.create_task(fence.pause())
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(.001)
        self.assertEqual(len(sent), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(fence.status, "reconciliation_required")
        self.assertFalse(admission_fence(client).gate.is_set())
        self.assertEqual(len(sent), 1)


@contextmanager
def patched_sources():
    fixture = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"])
    paths = {"vllm/v1/worker/worker_base.py": "worker_base.py",
             "vllm/v1/engine/core.py": "core.py",
             "vllm/v1/engine/__init__.py": "engine_init.py",
             "vllm/v1/engine/core_client.py": "core_client.py",
             "vllm/v1/engine/coordinator.py": "coordinator.py"}
    with tempfile.TemporaryDirectory(prefix="context-fence-patch-") as tmp:
        root = Path(tmp)
        for target, original in paths.items():
            path = root / target
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((fixture / original).read_bytes())
        names = re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', (PATCHES / "patch.sh").read_text())
        if "runtime_context_fence.patch" not in names:
            names.append("runtime_context_fence.patch")
        selected = []
        for name in names:
            source = "".join(line for line in (PATCHES / name).read_text().splitlines(True)
                             if not line.startswith("diff --git "))
            blocks = re.split(r"(?=^--- )", source, flags=re.M)
            text = "".join(block for block in blocks
                           if any(f"+++ b/{target}\n" in block for target in paths))
            if text:
                process = subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"],
                                         input=text, cwd=tmp, capture_output=True, text=True)
                if process.returncode:
                    raise AssertionError(name + process.stdout + process.stderr)
                selected.append(text)
        for target in paths:
            ast.parse((root / target).read_text())
        yield root
        for text in reversed(selected):
            process = subprocess.run(["patch", "--batch", "--fuzz=0", "-R", "-p1"],
                                     input=text, cwd=tmp, capture_output=True, text=True)
            if process.returncode:
                raise AssertionError(process.stdout + process.stderr)
        for target, original in paths.items():
            if (root / target).read_bytes() != (fixture / original).read_bytes():
                raise AssertionError("patch reversal did not restore " + target)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM 0.11.2 sources")
class PinnedFenceTests(unittest.TestCase):
    def test_stack_applies_and_reverses_without_fuzz_or_residual_source_changes(self):
        with patched_sources():
            pass

    def test_preceding_patch_reverse_checks_remain_idempotent_after_new_patch(self):
        with patched_sources() as root:
            targets = ("vllm/v1/engine/core.py", "vllm/v1/worker/worker_base.py",
                       "vllm/v1/engine/core_client.py", "vllm/v1/engine/coordinator.py",
                       "vllm/v1/engine/__init__.py")
            for name in ("runtime_elastic_ep.patch", "runtime_model_context_inventory.patch",
                         "runtime_retained_ep_staging.patch", "runtime_context_fence.patch"):
                source = "".join(line for line in (PATCHES / name).read_text().splitlines(True)
                                 if not line.startswith("diff --git "))
                blocks = re.split(r"(?=^--- )", source, flags=re.M)
                text = "".join(block for block in blocks
                               if any("+++ b/" + target + "\n" in block for target in targets))
                result = subprocess.run(
                    ["patch", "--batch", "--force", "--fuzz=0", "--dry-run", "-R", "-p1"],
                    input=text, cwd=root, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, name + result.stdout + result.stderr)

    def test_patched_core_dispatch_preserves_source_and_does_not_execute_tokens_while_frozen(self):
        with patched_sources() as root:
            source = ast.parse((root / "vllm/v1/engine/core.py").read_text())
            classes = {node.name: node for node in source.body if isinstance(node, ast.ClassDef)}
            methods = [node for node in classes["EngineCoreProc"].body
                       if isinstance(node, ast.FunctionDef) and node.name in (
                           "_process_engine_step", "_spotserve_dispatch_client_request")]

            class Base:
                def _handle_client_request(self, kind, value):
                    self.delivered.append((kind, value))

            methods.extend(node for node in classes["DPEngineCoreProc"].body
                           if isinstance(node, ast.FunctionDef) and node.name == "_handle_client_request")
            mini = ast.ClassDef(name="Mini", bases=[ast.Name(id="Base", ctx=ast.Load())],
                                keywords=[], body=methods, decorator_list=[])
            ns = {"Base": Base, "Any": object, "EngineCoreRequestType": Kind}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[mini], type_ignores=[])),
                         "<actual patched core methods>", "exec"), ns)
            core = ns["Mini"]()
            core.__dict__.update(make_core().__dict__)
            del core._handle_client_request
            core.step_fn = lambda: self.fail("must not schedule or execute a token")
            core._spotserve_dispatch_client_request(Kind.SPOTSERVE_CONTEXT_CONTROL, ("freeze", "tx"))
            self.assertFalse(core._process_engine_step())
            core._spotserve_dispatch_client_request(Kind.ADD, "new")
            core._spotserve_dispatch_client_request(Kind.ABORT, "old")
            self.assertEqual(core.delivered, [])
            core.engines_running = False
            prepare_core_resume(core, "tx")
            core._spotserve_dispatch_client_request(Kind.SPOTSERVE_CONTEXT_CONTROL, ("resume", "tx"))
            self.assertEqual(core.delivered, [(Kind.ADD, "new"), (Kind.ABORT, "old")])


def coordinator_fixture(root):
    """Execute pinned coordinator class and output wire struct, not a wheel.

    We stub logging/socket construction and unused output annotation types;
    transport, msgpack fields and coordinator event-loop code are real.
    """
    source = ast.parse((root / "vllm/v1/engine/__init__.py").read_text())
    outputs = next(node for node in source.body if isinstance(node, ast.ClassDef)
                   and node.name == "EngineCoreOutputs")
    ns = {"msgspec": msgspec, "time": time, "Any": Any, "EngineCoreOutput": Any,
          "SchedulerStats": Any, "UtilityOutput": Any}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[outputs], type_ignores=[])),
                 "<pinned EngineCoreOutputs wire struct>", "exec"), ns)

    def make_socket(*, path, ctx, socket_type, bind):
        sock = ctx.socket(socket_type)
        sock.setsockopt(zmq.LINGER, 0)
        if socket_type == zmq.XPUB:
            # v0.11.2 network_utils.make_zmq_socket: report EACH identical
            # subscription, not just the first subscriber to a topic.
            sock.setsockopt(zmq.XPUB_VERBOSE, True)
        (sock.bind if bind else sock.connect)(path)
        return sock

    ns.update(zmq=zmq, set_process_title=lambda *_: None,
              logger=logging.getLogger("context-fence-cpu-test"), make_zmq_socket=make_socket,
              EngineCoreRequestType=Kind,
              MsgpackDecoder=lambda kind: msgspec.msgpack.Decoder(type=kind))
    import copy

    ns["copy"] = copy
    source = ast.parse((root / "vllm/v1/engine/coordinator.py").read_text())
    classes = [node for node in source.body if isinstance(node, ast.ClassDef)
               and node.name in ("EngineState", "DPCoordinatorProc")]
    exec(compile(ast.fix_missing_locations(ast.Module(body=classes, type_ignores=[])),
                 "<pinned patched coordinator loop>", "exec"), ns)
    return ns["DPCoordinatorProc"], ns["EngineCoreOutputs"]


@unittest.skipUnless(msgspec and zmq and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                     "requires optional ZMQ/msgspec and pinned upstream sources")
class CoordinatorSocketTests(unittest.TestCase):
    def test_real_ordered_socket_fence_suppresses_both_native_wave_sources(self):
        with patched_sources() as root, tempfile.TemporaryDirectory(prefix="fence-socket-") as tmp:
            coordinator_class, outputs_class = coordinator_fixture(root)
            coordinator = coordinator_class(4, min_stats_update_interval_ms=1)
            addresses = ["ipc://" + tmp + "/" + name for name in ("front", "output", "back")]
            errors = []

            def run():
                try:
                    coordinator.process_input_socket(*addresses)
                except zmq.ContextTerminated:
                    pass
                except BaseException as exc:
                    errors.append(exc)

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            ctx, sockets = zmq.Context(), []
            try:
                for _ in range(4):
                    sock = ctx.socket(zmq.SUB)
                    sockets.append(sock)
                    sock.setsockopt(zmq.SUBSCRIBE, b"")
                    sock.setsockopt(zmq.RCVTIMEO, 3000)
                    sock.connect(addresses[2])
                for sock in sockets:
                    self.assertEqual(sock.recv(), b"READY")
                front = ctx.socket(zmq.XSUB)
                front.setsockopt(zmq.RCVTIMEO, 3000)
                front.connect(addresses[0])
                front.send(b"\x01")
                back = ctx.socket(zmq.PUSH)
                back.connect(addresses[1])
                sockets.extend((front, back))
                stats = msgspec.msgpack.decode(front.recv())
                self.assertEqual(stats[3]["spotserve_context_fence"], 1)
                front.send(msgspec.msgpack.encode((0, 0)))
                for sock in sockets[:4]:
                    kind, _ = sock.recv_multipart()
                    self.assertEqual(kind, Kind.START_DP_WAVE.value)
                front.send(msgspec.msgpack.encode((CONTROL_MARKER, "freeze", "tx")))
                for sock in sockets[:4]:
                    kind, value = sock.recv_multipart()
                    self.assertEqual(kind, Kind.SPOTSERVE_CONTEXT_CONTROL.value)
                    self.assertEqual(msgspec.msgpack.decode(value), ["freeze", "tx"])

                # Simulate the native idle reduction, followed by late requests
                # on BOTH native notification sockets. Neither may start work.
                back.send(msgspec.msgpack.encode(outputs_class(wave_complete=0)))
                front.send(msgspec.msgpack.encode((0, 0)))
                back.send(msgspec.msgpack.encode(outputs_class(start_wave=1)))
                deadline = time.monotonic() + 3
                while True:
                    stats = msgspec.msgpack.decode(front.recv())
                    if stats[1] == 1 and not stats[2] and stats[3]["active_transaction"] == "tx":
                        break
                    self.assertLess(time.monotonic(), deadline)
                for sock in sockets[:4]:
                    self.assertFalse(sock.poll(30), "wave crossed the coordinator fence")
                front.send(msgspec.msgpack.encode((CONTROL_MARKER, "resume", "tx")))
                for sock in sockets[:4]:
                    first, second = sock.recv_multipart(), sock.recv_multipart()
                    self.assertEqual(first[0], Kind.SPOTSERVE_CONTEXT_CONTROL.value)
                    self.assertEqual(msgspec.msgpack.decode(first[1]), ["resume", "tx"])
                    self.assertEqual(second[0], Kind.START_DP_WAVE.value)
                    self.assertEqual(msgspec.msgpack.decode(second[1]), [1, None])
            finally:
                for sock in sockets:
                    sock.close(linger=0)
                ctx.term()
                coordinator.ctx.term()
                thread.join(timeout=3)
            self.assertFalse(thread.is_alive())
            self.assertEqual(errors, [])


class StopLoop(BaseException):
    pass


def _gloo_core_worker(rank, init_path, core_source, incoming, responses, progress):
    """Pinned DP loop + real Gloo; token/KV executor remains a CPU test double."""
    from datetime import timedelta

    dist.init_process_group("gloo", rank=rank, world_size=4,
                            init_method="file://" + init_path, timeout=timedelta(seconds=15))

    class Base:
        def _handle_client_request(self, kind, value):
            if kind == Kind.UTILITY:
                method, txn, call_id = value
                if method == "stop":
                    raise StopLoop()
                try:
                    if method == "state":
                        result = core_fence_state(self, txn)
                        result["cpu_kv_value"] = self.kv.item()
                    elif method == "resume":
                        result = prepare_core_resume(self, txn)
                    else:
                        raise AssertionError(method)
                    responses.put((rank, call_id, result))
                except Exception as exc:
                    responses.put((rank, call_id, {"error": repr(exc)}))
            else:
                raise AssertionError("unexpected test input")

    class Parallel:
        @staticmethod
        def has_unfinished_dp(group, unfinished):
            tensor = torch.tensor(int(unfinished))
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX, group=group)
            return bool(tensor.item())

    source = ast.parse(Path(core_source).read_text())
    classes = {node.name: node for node in source.body if isinstance(node, ast.ClassDef)}
    names = {"_process_input_queue", "_process_engine_step", "_spotserve_dispatch_client_request"}
    base_methods = [node for node in classes["EngineCoreProc"].body
                    if isinstance(node, ast.FunctionDef) and node.name in names]
    mini_base = ast.ClassDef(name="MiniBase", bases=[ast.Name(id="Base", ctx=ast.Load())],
                             keywords=[], body=base_methods, decorator_list=[])
    names = {"_handle_client_request", "run_busy_loop", "_has_global_unfinished_reqs"}
    dp_methods = [node for node in classes["DPEngineCoreProc"].body
                  if isinstance(node, ast.FunctionDef) and node.name in names]
    mini_dp = ast.ClassDef(name="MiniDP", bases=[ast.Name(id="MiniBase", ctx=ast.Load())],
                           keywords=[], body=dp_methods, decorator_list=[])
    ns = {"Base": Base, "Any": object, "EngineCoreRequestType": Kind, "ParallelConfig": Parallel,
          "EngineCoreOutputs": SimpleNamespace, "logger": logging.getLogger("fence-gloo"),
          "DEBUG": logging.DEBUG}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[mini_base, mini_dp], type_ignores=[])),
                 "<pinned patched DP loop with CPU executor>", "exec"), ns)
    core = ns["MiniDP"]()
    core.__dict__.update(make_core(rank).__dict__)
    del core._handle_client_request
    core.engine_index = rank
    core.input_queue = incoming
    core.output_queue = queue.Queue()
    core.dp_group = dist.group.WORLD
    core.step_counter = 0
    core.kv = torch.tensor(0)
    if rank % 2:
        core.scheduler.requests.clear()  # Mix busy ranks and initially idle ranks.
    core.scheduler.has_requests = lambda: bool(core.scheduler.requests)
    core.scheduler.has_unfinished_requests = core.scheduler.has_requests
    core._maybe_publish_request_counts = lambda: None
    core.post_step = lambda _: None

    def collective():
        marker = torch.tensor(1)
        dist.all_reduce(marker)
        assert marker.item() == 4

    def step():
        if not core.scheduler.requests:
            return {}, False
        request = core.scheduler.requests["request"]
        request.num_computed_tokens += 1
        request.all_token_ids.append(6)
        request.output_token_ids.append(6)
        core.kv += 1
        progress[rank] += 1
        collective()
        return {}, True

    core.step_fn = step
    core.execute_dummy_batch = collective
    try:
        core.run_busy_loop()
    except StopLoop:
        pass
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(torch and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                     "requires optional CPU PyTorch and pinned upstream sources")
class FourRankLoopTests(unittest.TestCase):
    def test_staggered_freeze_preserves_tokens_and_cpu_kv_then_resumes_same_requests(self):
        ctx = multiprocessing.get_context("spawn")
        with patched_sources() as root, tempfile.TemporaryDirectory(prefix="fence-gloo-") as tmp:
            incoming = [ctx.Queue() for _ in range(4)]
            responses = ctx.Queue()
            progress = ctx.Array("q", 4)
            processes = [ctx.Process(target=_gloo_core_worker,
                                    args=(rank, tmp + "/store", str(root / "vllm/v1/engine/core.py"),
                                          incoming[rank], responses, progress)) for rank in range(4)]
            counter = 0

            def query(method, txn):
                nonlocal counter
                counter += 1
                for mailbox in incoming:
                    mailbox.put((Kind.UTILITY, (method, txn, counter)))
                result = {}
                deadline = time.monotonic() + 15
                while len(result) < 4:
                    rank, call_id, row = responses.get(timeout=max(.01, deadline - time.monotonic()))
                    self.assertEqual(call_id, counter)
                    self.assertNotIn("error", row)
                    result[rank] = row
                return [result[rank] for rank in range(4)]

            def freeze(txn):
                for rank, mailbox in enumerate(incoming):
                    mailbox.put((Kind.SPOTSERVE_CONTEXT_CONTROL, ("freeze", txn)))
                    if rank == 0:
                        time.sleep(.02)  # Some ranks run dummy, others real steps.
                deadline = time.monotonic() + 15
                while True:
                    rows = query("state", txn)
                    if all(row["status"] == "frozen" for row in rows):
                        return rows
                    self.assertLess(time.monotonic(), deadline)

            try:
                for process in processes:
                    process.start()
                deadline = time.monotonic() + 15
                while progress[0] < 3:
                    self.assertTrue(all(p.exitcode is None for p in processes))
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                frozen = freeze("tx")
                self.assertEqual({row["wave"] for row in frozen}, {1})
                self.assertEqual([len(row["source_snapshot"]["requests"]) for row in frozen], [1, 0, 1, 0])
                old_progress = list(progress)
                time.sleep(.05)
                still = query("state", "tx")
                self.assertEqual(list(progress), old_progress)
                self.assertEqual([r["metadata_digest"] for r in still],
                                 [r["metadata_digest"] for r in frozen])
                self.assertEqual([r["cpu_kv_value"] for r in still],
                                 [r["cpu_kv_value"] for r in frozen])
                self.assertTrue(all(row["status"] == "resume_prepared" for row in query("resume", "tx")))
                for mailbox in incoming:
                    mailbox.put((Kind.SPOTSERVE_CONTEXT_CONTROL, ("resume", "tx")))
                deadline = time.monotonic() + 15
                while progress[0] <= old_progress[0] or progress[2] <= old_progress[2]:
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.01)
                after = freeze("cleanup")
                for rank in (0, 2):
                    before_request = frozen[rank]["source_snapshot"]["requests"][0]
                    after_request = after[rank]["source_snapshot"]["requests"][0]
                    self.assertEqual(before_request["source_object_id"], after_request["source_object_id"])
                    self.assertEqual(before_request["kv_block_ids"], after_request["kv_block_ids"])
                    self.assertGreater(after_request["num_computed_tokens"], before_request["num_computed_tokens"])
                for mailbox in incoming:
                    mailbox.put((Kind.UTILITY, ("stop", "cleanup", 0)))
                for process in processes:
                    process.join(timeout=5)
                    self.assertEqual(process.exitcode, 0)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                        process.join(timeout=3)
                for mailbox in incoming + [responses]:
                    mailbox.close()


if __name__ == "__main__":
    unittest.main()
