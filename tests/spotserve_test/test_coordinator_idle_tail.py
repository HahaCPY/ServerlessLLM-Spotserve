"""Actual coordinator event-loop transport; no model or serving resize."""

from contextlib import contextmanager
import copy
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest

from sllm.vllm_coordinator_idle_tail import CoordinatorIdleTailFence, handle_idle_tail_probe
from sllm.vllm_context_fence import CONTROL_MARKER, CoordinatorContextFence
from test_context_fence import coordinator_fixture, Kind, msgspec, patched_sources, zmq
from test_native_topology_boundary import pinned_method

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "sllm_store/vllm_patch/runtime_coordinator_idle_tail_probe.patch"


def message(size=3, tx="coordinator-test", wave=1):
    return (CONTROL_MARKER, {"action": "probe_idle_tail", "target_size": size,
                            "source_wave": wave, "descriptor_id": "a" * 64}, tx)


def fixture(size=3):
    fence = CoordinatorIdleTailFence()
    fence.handle((CONTROL_MARKER, "freeze", "coordinator-test"), lambda _: None, lambda: None)
    coordinator = NS(_spotserve_context_fence=fence,
                     engines=[NS(request_counts=[0, int(rank < size)]) for rank in range(4)])
    native_counts = pinned_method("coordinator.py", "DPCoordinatorProc", "_get_engine_counts", {"copy": copy})
    coordinator._get_engine_counts = lambda **kw: native_counts(coordinator, **kw)
    return coordinator


@contextmanager
def patched_coordinator():
    text = PATCH.read_text()
    with patched_sources() as root:
        def apply(reverse=False, dry_run=False, selected=text):
            args = ["patch", "--batch", "--force", "--fuzz=0", "-p1"]
            if reverse:
                args.append("-R")
            if dry_run:
                args.append("--dry-run")
            result = subprocess.run(args, input=selected, text=True, capture_output=True, cwd=root)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)
        apply()
        try:
            yield root, apply
        finally:
            apply(reverse=True)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM source")
class CoordinatorIdleTailTests(unittest.TestCase):
    def test_native_membership_binding_rolls_back_every_source_identity_and_cached_count(self):
        for size in (2, 3):
            coordinator = fixture(size)
            fence = coordinator._spotserve_context_fence
            source, identities = coordinator.engines, tuple(coordinator.engines)
            refs = [row.request_counts for row in source]
            cached = coordinator._get_engine_counts(do_copy=True)
            before = copy.deepcopy(cached)
            seen = []
            native = coordinator._get_engine_counts
            def observe(**kw):
                seen.append((len(coordinator.engines), fence.phase))
                return native(**kw)
            coordinator._get_engine_counts = observe
            self.assertTrue(handle_idle_tail_probe(coordinator, message(size), 1, False, cached))
            self.assertEqual(seen, [(4, "holding"), (size, "coordinator_binding_probe")])
            self.assertIs(coordinator.engines, source)
            self.assertTrue(all(row is saved for row, saved in zip(source, identities)))
            self.assertTrue(all(row.request_counts is ref for row, ref in zip(source, refs)))
            self.assertEqual(cached, before)
            receipt = fence.capabilities()["idle_tail_probe"]
            self.assertEqual(receipt["status"], "binding_rolled_back")
            self.assertEqual(receipt["candidate_engine_count"], size)
            self.assertEqual(receipt["source_engine_count"], 4)
            self.assertEqual(fence.phase, "holding")
            self.assertIsNone(fence.error)
            self.assertEqual(fence.active, "coordinator-test")
            for field in ("candidate_frame_published", "wave_started", "coordinator_membership_changed",
                          "core_group_readiness_verified", "worker_installation_verified",
                          "target_owned_kv_ack", "serving_topology_activated",
                          "resize_committed", "kv_recovery_verified", "formal_ready"):
                self.assertIs(receipt[field], False)

    def test_unrelated_controls_are_left_to_the_existing_handler(self):
        for row in ((CONTROL_MARKER, "freeze", "other"), (0, 1), ("SCALE_ELASTIC_EP", 3),
                    (CONTROL_MARKER, {"action": "other"}, "tx")):
            coordinator = fixture()
            self.assertFalse(handle_idle_tail_probe(coordinator, row, 1, False, None))
            self.assertIsNone(getattr(coordinator._spotserve_context_fence, "_spotserve_idle_tail_probe", None))

    def test_bad_geometry_wave_transaction_running_or_busy_counts_reject_before_binding(self):
        for fault in ("size", "wave", "transaction", "running", "counts", "cache", "descriptor", "extra"):
            with self.subTest(fault=fault):
                coordinator = fixture()
                source = coordinator.engines
                row = message()
                payload = row[1]
                cached = coordinator._get_engine_counts(do_copy=True)
                running = False
                if fault == "size":
                    payload["target_size"] = True
                elif fault == "wave":
                    payload["source_wave"] = 2
                elif fault == "transaction":
                    row = (row[0], payload, "other")
                elif fault == "running":
                    running = True
                elif fault == "counts":
                    coordinator.engines[3].request_counts[1] = 1
                elif fault == "cache":
                    cached[3][0] = 1
                elif fault == "descriptor":
                    payload["descriptor_id"] = "unverified"
                else:
                    payload["unchecked_commit"] = True
                self.assertTrue(handle_idle_tail_probe(coordinator, row, 1, running, cached))
                self.assertIs(coordinator.engines, source)
                fence = coordinator._spotserve_context_fence
                self.assertIsNotNone(fence.error)
                self.assertEqual(fence.active, "coordinator-test")
                self.assertEqual(fence.phase, "reconciliation_required")

    def test_repeat_control_is_not_a_second_binding_or_source_resume_permission(self):
        coordinator = fixture()
        for _ in range(2):
            handle_idle_tail_probe(coordinator, message(), 1, False, None)
        fence = coordinator._spotserve_context_fence
        self.assertTrue(fence.capabilities()["idle_tail_probe"]["replay_rejected"])
        sent = []
        self.assertEqual(fence.handle((CONTROL_MARKER, "resume", "coordinator-test"),
                                     sent.append, lambda: sent.append("wave")), "error")
        self.assertEqual(sent, [])

    def test_capability_receipt_is_detached_from_owned_record(self):
        coordinator = fixture()
        handle_idle_tail_probe(coordinator, message(), 1, False, None)
        fence = coordinator._spotserve_context_fence
        receipt = fence.capabilities()["idle_tail_probe"]
        receipt["status"] = "forged"
        self.assertEqual(fence.capabilities()["idle_tail_probe"]["status"], "binding_rolled_back")

    def test_malformed_previous_record_or_shared_count_references_fail_closed(self):
        for fault in ("record", "counts"):
            coordinator = fixture()
            original = coordinator.engines
            if fault == "record":
                coordinator._spotserve_context_fence._spotserve_idle_tail_probe = object()
            else:
                coordinator.engines[2].request_counts = coordinator.engines[1].request_counts
            handle_idle_tail_probe(coordinator, message(), 1, False, None)
            self.assertIs(coordinator.engines, original)
            self.assertIsNotNone(coordinator._spotserve_context_fence.error)
            self.assertEqual(coordinator._spotserve_context_fence.phase, "reconciliation_required")

    def test_foreign_membership_and_cache_mutations_cannot_be_acknowledged(self):
        for fault in ("membership", "source_tail", "cache", "phase"):
            coordinator = fixture()
            original = coordinator.engines
            cached = coordinator._get_engine_counts(do_copy=True)
            native = coordinator._get_engine_counts
            calls = 0
            foreign = [NS(request_counts=[0, 0])]
            def corrupt(**kw):
                nonlocal calls
                calls += 1
                result = native(**kw)
                if calls == 2:
                    if fault == "membership":
                        coordinator.engines = foreign
                    elif fault == "source_tail":
                        original[3] = NS(request_counts=original[3].request_counts)
                    elif fault == "cache":
                        cached[0][0] += 1
                    else:
                        coordinator._spotserve_context_fence.phase = "foreign"
                return result
            coordinator._get_engine_counts = corrupt
            handle_idle_tail_probe(coordinator, message(), 1, False, cached)
            self.assertEqual(coordinator._spotserve_context_fence.phase, "reconciliation_required")
            self.assertIn("unknown_binding_ownership", coordinator._spotserve_context_fence.error)
            if fault == "membership":
                self.assertIs(coordinator.engines, foreign)

    def test_known_getter_failure_restores_source_and_never_emits_resume_or_success(self):
        coordinator = fixture()
        original = coordinator.engines
        native = coordinator._get_engine_counts
        def fail(**kw):
            if len(coordinator.engines) == 3:
                raise ValueError("injected native getter failure")
            return native(**kw)
        coordinator._get_engine_counts = fail
        handle_idle_tail_probe(coordinator, message(), 1, False, None)
        self.assertIs(coordinator.engines, original)
        fence = coordinator._spotserve_context_fence
        self.assertEqual(fence.phase, "reconciliation_required")
        self.assertEqual(fence.capabilities()["idle_tail_probe"]["status"], "reconciliation_required")

    def test_old_context_handler_rejects_probe_without_broadcasting_a_wave(self):
        fence = CoordinatorContextFence()
        fence.handle((CONTROL_MARKER, "freeze", "coordinator-test"), lambda _: None, lambda: None)
        sends = []
        self.assertEqual(fence.handle(message(), sends.append, lambda: sends.append("wave")), "error")
        self.assertEqual(sends, [])
        self.assertEqual(fence.active, "coordinator-test")

    def test_optional_patch_preserves_prior_reverse_checks_and_unmodified_loop_body(self):
        with patched_coordinator() as (root, apply):
            baseline = (ROOT / "sllm_store/vllm_patch/runtime_context_fence.patch").read_text()
            # Limit this check to coordinator hunks, matching normal source
            # installer checks without requiring the unrelated frozen patches.
            block = baseline.split("diff --git a/vllm/v1/engine/coordinator.py", 1)[1]
            block = "diff --git a/vllm/v1/engine/coordinator.py" + block.split("diff --git", 1)[0]
            apply(reverse=True, dry_run=True, selected=block)
            import ast
            ast.parse((root / "vllm/v1/engine/coordinator.py").read_text())


@unittest.skipUnless(zmq and msgspec and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                     "requires optional ZMQ/msgspec and pinned source")
class CoordinatorIdleTailSocketTests(unittest.TestCase):
    def test_native_event_loop_acks_probe_only_after_rollback_and_resumes_all_four_old_subscribers(self):
        for size in (2, 3):
            with self.subTest(size=size), patched_coordinator() as (root, _), tempfile.TemporaryDirectory(
                    prefix="coordinator-tail-probe-") as tmp:
                cls, outputs = coordinator_fixture(root)
                coordinator = cls(4, min_stats_update_interval_ms=1)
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
                        sock.setsockopt(zmq.SUBSCRIBE, b"")
                        sock.setsockopt(zmq.RCVTIMEO, 3000)
                        sock.connect(addresses[2])
                        sockets.append(sock)
                    for sock in sockets:
                        self.assertEqual(sock.recv(), b"READY")
                    front, back = ctx.socket(zmq.XSUB), ctx.socket(zmq.PUSH)
                    sockets.extend((front, back))
                    front.setsockopt(zmq.RCVTIMEO, 3000)
                    front.connect(addresses[0])
                    back.connect(addresses[1])
                    front.send(b"\x01")
                    front.recv()
                    front.send(msgspec.msgpack.encode((CONTROL_MARKER, "freeze", "coordinator-test")))
                    for sock in sockets[:4]:
                        kind, row = sock.recv_multipart()
                        self.assertEqual(kind, Kind.SPOTSERVE_CONTEXT_CONTROL.value)
                        self.assertEqual(msgspec.msgpack.decode(row), ["freeze", "coordinator-test"])
                    back.send(msgspec.msgpack.encode(outputs(wave_complete=0)))
                    deadline = time.monotonic() + 3
                    while True:
                        stats = msgspec.msgpack.decode(front.recv())
                        if stats[1] == 1 and not stats[2] and stats[3]["active_transaction"] == "coordinator-test":
                            break
                        self.assertLess(time.monotonic(), deadline)
                    original, refs = coordinator.engines, tuple(coordinator.engines)
                    front.send(msgspec.msgpack.encode(message(size)))
                    deadline = time.monotonic() + 3
                    while True:
                        stats = msgspec.msgpack.decode(front.recv())
                        if stats[3].get("idle_tail_probe"):
                            break
                        self.assertLess(time.monotonic(), deadline)
                    receipt = stats[3]["idle_tail_probe"]
                    self.assertEqual(receipt["status"], "binding_rolled_back")
                    self.assertEqual(receipt["candidate_engine_count"], size)
                    self.assertEqual(len(stats[0]), 4)  # Never publish a target frame during the probe.
                    self.assertEqual(stats[1:3], [1, False])
                    self.assertIs(coordinator.engines, original)
                    self.assertTrue(all(row is saved for row, saved in zip(original, refs)))
                    self.assertEqual(stats[3]["phase"], "holding")
                    for sock in sockets[:4]:
                        self.assertFalse(sock.poll(10), "probe must not broadcast any control/start wave")
                    front.send(msgspec.msgpack.encode((CONTROL_MARKER, "resume", "coordinator-test")))
                    for sock in sockets[:4]:
                        control, wave = sock.recv_multipart(), sock.recv_multipart()
                        self.assertEqual(msgspec.msgpack.decode(control[1]), ["resume", "coordinator-test"])
                        self.assertEqual(wave[0], Kind.START_DP_WAVE.value)
                        self.assertEqual(msgspec.msgpack.decode(wave[1]), [1, None])
                finally:
                    for sock in sockets:
                        sock.close(linger=0)
                    ctx.term()
                    coordinator.ctx.term()
                    thread.join(timeout=3)
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
