"""Core binding/rollback on CPU; never worker decode or serving cutover."""

from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import (
    CandidateCoreControlGroup, ControlGroupSpec, guard_source_resume_with_candidate,
)
from sllm.vllm_context_fence import core_fence_control, core_fence_state
from test_candidate_control_group import pinned_gloo_module
from test_context_fence import make_core
from test_native_topology_boundary import pinned_method

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    torch = dist = mp = None


def core_fixture(rank, size, group=None):
    core = make_core(rank)
    if rank >= size:
        core.scheduler.requests.clear()
    core.dp_group = group if group is not None else NS(size=lambda: 4, rank=lambda: rank)
    core.step_counter = 17
    p = core.vllm_config.parallel_config
    p.data_parallel_master_ip, p.data_parallel_master_port = "127.0.0.1", 27120
    p._data_parallel_master_port_list = [27125, 27126]
    core_fence_control(core, ("freeze", "control-test"))
    core.engines_running = False
    source = core_fence_state(core, "control-test")
    return core, source


def unit_candidate(rank=0, size=3):
    core, source = core_fixture(rank, size)
    candidate = CandidateCoreControlGroup(core,
        ControlGroupSpec("control-test", size, "127.0.0.1", 27130), source["metadata_digest"],
        create_group=lambda *_: NS(size=lambda: size, rank=lambda: rank), destroy_group=lambda _: None)
    candidate.prepare()
    def gather(outputs, inputs):
        for index, value in enumerate(outputs[0]):
            value.copy_(inputs[0])
            value[0] = index
        return NS(wait=lambda: None)
    if candidate.member:
        candidate.group.allgather = gather
    candidate.probe()
    calls = []
    def reduce(busy):
        calls.append(busy)
        assert core.dp_group is candidate.group
        assert core.vllm_config.parallel_config is not candidate.old_config
        assert core.vllm_config.parallel_config.data_parallel_size == size
        assert core.vllm_config.parallel_config.data_parallel_master_port == candidate.spec.port
        assert core._spotserve_context_frozen and not core.engines_running
        core.step_counter += 1
        return len(calls) == 2
    core._has_global_unfinished_reqs = reduce
    return candidate, core, source, calls


@unittest.skipIf(torch is None, "requires CPU torch for group identity probe")
class CoreControlBindingTests(unittest.TestCase):
    def test_members_bind_real_core_fields_and_restore_exact_source_references(self):
        for size in (2, 3):
            for rank in range(size):
                with self.subTest(size=size, rank=rank):
                    value, core, source, calls = unit_candidate(rank, size)
                    config, group = core.vllm_config.parallel_config, core.dp_group
                    request = core.scheduler.requests["request"]
                    snapshot, deferred = core._spotserve_context_snapshot, core._spotserve_context_deferred
                    report = value.probe_binding()
                    self.assertEqual(report["status"], "binding_rolled_back")
                    self.assertTrue(report["native_idle_reduction_verified"])
                    self.assertEqual(calls, [False, rank == 0])
                    self.assertIs(core.vllm_config.parallel_config, config)
                    self.assertIs(core.dp_group, group)
                    self.assertIs(core._spotserve_context_snapshot, snapshot)
                    self.assertIs(core._spotserve_context_deferred, deferred)
                    self.assertIs(core.scheduler.requests["request"], request)
                    self.assertEqual(core.step_counter, 17)
                    self.assertEqual(core_fence_state(core, "control-test"), source)
                    with self.assertRaisesRegex(ModelContextError, "single_verified_probe"):
                        value.probe_binding()
                    with self.assertRaisesRegex(ModelContextError, "requires_candidate_discard"):
                        guard_source_resume_with_candidate(core)
                    value.discard()
                    guard_source_resume_with_candidate(core)

    def test_idle_standby_never_enters_collective_or_binds_candidate_geometry(self):
        for size in (2, 3):
            for rank in range(size, 4):
                value, core, source, calls = unit_candidate(rank, size)
                report = value.probe_binding()
                self.assertFalse(report["core_binding_exercised"])
                self.assertTrue(report["standby_kept_original_group"])
                self.assertEqual(calls, [])
                self.assertEqual(core_fence_state(core, "control-test"), source)
                value.discard()

    def test_busy_or_deferred_standby_is_rejected_before_binding(self):
        for fault in ("request", "deferred"):
            value, core, _, calls = unit_candidate(rank=3)
            if fault == "request":
                # An independent busy source fixture captured before prepare.
                core._spotserve_context_snapshot = None
                core.scheduler.requests.update(make_core().scheduler.requests)
                value.source_digest = core_fence_state(core, "control-test")["metadata_digest"]
            else:
                core._spotserve_context_deferred.append(("ADD", "pending"))
            with self.assertRaisesRegex(ModelContextError, "idle_tail"):
                value.probe_binding()
            self.assertEqual(value.status, "probe_verified")
            self.assertEqual(core.vllm_config.parallel_config.data_parallel_size, 4)
            self.assertEqual(calls, [])

    def test_original_thread_required_without_mutation(self):
        value, core, _, calls = unit_candidate()
        errors = []
        def other_thread():
            try:
                value.probe_binding()
            except ModelContextError as exc:
                errors.append(str(exc))
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join(timeout=2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, ["candidate_binding_requires_original_core_thread"])
        self.assertEqual(calls, [])
        self.assertEqual(value.status, "probe_verified")
        self.assertIs(core.dp_group, value.old_group)

    def test_prepared_but_unverified_group_and_foreign_ledger_cannot_bind(self):
        for fault in ("unverified", "ledger"):
            value, core, _, calls = unit_candidate()
            if fault == "unverified":
                value.status = "prepared"
            else:
                core._spotserve_candidate_control_groups["active"] = object()
            with self.assertRaises(ModelContextError):
                value.probe_binding()
            self.assertEqual(calls, [])
            self.assertIs(core.dp_group, value.old_group)

    def test_collective_timeout_restores_source_pointers_but_is_not_cleanup_or_resume_ack(self):
        value, core, _, calls = unit_candidate()
        def timeout(_):
            calls.append("one_attempt")
            raise TimeoutError("injected collective timeout")
        core._has_global_unfinished_reqs = timeout
        with self.assertRaises(TimeoutError):
            value.probe_binding()
        self.assertEqual(calls, ["one_attempt"])
        self.assertIs(core.dp_group, value.old_group)
        self.assertIs(core.vllm_config.parallel_config, value.old_config)
        self.assertEqual(value.status, "reconciliation_required")
        self.assertTrue(core._spotserve_context_frozen)
        for action in (value.probe_binding, value.discard,
                       lambda: guard_source_resume_with_candidate(core)):
            with self.assertRaises(ModelContextError):
                action()

    def test_foreign_core_binding_or_changed_phase_is_not_overwritten(self):
        for fault in ("group", "phase", "ledger"):
            value, core, _, _ = unit_candidate()
            foreign = object()
            def corrupt(_):
                if fault == "group":
                    core.dp_group = foreign
                elif fault == "phase":
                    core._spotserve_context_phase = "foreign"
                else:
                    core._spotserve_candidate_control_groups["active"] = foreign
                return False
            core._has_global_unfinished_reqs = corrupt
            with self.assertRaisesRegex(ModelContextError, "unknown_ownership"):
                value.probe_binding()
            self.assertEqual(value.status, "reconciliation_required")
            self.assertTrue(core._spotserve_context_frozen)
            if fault == "group":
                self.assertIs(core.dp_group, foreign)
            self.assertIsNot(core.vllm_config.parallel_config, value.old_config)

    def test_reentrant_legacy_snapshot_poll_fails_closed_without_clearing_integrity_error(self):
        value, core, _, _ = unit_candidate()
        core._has_global_unfinished_reqs = lambda _: core_fence_state(core, "control-test")
        with self.assertRaisesRegex(ModelContextError, "unknown_ownership"):
            value.probe_binding()
        self.assertEqual(core._spotserve_context_error, "context_fence_source_changed_while_frozen")
        self.assertEqual(value.status, "reconciliation_required")
        self.assertTrue(core._spotserve_context_frozen)

    def test_request_or_source_config_corruption_does_not_manufacture_success(self):
        for fault in ("token", "config", "deferred"):
            value, core, _, _ = unit_candidate()
            count = 0
            def corrupt(_):
                nonlocal count
                count += 1
                if count == 2:
                    if fault == "token":
                        core.scheduler.requests["request"].all_token_ids[-1] = 999
                    elif fault == "config":
                        value.old_config.data_parallel_master_port += 1
                    else:
                        core._spotserve_context_deferred.append(("ADD", "unexpected"))
                return count == 2
            core._has_global_unfinished_reqs = corrupt
            with self.assertRaises(ModelContextError):
                value.probe_binding()
            self.assertEqual(value.status, "reconciliation_required")
            self.assertTrue(core._spotserve_context_frozen)
            with self.assertRaises(ModelContextError):
                value.discard()


def binding_worker(rank, root, ports):
    torch.set_num_threads(1)
    old = dist.ProcessGroupGloo(dist.FileStore(str(Path(root) / "old"), 4), rank, 4,
                                timedelta(seconds=20))
    unfinished = pinned_method("parallel_config.py", "ParallelConfig", "has_unfinished_dp",
                                {"torch": torch, "ReduceOp": dist.ReduceOp})
    native = pinned_method("core.py", "DPEngineCoreProc", "_has_global_unfinished_reqs",
                            {"ParallelConfig": NS(has_unfinished_dp=unfinished)})
    proofs = []
    try:
        module = pinned_gloo_module()
        with patch.dict(sys.modules, {module.__name__: module}):
            for size, port in zip((2, 3), ports):
                core, source = core_fixture(rank, size, old)
                core._has_global_unfinished_reqs = MethodType(native, core)
                spec = ControlGroupSpec("control-test", size, "127.0.0.1", port, 10)
                value = CandidateCoreControlGroup(core, spec, source["metadata_digest"])
                value.prepare()
                prepared = value.probe()
                report = value.probe_binding()
                assert report["status"] == "binding_rolled_back"
                assert core.dp_group is old and core.step_counter == 17
                assert core_fence_state(core, "control-test") == source
                # Every original rank still participates after the target
                # subgroup reductions. This is deliberately NOT GPU release.
                total = torch.tensor([rank + 1])
                old.allreduce([total]).wait()
                assert total.item() == 10
                value.discard()
                guard_source_resume_with_candidate(core)
                assert not dist.is_initialized()
                proofs.append({"rank": rank, "source": source, "prepared": prepared,
                               "binding": report, "discarded": value.status})
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps(proofs))
    finally:
        old.shutdown()


@unittest.skipUnless(torch is not None and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE")
    and (Path(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE", "/missing")) /
         "parallel_config.py").is_file(), "requires CPU torch and pinned ParallelConfig source")
class RealCoreControlBindingTests(unittest.TestCase):
    def test_four_processes_bind_native_core_idle_reductions_to_ep2_and_ep3_then_restore(self):
        with tempfile.TemporaryDirectory(prefix="native-core-binding-") as tmp:
            sockets = [socket.socket(), socket.socket()]
            try:
                for sock in sockets:
                    sock.bind(("127.0.0.1", 0))
                ports = [sock.getsockname()[1] for sock in sockets]
            finally:
                for sock in sockets:
                    sock.close()
            mp.spawn(binding_worker, args=(tmp, ports), nprocs=4, join=True)
            proofs = [json.loads((Path(tmp) / f"rank-{rank}.json").read_text()) for rank in range(4)]
            from sllm.spot.topology_control import validate_prepared_control_groups
            for index, (size, port) in enumerate(zip((2, 3), ports)):
                rows = [rank[index] for rank in proofs]
                validate_prepared_control_groups(ControlGroupSpec("control-test", size, "127.0.0.1", port, 10),
                    [row["source"] for row in rows], [row["prepared"] for row in rows])
                for rank, row in enumerate(rows):
                    self.assertIs(row["binding"]["core_binding_exercised"], rank < size)
                    self.assertTrue(row["binding"]["source_snapshot_restored"])
                    self.assertEqual(row["discarded"], "discarded")
                    for field in ("serving_topology_activated", "worker_groups_activated",
                                  "coordinator_membership_changed", "resize_committed",
                                  "kv_recovery_verified", "formal_ready"):
                        self.assertIs(row["binding"][field], False)


if __name__ == "__main__":
    unittest.main()
