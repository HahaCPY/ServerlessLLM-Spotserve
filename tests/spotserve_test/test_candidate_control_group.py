"""Real independent CPU Gloo groups; no native model or serving activation."""

import ast
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import (
    CandidateCoreControlGroup, ControlGroupSpec, guard_source_resume_with_candidate,
)
from sllm.vllm_context_fence import core_fence_control, core_fence_state
from test_context_fence import make_core

try:
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp
except ImportError:
    torch = dist = mp = None


def frozen_core(rank=0, group=None):
    core = make_core(rank)
    core.dp_group = group or NS(rank=lambda: rank, size=lambda: 4)
    config = core.vllm_config.parallel_config
    config.data_parallel_master_ip = "127.0.0.1"
    config.data_parallel_master_port = 27120
    config._data_parallel_master_port_list = [27125, 27126]
    core_fence_control(core, ("freeze", "control-test"))
    core.engines_running = False
    digest = core_fence_state(core, "control-test")["metadata_digest"]
    return core, digest


class CandidateControlGroupTests(unittest.TestCase):
    def candidate(self, rank=0, size=2, create=None, destroy=None):
        core, digest = frozen_core(rank)
        calls, destroyed = [], []

        def factory(spec, index):
            calls.append((spec, index))
            return NS(size=lambda: size, rank=lambda: rank)

        value = CandidateCoreControlGroup(
            core, ControlGroupSpec("control-test", size, "127.0.0.1", 27130), digest,
            create_group=factory if create is None else create,
            destroy_group=destroyed.append if destroy is None else destroy)
        return value, core, calls, destroyed

    def test_prepare_and_discard_preserve_source_group_config_requests_and_ports(self):
        value, core, calls, destroyed = self.candidate()
        original_group = core.dp_group
        original_request = core.scheduler.requests["request"]
        ports = core.vllm_config.parallel_config._data_parallel_master_port_list
        prepared = value.prepare()
        self.assertEqual(prepared["status"], "prepared")
        self.assertFalse(prepared["serving_topology_activated"])
        group = value.group
        self.assertEqual(len(calls), 1)
        self.assertIs(core.dp_group, original_group)
        self.assertEqual(value.discard()["status"], "discarded")
        self.assertEqual(destroyed, [group])
        self.assertIs(core.dp_group, original_group)
        self.assertIs(core.scheduler.requests["request"], original_request)
        self.assertIs(core.vllm_config.parallel_config._data_parallel_master_port_list, ports)
        self.assertEqual(ports, [27125, 27126])
        self.assertEqual(core.vllm_config.parallel_config.data_parallel_size, 4)

    def test_nonmember_never_creates_or_destroys_a_candidate_group(self):
        value, _, calls, destroyed = self.candidate(rank=3)
        self.assertFalse(value.prepare()["candidate_member"])
        self.assertEqual(value.probe()["status"], "probe_verified")
        value.discard()
        self.assertFalse(calls)
        self.assertFalse(destroyed)

    def test_invalid_specs_do_not_allocate(self):
        for size, host, port, timeout in ((1, "127.0.0.1", 27130, 30),
                                          (4, "127.0.0.1", 27130, 30),
                                          (True, "127.0.0.1", 27130, 30),
                                          (2, "untrusted-host", 27130, 30),
                                          (2, "127.0.0.1", 0, 30),
                                          (2, "127.0.0.1", 27130, float("inf"))):
            with self.assertRaises(ModelContextError):
                ControlGroupSpec("control-test", size, host, port, timeout)

    def test_wrong_source_digest_transaction_or_reserved_port_does_no_network(self):
        for fault in ("digest", "transaction", "port", "not_frozen"):
            value, core, calls, _ = self.candidate()
            if fault == "digest":
                value.source_digest = "foreign"
            elif fault == "transaction":
                value.spec = ControlGroupSpec("foreign", 2, "127.0.0.1", 27130)
            elif fault == "port":
                value.spec = ControlGroupSpec("control-test", 2, "127.0.0.1", 27125)
            else:
                core._spotserve_context_frozen = False
            with self.assertRaises(ModelContextError):
                value.prepare()
            self.assertEqual(calls, [])

    def test_no_parallel_preparation_or_descriptor_replay(self):
        value, core, calls, _ = self.candidate()
        value.prepare()
        other = CandidateCoreControlGroup(core, value.spec, value.source_digest,
                                           create_group=lambda *_: self.fail("must not create"))
        with self.assertRaisesRegex(ModelContextError, "requires_reconciliation"):
            other.prepare()
        value.discard()
        with self.assertRaisesRegex(ModelContextError, "replayed"):
            other.prepare()
        self.assertEqual(len(calls), 1)

    def test_creation_failure_has_one_attempt_keeps_source_and_prevents_blind_retry(self):
        calls = []

        def fail(spec, rank):
            calls.append((spec.port, rank))
            raise TimeoutError("injected_creation_timeout")

        value, core, _, destroyed = self.candidate(create=fail)
        original = core.dp_group
        with self.assertRaises(TimeoutError):
            value.prepare()
        self.assertEqual(value.status, "reconciliation_required")
        self.assertEqual(calls, [(27130, 0)])
        with self.assertRaises(ModelContextError):
            value.discard()
        with self.assertRaises(ModelContextError):
            value.prepare()
        self.assertIs(core.dp_group, original)
        self.assertFalse(destroyed)

    def test_cleanup_failure_is_not_an_ack_or_automatic_retry(self):
        calls = []

        def destroy(group):
            calls.append(group)
            raise TimeoutError("injected_destroy_timeout")

        value, core, _, _ = self.candidate(destroy=destroy)
        value.prepare()
        candidate, original = value.group, core.dp_group
        with self.assertRaises(TimeoutError):
            value.discard()
        self.assertIs(value.group, candidate)
        self.assertIs(core.dp_group, original)
        self.assertEqual(value.status, "reconciliation_required")
        with self.assertRaises(ModelContextError):
            value.discard()
        self.assertEqual(calls, [candidate])

    def test_changed_source_does_not_authorize_discard_or_fabricated_restoration(self):
        value, core, _, destroyed = self.candidate()
        value.prepare()
        core.vllm_config.parallel_config.data_parallel_master_port += 1
        with self.assertRaisesRegex(ModelContextError, "source_identity"):
            value.discard()
        self.assertFalse(destroyed)
        self.assertEqual(value.status, "reconciliation_required")

    def test_aliased_old_group_is_never_destroyed_as_candidate(self):
        value, core, _, destroyed = self.candidate()
        value.create_group = lambda *_: core.dp_group
        with self.assertRaisesRegex(ModelContextError, "geometry_invalid"):
            value.prepare()
        with self.assertRaises(ModelContextError):
            value.discard()
        self.assertFalse(destroyed)

    @unittest.skipIf(torch is None, "requires CPU torch")
    def test_forged_peer_identity_is_not_a_verified_group(self):
        value, _, _, destroyed = self.candidate()
        value.prepare()

        def gather(outputs, inputs):
            for rank, tensor in enumerate(outputs[0]):
                tensor.copy_(inputs[0])
                tensor[0] = rank
            outputs[0][1][1] += 1
            return NS(wait=lambda: None)

        value.group.allgather = gather
        with self.assertRaisesRegex(ModelContextError, "peer_identity_mismatch"):
            value.probe()
        self.assertEqual(value.status, "reconciliation_required")
        self.assertFalse(destroyed)


def pinned_gloo_module():
    source = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"]) / "distributed_utils.py"
    tree = ast.parse(source.read_text())
    method = next(node for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name == "init_gloo_process_group")
    prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    namespace = {"torch": torch, "ProcessGroup": dist.ProcessGroup,
                 "is_torch_equal_or_newer": lambda version: True}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix, method], type_ignores=[])),
                 str(source), "exec"), namespace)
    module = ModuleType("vllm.distributed.utils")
    module.init_gloo_process_group = namespace["init_gloo_process_group"]
    return module


def distributed_worker(rank, root, ports, queue):
    torch.set_num_threads(1)
    old = dist.ProcessGroupGloo(dist.FileStore(str(Path(root) / "old"), 4), rank, 4,
                                 timedelta(seconds=30))
    core, digest = frozen_core(rank, old)
    original_request = core.scheduler.requests["request"]
    proofs = []

    def old_sum():
        value = torch.tensor([rank + 1], dtype=torch.int64)
        old.allreduce([value]).wait()
        assert value.item() == 10

    try:
        module = pinned_gloo_module()
        with patch.dict(sys.modules, {module.__name__: module}):
            for size, port in zip((2, 3), ports):
                old_sum()
                spec = ControlGroupSpec("control-test", size, "127.0.0.1", port, 10)
                source = core_fence_state(core, "control-test")
                value = CandidateCoreControlGroup(core, spec, digest)
                result = value.prepare()
                assert result["candidate_member"] is (rank < size)
                try:
                    guard_source_resume_with_candidate(core)
                except ModelContextError:
                    pass
                else:
                    raise AssertionError("all candidate members and standbys must block source resume")
                probe = value.probe()
                assert probe["status"] == "probe_verified"
                old_sum()  # Old four-core group is still functional alongside the candidate.
                discard = value.discard()
                assert discard["status"] == "discarded"
                guard_source_resume_with_candidate(core)
                old_sum()
                assert core.dp_group is old
                assert core.scheduler.requests["request"] is original_request
                assert core_fence_state(core, "control-test")["metadata_digest"] == digest
                assert core.vllm_config.parallel_config.data_parallel_size == 4
                assert not dist.is_initialized()  # No default group pollution.
                proofs.append({"target_size": size, "port": port, "source": source,
                               "probe": probe, "discard": discard})
        # Keep large evidence out of the queue: join-before-read would otherwise
        # risk pipe backpressure. These files are owned by this temporary test.
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps(proofs))
        queue.put({"rank": rank, "candidate_sizes": [2, 3], "source_size": old.size()})
    finally:
        old.shutdown()


@unittest.skipUnless(torch is not None and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE")
                     and (Path(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE", "/missing")) /
                          "distributed_utils.py").is_file(), "requires pinned Gloo helper and CPU torch")
class CandidateControlGroupDistributedTests(unittest.TestCase):
    def test_four_old_cores_prepare_probe_and_discard_two_and_three_rank_groups(self):
        with tempfile.TemporaryDirectory(prefix="candidate-core-gloo-") as tmp:
            sockets = [socket.socket(), socket.socket()]
            try:
                for sock in sockets:
                    sock.bind(("127.0.0.1", 0))
                ports = [sock.getsockname()[1] for sock in sockets]
            finally:
                for sock in sockets:
                    sock.close()
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(distributed_worker, args=(tmp, ports, queue), nprocs=4, join=True)
            rows = [queue.get() for _ in range(4)]
            self.assertEqual({row["rank"] for row in rows}, set(range(4)))
            self.assertTrue(all(row["candidate_sizes"] == [2, 3] and row["source_size"] == 4 for row in rows))
            from sllm.spot.topology_control import validate_prepared_control_groups

            proofs = [json.loads((Path(tmp) / f"rank-{rank}.json").read_text()) for rank in range(4)]
            for index, (size, port) in enumerate(zip((2, 3), ports)):
                actual = [row[index] for row in proofs]
                spec = ControlGroupSpec("control-test", size, "127.0.0.1", port, 10)
                report = validate_prepared_control_groups(
                    spec, [row["source"] for row in actual], [row["probe"] for row in actual])
                self.assertEqual(report["acknowledged_old_core_ranks"], list(range(4)))
                self.assertEqual(report["candidate_core_ranks"], list(range(size)))
                self.assertFalse(report["serving_topology_activated"])
                self.assertTrue(all(row["discard"]["status"] == "discarded"
                                    and row["discard"]["candidate_group_present"] is False for row in actual))


if __name__ == "__main__":
    unittest.main()
