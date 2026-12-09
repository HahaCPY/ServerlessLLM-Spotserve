"""Joined rollback diagnostics; never a target-serving or KV-commit pass."""

import ast
import asyncio
import copy
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import sys
import socket
import tarfile
import tempfile
from types import MethodType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import core_fence_state
from sllm.vllm_candidate_control_group import ControlGroupSpec, guard_source_resume_with_candidate
from sllm.vllm_context_fence import prepare_core_resume
from sllm.vllm_coordinator_idle_tail import CoordinatorIdleTailFence, handle_idle_tail_probe
from sllm.vllm_frozen_weight_stage import frozen_context_weight_stage
from sllm.spot.context_fence_adapter import fenced_add_request
from sllm.spot.joint_topology_probe import JointTopologyRollbackProbe
from test_candidate_control_group import frozen_core
from test_frozen_binding import proof
from test_idle_tail_topology import fixture
from test_native_topology_boundary import pinned_method
from test_core_control_binding import core_fixture, torch, dist, mp
from test_candidate_control_group import pinned_gloo_module


class JointTopologyBoundaryDiagnosis(unittest.TestCase):
    def test_existing_frozen_utility_has_no_control_group_transaction_action(self):
        archive = Path(__file__).resolve().parents[4] / "cscc-frozen-binding-r11-build-context-20261112-r1.tar.gz"
        if not archive.is_file():
            self.skipTest("immutable r11 source required")
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                         "65bc8f9bc1507a58c0dfc587164939a91a543b7effbdb203c93a421247a95660")
        with tarfile.open(archive) as old:
            tree = ast.parse(old.extractfile("sllm/vllm_frozen_weight_stage.py").read())
        method = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "frozen_context_weight_stage")
        namespace = {"ModelContextError": ModelContextError}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                     "immutable-r11-dispatch", "exec"), namespace)
        core, digest = frozen_core()
        original = core_fence_state(core, "control-test")
        with self.assertRaisesRegex(ModelContextError, "action_or_payload_invalid"):
            namespace[method.name](core, "control-test", digest, "control_prepare", {})
        self.assertEqual(core_fence_state(core, "control-test"), original)
        self.assertFalse(hasattr(core, "_spotserve_candidate_control_groups"))


def fake_group(spec, rank):
    def gather(outputs, inputs):
        for index, value in enumerate(outputs[0]):
            value.copy_(inputs[0])
            value[0] = index
        return NS(wait=lambda: None)
    return NS(rank=lambda: rank, size=lambda: spec.target_size, allgather=gather)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned native methods")
class JointRollbackTests(unittest.IsolatedAsyncioTestCase):
    def harness(self, fault=None, hold_weights=None):
        frontend, cores, client, _ = fixture()
        fence, spec = frontend.fence, frontend.spec
        calls, destroys, sent, delivered = [], [], [], []
        native_counts = pinned_method("coordinator.py", "DPCoordinatorProc", "_get_engine_counts", {"copy": copy})
        coordinator = NS(_spotserve_context_fence=CoordinatorIdleTailFence(),
                         engines=[NS(request_counts=[0, 0]) for _ in range(4)])
        coordinator._get_engine_counts = lambda **kw: native_counts(coordinator, **kw)
        coordinator._spotserve_context_fence.handle(("SPOTSERVE_CONTEXT_FENCE", "freeze", spec.transaction_id),
                                                   lambda _: None, lambda: None)
        client._ensure_stats_update_task = lambda: None
        client.resources.stats_update_task = None
        client.get_core_engine_for_request = MethodType(pinned_method("core_client.py", "DPLBAsyncMPClient",
            "get_core_engine_for_request", {"sys": sys}), client)
        client._spotserve_add_request_unfenced_async = lambda request: delivered.append(request)
        for rank, core in enumerate(cores):
            p = core.vllm_config.parallel_config
            p.data_parallel_master_ip, p.data_parallel_master_port = spec.host, 27120
            p._data_parallel_master_port_list = [27125, 27126]
            core.step_counter = 17
            def native_reduce(_, core=core):
                core.step_counter += 1
                count = getattr(core, "fixture_native_calls", 0) + 1
                core.fixture_native_calls = count
                return count == 2
            core._has_global_unfinished_reqs = native_reduce
        async def rpc(method, *args, engine):
            rank = int.from_bytes(engine, "little")
            core = cores[rank]
            if method == "get_context_fence_state":
                return core_fence_state(core, args[0])
            if method == "prepare_context_fence_resume":
                guard_source_resume_with_candidate(core)
                return prepare_core_resume(core, args[0])
            self.assertEqual(method, "frozen_context_weight_stage")
            action = args[2]
            calls.append((action, rank))
            if fault == action and rank == 1:
                raise TimeoutError("injected partial RPC outcome")
            row = frozen_context_weight_stage(core, *args)
            if fault == "forged_core" and action == "control_bind" and rank == 1:
                row["descriptor_id"] = "f" * 64
            if fault == "forged_discard" and action == "control_discard" and rank == 1:
                row["source_metadata_digest"] = "f" * 64
            return row
        client._call_utility_async = rpc
        async def send(buffer):
            import msgspec
            row = msgspec.msgpack.decode(buffer)
            sent.append(row)
            self.assertEqual(row[1]["action"], "probe_idle_tail")
            self.assertTrue(handle_idle_tail_probe(coordinator, row, 0, False, None))
            client._spotserve_context_capabilities = coordinator._spotserve_context_fence.capabilities()
            if fault == "coordinator":
                client._spotserve_context_capabilities["idle_tail_probe"]["descriptor_id"] = "f" * 64
        client.first_req_send_socket = NS(send=send)
        async def worker_report():
            calls.append(("worker_binding", None))
            if hold_weights is not None:
                await hold_weights.wait()
            if fault == "worker_binding":
                raise TimeoutError("injected worker outcome unknown")
            rows = [proof(rank, spec.transaction_id, "weights-" + spec.transaction_id) for rank in range(4)]
            if fault == "forged_worker":
                rows[1]["snapshot_id"] = "foreign"
            return {"status": "staging_verified_and_discarded_source_still_frozen",
                    "transaction_id": spec.transaction_id, "source_still_frozen": True,
                    "source_metadata_unchanged": True, "original_ep4_still_installed": True,
                    "binding_probe": {"status": "four_rank_bindings_rolled_back", "workers": rows},
                    "target_owned_kv_ack": False, "resize_committed": False, "formal_ready": False}
        weights = NS(run=worker_report)
        probe = JointTopologyRollbackProbe(fence, spec, revision="tiny-fixture", reserve_bytes=0, timeout_s=.2)
        return probe, cores, calls, destroys, sent, delivered, weights

    async def run_with_factories(self, probe, weights, destroys):
        with patch("sllm.vllm_candidate_control_group._create_group", side_effect=fake_group), \
                patch("sllm.vllm_candidate_control_group._destroy_group", side_effect=destroys.append), \
                patch("sllm.spot.joint_topology_probe.FrozenSourceWeightStaging", return_value=weights):
            return await probe.run()

    async def test_joined_order_and_same_source_restoration_before_explicit_resume(self):
        probe, cores, calls, destroys, sent, _, weights = self.harness()
        snapshots = [core_fence_state(core, "control-test") for core in cores]
        result = await self.run_with_factories(probe, weights, destroys)
        self.assertEqual(result["status"], "joint_binding_rollback_verified_source_still_frozen")
        actions = [action for action, _ in calls]
        self.assertEqual(actions, ["control_prepare"] * 4 + ["control_probe"] * 4
            + ["inspect_idle_tail"] * 4 + ["worker_binding"] + ["control_bind"] * 4 + ["control_discard"] * 4)
        self.assertEqual(len(destroys), 3)
        self.assertEqual(len(sent), 1)
        self.assertEqual([core_fence_state(core, "control-test") for core in cores], snapshots)
        self.assertEqual(probe.fence.status, "frozen")
        self.assertFalse(probe.fence.fence.gate.is_set())
        for core in cores:
            guard_source_resume_with_candidate(core)
        for field in ("candidate_forward_tested", "resize_committed", "kv_recovery_verified", "formal_ready"):
            self.assertIs(result[field], False)
        with self.assertRaisesRegex(ModelContextError, "single_use"):
            await probe.run()

    async def test_partial_or_forged_participant_outcome_never_resumes_or_blindly_discards(self):
        for fault in ("control_prepare", "control_probe", "worker_binding", "control_bind",
                      "coordinator", "forged_core", "forged_worker", "forged_discard"):
            with self.subTest(fault=fault):
                probe, _, calls, destroys, sent, _, weights = self.harness(fault)
                with self.assertRaises((ModelContextError, TimeoutError)):
                    await self.run_with_factories(probe, weights, destroys)
                self.assertEqual(probe.status, "reconciliation_required")
                self.assertEqual(probe.fence.status, "topology_reconciliation_required")
                self.assertFalse(probe.fence.fence.gate.is_set())
                with self.assertRaisesRegex(ModelContextError, "no_matching_paused_source"):
                    await probe.fence.resume_source()
                self.assertTrue(all(not isinstance(row[1], str) or row[1] != "resume" for row in sent))
                if fault != "forged_discard":
                    self.assertEqual(destroys, [])
                    self.assertNotIn("control_discard", [action for action, _ in calls])

    async def test_pending_participant_keeps_new_admission_blocked_and_cancellation_stays_closed(self):
        hold = asyncio.Event()
        probe, _, calls, destroys, sent, delivered, weights = self.harness(hold_weights=hold)
        with patch("sllm.vllm_candidate_control_group._create_group", side_effect=fake_group), \
                patch("sllm.vllm_candidate_control_group._destroy_group", side_effect=destroys.append), \
                patch("sllm.spot.joint_topology_probe.FrozenSourceWeightStaging", return_value=weights):
            task = asyncio.create_task(probe.run())
            try:
                for _ in range(100):
                    if ("worker_binding", None) in calls:
                        break
                    await asyncio.sleep(.001)
                self.assertIn(("worker_binding", None), calls)
                waiter = asyncio.create_task(fenced_add_request(probe.client, "newcomer"))
                await asyncio.sleep(.005)
                self.assertFalse(waiter.done())
                self.assertEqual(delivered, [])
                # A real native prepare-resume guard rejects every Core while
                # the transaction still owns candidate resources.
                for core in probe.client.core_engines:
                    with self.assertRaises(ModelContextError):
                        await probe.client._call_utility_async("prepare_context_fence_resume", "control-test", engine=core)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertEqual(probe.fence.status, "topology_reconciliation_required")
                self.assertFalse(probe.fence.fence.gate.is_set())
                self.assertEqual(destroys, [])
                self.assertEqual(sent, [])
            finally:
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                if "waiter" in locals():
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)

    async def test_ep2_is_not_advertised_as_full_worker_support(self):
        probe, _, _, _, _, _, _ = self.harness()
        spec = ControlGroupSpec("control-test", 2, "127.0.0.1", 27130)
        with self.assertRaisesRegex(ModelContextError, "ep4_ep3"):
            JointTopologyRollbackProbe(probe.fence, spec, revision="test", reserve_bytes=0)


def control_utility_worker(rank, root, port):
    torch.set_num_threads(1)
    old = dist.ProcessGroupGloo(dist.FileStore(str(Path(root) / "old"), 4), rank, 4,
                                timedelta(seconds=20))
    core, source = core_fixture(rank, 3, old)
    native_reduce = pinned_method("parallel_config.py", "ParallelConfig", "has_unfinished_dp",
                                  {"torch": torch, "ReduceOp": dist.ReduceOp})
    native_core = pinned_method("core.py", "DPEngineCoreProc", "_has_global_unfinished_reqs",
                                {"ParallelConfig": NS(has_unfinished_dp=native_reduce)})
    core._has_global_unfinished_reqs = MethodType(native_core, core)
    spec = ControlGroupSpec("control-test", 3, "127.0.0.1", port, 10)
    module = pinned_gloo_module()
    receipts = {}
    try:
        with patch.dict(sys.modules, {module.__name__: module}):
            for action, payload in (
                ("control_prepare", {"target_size": 3, "host": spec.host, "port": port,
                    "timeout_s": 10, "descriptor_id": spec.identity}),
                ("control_probe", {"descriptor_id": spec.identity}),
                ("control_bind", {"descriptor_id": spec.identity}),
                ("control_discard", {"descriptor_id": spec.identity}),
            ):
                receipts[action] = frozen_context_weight_stage(core, "control-test", source["metadata_digest"],
                                                               action, payload)
            guard_source_resume_with_candidate(core)
            assert core.dp_group is old and core.step_counter == 17
            assert core_fence_state(core, "control-test") == source
            total = torch.tensor([rank + 1])
            old.allreduce([total]).wait()
            assert total.item() == 10
        import json
        (Path(root) / f"rank-{rank}.json").write_text(json.dumps(receipts))
    finally:
        old.shutdown()


@unittest.skipUnless(torch is not None and os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE")
    and (Path(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE", "/missing")) / "parallel_config.py").is_file(),
    "requires CPU torch and pinned native methods")
class RealControlUtilityTests(unittest.TestCase):
    def test_four_process_narrow_utility_lifecycle_and_original_group_restoration(self):
        import json
        with tempfile.TemporaryDirectory(prefix="frozen-control-utility-") as tmp:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(control_utility_worker, args=(tmp, port), nprocs=4, join=True)
            for rank in range(4):
                rows = json.loads((Path(tmp) / f"rank-{rank}.json").read_text())
                self.assertEqual(rows["control_bind"]["status"], "binding_rolled_back")
                self.assertIs(rows["control_bind"]["core_binding_exercised"], rank < 3)
                self.assertEqual(rows["control_discard"]["status"], "discarded")
                self.assertFalse(rows["control_discard"]["candidate_group_present"])


class ControlUtilityValidationTests(unittest.TestCase):
    def test_bad_descriptor_payload_or_snapshot_allocates_nothing(self):
        for fault in ("descriptor", "extra", "digest", "not_prepared", "busy_tail"):
            core, source = core_fixture(3 if fault == "busy_tail" else 0, 4 if fault == "busy_tail" else 3)
            spec = ControlGroupSpec("control-test", 3, "127.0.0.1", 27130)
            payload = {"target_size": 3, "host": spec.host, "port": spec.port,
                       "timeout_s": spec.timeout_s, "descriptor_id": spec.identity}
            action, digest = "control_prepare", source["metadata_digest"]
            if fault == "descriptor":
                payload["descriptor_id"] = "f" * 64
            elif fault == "extra":
                payload["commit"] = True
            elif fault == "digest":
                digest = "foreign"
            elif fault == "not_prepared":
                action, payload = "control_bind", {"descriptor_id": spec.identity}
            with patch("sllm.vllm_candidate_control_group._create_group") as create:
                with self.assertRaises(ModelContextError):
                    frozen_context_weight_stage(core, "control-test", digest, action, payload)
            create.assert_not_called()
            self.assertFalse(hasattr(core, "_spotserve_candidate_control_groups"))


if __name__ == "__main__":
    unittest.main()
