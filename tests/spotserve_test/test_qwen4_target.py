"""CPU receiver/commit doubles and pinned source tests, not GPU KV evidence."""

import asyncio
import ast
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen4_target_client import Qwen4TargetClient
from sllm.vllm_model_context import WorkerModelContext
from sllm.vllm_nixl_handoff import KEY, digest
from sllm.vllm_qwen4_source import OPT_IN as SOURCE_OPT_IN
from sllm.vllm_qwen4_target import (
    OPT_IN, Qwen4TargetMixin, collect_target_inventory, guard_utility,
    target_control, target_worker_identity,
)
from test_nixl_handoff import NativeFixture, descriptor
from test_qwen4_existing_target import fixture as weight_fixture
from test_qwen4_source import make_core
from test_worker_model_context import Model

ROOT = Path(__file__).resolve().parents[2]


class Scheduler(Qwen4TargetMixin, NativeFixture):
    def _qwen4_native_add(self, request):
        return NativeFixture.add_request(self, request)

    def finish_requests(self, request_ids, status):
        for rid in request_ids:
            del self.requests[rid]


def native_identity(rank, inventory):
    return {"engine_id": f"B-engine-{rank}", "gpu_uuid": inventory["device"],
        "KV_allocation_digest": f"B-cache-{rank}", "cache_layers": 24,
        "cache_dtypes": ["torch.bfloat16"], "layout": "HND", "block_size": 2,
        "physical_kernel_block_size": 2,
        "parallel": {"ep_size": 2, "ep_rank": rank, "tp_size": 1, "pp_size": 1},
        "existing_weights": {"status": "verified_existing_EP2_weights", "transaction_id": "tx",
            "model_fingerprint": "qwen-revision", "owner": inventory["owner"],
            "snapshot_id": inventory["snapshot_id"], "inventory_digest": digest(inventory)}}


def make_export(number=0, source_rank=0):
    desc = descriptor()
    desc.update(transaction_id="tx", model_fingerprint="qwen-revision", source_engine_id=f"A-engine-{source_rank}",
                source_gpu_uuid=f"GPU-A-{source_rank}", source_request_id=f"A-request-{number}")
    source = {"engine_id": desc["source_engine_id"], "gpu_uuid": desc["source_gpu_uuid"],
        "cache_layers": 24, "cache_dtypes": ["torch.bfloat16"], "layout": "HND", "block_size": 2,
        "physical_kernel_block_size": 2,
        "parallel": {"ep_size": 2, "ep_rank": source_rank, "tp_size": 1, "pp_size": 1}}
    params = {"do_remote_prefill": True, "remote_engine_id": desc["source_engine_id"],
        "remote_request_id": desc["source_request_id"], "remote_block_ids": desc["source_block_ids"],
        "remote_num_tokens": desc["computed_tokens"]}
    return {"descriptor": desc, "source_identity": source, "kv_transfer_params": params}


def make_request(export, rid):
    return NS(request_id=rid, prompt_token_ids=[10, 11, 12, 13], output_token_ids=[],
        num_computed_tokens=0, kv_transfer_params=copy.deepcopy(export["kv_transfer_params"]),
        sampling_params=NS(temperature=0, extra_args={KEY: copy.deepcopy(export["descriptor"])}))


def target_fixture(rank=0, count=1):
    core = make_core(rank, request_count=0)
    c = core.vllm_config
    c.additional_config.update({SOURCE_OPT_IN: False, OPT_IN: True})
    c.kv_transfer_config.kv_role = "kv_consumer"
    core.scheduler = Scheduler(vllm_config=c)
    core.scheduler.get_kv_connector = lambda: type("SpotServeNixlConnector", (), {})()
    inventory = weight_fixture()[2]["workers"][rank]
    identity = native_identity(rank, inventory)
    calls = []

    def rpc(method, timeout, args):
        assert method is target_worker_identity
        assert args == ("tx", inventory)
        calls.append(method)
        return [copy.deepcopy(identity)]

    core.model_executor.collective_rpc = rpc
    exports = [make_export(n, source_rank=rank) for n in range(count)]
    payload = {"worker_inventory": inventory, "exports": exports}
    return core, payload, identity, calls


def receive(core, payload):
    target_control(core, "register", "tx", payload)
    requests = []
    for i, export in enumerate(payload["exports"]):
        request = make_request(export, f"B-{core.dp_rank}-import-{i}")
        core.scheduler.add_request(request)
        core.scheduler.finished_recving_kv_req_ids.add(request.request_id)
        assert core.scheduler._update_waiting_for_remote_kv(request) is False
        requests.append(request)
    receipts = target_control(core, "receipts", "tx", {})["receipts"]
    return requests, receipts


class TargetNativeTests(unittest.TestCase):
    def test_existing_B_receives_without_peer_loader_or_weight_replacement(self):
        core, payload, identity, calls = target_fixture(count=2)
        ordinary = make_request(make_export(99), "B-original")
        ordinary.sampling_params.extra_args = {}
        ordinary.sampling_params.temperature = 1  # No new restriction on ordinary B traffic.
        ordinary.kv_transfer_params = None
        core.scheduler.add_request(ordinary)
        requests, receipts = receive(core, payload)
        self.assertEqual(len(receipts), 2)
        self.assertIs(core.scheduler.requests[ordinary.request_id], ordinary)
        self.assertTrue(core.scheduler.has_requests())
        self.assertTrue(admission_fence(NS()).gate.is_set())
        for rid, receipt in receipts.items():
            self.assertEqual(receipt["target_identity"], identity)
            self.assertEqual(receipt["resumed_output_tokens"], 0)
            self.assertTrue(receipt["native_receive_success"])
            self.assertTrue(receipt["target_owned"])
            self.assertFalse(receipt["source_dependent_lease"])
        expected = {rid: digest(receipt) for rid, receipt in receipts.items()}
        target_control(core, "prepare_commit", "tx", {"receipt_digests": expected})
        native_calls = core.scheduler.native_receive_calls
        for request in requests:
            self.assertFalse(core.scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(core.scheduler.native_receive_calls, native_calls)
        rpc_count = len(calls)
        ack = target_control(core, "commit", "tx", {"receipt_digests": expected})
        self.assertEqual(ack["receipt_digests"], expected)
        self.assertEqual(len(calls), rpc_count)  # No CUDA/worker RPC between rank commits.
        for request in requests:
            self.assertTrue(core.scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(core.scheduler.native_receive_calls, native_calls)
        self.assertIs(core.scheduler.requests[ordinary.request_id], ordinary)

    def test_receive_failure_never_falls_back_to_recompute_or_stops_ordinary_B(self):
        core, payload, _, _ = target_fixture()
        target_control(core, "register", "tx", payload)
        request = make_request(payload["exports"][0], "import")
        core.scheduler.add_request(request)
        core.scheduler.failed_recving_kv_req_ids.add(request.request_id)
        self.assertFalse(core.scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(core.scheduler.native_receive_calls, 0)
        self.assertEqual(target_control(core, "receipts", "tx", {})["status"], "failed")
        with self.assertRaises(ModelContextError):
            target_control(core, "prepare_commit", "tx", {"receipt_digests": {}})

    def test_registered_request_and_full_prefix_are_required_before_admission(self):
        for fault in ("transaction", "model", "history", "remote", "unregistered"):
            core, payload, _, _ = target_fixture()
            target_control(core, "register", "tx", payload)
            request = make_request(payload["exports"][0], "import")
            desc = request.sampling_params.extra_args[KEY]
            if fault == "transaction": desc["transaction_id"] = "foreign"
            elif fault == "model": desc["model_fingerprint"] = "other-model"
            elif fault == "history": request.prompt_token_ids[0] = 99
            elif fault == "remote": request.kv_transfer_params["remote_num_tokens"] = 2
            else: desc["source_request_id"] = "not-registered"
            with self.assertRaises(ModelContextError):
                core.scheduler.add_request(request)
            self.assertFalse(core.scheduler.requests)

    def test_duplicate_source_import_and_existing_B_request_ID_collision_rejected(self):
        core, payload, _, _ = target_fixture()
        target_control(core, "register", "tx", payload)
        request = make_request(payload["exports"][0], "import")
        core.scheduler.add_request(request)
        with self.assertRaises(ModelContextError):
            core.scheduler.add_request(make_request(payload["exports"][0], "duplicate"))
        self.assertEqual(set(core.scheduler.requests), {"import"})
        core, payload, _, _ = target_fixture()
        target_control(core, "register", "tx", payload)
        core.scheduler.requests["B-existing"] = object()
        with self.assertRaises(ModelContextError):
            core.scheduler.add_request(make_request(payload["exports"][0], "B-existing"))

    def test_native_admission_exception_is_not_replayed_as_new_request(self):
        core, payload, _, _ = target_fixture()
        target_control(core, "register", "tx", payload)
        def fail(request):
            raise RuntimeError("admission_unknown")
        core.scheduler._qwen4_native_add = fail
        request = make_request(payload["exports"][0], "import")
        with self.assertRaises(RuntimeError): core.scheduler.add_request(request)
        self.assertEqual(core.scheduler.handoff_targets["import"]["phase"], "failed")
        with self.assertRaises(ModelContextError): core.scheduler.add_request(request)

    def test_partial_export_coverage_or_wrong_receipt_cannot_commit_any_request(self):
        core, payload, _, _ = target_fixture(count=2)
        target_control(core, "register", "tx", payload)
        request = make_request(payload["exports"][0], "one-of-two")
        core.scheduler.add_request(request)
        core.scheduler.finished_recving_kv_req_ids.add(request.request_id)
        core.scheduler._update_waiting_for_remote_kv(request)
        with self.assertRaisesRegex(ModelContextError, "all_expected_exports"):
            target_control(core, "prepare_commit", "tx", {"receipt_digests": {}})
        self.assertEqual(core.scheduler.handoff_targets[request.request_id]["phase"], "received_held")
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        with self.assertRaisesRegex(ModelContextError, "all_native_receipt_digests"):
            target_control(core, "prepare_commit", "tx", {"receipt_digests": {}})
        self.assertEqual(core.scheduler.handoff_targets[requests[0].request_id]["phase"], "received_held")

    def test_commit_requires_prepare_and_does_not_accept_expired_KV(self):
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        with self.assertRaisesRegex(ModelContextError, "prepared_commit"):
            target_control(core, "commit", "tx", {"receipt_digests": hashes})
        target_control(core, "prepare_commit", "tx", {"receipt_digests": hashes})
        core.scheduler.handoff_targets[requests[0].request_id]["receive_deadline_monotonic_s"] = time.monotonic() - 1
        with self.assertRaisesRegex(ModelContextError, "deadline_changed"):
            target_control(core, "commit", "tx", {"receipt_digests": hashes})
        self.assertEqual(core.scheduler.qwen4_binding["phase"], "commit_prepared")

    def test_empty_rank_returns_real_native_registration_and_empty_commit_coverage(self):
        core, payload, _, _ = target_fixture(rank=1, count=0)
        requests, receipts = receive(core, payload)
        self.assertEqual(receipts, {})
        target_control(core, "prepare_commit", "tx", {"receipt_digests": {}})
        ack = target_control(core, "commit", "tx", {"receipt_digests": {}})
        self.assertEqual(ack["dp_rank"], 1)
        self.assertEqual(target_control(core, "progress", "tx", {})["output_tokens"], {})

    def test_progress_is_native_request_output_not_an_authorization_to_release_A(self):
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        target_control(core, "prepare_commit", "tx", {"receipt_digests": hashes})
        target_control(core, "commit", "tx", {"receipt_digests": hashes})
        self.assertEqual(target_control(core, "progress", "tx", {})["output_tokens"], {requests[0].request_id: 0})
        requests[0].output_token_ids.append(42)
        reply = target_control(core, "progress", "tx", {})
        self.assertEqual(reply["output_tokens"], {requests[0].request_id: 1})
        self.assertFalse(reply["source_release_authorized"])
        with self.assertRaises(ModelContextError): target_control(core, "release_source", "tx", {})

    def test_target_owner_allocation_and_KV_layout_mismatch_rejected(self):
        core, payload, identity, _ = target_fixture()
        identity["existing_weights"]["owner"] = "different-worker"
        with self.assertRaisesRegex(ModelContextError, "weight_owner_receipt"):
            target_control(core, "register", "tx", payload)
        for field, value in (("layout", "NHD"), ("block_size", 4), ("cache_layers", 32)):
            core, payload, _, _ = target_fixture()
            payload["exports"][0]["source_identity"][field] = value
            with self.assertRaisesRegex(ModelContextError, "layout_incompatible"):
                target_control(core, "register", "tx", payload)
        core, payload, _, _ = target_fixture()
        receive(core, payload)
        core.model_executor.collective_rpc = lambda *args, **kwargs: [dict(native_identity(0, payload["worker_inventory"]),
                                                                        KV_allocation_digest="reallocated")]
        with self.assertRaisesRegex(ModelContextError, "native_owner_changed"):
            target_control(core, "identity", "tx", {})

    def test_B_reload_resize_utilities_blocked_while_normal_admission_stays_open(self):
        core, payload, _, _ = target_fixture()
        guard_utility(core, "reinitialize_distributed")  # Not registered yet.
        target_control(core, "register", "tx", payload)
        guard_utility(core, "qwen4_target_control")
        for method in ("reinitialize_distributed", "collective_rpc", "sleep", "reload_weights"):
            with self.assertRaisesRegex(ModelContextError, "mutation_blocked"):
                guard_utility(core, method)
        request = make_request(make_export(9), "ordinary-B")
        request.sampling_params.extra_args = {}
        core.scheduler.add_request(request)
        self.assertIs(core.scheduler.requests[request.request_id], request)

    def test_received_abort_frees_only_imports_and_rejects_post_commit_abort(self):
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        core.scheduler.requests["ordinary-B"] = object()
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        request_module = ModuleType("vllm.v1.request")
        request_module.RequestStatus = NS(FINISHED_ABORTED="aborted")
        with patch.dict(sys.modules, {"vllm.v1.request": request_module}):
            ack = target_control(core, "abort_received", "tx", {"receipt_digests": hashes})
        self.assertTrue(ack["target_request_freed"])
        self.assertFalse(ack["target_committed"])
        self.assertFalse(ack["source_release_authorized"])
        self.assertEqual(set(core.scheduler.requests), {"ordinary-B"})
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        target_control(core, "prepare_commit", "tx", {"receipt_digests": hashes})
        target_control(core, "commit", "tx", {"receipt_digests": hashes})
        with self.assertRaisesRegex(ModelContextError, "cannot_abort_committed"):
            target_control(core, "abort_received", "tx", {"receipt_digests": hashes})

    def test_partial_abort_or_bad_KV_pointer_does_not_acknowledge_free_or_commit(self):
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        core.scheduler.kv_cache_manager.get_block_ids = lambda _: ([99, 100],)
        with self.assertRaisesRegex(ModelContextError, "allocation_or_deadline_changed"):
            target_control(core, "prepare_commit", "tx", {"receipt_digests": hashes})
        core, payload, _, _ = target_fixture()
        requests, receipts = receive(core, payload)
        hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
        core.scheduler.finish_requests = lambda *args: None
        module = ModuleType("vllm.v1.request")
        module.RequestStatus = NS(FINISHED_ABORTED="aborted")
        with patch.dict(sys.modules, {"vllm.v1.request": module}):
            with self.assertRaisesRegex(ModelContextError, "abort_not_acknowledged"):
                target_control(core, "abort_received", "tx", {"receipt_digests": hashes})
        self.assertEqual(core.scheduler.qwen4_binding["phase"], "abort_unknown")

    def test_native_scheduler_leaf_preserves_actual_native_add_call(self):
        module_name = "vllm.v1.core.sched.scheduler"
        module = ModuleType(module_name)
        module.Scheduler = NativeFixture
        spec = importlib.util.spec_from_file_location("qwen4_scheduler_fixture", ROOT / "sllm/spot/qwen4_target_scheduler.py")
        loaded = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {module_name: module}): spec.loader.exec_module(loaded)
        base = target_fixture()[0]
        scheduler = loaded.Qwen4TargetScheduler(vllm_config=base.vllm_config)
        request = make_request(make_export(), "normal")
        request.sampling_params.extra_args = {}
        scheduler.add_request(request)
        self.assertIs(scheduler.requests[request.request_id], request)


class OwnerInventoryTests(unittest.TestCase):
    def test_owner_generated_digest_receipt_is_cached_and_rebind_detected_without_rehash(self):
        config = target_fixture()[0].vllm_config
        model = type("Qwen2MoeForCausalLM", (Model,), {})()
        owner = WorkerModelContext("GPU-B-0")
        worker = NS(vllm_config=config, get_model=lambda: model, _spotserve_model_context=owner)
        hashed = []
        def inventory(worker, revision, include_digests=False, pin=False, snapshot_id=None):
            result = owner.inventory(model, revision, include_digests=include_digests, pin=pin,
                snapshot_id=snapshot_id, digest_fn=lambda tensor: hashed.append(tensor) or "CPU-fixture-digest")
            return dict(result, data_parallel_rank=0, data_parallel_size=2)
        identity = {"gpu_uuid": owner.device_identity}
        with patch("sllm.vllm_qwen4_target.worker_inventory", side_effect=inventory), \
                patch("sllm.vllm_qwen4_target.worker_identity", return_value=identity):
            report = collect_target_inventory(worker, "tx")
            count = len(hashed)
            self.assertGreater(count, 0)
            self.assertEqual(target_worker_identity(worker, "tx", report)["existing_weights"]["owner"], owner.owner_id)
            self.assertEqual(len(hashed), count)
            with self.assertRaisesRegex(ModelContextError, "no_rehash_or_replay"):
                collect_target_inventory(worker, "tx")
            tampered = copy.deepcopy(report)
            tampered["shards"][0]["digest"] = "forged"
            with self.assertRaisesRegex(ModelContextError, "owner_generated_inventory"):
                target_worker_identity(worker, "tx", tampered)
            model.dense.pointer += 8
            with self.assertRaisesRegex(ModelContextError, "allocations_changed"):
                target_worker_identity(worker, "tx", report)
            self.assertEqual(len(hashed), count)


class TargetClientTests(unittest.IsolatedAsyncioTestCase):
    def fixture(self, *, idle_peer=True):
        cores, all_receipts = [], []
        for rank in (0, 1):
            core, payload, _, _ = target_fixture(rank, 0 if rank == 1 and idle_peer else 1)
            _, receipts = receive(core, payload)
            cores.append(core)
            all_receipts.append(receipts)
        calls = []
        client = NS(client_count=1, engine_ranks_managed=[0, 1], core_engines=["B0", "B1"],
                    _ensure_stats_update_task=lambda: None, resources=NS(stats_update_task=NS(done=lambda: False)))
        async def rpc(method, action, tx, payload, *, engine):
            self.assertEqual(method, "qwen4_target_control")
            calls.append((action, engine))
            return target_control(cores[int(engine[-1])], action, tx, payload)
        client._call_utility_async = rpc
        adapter = Qwen4TargetClient(client, "tx")
        async def wake(deadline):
            calls.append(("wake-all", None))
            for core in cores:
                for row in core.scheduler.handoff_targets.values():
                    self.assertEqual(row["phase"], "committed")
                    row["request"].output_token_ids.append(42)
        adapter._wake = wake
        return client, adapter, cores, all_receipts, calls

    async def test_two_rank_commit_then_wake_then_native_progress_no_source_release(self):
        client, adapter, cores, receipts, calls = self.fixture()
        before_admission = admission_fence(client)
        result = await adapter.commit_and_observe(receipts, timeout_s=1)
        self.assertEqual(result["status"], "target_progress_observed")
        self.assertFalse(result["source_release_authorized"])
        self.assertFalse(result["formal_ready"])
        self.assertTrue(before_admission.gate.is_set())
        self.assertEqual({engine for action, engine in calls if action == "commit"}, {"B0", "B1"})
        self.assertLess(max(i for i, call in enumerate(calls) if call[0] == "commit"), calls.index(("wake-all", None)))
        with self.assertRaisesRegex(ModelContextError, "single_use"):
            await adapter.commit_and_observe(receipts, timeout_s=1)

    async def test_commit_reply_missing_or_wake_failure_keeps_reconciliation_and_no_release(self):
        for fault in ("commit", "wake"):
            client, adapter, cores, receipts, calls = self.fixture()
            original = client._call_utility_async
            async def rpc(method, action, tx, payload, *, engine):
                result = await original(method, action, tx, payload, engine=engine)
                if fault == "commit" and action == "commit" and engine == "B1":
                    raise TimeoutError("commit_may_have_happened")
                return result
            client._call_utility_async = rpc
            if fault == "wake":
                async def fail(deadline): raise OSError("wake_outcome_unknown")
                adapter._wake = fail
            with self.assertRaises((TimeoutError, OSError)):
                await adapter.commit_and_observe(receipts, timeout_s=1)
            self.assertEqual(adapter.phase, "reconciliation_required")
            if fault == "commit": self.assertNotIn(("wake-all", None), calls)

    async def test_changed_rank_identity_or_request_coverage_cannot_be_success(self):
        for fault in ("rank", "coverage", "cores"):
            client, adapter, cores, receipts, calls = self.fixture()
            original = client._call_utility_async
            async def rpc(method, action, tx, payload, *, engine):
                result = await original(method, action, tx, payload, engine=engine)
                if fault == "rank" and action == "prepare_commit" and engine == "B1": result["dp_rank"] = 0
                if fault == "coverage" and action == "progress" and engine == "B0": result["output_tokens"] = {}
                return result
            client._call_utility_async = rpc
            if fault == "cores": client.core_engines[1] = "replacement"
            with self.assertRaises(ModelContextError):
                await adapter.commit_and_observe(receipts, timeout_s=1)
            self.assertEqual(adapter.phase, "reconciliation_required")

    async def test_both_empty_receipts_are_not_a_continuation_pass(self):
        client, adapter, cores, receipts, calls = self.fixture()
        with self.assertRaisesRegex(ModelContextError, "two_rank_receipts"):
            await adapter.commit_and_observe([{}, {}], timeout_s=1)
        self.assertEqual(calls, [])

    async def test_native_wake_uses_FIRST_REQ_None_not_new_groups_or_per_rank_flags(self):
        client, adapter, cores, receipts, calls = self.fixture()
        sent = []
        async def send(value): sent.append(json.loads(value))
        client.first_req_send_socket = NS(send=send)
        codec = ModuleType("msgspec.msgpack")
        codec.encode = lambda value: json.dumps(value).encode()
        msgspec = ModuleType("msgspec")
        msgspec.msgpack = codec
        with patch.dict(sys.modules, {"msgspec": msgspec, "msgspec.msgpack": codec}):
            await Qwen4TargetClient._wake(adapter, time.monotonic() + 1)
        self.assertEqual(sent, [["FIRST_REQ", None]])
        self.assertTrue(all(core.engines_running for core in cores))


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM 0.11.2 source")
class TargetPatchTests(unittest.TestCase):
    def test_isolated_patch_adds_target_utility_and_guard_to_pinned_source_copy(self):
        from test_qwen4_source import Qwen4SourcePatchTests

        helper = Qwen4SourcePatchTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        patch_path = ROOT / "sllm_store/vllm_patch/runtime_qwen4_target.patch"
        result = subprocess.run(["git", "apply", "--check", str(patch_path)],
                                cwd=helper.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run(["git", "apply", str(patch_path)],
                                cwd=helper.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        helper.tree = ast.parse(helper.core_path.read_text())
        core, payload, _, _ = target_fixture()
        reply = helper.method("qwen4_target_control")(core, "register", "tx", payload)
        self.assertEqual(reply["status"], "target_registered")
        source = helper.core_path.read_text()
        self.assertIn("guard_target_utility(self, method_name)", source)
        result = subprocess.run(["git", "apply", "--reverse", "--check", str(patch_path)],
                                cwd=helper.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
