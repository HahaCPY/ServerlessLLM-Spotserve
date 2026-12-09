"""Critical EP4 KV receiver/commit contracts, CPU mocks NOT native GPU proof."""

import asyncio
import copy
import sys
import time
import unittest
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen4_target_client import Qwen4TargetClient
from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.qwen_ep4_rollback import QwenEP4ReceivedRollback
from sllm.vllm_nixl_handoff import digest
from sllm.vllm_qwen4_target import (
    OPT_IN as OLD_TARGET, target_control, target_worker_identity,
    collect_target_inventory, guard_utility,
)
from sllm.vllm_qwen_ep4_target import (
    OPT_IN, WEIGHT_STATUS, source_peer_identity, unpin_aborted_requests,
)
from sllm.vllm_qwen4_source import source_control, prepare_resume, pin_request
from sllm.vllm_context_fence import core_frozen
from sllm.vllm_qwen_peer_loader import LOAD_FORMAT, model_binding_metadata
from test_qwen4_target import target_fixture, make_export, make_request, receive
from test_qwen_peer_load import model
from test_qwen4_source import make_core, freeze
from sllm.vllm_model_context import WorkerModelContext

DIGESTS = ["d" * 64, "e" * 64]


def fixture(rank=0, count=1):
    # Deliberately fabricated native-wire identities; no persisted GPU result.
    core, payload, identity, calls = target_fixture(rank % 2, 0)
    p = core.vllm_config.parallel_config
    p.data_parallel_size, p.data_parallel_rank = 4, rank
    core.dp_rank = rank
    core.dp_group = NS(size=lambda: 4, rank=lambda: rank)
    core.vllm_config.additional_config.update({OLD_TARGET: False, OPT_IN: True})
    core.vllm_config.load_config = NS(load_format=LOAD_FORMAT)
    inv = payload["worker_inventory"]
    inv.update(data_parallel_size=4, data_parallel_rank=rank,
               owner=f"target-owner-{rank}", device=f"target-GPU-{rank}")
    for row in inv["shards"]:
        row.update(owner=inv["owner"], device=inv["device"])
    identity.update(engine_id=f"target-engine-{rank}", gpu_uuid=inv["device"],
                    parallel=dict(ep_size=4, ep_rank=rank, tp_size=1, pp_size=1))
    identity["existing_weights"].update(status=WEIGHT_STATUS, owner=inv["owner"],
        inventory_digest=digest(inv), source_manifest_digests=DIGESTS[:], peer_receipt_digest="f" * 64)
    exports = []
    for i in range(count):
        export = make_export(rank * 10 + i, source_rank=i % 2)
        descriptor, source = export["descriptor"], export["source_identity"]
        source_rank = source["parallel"]["ep_rank"]
        descriptor["weight_manifest_digest"] = DIGESTS[source_rank]
        source["qwen_peer_source"] = dict(transaction_id="tx", manifest_digest=DIGESTS[source_rank],
            model_fingerprint="qwen-revision", owner=f"source-owner-{source_rank}",
            gpu_uuid=source["gpu_uuid"], ep_rank=source_rank)
        exports.append(export)
    payload.update(exports=exports, source_manifest_digests=DIGESTS[:])

    def rpc(method, timeout, args):
        assert method is target_worker_identity and args == ("tx", inv)
        calls.append(method)
        return [copy.deepcopy(identity)]
    core.model_executor.collective_rpc = rpc
    return core, payload, identity


class EP4ReceiverTests(unittest.TestCase):
    def test_four_native_ranks_hold_KV_before_commit_including_idle_ranks(self):
        for rank in range(4):
            core, payload, identity = fixture(rank, 2 if rank == 0 else 0)
            requests, receipts = receive(core, payload)
            self.assertEqual(set(receipts), {r.request_id for r in requests})
            self.assertTrue(all(r["target_identity"] == identity and r["resumed_output_tokens"] == 0
                                for r in receipts.values()))
            hashes = {rid: digest(receipt) for rid, receipt in receipts.items()}
            prepared = target_control(core, "prepare_commit", "tx", dict(receipt_digests=hashes))
            self.assertEqual(prepared["dp_rank"], rank)
            for r in requests:
                self.assertFalse(core.scheduler._update_waiting_for_remote_kv(r))
            ack = target_control(core, "commit", "tx", dict(receipt_digests=hashes))
            self.assertEqual(ack["receipt_digests"], hashes)
            for r in requests:
                self.assertTrue(core.scheduler._update_waiting_for_remote_kv(r))

    def test_cold_loaded_or_mixed_EP2_flags_are_not_EP4_peer_weight_evidence(self):
        for kind in ("cold", "old_mode", "size"):
            core, payload, _ = fixture()
            if kind == "cold":
                core.vllm_config.load_config.load_format = "safetensors"
            elif kind == "old_mode":
                core.vllm_config.additional_config[OLD_TARGET] = True
            else:
                core.vllm_config.parallel_config.data_parallel_size = 2
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                target_control(core, "register", "tx", payload)
            self.assertIsNone(core.scheduler.qwen4_binding)

    def test_KV_exports_must_bind_the_same_source_publications_as_full_weights(self):
        for kind in ("manifest", "source_GPU", "transaction", "descriptor", "missing"):
            core, payload, _ = fixture()
            export = payload["exports"][0]
            if kind == "manifest":
                payload["source_manifest_digests"] = DIGESTS[::-1]
            elif kind == "source_GPU":
                export["source_identity"]["qwen_peer_source"]["gpu_uuid"] = "wrong"
            elif kind == "transaction":
                export["source_identity"]["qwen_peer_source"]["transaction_id"] = "old"
            elif kind == "descriptor":
                export["descriptor"]["weight_manifest_digest"] = "wrong"
            else:
                export["source_identity"].pop("qwen_peer_source")
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                target_control(core, "register", "tx", payload)
            self.assertIsNone(core.scheduler.qwen4_binding)

    def test_idle_rank_still_requires_complete_native_weight_provenance(self):
        core, payload, identity = fixture(rank=3, count=0)
        identity["existing_weights"].pop("peer_receipt_digest")
        with self.assertRaisesRegex(ModelContextError, "complete_peer_provenance"):
            target_control(core, "register", "tx", payload)

    def test_precommit_abort_frees_only_imports_never_authorizes_Source_release(self):
        core, payload, _ = fixture(rank=3)
        requests, receipts = receive(core, payload)
        ordinary = make_request(make_export(99), "ordinary")
        ordinary.sampling_params.extra_args = {}
        core.scheduler.add_request(ordinary)
        module = ModuleType("vllm.v1.request")
        module.RequestStatus = NS(FINISHED_ABORTED="abort")
        with patch.dict(sys.modules, {"vllm.v1.request": module}):
            reply = target_control(core, "abort_received", "tx",
                dict(receipt_digests={rid: digest(r) for rid, r in receipts.items()}))
        self.assertTrue(reply["target_request_freed"])
        self.assertFalse(reply["source_release_authorized"])
        self.assertEqual(set(core.scheduler.requests), {"ordinary"})

    def test_mutating_utilities_are_blocked_but_ordinary_admission_stays_native(self):
        core, payload, _ = fixture()
        target_control(core, "register", "tx", payload)
        with self.assertRaises(ModelContextError):
            guard_utility(core, "reload_weights")
        guard_utility(core, "qwen4_target_control")
        request = make_request(make_export(20), "ordinary")
        request.sampling_params.extra_args = {}
        core.scheduler.add_request(request)
        self.assertIs(core.scheduler.requests["ordinary"], request)


class EP4InventoryTests(unittest.TestCase):
    def fixture(self):
        core, _, _ = fixture()
        value = model(0, 4)
        value.__class__ = type("Qwen2MoeForCausalLM", (type(value),), {})
        owner = WorkerModelContext("target-GPU")
        inventory = owner.inventory(value, "qwen-revision")
        inventory.update(data_parallel_size=4, data_parallel_rank=0)
        value._spotserve_qwen_peer_owner = owner
        value._spotserve_qwen_peer_bindings = model_binding_metadata(value, owner.owner_id)
        value._spotserve_qwen_peer_receipt = dict(status="verified_full_Qwen_peer_model_weights",
            execution_scope="native_CUDA_NIXL_UCX", transaction_id="tx", model_fingerprint="qwen-revision",
            post_load_verified=True, native_NIXL_DONE=True, checkpoint_fallback_bytes=0,
            source_manifest_digests=DIGESTS[:], target_inventory=inventory)
        value._spotserve_qwen_peer_ledger = dict(status="verified_after_native_post_load",
            native_NIXL_DONE=True, cleanup_confirmed=True, READ_may_be_active=False,
            tensors={name: t for name, t in value.named_parameters()})
        worker = NS(vllm_config=core.vllm_config, get_model=lambda: value)
        return worker, value, owner

    def test_owner_receipt_is_reused_without_rehashing_or_CUDA_copy_during_decode(self):
        worker, value, owner = self.fixture()
        with patch("sllm.vllm_qwen4_target.worker_inventory", side_effect=AssertionError("no rehash")), \
             patch("sllm.vllm_qwen4_target.worker_identity", return_value=dict(gpu_uuid=owner.device_identity)):
            inventory = collect_target_inventory(worker, "tx")
            identity = target_worker_identity(worker, "tx", inventory)
            self.assertTrue(inventory["pinned"])
            self.assertEqual(identity["existing_weights"]["status"], WEIGHT_STATUS)
            self.assertEqual(identity["existing_weights"]["source_manifest_digests"], DIGESTS)
            with self.assertRaises(ModelContextError):
                collect_target_inventory(worker, "tx")

    def test_changed_peer_receipt_or_model_allocation_cannot_be_used_for_KV_admission(self):
        for kind in ("receipt", "allocation", "CPU_receipt"):
            worker, value, owner = self.fixture()
            with patch("sllm.vllm_qwen4_target.worker_identity", return_value=dict(gpu_uuid=owner.device_identity)):
                inventory = collect_target_inventory(worker, "tx")
                if kind == "receipt":
                    value._spotserve_qwen_peer_receipt["source_manifest_digests"] = DIGESTS[::-1]
                elif kind == "allocation":
                    value.model.embed.weight.data = value.model.embed.weight.clone()
                else:
                    value._spotserve_qwen_peer_receipt["native_NIXL_DONE"] = False
                with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                    target_worker_identity(worker, "tx", inventory)


class EP4ClientTests(unittest.IsolatedAsyncioTestCase):
    async def build(self):
        cores, receipts = [], []
        for rank in range(4):
            core, payload, _ = fixture(rank, 1 if rank == 0 else 0)
            _, row = receive(core, payload)
            cores.append(core)
            receipts.append(row)
        calls = []
        client = NS(client_count=1, core_engines=list(range(4)), engine_ranks_managed=list(range(4)))
        async def rpc(method, action, transaction, payload, *, engine):
            calls.append((action, engine))
            return target_control(cores[engine], action, transaction, payload)
        client._call_utility_async = rpc
        adapter = Qwen4TargetClient(client, "tx", ep_size=4)
        async def wake(deadline):
            calls.append(("wake_all", None))
            for row in cores[0].scheduler.handoff_targets.values():
                row["request"].output_token_ids.append(42)
        adapter._wake = wake
        return client, adapter, cores, receipts, calls

    async def test_all_four_prepare_and_commit_before_one_native_wake(self):
        _, adapter, _, receipts, calls = await self.build()
        result = await adapter.commit_and_observe(receipts, timeout_s=1)
        self.assertEqual(result["status"], "target_progress_observed")
        self.assertEqual(len(result["commit_acks"]), 4)
        self.assertFalse(result["source_release_authorized"] or result["formal_ready"])
        wake = calls.index(("wake_all", None))
        self.assertEqual([r for action, r in calls[:wake] if action == "commit"], [0, 1, 2, 3])

    async def test_partial_commit_or_wake_failure_never_retries_or_releases_Source(self):
        for kind in ("commit", "wake"):
            client, adapter, cores, receipts, calls = await self.build()
            native = client._call_utility_async
            if kind == "commit":
                async def fail(method, action, transaction, payload, *, engine):
                    if action == "commit" and engine == 2:
                        raise TimeoutError("sent_but_ack_unknown")
                    return await native(method, action, transaction, payload, engine=engine)
                client._call_utility_async = fail
            else:
                async def fail_wake(deadline):
                    raise TimeoutError("wake_unknown")
                adapter._wake = fail_wake
            with self.subTest(kind=kind), self.assertRaises(TimeoutError):
                await adapter.commit_and_observe(receipts, timeout_s=1)
            self.assertEqual(adapter.phase, "reconciliation_required")
            with self.assertRaises(ModelContextError):
                await adapter.commit_and_observe(receipts, timeout_s=1)
            if kind == "commit":
                self.assertNotIn(("wake_all", None), calls)


class EP4SourceAbortTests(unittest.TestCase):
    def test_real_source_ledger_GPU_pins_and_config_bind_the_export_identity(self):
        inventory = dict(owner="source-owner", device="source-GPU", snapshot_id="pin", data_parallel_rank=0)
        tensors = {"weight": object()}
        owner = NS(owner_id="source-owner", pins={"pin": tensors})
        manifest = dict(transaction_id="tx", model_fingerprint="qwen-revision",
                        manifest_digest=DIGESTS[0], inventory=inventory)
        ledger = dict(status="published_keep_source_pins", owner=owner,
                      tensors=tensors, inventory=inventory, manifest=manifest)
        worker = NS(_spotserve_qwen_peer_source=ledger,
                    vllm_config=NS(additional_config=dict(spotserve_checkpoint_fingerprint="qwen-revision")))
        native = dict(gpu_uuid="source-GPU", parallel=dict(ep_size=2, ep_rank=0, tp_size=1, pp_size=1))
        with patch("sllm.vllm_qwen_ep4_target.worker_identity", return_value=native):
            self.assertEqual(source_peer_identity(worker)["qwen_peer_source"]["manifest_digest"], DIGESTS[0])
            owner.pins.clear()
            with self.assertRaises(ModelContextError):
                source_peer_identity(worker)
            owner.pins["pin"] = tensors
            worker.vllm_config.additional_config["spotserve_checkpoint_fingerprint"] = "other-model"
            with self.assertRaises(ModelContextError):
                source_peer_identity(worker)

    def fixture(self):
        core = make_core()
        source = copy.deepcopy(make_export()["source_identity"])
        source.update(engine_id="source-engine-0", gpu_uuid="GPU-source-0")
        source["qwen_peer_source"] = dict(transaction_id="tx", manifest_digest=DIGESTS[0],
            model_fingerprint="qwen-revision", owner="source-owner", gpu_uuid=source["gpu_uuid"], ep_rank=0)
        core.model_executor.collective_rpc = lambda method, **kwargs: [copy.deepcopy(source)]
        connector = core.scheduler.get_kv_connector()
        # The older source-only fixture intentionally exports just two fields.
        # Match the installed runtime_kv_restore.patch wire contract when this
        # fixture actually crosses the strict target-admission boundary.
        def export_request(request, blocks):
            return dict(do_remote_prefill=True, do_remote_decode=False,
                remote_engine_id=source["engine_id"], remote_request_id=request.request_id,
                remote_block_ids=list(blocks), remote_num_tokens=request.num_computed_tokens)
        connector.export_active_request = export_request
        freeze(core)
        exported = source_control(core, "export_requests", "tx", dict(lease_duration_s=30))
        acks, receipts = [], []
        module = ModuleType("vllm.v1.request")
        module.RequestStatus = NS(FINISHED_ABORTED="abort")
        for rank in range(4):
            target, payload, _ = fixture(rank, count=0)
            payload["exports"] = exported["exports"] if rank == 0 else []
            _, held = receive(target, payload)
            with patch.dict(sys.modules, {"vllm.v1.request": module}):
                ack = target_control(target, "abort_received", "tx",
                    dict(receipt_digests={rid: digest(row) for rid, row in held.items()}))
            acks.append(ack)
            receipts.append(held)
        ids = [r["descriptor"]["source_request_id"] for r in exported["exports"]]
        native = NS(_spotserve_exported_requests=set(ids), _spotserve_export_params={rid: {} for rid in ids},
                    _reqs_in_batch=set(ids))
        core.scheduler.get_kv_connector().connector_scheduler = native
        events = []
        def rpc(method, timeout, args):
            if method is source_peer_identity:
                return [copy.deepcopy(source)]
            self.assertIs(method, unpin_aborted_requests)
            events.append(args)
            return [dict(status="aborted_export_pins_removed", transaction_id="tx",
                         request_ids=sorted(ids), model_weight_pins_released=False)]
        core.model_executor.collective_rpc = rpc
        return core, dict(abort_acks=acks, receipts_by_rank=receipts), events, native

    def test_only_received_precommit_abort_can_prepare_source_for_existing_all_rank_resume(self):
        core, payload, events, native = self.fixture()
        originals = dict(core.scheduler.requests)
        result = source_control(core, "reconcile_EP4_received_abort", "tx", payload)
        self.assertTrue(result["source_still_frozen"])
        self.assertFalse(result["source_release_authorized"] or result["model_weight_pins_released"])
        self.assertTrue(core_frozen(core))
        self.assertEqual(len(events), 1)
        self.assertIsNone(core._spotserve_qwen4_exports)
        self.assertEqual(native._spotserve_exported_requests, set())
        self.assertEqual(core.scheduler.requests, originals)
        self.assertEqual(prepare_resume(core, "tx")["status"], "resume_prepared")

    def test_partial_committed_stale_or_foreign_abort_proof_cannot_unpin_or_resume(self):
        for kind in ("missing_rank", "committed", "wrong_manifest", "missing_receipt", "mutated_snapshot"):
            core, payload, events, _ = self.fixture()
            if kind == "missing_rank":
                payload["abort_acks"].pop()
            elif kind == "committed":
                payload["abort_acks"][2]["target_committed"] = True
            elif kind == "wrong_manifest":
                payload["abort_acks"][2]["identity"]["existing_weights"]["source_manifest_digests"] = DIGESTS[::-1]
            elif kind == "missing_receipt":
                payload["receipts_by_rank"][0] = {}
                payload["abort_acks"][0]["receipt_digests"] = {}
            else:
                next(iter(core.scheduler.requests.values())).all_token_ids[-1] = 99
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                source_control(core, "reconcile_EP4_received_abort", "tx", payload)
            self.assertEqual(events, [])
            self.assertTrue(core_frozen(core))
            with self.assertRaises(ModelContextError):
                prepare_resume(core, "tx")

    def test_lost_unpin_ACK_keeps_Source_frozen_and_forbids_replay(self):
        core, payload, events, _ = self.fixture()
        native = core.model_executor.collective_rpc
        def lost(method, timeout, args):
            if method is unpin_aborted_requests:
                events.append("unknown")
                raise TimeoutError("unpin_may_have_completed")
            return native(method, timeout, args)
        core.model_executor.collective_rpc = lost
        with self.assertRaises(TimeoutError):
            source_control(core, "reconcile_EP4_received_abort", "tx", payload)
        self.assertEqual(events, ["unknown"])
        with self.assertRaises(ModelContextError):
            source_control(core, "reconcile_EP4_received_abort", "tx", payload)
        self.assertEqual(events, ["unknown"])
        self.assertTrue(core_frozen(core))

    def test_worker_unpin_is_exactly_owned_and_does_not_release_model_pins(self):
        module = ModuleType("vllm.distributed.kv_transfer")
        state = NS(_reqs_to_process={"owned", "other"}, _reqs_to_send={"owned": {}, "other": {}})
        module.get_kv_transfer_group = lambda: NS(connector_worker=state)
        worker = NS(_spotserve_qwen4_KV_pins=dict(transaction_id="tx", requests={"owned"}),
                    _spotserve_model_context=NS(pins={"weights": object()}))
        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaises(ModelContextError):
                unpin_aborted_requests(worker, "tx", ["other"])
            reply = unpin_aborted_requests(worker, "tx", ["owned"])
        self.assertFalse(reply["model_weight_pins_released"])
        self.assertEqual(state._reqs_to_process, {"other"})
        self.assertIn("weights", worker._spotserve_model_context.pins)

    def test_Source_weight_publication_is_bound_before_KV_pin_side_effects(self):
        module = ModuleType("vllm.distributed.kv_transfer")
        state = NS(_reqs_to_process=set())
        module.get_kv_transfer_group = lambda: NS(connector_worker=state)
        worker = NS(_spotserve_qwen_peer_source={})
        identity = dict(qwen_peer_source=dict(transaction_id="other"))
        with patch.dict(sys.modules, {module.__name__: module}), \
             patch("sllm.vllm_qwen_ep4_target.source_peer_identity", return_value=identity):
            with self.assertRaises(ModelContextError):
                pin_request(worker, "tx", "request")
        self.assertEqual(state._reqs_to_process, set())


class EP4RollbackClientTests(unittest.IsolatedAsyncioTestCase):
    async def build(self, failure=None):
        client, target, cores, receipts, events = await EP4ClientTests().build()
        source_client = NS(core_engines=["S0", "S1"])
        fence = admission_fence(source_client)
        fence.transaction, fence.phase = "tx", "frozen"
        fence.gate.clear()
        source = NS(transaction_id="tx", status="frozen", fence=fence,
                    client=source_client, _scope=lambda: None)
        async def reconcile(method, action, transaction, payload, *, engine):
            self.assertTrue(all(c.scheduler.qwen4_binding["phase"] == "aborted_after_receive" for c in cores))
            self.assertEqual((method, action, transaction),
                ("qwen4_source_control", "reconcile_EP4_received_abort", "tx"))
            events.append(("source_reconcile", engine))
            if failure == "source_ACK" and engine == "S1":
                raise TimeoutError("source_unpin_unknown")
            return dict(status="source_exports_reconciled_after_EP4_received_abort", transaction_id="tx",
                        dp_rank=int(engine[-1]), source_still_frozen=True, model_weight_pins_released=False)
        source_client._call_utility_async = reconcile
        async def resume():
            events.append(("ordered_resume", None))
            self.assertEqual([e for action, e in events if action == "source_reconcile"], ["S0", "S1"])
            fence.gate.set()
            if failure == "resume_ACK":
                raise TimeoutError("native_resume_reply_unknown")
            source.status = "resumed"
            return dict(status="source_resumed", transaction_id="tx", requests_preserved_in_source=True)
        source.resume_source = resume
        phases = []
        adapter = QwenEP4ReceivedRollback(source, target, save=phases.append)
        return source, target, adapter, receipts, events, phases

    async def test_four_native_abort_ACKs_then_both_source_ACKs_then_one_ordered_resume(self):
        source, target, adapter, receipts, events, phases = await self.build()
        module = ModuleType("vllm.v1.request")
        module.RequestStatus = NS(FINISHED_ABORTED="abort")
        with patch.dict(sys.modules, {module.__name__: module}):
            result = await adapter.run(receipts, deadline=time.monotonic() + 1)
        self.assertEqual(result["status"], "source_resumed_after_confirmed_EP4_abort")
        self.assertTrue(source.fence.gate.is_set())
        self.assertFalse(result["source_release_authorized"] or result["formal_ready"])
        self.assertEqual([r["phase"] for r in phases], ["target_abort_unknown", "source_export_unpin_unknown",
            "ordered_source_resume_unknown", "source_resumed_after_confirmed_EP4_abort"])
        with self.assertRaises(ModelContextError):
            await adapter.run(receipts, deadline=time.monotonic() + 1)

    async def test_any_commit_dispatch_missing_source_ACK_or_unknown_resume_keeps_admission_closed(self):
        for failure in ("commit_sent", "source_ACK", "resume_ACK"):
            source, target, adapter, receipts, events, phases = await self.build(failure)
            if failure == "commit_sent":
                target.commit_dispatched = True
            module = ModuleType("vllm.v1.request")
            module.RequestStatus = NS(FINISHED_ABORTED="abort")
            with self.subTest(failure=failure), patch.dict(sys.modules, {module.__name__: module}):
                with self.assertRaises((ModelContextError, TimeoutError)):
                    await adapter.run(receipts, deadline=time.monotonic() + 1)
            self.assertFalse(source.fence.gate.is_set())
            if failure == "commit_sent":
                self.assertEqual(events, [])
            else:
                self.assertEqual(adapter.phase, "reconciliation_required_no_retry_keep_source")


if __name__ == "__main__":
    unittest.main()
