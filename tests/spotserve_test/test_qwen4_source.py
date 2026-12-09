"""Native-boundary CPU doubles; no GPU/NIXL or completed KV handoff claim."""

import asyncio
import ast
import enum
import os
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.context_fence_adapter import admission_fence, fenced_add_request
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen4_source_fence import Qwen4SourceFence
from sllm.vllm_context_fence import (
    CONTROL_MARKER, CoordinatorContextFence, core_fence_state, defer_core_message,
    prepare_core_fence,
)
from sllm.vllm_nixl_handoff import NixlHandoffMixin, control as old_control
from sllm.vllm_qwen4_source import (
    OPT_IN, SOURCE_ABI, export_requests, fence_control, guard_utility,
    pin_request, prepare_resume, prepare_source, source_control,
)


class Kind(enum.Enum):
    ADD = b"0"
    ABORT = b"1"
    START_DP_WAVE = b"2"


class Scheduler(NixlHandoffMixin):
    def __init__(self):
        self.requests = {}
        self.block_size = 2
        self.kv_cache_manager = NS(get_block_ids=lambda _: ([7, 8],))


def make_core(rank=0, request_count=1):
    p = NS(data_parallel_size=2, data_parallel_rank=rank, tensor_parallel_size=1,
           pipeline_parallel_size=1, enable_expert_parallel=True, enable_eplb=False,
           data_parallel_external_lb=False, data_parallel_hybrid_lb=False)
    scheduler = Scheduler()
    for number in range(request_count):
        rid = f"rank{rank}-request{number}"
        scheduler.requests[rid] = NS(request_id=rid, all_token_ids=[10, 11, 12, 13],
            output_token_ids=[12, 13], num_computed_tokens=3, num_output_placeholders=0,
            spec_token_ids=[], status="RUNNING", kv_transfer_params=None,
            sampling_params=NS(temperature=0.0))
    events = []

    def export(request, blocks):
        events.append(("export", request.request_id, list(blocks)))
        return {"remote_request_id": request.request_id, "remote_block_ids": list(blocks)}

    connector = type("SpotServeNixlConnector", (), {"export_active_request": staticmethod(export)})()
    scheduler.get_kv_connector = lambda: connector
    c = NS(parallel_config=p, additional_config={OPT_IN: True,
           "spotserve_checkpoint_fingerprint": "qwen-revision"}, speculative_config=None,
           lora_config=None, kv_transfer_config=NS(kv_buffer_device="cuda", kv_role="kv_producer"),
           model_config=NS(enforce_eager=True, is_encoder_decoder=False, multimodal_config=None,
               quantization=None, dtype="torch.bfloat16", hf_config=NS(architectures=["Qwen2MoeForCausalLM"])))

    def rpc(method, timeout, args):
        assert method is pin_request
        assert timeout > 0
        events.append(("pin", *args))
        return [{"engine_id": f"source-engine-{rank}", "gpu_uuid": f"GPU-source-{rank}",
                 "parallel": {"ep_size": 2, "ep_rank": rank, "tp_size": 1, "pp_size": 1}}]

    core = NS(vllm_config=c, scheduler=scheduler, dp_rank=rank, client_count=1,
              has_coordinator=True, dp_group=NS(size=lambda: 2, rank=lambda: rank),
              async_scheduling=False, batch_queue=None, current_wave=7, engines_running=True,
              model_executor=NS(collective_rpc=rpc), delivered=[], events=events)
    core._handle_client_request = lambda kind, request: core.delivered.append((kind, request))
    return core


def freeze(core):
    fence_control(core, ("freeze", "tx"))
    core.engines_running = False  # Stand-in for native DP all-rank idle reduction.
    return core_fence_state(core, "tx")


class Qwen4SourceCoreTests(unittest.TestCase):
    def test_weight_publication_requires_the_owned_native_fence(self):
        core = make_core()
        calls = []
        def publish(method, timeout, args):
            calls.append((method, args))
            return [{"manifest_digest": "a" * 64}]
        core.model_executor.collective_rpc = publish
        payload = dict(fingerprint="b" * 64, config_sha256="c" * 64)
        with self.assertRaisesRegex(ModelContextError, "frozen_source"):
            source_control(core, "publish_weights", "tx", payload)
        self.assertFalse(calls)
        freeze(core)
        row = source_control(core, "publish_weights", "tx", payload)
        self.assertEqual(row["dp_rank"], 0)
        self.assertEqual(calls, [("export_qwen_ep2_peer_weights", ("tx", payload["fingerprint"], payload["config_sha256"]))])

    def test_opt_in_EP2_NIXL_preflight_does_not_weaken_old_EP4_or_EP1_scope(self):
        core = make_core()
        self.assertEqual(prepare_source(core, "tx")["ep_size"], 2)
        self.assertEqual(source_control(core, "capabilities", "tx", {})["qwen4_source_abi"], SOURCE_ABI)
        self.assertFalse(hasattr(core, "_spotserve_context_frozen"))
        with self.assertRaises(ModelContextError):
            prepare_core_fence(core, "tx")
        with self.assertRaises(ModelContextError):
            old_control(core, "freeze_export", "tx", {})

    def test_freeze_keeps_requests_and_requires_native_all_rank_idle(self):
        core = make_core()
        request = next(iter(core.scheduler.requests.values()))
        fence_control(core, ("freeze", "tx"))
        self.assertEqual(core_fence_state(core, "tx")["status"], "quiescing")
        with self.assertRaisesRegex(ModelContextError, "frozen_owned_source"):
            export_requests(core, "tx", 30)
        self.assertEqual(core.events, [])
        core.engines_running = False
        self.assertEqual(core_fence_state(core, "tx")["status"], "frozen")
        self.assertIs(next(iter(core.scheduler.requests.values())), request)

    def test_batch_export_preserves_every_request_and_only_serializes_relative_duration(self):
        core = make_core(request_count=2)
        before = freeze(core)
        originals = dict(core.scheduler.requests)
        result = export_requests(core, "tx", 30)
        self.assertEqual(result["request_count"], 2)
        self.assertEqual(result["status"], "source_held_exported")
        self.assertFalse(result["source_release_authorized"])
        self.assertFalse(result["target_owned_kv_ack"])
        self.assertFalse(result["formal_ready"])
        for row in result["exports"]:
            descriptor = row["descriptor"]
            self.assertNotIn("deadline_local", descriptor)
            self.assertNotIn("deadline_monotonic_s", descriptor)
            self.assertGreater(descriptor["lease_duration_s"], 0)
            self.assertLessEqual(descriptor["lease_duration_s"], 30)
            self.assertEqual(descriptor["computed_tokens"], 3)
            self.assertEqual(descriptor["all_tokens_count"], 4)
        self.assertEqual(core_fence_state(core, "tx"), before)
        self.assertEqual(core.scheduler.requests, originals)
        self.assertTrue(all(core.scheduler.requests[key] is request for key, request in originals.items()))
        with self.assertRaisesRegex(ModelContextError, "without_replay"):
            export_requests(core, "tx", 30)
        with self.assertRaisesRegex(ModelContextError, "receiver_reconciliation"):
            prepare_resume(core, "tx")

    def test_empty_peer_returns_explicit_coverage_instead_of_being_omitted(self):
        core = make_core(rank=1, request_count=0)
        freeze(core)
        result = export_requests(core, "tx", 30)
        self.assertEqual(result["dp_rank"], 1)
        self.assertEqual(result["exports"], [])
        self.assertEqual(result["request_count"], 0)
        self.assertEqual(core.events, [])

    def test_all_local_requests_are_validated_before_first_pin(self):
        core = make_core(request_count=2)
        request = list(core.scheduler.requests.values())[1]
        request.output_token_ids = []
        freeze(core)
        with self.assertRaisesRegex(ModelContextError, "single_pending_token"):
            export_requests(core, "tx", 30)
        self.assertEqual(core.events, [])
        self.assertFalse(hasattr(core, "_spotserve_qwen4_exports"))

    def test_bad_block_coverage_is_rejected_before_first_pin(self):
        core = make_core()
        core.scheduler.kv_cache_manager.get_block_ids = lambda _: ([7],)
        freeze(core)
        with self.assertRaisesRegex(ModelContextError, "block_coverage"):
            export_requests(core, "tx", 30)
        self.assertEqual(core.events, [])

    def test_partial_RPC_failure_keeps_source_frozen_and_never_resumes_or_releases(self):
        core = make_core(request_count=2)
        freeze(core)
        original = core.model_executor.collective_rpc

        def uncertain(method, timeout, args):
            if args[1].endswith("request1"):
                raise TimeoutError("pin_may_have_been_installed")
            return original(method, timeout, args)

        core.model_executor.collective_rpc = uncertain
        with self.assertRaises(TimeoutError):
            export_requests(core, "tx", 30)
        self.assertEqual(core._spotserve_qwen4_exports["phase"], "reconciliation_required")
        self.assertTrue(core._spotserve_context_frozen)
        self.assertEqual(len(core._spotserve_qwen4_exports["exports"]), 1)
        self.assertFalse(core._spotserve_qwen4_exports["source_release_authorized"])
        with self.assertRaisesRegex(ModelContextError, "receiver_reconciliation"):
            prepare_resume(core, "tx")

    def test_wrong_native_rank_cannot_be_published_as_source_evidence(self):
        core = make_core(rank=1)
        freeze(core)
        core.model_executor.collective_rpc = lambda *args, **kwargs: [{
            "parallel": {"ep_size": 2, "ep_rank": 0, "tp_size": 1, "pp_size": 1}}]
        with self.assertRaisesRegex(ModelContextError, "rank_identity_mismatch"):
            export_requests(core, "tx", 30)
        self.assertTrue(core._spotserve_context_frozen)
        self.assertEqual(core.events, [])

    def test_one_lease_budget_covers_the_whole_export_and_is_not_restarted(self):
        core = make_core(request_count=2)
        freeze(core)
        with patch("sllm.vllm_qwen4_source.time.monotonic", side_effect=[100.0, 100.1, 101.0]):
            with self.assertRaisesRegex(ModelContextError, "lease_expired_keep_pins"):
                export_requests(core, "tx", 1)
        self.assertTrue(core._spotserve_context_frozen)
        self.assertEqual(core._spotserve_qwen4_exports["phase"], "reconciliation_required")
        self.assertEqual(core._spotserve_qwen4_exports["exports"], [])

    def test_opt_in_bad_geometry_host_KV_or_model_fails_before_source_mutation(self):
        for fault in ("off", "EP1", "rank", "group", "TP", "expert", "consumer", "host", "granite", "quant", "sample"):
            with self.subTest(fault=fault):
                core = make_core()
                c, p = core.vllm_config, core.vllm_config.parallel_config
                if fault == "off": c.additional_config[OPT_IN] = False
                elif fault == "EP1": p.data_parallel_size = 1
                elif fault == "rank": p.data_parallel_rank = False
                elif fault == "group": core.dp_group.size = lambda: 4
                elif fault == "TP": p.tensor_parallel_size = 2
                elif fault == "expert": p.enable_expert_parallel = False
                elif fault == "consumer": c.kv_transfer_config.kv_role = "kv_consumer"
                elif fault == "host": c.kv_transfer_config.kv_buffer_device = "cpu"
                elif fault == "granite": c.model_config.hf_config.architectures = ["GraniteMoeForCausalLM"]
                elif fault == "quant": c.model_config.quantization = "fp8"
                else: next(iter(core.scheduler.requests.values())).sampling_params.temperature = 1
                with self.assertRaises(ModelContextError):
                    prepare_source(core, "tx")
                self.assertEqual(core.events, [])
                self.assertFalse(hasattr(core, "_spotserve_context_frozen"))

    def test_source_change_or_wrong_transaction_cannot_export(self):
        for fault in ("wrong_tx", "tokens"):
            core = make_core()
            freeze(core)
            transaction = "other" if fault == "wrong_tx" else "tx"
            if fault == "tokens": next(iter(core.scheduler.requests.values())).all_token_ids[0] = 99
            with self.assertRaises(ModelContextError):
                export_requests(core, transaction, 30)
            self.assertEqual(core.events, [])

    def test_no_export_resume_replays_only_source_deferred_messages(self):
        core = make_core()
        freeze(core)
        self.assertTrue(defer_core_message(core, Kind.ABORT, "cancel", Kind))
        prepare_resume(core, "tx")
        fence_control(core, ("resume", "tx"))
        self.assertFalse(core._spotserve_context_frozen)
        self.assertEqual(core.delivered, [(Kind.ABORT, "cancel")])

    def test_failed_deferred_replay_refreezes_source(self):
        core = make_core()
        freeze(core)
        defer_core_message(core, Kind.ADD, "queued", Kind)
        prepare_resume(core, "tx")
        def fail(*args):
            raise RuntimeError("admission_replay_failed")
        core._handle_client_request = fail
        fence_control(core, ("resume", "tx"))
        self.assertTrue(core._spotserve_context_frozen)
        self.assertEqual(core._spotserve_context_phase, "reconciliation_required")

    def test_frozen_source_only_allows_narrow_source_control_and_has_no_release_action(self):
        core = make_core()
        freeze(core)
        guard_utility(core, "qwen4_source_control")
        with self.assertRaisesRegex(ModelContextError, "mutating_utility_blocked"):
            guard_utility(core, "collective_rpc")
        with self.assertRaisesRegex(ModelContextError, "no_release"):
            source_control(core, "release_source", "tx", {})
        self.assertTrue(core._spotserve_context_frozen)

    def test_worker_native_publication_supports_multiple_requests_and_rejects_foreign_owner(self):
        module = ModuleType("vllm.distributed.kv_transfer")
        native = NS(_reqs_to_process=set())
        module.get_kv_transfer_group = lambda: NS(connector_worker=native)
        worker = NS()
        with patch.dict(sys.modules, {"vllm.distributed.kv_transfer": module}), \
                patch("sllm.vllm_qwen4_source.worker_identity", return_value={"gpu_uuid": "GPU-source"}):
            pin_request(worker, "tx", "request0")
            pin_request(worker, "tx", "request1")
            self.assertEqual(native._reqs_to_process, {"request0", "request1"})
            with self.assertRaisesRegex(ModelContextError, "pin_owner_conflict"):
                pin_request(worker, "other", "request2")
        self.assertEqual(native._reqs_to_process, {"request0", "request1"})


class SourceFenceClientTests(unittest.IsolatedAsyncioTestCase):
    def fixture(self, *, idle_peer=False):
        cores = [make_core(0), make_core(1, 0 if idle_peer else 1)]
        coordinator = CoordinatorContextFence()
        client = NS(client_count=1, engine_ranks_managed=[0, 1], core_engines=["A0", "A1"],
                    current_wave=7, engines_running=True, resources=NS(stats_update_task=None),
                    _ensure_stats_update_task=lambda: None,
                    _spotserve_context_capabilities=coordinator.capabilities())
        calls = []

        async def rpc(method, transaction, *, engine):
            calls.append((method, engine))
            core = cores[int(engine[-1])]
            if method == "prepare_context_fence": return prepare_source(core, transaction)
            if method == "get_context_fence_state": return core_fence_state(core, transaction)
            if method == "prepare_context_fence_resume": return prepare_resume(core, transaction)
            raise AssertionError(method)

        client._call_utility_async = rpc
        adapter = Qwen4SourceFence(client, "tx", timeout_s=1)

        async def send(action, deadline):
            coordinator.handle((CONTROL_MARKER, action, "tx"),
                lambda message: [fence_control(core, message) for core in cores], lambda: None)
            for core in cores: core.engines_running = False
            client.engines_running = False
            client._spotserve_context_capabilities = coordinator.capabilities()

        adapter._send = send
        return client, adapter, cores, calls

    async def test_both_A_ranks_pause_even_if_one_idle_and_B_admission_remains_open(self):
        client, adapter, cores, calls = self.fixture(idle_peer=True)
        B = NS()
        result = await adapter.pause()
        self.assertEqual([row["dp_rank"] for row in result["cores"]], [0, 1])
        self.assertFalse(admission_fence(client).gate.is_set())
        self.assertTrue(admission_fence(B).gate.is_set())
        self.assertEqual({engine for _, engine in calls}, {"A0", "A1"})
        self.assertTrue(all(core._spotserve_context_frozen for core in cores))
        await adapter.resume_source()
        self.assertTrue(admission_fence(client).gate.is_set())

    async def test_new_A_admission_waits_while_B_can_continue(self):
        client, adapter, cores, calls = self.fixture()
        accepted = []
        async def add(request): accepted.append(request)
        client._spotserve_add_request_unfenced_async = add
        await adapter.pause()
        task = asyncio.create_task(fenced_add_request(client, "new-request"))
        await asyncio.sleep(0)
        self.assertEqual(accepted, [])
        await adapter.resume_source()
        await task
        self.assertEqual(accepted, ["new-request"])

    async def test_missing_rank_or_missing_native_support_fails_preflight_with_admission_restored(self):
        for fault in ("rank", "abi"):
            client, adapter, cores, calls = self.fixture()
            original = client._call_utility_async
            async def bad(method, transaction, *, engine):
                result = await original(method, transaction, engine=engine)
                if method == "prepare_context_fence" and engine == "A1":
                    result["dp_rank" if fault == "rank" else "qwen4_source_abi"] = 0
                return result
            client._call_utility_async = bad
            with self.assertRaises(ModelContextError):
                await adapter.pause()
            self.assertTrue(admission_fence(client).gate.is_set())
            self.assertFalse(any(getattr(core, "_spotserve_context_frozen", False) for core in cores))

    async def test_uncertain_freeze_send_keeps_A_closed(self):
        client, adapter, cores, calls = self.fixture()
        original = adapter._send
        async def uncertain(action, deadline):
            await original(action, deadline)
            raise TimeoutError("freeze_sent_reply_unknown")
        adapter._send = uncertain
        with self.assertRaises(TimeoutError):
            await adapter.pause()
        self.assertFalse(admission_fence(client).gate.is_set())
        self.assertEqual(adapter.status, "reconciliation_required")

    async def test_wrong_client_geometry_is_not_reinterpreted_as_EP2(self):
        client, adapter, cores, calls = self.fixture()
        client.engine_ranks_managed = [0, 1, 2, 3]
        with self.assertRaisesRegex(ModelContextError, "both_cores"):
            await adapter.pause()
        self.assertEqual(calls, [])


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM 0.11.2 source")
class Qwen4SourcePatchTests(unittest.TestCase):
    def setUp(self):
        from test_context_fence_image import ImagePatchCompatibilityTests, ROOT, image

        helper = ImagePatchCompatibilityTests()
        helper.setUp()
        self.addCleanup(helper.doCleanups)
        image.install_sources(helper.vllm, helper.sllm, ROOT)
        self.base = helper.root
        self.core_path = helper.vllm / "v1/engine/core.py"
        self.patch = ROOT / "sllm_store/vllm_patch/runtime_qwen4_source.patch"
        check = subprocess.run(["git", "apply", "--check", str(self.patch)],
                               cwd=self.base, capture_output=True, text=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        apply = subprocess.run(["git", "apply", str(self.patch)],
                               cwd=self.base, capture_output=True, text=True)
        self.assertEqual(apply.returncode, 0, apply.stderr)
        self.tree = ast.parse(self.core_path.read_text())

    def method(self, name):
        node = next(n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        namespace = {"EngineCoreRequestType": NS(SPOTSERVE_CONTEXT_CONTROL="fence")}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                     "qwen4-patched-core", "exec"), namespace)
        return namespace[name]

    def test_patch_applies_to_pinned_context_fence_and_native_EP2_methods_dispatch(self):
        core = make_core()
        result = self.method("prepare_context_fence")(core, "tx")
        self.assertEqual(result["qwen4_source_abi"], SOURCE_ABI)
        self.method("_spotserve_dispatch_client_request")(core, "fence", ("freeze", "tx"))
        core.engines_running = False
        self.assertEqual(core_fence_state(core, "tx")["status"], "frozen")
        result = self.method("qwen4_source_control")(core, "export_requests", "tx", {"lease_duration_s": 30})
        self.assertEqual(result["status"], "source_held_exported")
        self.assertFalse(result["source_release_authorized"])
        with self.assertRaisesRegex(ModelContextError, "receiver_reconciliation"):
            self.method("prepare_context_fence_resume")(core, "tx")
        reverse = subprocess.run(["git", "apply", "--reverse", "--check", str(self.patch)],
                                 cwd=self.base, capture_output=True, text=True)
        self.assertEqual(reverse.returncode, 0, reverse.stderr)

    def test_non_opt_in_keeps_old_EP4_preflight_and_ordered_dispatch(self):
        from test_context_fence import make_core as old_fixture

        core = old_fixture()
        core.vllm_config.additional_config = {}
        reply = self.method("prepare_context_fence")(core, "tx")
        self.assertEqual(reply["status"], "eligible")
        self.assertNotIn("qwen4_source_abi", reply)
        self.method("_spotserve_dispatch_client_request")(core, "fence", ("freeze", "tx"))
        core.engines_running = False
        self.assertEqual(core_fence_state(core, "tx")["status"], "frozen")
        reply = self.method("prepare_context_fence_resume")(core, "tx")
        self.assertEqual(reply["status"], "resume_prepared")
        self.method("_spotserve_dispatch_client_request")(core, "fence", ("resume", "tx"))
        self.assertFalse(core._spotserve_context_frozen)


if __name__ == "__main__":
    unittest.main()
