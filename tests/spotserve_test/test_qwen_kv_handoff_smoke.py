"""CPU wiring, ownership and failure contracts; no native CUDA claims."""

import asyncio
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
sys.path.insert(0, str(ROOT / "scripts"))

import qwen_kv_core_overlay as overlay
import qwen_kv_smoke as smoke
import qwen_kv_smoke_runtime as smoke_runtime
import package_qwen_kv_handoff_smoke as packaging
from qwen_kv_smoke_runtime import HandoffFrontend
from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_kv_release import validate_receipts, source_control
from sllm.vllm_nixl_handoff import digest


def wire():
    manifests = ["d" * 64, "e" * 64]
    layout = dict(cache_layers=24, cache_dtypes=["torch.bfloat16"], layout="HND",
                  block_size=2, physical_kernel_block_size=2)
    descriptor = dict(transaction_id="tx", source_engine_id="source-engine-0",
        source_request_id="original", source_gpu_uuid="source-GPU-0", snapshot_digest="snapshot",
        all_tokens_digest="tokens", computed_prefix_digest="prefix", model_fingerprint="qwen-revision",
        computed_tokens=3, all_tokens_count=4, block_size=2, source_block_ids=[7, 8],
        lease_protocol="source_owned_duration_v2", lease_duration_s=30,
        weight_manifest_digest=manifests[0])
    source = dict(layout, engine_id="source-engine-0", gpu_uuid="source-GPU-0",
        parallel=dict(ep_size=2, ep_rank=0, tp_size=1, pp_size=1),
        qwen_peer_source=dict(transaction_id="tx", model_fingerprint="qwen-revision",
            ep_rank=0, gpu_uuid="source-GPU-0", manifest_digest=manifests[0]))
    exports = [dict(descriptor=descriptor, source_identity=source)]
    identities, receipt_sets = [], []
    for rank in range(4):
        identity = dict(layout, engine_id=f"target-engine-{rank}", gpu_uuid=f"target-GPU-{rank}",
            parallel=dict(ep_size=4, ep_rank=rank, tp_size=1, pp_size=1),
            existing_weights=dict(status="verified_peer_EP4_weights", transaction_id="tx",
                model_fingerprint="qwen-revision", source_manifest_digests=list(manifests),
                peer_receipt_digest="f" * 64))
        receipts = {} if rank else {"target-request": dict(status="target_owned_received_held",
            transaction_id="tx", descriptor_digest=digest(descriptor), target_request_id="target-request",
            target_identity=copy.deepcopy(identity), native_receive_success=True, target_owned=True,
            source_dependent_lease=False, resumed_output_tokens=0, computed_tokens=3,
            target_block_ids=[17, 18])}
        identities.append(identity)
        receipt_sets.append(receipts)
    reports = [dict(status="source_held_exported", transaction_id="tx", ep_size=2,
                    dp_rank=rank, snapshot_digest="snapshot", request_count=len(rows), exports=rows)
               for rank, rows in enumerate((exports, []))]
    return reports, identities, receipt_sets


class ReleaseProofTests(unittest.TestCase):
    def test_complete_native_wire_including_idle_cores_has_one_bound_digest(self):
        reports, identities, receipts = wire()
        result = validate_receipts(reports, identities, receipts, "tx", "qwen-revision")
        self.assertEqual(len(result), 64)

    def test_missing_duplicate_or_foreign_exports_stop_retirement(self):
        for fault in ("missing", "duplicate", "foreign", "decoded", "lease", "manifest", "gpu", "layout"):
            reports, identities, receipts = wire()
            rid, receipt = next(iter(receipts[0].items()))
            if fault == "missing": receipts[0] = {}
            elif fault == "duplicate": receipts[1][rid] = copy.deepcopy(receipt)
            elif fault == "foreign": receipt["descriptor_digest"] = "bad"
            elif fault == "decoded": receipt["resumed_output_tokens"] = 1
            elif fault == "lease": receipt["source_dependent_lease"] = True
            elif fault == "manifest": identities[3]["existing_weights"]["source_manifest_digests"].reverse()
            elif fault == "gpu": identities[3]["gpu_uuid"] = identities[2]["gpu_uuid"]
            elif fault == "layout": identities[3]["layout"] = "different"
            with self.subTest(fault=fault), self.assertRaises(ModelContextError):
                validate_receipts(reports, identities, receipts, "tx", "qwen-revision")

    def test_empty_source_rank_is_required_and_no_active_request_is_not_a_pass(self):
        reports, identities, receipts = wire()
        with self.assertRaises(ModelContextError):
            validate_receipts(reports[:1], identities, receipts, "tx", "qwen-revision")
        reports[0].update(exports=[], request_count=0)
        with self.assertRaises(ModelContextError):
            validate_receipts(reports, identities, [{}, {}, {}, {}], "tx", "qwen-revision")

    def test_unrelated_actions_still_use_existing_Qwen_protocol(self):
        with patch("sllm.vllm_qwen4_source.source_control", return_value={"original": True}) as existing:
            self.assertEqual(source_control("core", "export_requests", "tx", {}), {"original": True})
            existing.assert_called_once_with("core", "export_requests", "tx", {})

    def make_source(self):
        from test_qwen4_source import make_core, freeze
        from sllm.vllm_context_fence import core_fence_state
        core = make_core()
        freeze(core)
        reports, targets, receipts = wire()
        snapshot = core_fence_state(core, "tx")["metadata_digest"]
        reports[0]["snapshot_digest"] = snapshot
        core._spotserve_qwen4_exports = dict(transaction_id="tx", phase="source_held_exported",
            snapshot_digest=snapshot, deadline_local=time.monotonic() + 30,
            exports=copy.deepcopy(reports[0]["exports"]))
        native_identity = copy.deepcopy(reports[0]["exports"][0]["source_identity"])
        core.model_executor.collective_rpc = lambda *a, **k: [copy.deepcopy(native_identity)]
        return core, dict(source_reports=reports, target_identities=targets, receipts_by_rank=receipts)

    def test_source_permit_rechecks_local_snapshot_and_cannot_be_replayed(self):
        core, payload = self.make_source()
        result = source_control(core, "authorize_EP4_received_retirement", "tx", payload)
        self.assertEqual(result["status"], "source_retirement_permitted")
        self.assertFalse(result["actor_death_verified"])
        self.assertEqual(core._spotserve_qwen4_exports["phase"], "retirement_permitted")
        self.assertTrue(core._spotserve_context_frozen)
        with self.assertRaises(ModelContextError):
            source_control(core, "authorize_EP4_received_retirement", "tx", payload)

    def test_expired_source_or_changed_snapshot_cannot_authorize_retirement(self):
        for fault in ("expired", "snapshot", "local_exports"):
            core, payload = self.make_source()
            if fault == "expired": core._spotserve_qwen4_exports["deadline_local"] = 0
            elif fault == "snapshot": next(iter(core.scheduler.requests.values())).all_token_ids.append(99)
            else: payload["source_reports"][0]["exports"] = []
            with self.subTest(fault=fault), self.assertRaises(ModelContextError):
                source_control(core, "authorize_EP4_received_retirement", "tx", payload)
            self.assertEqual(core._spotserve_qwen4_exports["phase"], "source_held_exported")


class OverlayTests(unittest.TestCase):
    def test_exact_Image_reconstruction_and_added_imports_are_available(self):
        original = packaging.reconstruct("v1/engine/core.py")
        self.assertEqual(hashlib.sha256(original).hexdigest(), overlay.EXPECTED)
        raw = original
        patch_files = {}
        for name in ("runtime_qwen4_source.patch", "runtime_qwen4_target.patch"):
            patch_files[name] = (ROOT / "sllm_store/vllm_patch" / name).read_bytes()
            raw = overlay.apply_hunks(raw, patch_files[name])
        raw = raw.replace(b"from sllm.vllm_qwen4_source import source_control",
                          b"from sllm.spot.qwen_kv_release import source_control")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, data in patch_files.items():
                (root / name).write_bytes(data)
            manifest = dict(sha256={n: hashlib.sha256(v).hexdigest() for n, v in patch_files.items()},
                            KV_overlay_source_sha256=hashlib.sha256(raw).hexdigest())
            (root / "payload-manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(overlay.transform(original, root), raw)
            with self.assertRaisesRegex(RuntimeError, "unreviewed"):
                overlay.transform(original + b"\n", root)
            (root / "runtime_qwen4_source.patch").write_bytes(b"wrong")
            with self.assertRaisesRegex(RuntimeError, "integrity"):
                overlay.transform(original, root)

    def test_unknown_patch_context_is_not_forced(self):
        with self.assertRaisesRegex(RuntimeError, "context_not_unique"):
            overlay.apply_hunks(b"one\none\n", b"@@ -1 +1 @@\n-one\n+two\n")

    def test_an_already_loaded_unpatched_core_stops_setup(self):
        with patch.dict(sys.modules, {overlay.CORE: NS()}):
            with self.assertRaisesRegex(RuntimeError, "imported_before"):
                overlay.install()


class ConfigurationTests(unittest.TestCase):
    def test_source_and_target_share_native_KV_and_exclusive_modes(self):
        for role, size in (("source", 2), ("target", 4)):
            frontend = HandoffFrontend("unused", "namespace", role, "tx", "signature", "unused.json")
            with patch("sllm.vllm_qwen_peer_loader.register_qwen_ep4_peer_loader"):
                config = frontend.engine_args("model", [str(i) for i in range(size)], 151936)
            self.assertEqual(config["worker_extension_cls"], "qwen_kv_smoke_worker.KVWorker")
            self.assertEqual(config["kv_transfer_config"]["kv_connector"], "SpotServeNixlConnector")
            self.assertEqual(config["additional_config"]["spotserve_checkpoint_fingerprint"], "signature")
            flag = "spotserve_qwen4_ep2_source" if role == "source" else "spotserve_qwen_ep4_peer_target"
            self.assertIs(config["additional_config"][flag], True)
            self.assertFalse(config["enable_prefix_caching"])


class PreparationTests(unittest.IsolatedAsyncioTestCase):
    def frontend(self):
        return HandoffFrontend("unused", "namespace", "source", "tx", "signature", "unused.json")

    async def test_first_token_preparation_can_exceed_thirty_without_starting_a_lease(self):
        frontend = self.frontend()
        ticks = iter((10.0, 65.0))  # Simulated 55s of first-request preparation.
        async def collect(request_id, prompt, count, *, seen):
            frontend.KV_output_count = 8
            seen.set()
            await asyncio.Event().wait()
        frontend._collect = collect
        try:
            with patch.object(smoke_runtime, "time", NS(monotonic=lambda: next(ticks))):
                result = await frontend.prepare_active_request([1, 2, 3])
            self.assertEqual(result["elapsed_s"], 55)
            self.assertEqual(result["output_tokens"], 8)
            self.assertFalse(result["KV_grace_started"])
            self.assertFalse(result["frozen"])
            self.assertFalse(hasattr(frontend, "KV_started"))
            self.assertFalse(hasattr(frontend, "KV_fence"))
        finally:
            if getattr(frontend, "KV_task", None):
                frontend.KV_task.cancel()
                await asyncio.gather(frontend.KV_task, return_exceptions=True)

    async def test_freeze_before_live_preparation_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "prepared_still_active"):
            await self.frontend().freeze_active_request([1, 2, 3])

    async def test_completed_or_failed_source_request_never_passes_preparation(self):
        for fail in (False, True):
            frontend = self.frontend()
            async def collect(*args, **kwargs):
                if fail:
                    raise RuntimeError("injected_source_decode_error")
                return [1] * 256
            frontend._collect = collect
            with self.subTest(fail=fail), self.assertRaisesRegex(
                    RuntimeError, "source_decode_error|completed_before_freeze"):
                await frontend.prepare_active_request([1, 2, 3])

    async def test_freeze_keeps_original_lease_bound_after_preparation(self):
        frontend = self.frontend()
        frontend.engine = NS(engine_core=object())
        prompt, output = [1, 2, 3], list(range(8))
        frontend.KV_prompt = prompt
        frontend.KV_total_output = 256
        frontend.KV_output_count = 8
        frontend.KV_task = asyncio.create_task(asyncio.Event().wait())
        captured = []
        class Fence:
            def __init__(self, client, transaction, timeout_s):
                captured.append(("pause_limit", timeout_s))
            async def pause(self): return {"frozen": True}
        async def controls(action, payloads, timeout):
            captured.append((action, payloads, timeout))
            return [{"exports": [{"request_snapshot": {
                "all_token_ids": prompt + output, "output_token_ids": output}}]}, {"exports": []}]
        frontend.controls = controls
        try:
            with patch("sllm.spot.qwen4_source_fence.Qwen4SourceFence", Fence), \
                    patch.object(smoke_runtime, "time", NS(monotonic=lambda: 100.0)):
                result = await frontend.freeze_active_request(prompt)
            self.assertEqual(captured[0], ("pause_limit", 20))
            self.assertEqual(captured[1][1], [{"lease_duration_s": 30.0}] * 2)
            self.assertEqual(captured[1][2], 30.0)
            self.assertEqual(result["remaining_grace_s"], 30.0)
            with self.assertRaisesRegex(RuntimeError, "prepared_still_active"):
                await frontend.freeze_active_request(prompt)
        finally:
            frontend.KV_task.cancel()
            await asyncio.gather(frontend.KV_task, return_exceptions=True)

    def test_driver_preparation_rpc_has_slack_but_freeze_stays_thirty(self):
        from run_qwen_kv_handoff_smoke import KVExperiment
        calls = []
        fake = NS(prompt=[1], frontends={"source": NS(
            prepare_active_request=NS(remote=lambda p: "prepare-ref"),
            freeze_active_request=NS(remote=lambda p: "freeze-ref"))},
            call=lambda ref, timeout: calls.append((ref, timeout)))
        KVExperiment.prepare_request(fake)
        KVExperiment.freeze(fake)
        self.assertEqual(calls, [("prepare-ref", 150), ("freeze-ref", 30)])


class ExecutionOrderTests(unittest.TestCase):
    def run_protocol(self, fault=None):
        events = []
        class Runtime:
            def __getattr__(self, name):
                def call(*args):
                    events.append(name)
                    if name == fault:
                        raise RuntimeError("injected_" + name)
                    return {"receipts": dict(weight_coverage_verified=True, logical_peer_bytes=10),
                            "prepare_request": dict(status="source_active_first_tokens_ready",
                                output_tokens=8, frozen=False, KV_grace_started=False),
                            "freeze": dict(total_output_tokens=256),
                            "complete": dict(status="target_completed_after_source_retirement",
                                historical_KV_received=True, recompute_fallback_used=False,
                                total_output_tokens=256)}.get(name, {})
                return call
        class Journal:
            state = smoke.protocol()
            def run(self, name, action): return action()
            def save(self): pass
        journal = Journal()
        clock = NS(monotonic=lambda: events.append("deadline_clock") or 100)
        if fault:
            with patch.object(smoke, "time", clock), self.assertRaisesRegex(RuntimeError, "injected"):
                smoke.execute(Runtime(), journal, signature="sig", vocab=151936)
        else:
            with patch.object(smoke, "time", clock):
                smoke.execute(Runtime(), journal, signature="sig", vocab=151936)
        return events, journal.state

    def test_source_exit_precedes_target_commit_and_success_is_not_formal(self):
        events, state = self.run_protocol()
        self.assertLess(events.index("permit"), events.index("retire"))
        self.assertLess(events.index("retire"), events.index("complete"))
        self.assertEqual(state["status"], smoke.PASS)
        self.assertFalse(state["formal_ready"])
        self.assertNotIn("source_measure", events)

    def test_receive_or_permit_failure_never_kills_source(self):
        for fault in ("receive", "permit"):
            events, _ = self.run_protocol(fault)
            self.assertNotIn("retire", events)
            self.assertNotIn("complete", events)

    def test_uncertain_source_exit_never_commits_target(self):
        events, _ = self.run_protocol("retire")
        self.assertNotIn("complete", events)

    def test_first_tokens_precede_grace_and_failed_preparation_never_freezes(self):
        events, state = self.run_protocol()
        self.assertLess(events.index("prepare_request"), events.index("deadline_clock"))
        self.assertLess(events.index("deadline_clock"), events.index("freeze"))
        self.assertEqual(state["frozen_KV_grace_s"], 30)
        self.assertTrue(state["source_request_preparation_verified"])
        events, state = self.run_protocol("prepare_request")
        self.assertNotIn("freeze", events)
        self.assertNotIn("deadline_clock", events)
        self.assertNotIn("retire", events)
        self.assertFalse(state["source_request_preparation_verified"])


if __name__ == "__main__":
    unittest.main()
