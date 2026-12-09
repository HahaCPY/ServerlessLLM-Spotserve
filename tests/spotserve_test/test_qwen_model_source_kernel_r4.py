"""CPU/FakeRay/FakeNIXL orchestration, NEVER evidence of native GPU success.

Some tests synthesize a native-looking JSON reply to exercise the driver gate;
the real public CUDA entry remains unmodified and rejects these CPU endpoints.
"""

import ast
import asyncio
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "deploy/cscc-ray"), str(ROOT / "scripts")]
import qwen_candidate_kernel_probe as kernel
import inspect_qwen_candidate_kernel as sources
import qwen_loaded_tensor_core as core
import qwen_loaded_tensor_rpc_r4 as rpc
import qwen_loaded_tensor_protocol_r4 as protocol
import qwen_loaded_import_gate_r4 as import_gate
import run_qwen_loaded_tensor_candidate_r4 as runner
import test_qwen_loaded_tensor_candidate as old
import test_qwen_ep2_layout_probe as layout_tests
import test_qwen_candidate_kernel_probe as kernel_tests
from package_qwen_loaded_tensor_candidate_r4 import package

torch = old.torch


def source_report():
    return dict(status="passed_pinned_kernel_source_only", vllm_version="0.11.2",
        source_origin="installed_distribution_files", sources={name: dict(sha256=sha,
            path="/explicit-CPU-test-fixture/" + name) for name, sha in sources.EXPECTED.items()})


def fake_native_reply(endpoint):
    """Actual CPU contract body + explicitly synthetic wire-level GPU evidence."""
    def compute(**kw):
        m = endpoint.plan["moe_intermediate_size"]
        return kernel._reference(dict(gate_proj=kw["w1"][0, :m],
            up_proj=kw["w1"][0, m:], down_proj=kw["w2"][0]),
            kw["hidden_states"]).to(torch.bfloat16)
    report = kernel._Probe(endpoint, compute, lambda: None, 32 * 1024**2).run()
    assert report["native_kernel_verified"] is False  # CPU body never claims CUDA.
    report.update(native_kernel_verified=True,
        execution_scope="native_CUDA_low_level_fused_experts_only",
        kernel_source_report=source_report(), memory_gate=dict(
            free_GPU_bytes=1024**3, total_GPU_bytes=2 * 1024**3,
            minimum_free_GPU_bytes=512 * 1024**2, explicit_buffer_budget_bytes=32 * 1024**2,
            native_workspace_or_JIT_peak_guaranteed=False))
    return report


class Harness(old.Harness):
    fault = None
    def action(self, request):
        self.last_request = copy.deepcopy(request)
        action = request["action"]
        if action == "bind":
            for e in (self.source, self.target):
                e.bound_payload = copy.deepcopy(request["layout_payload"])
                e.bound_request = {k: copy.deepcopy(request[k]) for k in ("transaction", "source", "target")}
        if action in ("kernel_probe", "kernel_discard"):
            self.calls.append(action)
            if action == "kernel_probe":
                if self.fault in ("kernel_timeout", "kernel_death_unknown"):
                    raise TimeoutError("explicit_fake_kernel_RPC_timeout_no_retry")
                if self.fault in ("kernel_signal_TERM", "kernel_signal_INT"):
                    sig = signal.SIGTERM if self.fault.endswith("TERM") else signal.SIGINT
                    signal.getsignal(sig)(sig, None)
                result = fake_native_reply(self.target)
                if self.fault == "kernel_bad_reply": result["native_kernel_verified"] = False
                if self.fault == "kernel_bad_case": result["cases"][0]["all_finite"] = False
                if self.fault == "kernel_nan_reply": result["cases"][0]["max_absolute_delta"] = float("nan")
                if self.fault == "kernel_object_reply": result["unserializable"] = object()
            else:
                result = kernel.discard_detached_buffers(self.target)
                if self.fault == "kernel_discard_failed": result["detached_probe_refs_discarded"] = False
            rows = [dict(rank=0, action=action, revision=core.REVISION, result=dict(idle=True), error=None),
                    dict(rank=1, action=action, revision=core.REVISION, result=result, error=None)]
        else:
            rows = super().action(request)
        for row in rows: row["protocol_revision"] = protocol.RPC_REVISION
        return rows


@unittest.skipIf(torch is None, "requires CPU torch with fake NIXL")
class ProtocolTests(unittest.TestCase):
    def setUp(self):
        # Reuse ONLY the CPU guards/fixture setup; never execute CUDA.
        old.LoadedSourceTests.setUp(self)
        self.h.__class__ = Harness
        self.workers = [self.h.source.identity("epoch", 0), self.h.target.identity("epoch", 1)]
        self.saved, self.state, self.phases = [], {}, []

    def run_protocol(self, action=None):
        return protocol.execute(action or self.h.action, self.h.payload, self.workers, self.state,
            lambda: self.saved.append(copy.deepcopy(self.state)), self.phases.append, lambda: None)

    def test_success_single_READ_round_then_kernel_then_ref_discard_then_source_ACK(self):
        def call(req):
            if req["action"] == "kernel_probe":
                self.assertTrue(self.saved[-1]["kernel_may_be_active"])
                self.assertFalse(self.saved[-1]["READ_may_be_active"])
                self.assertFalse(self.h.source.agent.deregistered)
            if req["action"] == "close":
                self.assertTrue(self.state["detached_probe_discard_verified"])
            return self.h.action(req)
        self.run_protocol(call)
        self.assertEqual(self.h.calls, list(rpc.ACTIONS))
        self.assertEqual(self.h.world.events.count("READ"), 3)
        self.assertTrue(self.state["detached_kernel_verified"])
        self.assertFalse(self.state["kernel_may_be_active"])
        self.assertTrue(self.state["candidate_discard_verified"])
        self.assertFalse(getattr(self.h.target, kernel.ATTRIBUTE).buffers)

    def test_timeout_persists_uncertainty_and_no_source_ACK_or_second_kernel(self):
        self.h.fault = "kernel_timeout"
        with self.assertRaises(TimeoutError): self.run_protocol()
        self.assertTrue(self.state["kernel_may_be_active"])
        self.assertTrue(self.state["native_model_owned_transfer_verified"])
        self.assertFalse(self.state["READ_may_be_active"])
        self.assertFalse(self.h.source.agent.deregistered)
        self.assertEqual(self.h.calls, list(rpc.ACTIONS[:4]))
        self.assertIn("kernel_RPC_elapsed_s", self.saved[-1])

    def test_CPU_report_rejected_even_after_successful_contract_body(self):
        def action(req):
            rows = self.h.action(req)
            if req["action"] == "kernel_probe":
                rows[1]["result"] = copy.deepcopy(getattr(self.h.target, kernel.ATTRIBUTE).report)
                self.assertFalse(rows[1]["result"]["native_kernel_verified"])
            return rows
        with self.assertRaisesRegex(RuntimeError, "identity_or_completion"):
            self.run_protocol(action)
        self.assertTrue(self.state["kernel_may_be_active"])
        self.assertNotIn("close", self.h.calls)

    def test_malformed_phase_or_kernel_reply_never_clears_uncertainty(self):
        for fault in ("phase_revision", "missing_rank", "not_a_list", "missing_result", "null_report"):
            # Each subcase uses a FRESH transaction fixture, never a retry.
            with self.subTest(fault=fault):
                fresh = ProtocolTests("test_success_single_READ_round_then_kernel_then_ref_discard_then_source_ACK")
                fresh.setUp()
                try:
                    def action(req):
                        rows = fresh.h.action(req)
                        if req["action"] == "kernel_probe":
                            if fault == "phase_revision": rows[1]["protocol_revision"] = "r3"
                            elif fault == "missing_rank": rows.pop()
                            elif fault == "not_a_list": return {}
                            elif fault == "missing_result": del rows[1]["result"]
                            else: rows[1]["result"] = None
                        return rows
                    with self.assertRaises((RuntimeError, KeyError)): fresh.run_protocol(action)
                    self.assertTrue(fresh.state["kernel_may_be_active"])
                    self.assertNotIn("close", fresh.h.calls)
                finally: fresh.doCleanups()

    def test_report_identity_sources_memory_cases_and_scope_are_not_relaxed(self):
        self.run_protocol()
        request, report = self.h.last_request, self.state["detached_kernel_report"]
        mutations = (
            ("transaction_id", "wrong"), ("target", {}), ("source", {}),
            ("active_model_rebound", True), ("formal_ready", True),
            ("device_completion_confirmed", False), ("kernel_may_be_active", True),
            ("native_NIXL_executed_by_probe", True), ("rtol", .2), ("atol", .02),
            ("cases", []), ("kernel_source_report", {}), ("memory_gate", {}),
            ("receipt_checks", {}), ("kernel_call_count", 3), ("selected_bytes", 0))
        for key, value in mutations:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                protocol.validate_kernel_report({**copy.deepcopy(report), key: value}, request)
        for field, value in (("all_finite", False), ("output_sha256", "invalid"),
                ("tokens", 2), ("compared_elements", 3), ("max_absolute_delta", float("nan")),
                ("output_dtype", "torch.float32"), ("mean_absolute_delta", -1)):
            bad = copy.deepcopy(report)
            bad["cases"][0][field] = value
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                protocol.validate_kernel_report(bad, request)

    def test_probe_discard_failure_does_not_close_or_discard_original_candidate(self):
        self.h.fault = "kernel_discard_failed"
        with self.assertRaisesRegex(RuntimeError, "refs_discard_unconfirmed"): self.run_protocol()
        self.assertFalse(self.state["kernel_may_be_active"])
        self.assertTrue(self.h.target.tensors)
        self.assertFalse(self.h.source.agent.deregistered)
        self.assertNotIn("close", self.h.calls)

    def test_NaN_nonJSON_and_oversized_reply_do_not_poison_saved_state(self):
        def action(req):
            rows = self.h.action(req)
            if req["action"] == "kernel_probe": rows[1]["result"]["unknown_blob"] = "x" * 1024**2
            return rows
        with self.assertRaisesRegex(RuntimeError, "bounded_finite_JSON"): self.run_protocol(action)
        json.dumps(self.state, allow_nan=False)
        self.assertTrue(self.state["kernel_may_be_active"])
        self.assertNotIn("kernel_probe", self.state["candidate_phase_results"])
        self.assertFalse(self.h.source.agent.deregistered)


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_named_RPC_deadlines_finite_and_no_callable_or_second_dispatch(self):
        from unittest.mock import AsyncMock
        for action, timeout in (("bind", 120), ("kernel_probe", 150), ("kernel_discard", 120)):
            call = AsyncMock(return_value=[dict(rank=0), dict(rank=1)])
            with patch.object(rpc, "_all_workers", call):
                await rpc.engine_action("client", dict(action=action))
            call.assert_awaited_once_with("client", rpc.METHOD, dict(action=action), timeout)
        self.assertEqual(protocol.KERNEL_RPC_TIMEOUT_S, 180)
        self.assertGreater(protocol.KERNEL_RPC_TIMEOUT_S, protocol.KERNEL_UTILITY_TIMEOUT_S)


class FakeRay(old.FakeRay):
    def __init__(self, harness, fault=None):
        super().__init__(harness, "receiver_death_unknown" if fault == "kernel_death_unknown" else fault)
        harness.fault = fault


class LifecycleTests(old.LifecycleTests):
    """Whole actual r4 Runner with CPU model/FakeRay/FakeNIXL/JSON kernel fixture."""
    def setUp(self):
        for name, replacement in (("runner", runner), ("protocol", protocol),
                                  ("rpc", rpc), ("Harness", Harness), ("FakeRay", FakeRay)):
            guard = patch.object(old, name, replacement)
            guard.start()
            self.addCleanup(guard.stop)

    def test_kernel_failure_and_bad_reply_require_exact_receiver_death_before_source_shutdown(self):
        for fault in ("kernel_timeout", "kernel_bad_reply", "kernel_bad_case",
                      "kernel_nan_reply", "kernel_object_reply"):
            code, state, ray, harness = self.run_job(fault)
            self.assertEqual(code, 2, state.get("traceback"))
            self.assertTrue(state["kernel_may_be_active"])
            self.assertEqual(state["uncertain_receiver_reasons"], ["kernel_may_be_active"])
            self.assertTrue(state["uncertain_receiver_cleanup"]["confirmed"])
            self.assertTrue(state["cleanup_confirmed"])
            kill = next(i for i, e in enumerate(ray.events) if "kill_named:" in e and e.endswith("core-1"))
            self.assertLess(kill, ray.events.index("frontend_shutdown"))
            self.assertEqual(harness.calls.count("kernel_probe"), 1)
            self.assertNotIn("close", harness.calls)

    def test_kernel_unknown_receiver_death_keeps_source_no_explicit_teardown(self):
        # Force State API UNKNOWN only after the target PG removal.
        original_reconcile = protocol.reconcile_uncertain_receiver
        def reconcile(*a, **kw):
            return original_reconcile(*a, **kw,
                observe=lambda actor_id, *aa, **kk: dict(actor_id=actor_id, state="UNKNOWN_NOT_FOUND"))
        with patch.object(protocol, "reconcile_uncertain_receiver", side_effect=reconcile):
            code, state, ray, harness = self.run_job("kernel_timeout")
        self.assertEqual(code, 2)
        self.assertTrue(state["cleanup_unconfirmed"])
        self.assertFalse(state["uncertain_receiver_cleanup"]["confirmed"])
        self.assertNotIn("frontend_shutdown", ray.events)
        self.assertFalse(any("kill_named:" in e and e.endswith("core-0") for e in ray.events))
        self.assertFalse(harness.source.agent.deregistered)

    def test_kernel_SIGTERM_SIGINT_persist_reason_and_do_not_retry(self):
        for fault in ("kernel_signal_TERM", "kernel_signal_INT"):
            code, state, ray, harness = self.run_job(fault)
            self.assertEqual(code, 2)
            self.assertIn("SIG", state["stop_reason"])
            self.assertTrue(state["kernel_may_be_active"])
            self.assertTrue(state["cleanup_confirmed"])
            self.assertEqual(harness.calls.count("kernel_probe"), 1)
            self.assertNotIn("close", harness.calls)

    def test_runner_uses_finite_kernel_driver_deadline_and_periodic_waiter(self):
        actual_wait = runner.wait_rpc
        seen = []
        def wait(ray, ref, timeout, state, save, recorder):
            if state.get("candidate_action") == "kernel_probe" and timeout != 60:
                self.assertTrue(state["kernel_may_be_active"])
                self.assertEqual(timeout, 180)
                seen.append(timeout)
            return actual_wait(ray, ref, timeout, state, save, recorder)
        with patch.object(runner, "wait_rpc", side_effect=wait):
            code, state, _, harness = self.run_job()
        self.assertEqual(code, 0, state.get("traceback"))
        self.assertEqual(seen, [180])
        self.assertEqual(harness.world.events.count("READ"), 3)
        self.assertTrue(state["detached_kernel_verified"])
        self.assertTrue(state["detached_probe_discard_verified"])
        self.assertFalse(state["active_model_rebound"] or state["formal_ready"])


class DeadlineTests(unittest.TestCase):
    def test_real_waiter_monotonic_180s_persists_every_10s_without_resubmission(self):
        import qwen_ep2_baseline_runtime as runtime
        clock = NS(now=0.)
        samples, saved, waits = [], [], []
        state = dict(phase="detached_kernel", kernel_may_be_active=True)
        reference = object()  # Already dispatched exactly once by the caller.
        def wait(refs, timeout):
            self.assertEqual(refs, [reference])
            waits.append(timeout)
            clock.now += timeout
            return [], refs
        ray = NS(wait=wait, get=lambda *a, **k: self.fail("no result available"))
        recorder = NS(observe=lambda row, ray: samples.append(row), errors=[])
        with patch.object(runtime.diagnostics, "safe_snapshot", side_effect=lambda r, p, t: dict(elapsed=t)):
            with self.assertRaisesRegex(TimeoutError, "RPC_timeout_no_retry"):
                runtime.wait_rpc(ray, reference, protocol.KERNEL_RPC_TIMEOUT_S, state,
                    lambda: saved.append(copy.deepcopy(state)), recorder, clock=lambda: clock.now)
        self.assertEqual(clock.now, 180)
        self.assertEqual(waits, [10] * 18)
        self.assertEqual(len(saved), 18)
        self.assertTrue(all(s["kernel_may_be_active"] for s in saved))
        self.assertEqual([s["elapsed"] for s in samples], list(range(0, 180, 10)))


@unittest.skipIf(torch is None, "requires explicit CPU fake endpoints")
class WorkerTests(unittest.TestCase):
    setUp = old.LoadedSourceTests.setUp

    def workers(self):
        self.h.payload["output_dir"] = self.temp.name
        workers = []
        for rank in range(2):
            w = rpc.LoadedTensorWorkerExtension()
            w.vllm_config = NS(parallel_config=NS(data_parallel_rank=rank))
            w.spotserve_ep2_loaded_expert_layout = lambda p, rank=rank: dict(projection_digests=p["expected"][rank])
            workers.append(w)
        return workers

    def phase_call(self, workers, request):
        with patch.object(old.layout, "PERSONAL_RESULTS", Path(self.temp.name)), \
                patch.object(rpc, "LoadedTensorEndpoint", side_effect=lambda w, rank, epoch:
                    (self.h.source, self.h.target)[rank]):
            return [w.spotserve_EP2_model_owned_tensor_candidate_r4(request) for w in workers]

    def test_real_worker_phase_order_persistence_and_receipts_no_extra_READ(self):
        workers = self.workers()
        identities = [self.h.source.identity("epoch", 0), self.h.target.identity("epoch", 1)]
        with patch.object(rpc, "run_kernel", side_effect=fake_native_reply):
            state = {}
            protocol.execute(lambda req: self.phase_call(workers, req), self.h.payload,
                             identities, state, lambda: None, lambda _: None, lambda: None)
        files = list(Path(self.temp.name).glob("loaded-candidate-*-worker-*.json"))
        self.assertEqual(len(files), 16)
        row = json.loads((Path(self.temp.name) / "loaded-candidate-kernel_probe-worker-1.json").read_text())
        # Per-worker body retains truthful CPU evidence in this explicit fixture.
        self.assertFalse(row["detached_kernel_state"]["native_kernel_verified"])
        self.assertEqual(self.h.world.events.count("READ"), 3)

    def test_old_protocol_and_out_of_order_or_replayed_action_rejected(self):
        workers = self.workers()
        req = dict(revision=core.REVISION, protocol_revision=protocol.RPC_REVISION,
                   layout_payload=self.h.payload, action="bind", transaction="tx",
                   source=self.h.source.identity("epoch", 0), target=self.h.target.identity("epoch", 1))
        with self.assertRaisesRegex(ValueError, "bounded"):
            self.phase_call(workers, {**req, "protocol_revision": "r3"})
        self.phase_call(workers, req)
        for action in ("bind", "kernel_probe", "close", "discard"):
            with self.assertRaisesRegex(RuntimeError, "single_use|order_changed"):
                self.phase_call(workers, {**req, "action": action})
        self.assertFalse(self.h.world.agents)

    def test_failed_kernel_consumes_action_and_persists_uncertain_probe_no_retry(self):
        workers = self.workers()
        def failed(endpoint):
            def kernel_failure(**kw): raise RuntimeError("fake_kernel_failure")
            def sync_failure(): raise RuntimeError("fake_completion_unknown")
            return kernel._Probe(endpoint, kernel_failure, sync_failure, 32 * 1024**2).run()
        identities = [self.h.source.identity("epoch", 0), self.h.target.identity("epoch", 1)]
        last = {}
        def call(req):
            last.update(req)
            return self.phase_call(workers, req)
        with patch.object(rpc, "run_kernel", side_effect=failed):
            with self.assertRaises(RuntimeError):
                protocol.execute(call, self.h.payload, identities, {}, lambda: None, lambda _: None, lambda: None)
        row = json.loads((Path(self.temp.name) / "loaded-candidate-kernel_probe-worker-1.json").read_text())
        self.assertTrue(row["detached_kernel_state"]["kernel_may_be_active"])
        self.assertIn("fake_completion_unknown", row["error"])
        with self.assertRaisesRegex(RuntimeError, "order_changed"):
            self.phase_call(workers, last)
        self.assertFalse(self.h.source.agent.deregistered)
        with self.assertRaises(RuntimeError): kernel.discard_detached_buffers(self.h.target)

    def test_public_worker_kernel_rejects_CPU_and_insufficient_headroom(self):
        with self.assertRaisesRegex(RuntimeError, "no_CPU_fallback"):
            rpc.run_kernel(self.h.target)
        endpoint = NS(device=torch.device("cuda:0"))
        with patch.object(torch.cuda, "mem_get_info", return_value=(511 * 1024**2, 1024**3)), \
                patch.object(kernel, "probe_received_candidate", side_effect=AssertionError("no launch")):
            with self.assertRaisesRegex(RuntimeError, "headroom_before_launch"): rpc.run_kernel(endpoint)
        self.assertFalse(endpoint._spotserve_kernel_memory_gate["native_workspace_or_JIT_peak_guaranteed"])


class SourceAndPackageTests(unittest.TestCase):
    def test_standalone_packaging_without_site_PYTHONPATH_or_runtime_imports(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "standalone.tar.gz"
            environment = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL")}
            result = subprocess.run(["/usr/bin/python3", "-S",
                str(ROOT / "scripts/package_qwen_loaded_tensor_candidate_r4.py"), "--output", str(archive)],
                cwd=tmp, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["member_count"], 49)
            code = f'''import sys; sys.path.insert(0, {str(ROOT / 'scripts')!r})
import package_qwen_loaded_tensor_candidate_r4
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl','sllm'))
'''
            child = subprocess.run(["/usr/bin/python3", "-I", "-S", "-c", code],
                cwd=tmp, env=environment, capture_output=True, text=True, timeout=30)
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

    def test_Head_and_Probe_kernel_gate_failure_happens_before_model_access(self):
        saved = {}
        for worker in (False, True):
            with patch.object(import_gate, "inspect", return_value={}), \
                    patch.object(runner.sources, "inspect", return_value=layout_tests.source_report()), \
                    patch.object(sources, "inspect", return_value=dict(status="blocked_kernel_sources")), \
                    patch.object(runner, "write_json", side_effect=lambda path, report: saved.update(report)), \
                    patch.object(runner.BaselineProbe, "inspect", side_effect=AssertionError("must not access model")):
                with self.assertRaisesRegex(RuntimeError, "installed_kernel_source_gate"):
                    if worker:
                        object.__new__(runner.Probe).inspect("model", "signature", "epoch", 0, "/unused", "nonce")
                    else:
                        runner.source_check(saved.update)
        self.assertEqual(saved["kernel_source_report"]["status"], "blocked_kernel_sources")

    def test_actual_Runner_Head_source_failure_persists_before_metadata_Ray_or_PG(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runner, "PERSONAL_RESULTS", root), \
                    patch.object(runner, "verify_payload", return_value={}), \
                    patch.object(import_gate, "inspect", return_value={}), \
                    patch.object(runner.sources, "inspect", return_value=layout_tests.source_report()), \
                    patch.object(sources, "inspect", return_value=dict(status="blocked_kernel_sources")), \
                    patch.object(runner, "load_metadata", side_effect=AssertionError("no model access")), \
                    patch.dict(sys.modules, {"ray": None}), contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--metadata-report", "/unused", "--output-dir", str(root / "result"),
                                    "--expected-head-node-id", "approved"])
            self.assertEqual(code, 2)
            state = json.loads((root / "result/qwen-loaded-candidate-state.json").read_text())
            self.assertEqual(state["failure_phase"], "installed_Head_source_gate")
            self.assertEqual(state["head_loader_source_report"]["kernel_source_report"]["status"],
                             "blocked_kernel_sources")
            self.assertFalse(state["native_model_load_verified"] or state["kernel_may_be_active"])

    def test_existing_receiver_reconciliation_functions_kept_exactly(self):
        import qwen_loaded_tensor_protocol as old_protocol
        def functions(path):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(Path(path).read_bytes()).body
                    if isinstance(n, ast.FunctionDef)}
        before, after = functions(old_protocol.__file__), functions(protocol.__file__)
        for name in ("actor_observation", "require_live_workers", "reconcile_uncertain_receiver", "confirm_GPU_deaths"):
            self.assertEqual(before[name], after[name])

    def test_source_gate_persists_missing_kernel_evidence_before_model_or_Ray(self):
        saved = {}
        with patch.object(import_gate, "inspect", return_value={}), \
                patch.object(runner.sources, "inspect", return_value=layout_tests.source_report()), \
                patch.object(sources, "inspect", return_value=dict(status="blocked_kernel_sources")):
            with self.assertRaisesRegex(RuntimeError, "installed_kernel_source_gate"):
                runner.source_check(saved.update)
        self.assertEqual(saved["kernel_source_report"]["status"], "blocked_kernel_sources")

    def test_payload_all_hashes_Python311_no_site_dryrun_and_immutable_r3(self):
        frozen = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-startup-closure-20261129-r3.tar.gz"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                         "2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb")
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "r4.tar.gz"
            info = package(archive)
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), info["sha256"])
            with self.assertRaises(FileExistsError): package(archive)
            target = Path(tmp) / "payload"
            target.mkdir()
            with tarfile.open(archive) as tf:
                self.assertTrue(all(m.isfile() and ".." not in Path(m.name).parts
                                    and not Path(m.name).is_absolute() for m in tf.getmembers()))
                tf.extractall(target, filter="data")
            manifest = json.loads((target / "payload-manifest.json").read_text())
            self.assertEqual(info["member_count"], 49)
            self.assertEqual(len(manifest["sha256"]), 48)
            self.assertEqual(manifest["kernel_RPC_timeout_s"], 180)
            self.assertEqual(manifest["kernel_utility_timeout_s"], 150)
            self.assertFalse(manifest["candidate_model_binding"] or manifest["formal_ready"])
            self.assertEqual(manifest["maximum_GPU_demand"], 2)
            self.assertEqual(manifest["additional_GPU_Actors_for_transfer"], 0)
            for name, checksum in manifest["sha256"].items():
                raw = (target / name).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), checksum)
                if name.endswith(".py"): ast.parse(raw, filename=name, feature_version=(3, 11))
            contract = json.loads((target / import_gate.CONTRACT_FILE).read_text())
            for row in contract["modules"].values():
                self.assertEqual((target / row["path"]).read_bytes(), (ROOT / row["path"]).read_bytes())
            code = f'''import sys; sys.path.insert(0, {str(target)!r})
import run_qwen_loaded_tensor_candidate as runner
assert runner.verify_payload()
assert runner.protocol()['package_revision'] == {import_gate.PACKAGE_REVISION!r}
assert runner.main(['--dry-run', '--metadata-report', '/unused', '--output-dir', '/unused']) == 0
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
'''
            result = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_r4_package_isolated_real_Coordinator_constructor_gate_with_CPU_source_fixtures(self):
        from test_qwen_startup_closure_r3 import source_fixture
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package(root / "r4.tar.gz")
            target = root / "payload"
            target.mkdir()
            with tarfile.open(root / "r4.tar.gz") as tf: tf.extractall(target, filter="data")
            contract = json.loads((target / import_gate.CONTRACT_FILE).read_text())
            installed = root / "explicit-synthetic-CPU-import-sites"
            source_fixture(installed, contract)
            code = f'''import sys; sys.path.insert(0, {str(target)!r})
from pathlib import Path
import qwen_loaded_import_gate_r4 as gate
gate.package_root = lambda name: Path({str(installed)!r})
result = gate.inspect()
assert result['status'] == gate.SUCCESS
assert result['isolated_constructor']['fence_phase'] == 'open'
assert result['module_count'] == 21
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
'''
            result = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
