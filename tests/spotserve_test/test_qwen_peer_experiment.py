"""CPU-only controller/packaging tests, never actual Ray/GPU evidence."""

import asyncio
import contextlib
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import qwen_peer_experiment as controller
import qwen_peer_experiment_worker as worker
import run_qwen_ep2_ep4_peer_experiment as driver
import sllm.vllm_qwen_peer_loader as loader
from fixed_history_logits import token_digest
from package_qwen_peer_experiment import package

SIGNATURE = "a" * 64


def measurement(size, *, cases=None):
    cases = cases or dict(prompt=[0, 1], continuation16=[0, 1] + [2] * 16)
    rows = []
    for name, prefix in cases.items():
        for repeat in (0, 1):
            rows.append(dict(case_id=name, repeat=repeat, ep_size=size,
                prefix_digest=token_digest(prefix), prefix_tokens=len(prefix), vocab_size=4,
                model_metadata_signature=SIGNATURE, history_kind="recomputed_token_prefix",
                logprobs_mode="raw_logits", chosen_token=2, logits=[0., .5, 2., 1.],
                request_elapsed_s=.1,
                historical_KV_verified=False, formal_ready=False))
    return dict(cases=cases, measurements=rows)


class FakeRuntime:
    def __init__(self, failure=None):
        self.calls, self.failure = [], failure

    def action(self, name, result=None):
        self.calls.append(name)
        if name == self.failure:
            raise RuntimeError("injected_CPU_test_failure:" + name)
        return result

    def prepare(self): return self.action("prepare")
    def start_source(self): return self.action("start_source")
    def source_measure(self): return self.action("source_measure", measurement(2))
    def publish(self): return self.action("publish")
    def start_target(self): return self.action("start_target")
    def receipts(self): return self.action("receipts", dict(weight_coverage_verified=True, logical_peer_bytes=128))
    def target_measure(self, cases): return self.action("target_measure", measurement(4, cases=cases))
    def audit(self): return self.action("audit", [dict(source_contents_and_allocations_preserved=True,
                                                      source_pins_held=True)] * 2)


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now
    def advance(self, delay): self.now += delay


class ControllerTests(unittest.TestCase):
    def test_full_order_and_persistent_metrics_without_formal_claims(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            journal = controller.Journal(folder, controller.protocol())
            runtime = FakeRuntime()
            controller.execute(runtime, journal, signature=SIGNATURE, vocab=4)
            self.assertEqual(runtime.calls, ["prepare", "start_source", "source_measure", "publish",
                "start_target", "receipts", "target_measure", "audit"])
            state = json.loads((Path(folder) / "qwen-peer-experiment-state.json").read_text())
            self.assertEqual(state["status"], controller.PASS)
            self.assertFalse(state["formal_ready"])
            self.assertFalse(state["active_model_rebound"])
            self.assertFalse(state["cleanup_confirmed"])
            self.assertIn("target_EP4_native_peer_model_load", (Path(folder) / "stages.csv").read_text())
            self.assertTrue((Path(folder) / "inference-comparisons.json").is_file())
            self.assertEqual(len((Path(folder) / "requests.csv").read_text().splitlines()), 9)

    def test_every_failure_stops_without_retry_or_later_stage(self):
        ordered = ["prepare", "start_source", "source_measure", "publish", "start_target", "receipts", "target_measure", "audit"]
        for failure in ordered:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                journal = controller.Journal(folder, controller.protocol())
                runtime = FakeRuntime(failure)
                with self.assertRaisesRegex(RuntimeError, "injected_CPU_test_failure"):
                    controller.execute(runtime, journal, signature=SIGNATURE, vocab=4)
                self.assertEqual(runtime.calls, ordered[:ordered.index(failure) + 1])
                self.assertFalse(journal.state["formal_ready"])
                self.assertIn("failed_or_interrupted", (Path(folder) / "stages.csv").read_text())

    def test_incomplete_receipts_prevent_target_inference(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            runtime = FakeRuntime()
            runtime.receipts = lambda: dict(weight_coverage_verified=False)
            with self.assertRaisesRegex(RuntimeError, "full_model_weight_receipts"):
                controller.execute(runtime, controller.Journal(folder, controller.protocol()), signature=SIGNATURE, vocab=4)
            self.assertNotIn("target_measure", runtime.calls)

    def test_source_preservation_required_after_inference(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            runtime = FakeRuntime()
            runtime.audit = lambda: [dict(source_pins_held=False)] * 2
            state = controller.protocol()
            with self.assertRaisesRegex(RuntimeError, "both_source_weights"):
                controller.execute(runtime, controller.Journal(folder, state), signature=SIGNATURE, vocab=4)
            self.assertNotEqual(state["status"], controller.PASS)

    def test_sigterm_sigint_style_interrupts_persist_failed_stage(self):
        for name in ("SIGTERM", "SIGINT"):
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                journal = controller.Journal(folder, controller.protocol())
                def interrupt(): raise KeyboardInterrupt(name)
                with self.assertRaises(KeyboardInterrupt): journal.run("target_start", interrupt)
                self.assertIn("failed_or_interrupted", (Path(folder) / "stages.csv").read_text())

    def test_same_prefix_numerics_required(self):
        for change in ("prefix", "nan", "missing", "duplicate", "token", "delta", "scope"):
            with self.subTest(change=change):
                target = measurement(4)
                if change == "prefix": target["cases"]["prompt"] = [1, 0]
                if change == "nan": target["measurements"][0]["logits"][0] = float("nan")
                if change == "missing": target["measurements"].pop()
                if change == "duplicate": target["measurements"][1] = copy.deepcopy(target["measurements"][0])
                if change == "token":
                    target["measurements"][0].update(chosen_token=3, logits=[0., .5, 1., 2.])
                if change == "delta": target["measurements"][0]["logits"][0] = .1
                if change == "scope": target["measurements"][0]["formal_ready"] = True
                try:
                    result = controller.evaluate(measurement(2), target, signature=SIGNATURE, vocab=4)
                except (RuntimeError, ValueError):
                    continue
                self.assertFalse(result["passed"])

    def test_numeric_policy_not_post_run_tunable(self):
        report = controller.evaluate(measurement(2), measurement(4), signature=SIGNATURE, vocab=4)
        self.assertTrue(report["passed"])
        self.assertEqual(len(report["comparisons"]), 6)
        self.assertEqual((controller.RTOL, controller.ATOL), (.02, .002))

    def test_optional_worker_cap_does_not_reintroduce_1200_default(self):
        controller.validate_waits(None, 600)
        for cap, pg in ((1200, 601), (-1, 600), (float("inf"), 600)):
            with self.assertRaises(ValueError): controller.validate_waits(cap, pg)


class WaitTests(unittest.TestCase):
    def wait(self, *, count, pg_ready, cap=None, missing=None):
        clock = Clock()
        state = dict(ray_head_node_id="head")
        def snapshot(ray, pg, elapsed):
            return dict(nodes=[dict(node_id="head", alive=True)], t=clock(),
                        timestamp_utc="CPU_fixture_only", elapsed_s=elapsed,
                        count=None if missing else count(clock()))
        def qualified(sample):
            return None if sample["count"] is None else {"w" + str(n): {} for n in range(sample["count"])}
        def ready_bundles(sample, size):
            return {n: "w" + str(n) for n in range(size)} if sample["count"] == 6 and pg_ready(clock()) else None
        class Ray:
            @staticmethod
            def is_initialized(): return True
            @staticmethod
            def get(ref, timeout): return None
            @staticmethod
            def wait(refs, timeout):
                clock.advance(timeout)
                return (refs, []) if pg_ready(clock()) else ([], refs)
        def strict_event(kind, sample):
            # Match the REAL Recorder.event contract, not an unconstrained Mock.
            self.assertIn("timestamp_utc", sample)
            self.assertIn("elapsed_s", sample)
        recorder = NS(observe=lambda *a: None, event=strict_event)
        with patch.object(driver.diagnostics, "safe_snapshot", snapshot), \
                patch.object(driver.diagnostics, "qualified_gpu_workers", qualified), \
                patch.object(driver.diagnostics, "verified_ready_bundles", ready_bundles):
            result = driver.wait_six(Ray, NS(ready=lambda: "pg-ready"), state, lambda: None,
                                    recorder, cap=cap, clock=clock, pause=clock.advance)
        return result, state, clock

    def test_workers_after_1200_seconds_still_proceed(self):
        result, state, clock = self.wait(count=lambda t: 5 if t < 1300 else 6, pg_ready=lambda t: t >= 1310)
        self.assertEqual(len(result), 6)
        self.assertGreaterEqual(state["worker_registration_elapsed_s"], 1300)

    def test_PG_early_ready_waits_for_valid_worker_mapping(self):
        result, state, clock = self.wait(count=lambda t: 5 if t < 20 else 6, pg_ready=lambda t: True)
        self.assertEqual(clock(), 20)
        self.assertEqual(len(result), 6)

    def test_worker_loss_does_not_reset_PG_deadline(self):
        with self.assertRaisesRegex(TimeoutError, "placement_group_ready_timeout"):
            self.wait(count=lambda t: 6 if t < 10 else 5, pg_ready=lambda t: False)

    def test_PG_pending_timeout(self):
        with self.assertRaisesRegex(TimeoutError, "placement_group_ready_timeout"):
            self.wait(count=lambda t: 6, pg_ready=lambda t: False)

    def test_explicit_worker_cap(self):
        with self.assertRaisesRegex(TimeoutError, "worker_registration_wait_limit_reached"):
            self.wait(count=lambda t: 5, pg_ready=lambda t: False, cap=1500)

    def test_session_node_api_loss_stops(self):
        with self.assertRaisesRegex(RuntimeError, "session_lost"):
            self.wait(count=lambda t: 0, pg_ready=lambda t: False, missing=True)


class NativeBoundaryTests(unittest.TestCase):
    def test_only_source_generates_history_and_all_eight_requests_are_timed(self):
        from types import ModuleType
        vllm = ModuleType("vllm")
        vllm.SamplingParams = lambda **kwargs: kwargs
        calls = []
        class Engine:
            async def generate(self, prompt, params, request_id, **kwargs):
                calls.append(request_id)
                yield NS(finished=True, outputs=[NS(token_ids=[2] * 16)],
                         prompt_token_ids=prompt["prompt_token_ids"])
        async def capture(engine, prefix, *, case_id, repeat, model_metadata_signature):
            calls.append((case_id, repeat))
            return dict(case_id=case_id, repeat=repeat, logits=[0, 1], chosen_token=1)
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, vllm=vllm), \
                patch("fixed_history_logits.capture_next_token", capture):
            source, target = driver.Frontend.__new__(driver.Frontend), driver.Frontend.__new__(driver.Frontend)
            source.output, target.output = Path(folder) / "source", Path(folder) / "target"
            source.output.mkdir()
            target.output.mkdir()
            source.engine, target.engine = Engine(), Engine()
            baseline = asyncio.run(source.measured([0, 1], SIGNATURE))
            result = asyncio.run(target.measured([0, 1], SIGNATURE, baseline["cases"]))
            self.assertEqual(len(calls), 9)  # One history generation + eight captures.
            self.assertEqual(calls.count("peer-reference-history-16"), 1)
            self.assertTrue(all(r["request_elapsed_s"] > 0 for r in baseline["measurements"] + result["measurements"]))
            self.assertIsNone(result["history_generation_elapsed_s"])
            self.assertEqual(len(list(Path(folder).glob("*/prompt-r*.json"))), 4)

    def test_target_receipt_is_rechecked_against_actual_model_after_warmup(self):
        report = dict(model_fingerprint=SIGNATURE, receipts=[dict(target=dict(shard=dict(name="weight")),
                      target_allocation="allocation", digest="content")])
        rows = [dict(shard=dict(name="weight"), allocation="allocation", digest="content")]
        owner = NS(owner_id="owner", inventory=lambda *a, **k: dict(shards=rows, shard_count=len(rows)))
        model = NS(_spotserve_qwen_peer_owner=owner, _spotserve_qwen_peer_bindings=["actual-binding"])
        endpoint = NS(model_runner=NS(model=model), vllm_config=NS(),
                      qwen_ep4_peer_weight_receipt=lambda: copy.deepcopy(report))
        with patch.object(loader, "_plain_qwen"), patch.object(loader, "model_binding_metadata", return_value=["actual-binding"]):
            result = worker.PeerExperimentWorker.qwen_peer_experiment_receipts(endpoint)
            self.assertTrue(result["live_runtime_weight_audit_verified"])
            rows[0]["digest"] = "corrupted"
            with self.assertRaisesRegex(RuntimeError, "live_runtime_weights_changed"):
                worker.PeerExperimentWorker.qwen_peer_experiment_receipts(endpoint)

    def test_all_worker_routes_named_no_callable(self):
        class Client:
            core_engines = [b"a", b"b", b"c", b"d"]
            engine_ranks_managed = [0, 1, 2, 3]
            async def _call_utility_async(self, action, method, timeout, args, kwargs, engine):
                self_test.assertEqual(action, "collective_rpc")
                self_test.assertIsInstance(method, str)
                return [dict(rank=self.core_engines.index(engine))]
        self_test = self
        rows = asyncio.run(worker.all_workers(Client(), 4, "qwen_ep4_peer_weight_receipt"))
        self.assertEqual([r["rank"] for r in rows], [0, 1, 2, 3])

    def test_partial_native_route_coverage_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "distinct_native_engine_routes"):
            asyncio.run(worker.all_workers(NS(core_engines=[b"a"] * 4,
                engine_ranks_managed=list(range(4))), 4, "no_op"))

    def test_exact_GPU_deaths_not_absence_or_other_node(self):
        rows = [dict(actor_id="actor", ray_node_id="node")]
        for observation, expected in (({}, False), (dict(actor_id="actor", node_id="other", state="DEAD"), False),
                                      (dict(actor_id="actor", node_id="node", state="DEAD"), True)):
            clock = Clock()
            result = driver.confirm_deaths(rows, "http://head:8265", observe=lambda _: observation,
                                           clock=clock, pause=clock.advance)
            self.assertEqual(result["confirmed"], expected)

    def test_state_API_failure_leaves_cleanup_unconfirmed(self):
        def unavailable(_): raise ConnectionError("CPU-test disconnected")
        result = driver.confirm_deaths([dict(actor_id="a", ray_node_id="n")], "http://head:8265", observe=unavailable)
        self.assertFalse(result["confirmed"])

    def test_pre_READ_owner_journal_without_GPU_and_no_native_success_claim(self):
        with tempfile.TemporaryDirectory() as folder:
            config = NS(additional_config=dict(spotserve_qwen_peer_evidence_dir=folder),
                load_config=NS(model_loader_extra_config=dict(manifest_path=str(Path(folder) / "manifest.json"), transaction_id="txn")),
                parallel_config=NS(data_parallel_rank=0))
            ray = NS(is_initialized=lambda: True, get_runtime_context=lambda: NS(
                get_actor_id=lambda: "actor", get_node_id=lambda: "node"))
            with patch.object(loader, "EVIDENCE_RESULTS_ROOT", Path(folder)), patch.dict(sys.modules, ray=ray):
                loader.record_load_owner(config, NS(), NS(device_identity="GPU"), stage="before_READ")
            row = json.loads((Path(folder) / "target-load-owner-0.json").read_text())
            self.assertEqual(row["actor_id"], "actor")
            self.assertFalse(row["source_release_authorized"])
            self.assertFalse(row["formal_ready"])
            self.assertTrue(row["READ_may_be_active"])
            self.assertFalse(row["READ_completion_confirmed"])

    def test_receiver_uncertainty_prevents_explicit_source_shutdown(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = driver.RayExperiment.__new__(driver.RayExperiment)
            runtime.output, runtime.transaction = Path(folder), "txn"
            runtime.state = dict(internal_Dashboard="http://head:8265")
            runtime.journal = NS(save=lambda: None)
            runtime.ray = NS(get=lambda *a, **k: None)
            runtime.attempted = {"source", "target"}
            source = NS(shutdown=NS(remote=lambda: self.fail("Source must remain held")))
            target = NS(shutdown=NS(remote=lambda: None))
            runtime.frontends = dict(source=source, target=target)
            runtime.identities = {}
            runtime.probes, runtime.keepers, runtime.pg = [], [], None
            runtime.recorder = NS(finish=lambda *a: None)
            with patch.object(driver, "terminate_actors", return_value=dict(confirmed=True)), \
                    patch.object(driver, "cleanup_native", return_value=dict(confirmed=True)), \
                    patch.object(driver, "confirm_deaths", return_value=dict(confirmed=False)):
                runtime.cleanup()
            self.assertTrue(runtime.state["cleanup_unconfirmed"])
            self.assertIn("target_death_unconfirmed_no_explicit_source_teardown", runtime.state["cleanup_errors"])

    def test_successful_cleanup_requires_six_GPU_deaths_target_before_source(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = driver.RayExperiment.__new__(driver.RayExperiment)
            runtime.output, runtime.transaction = Path(folder), "txn"
            runtime.state = dict(internal_Dashboard="http://head:8265")
            runtime.journal = NS(save=lambda: None)
            runtime.ray = NS(get=lambda *a, **k: None)
            runtime.attempted = {"source", "target"}
            events = []
            runtime.frontends = {role: NS(shutdown=NS(remote=lambda role=role: events.append(role + "_shutdown")))
                                 for role in ("source", "target")}
            runtime.identities = dict(source=[dict(actor_id="s" + str(i), ray_node_id="n" + str(i)) for i in range(2)])
            runtime.workers = [dict(ray_node_id="n" + str(i), gpu_uuid="g" + str(i)) for i in range(6)]
            for rank in range(4):
                (Path(folder) / f"target-load-owner-{rank}.json").write_text(json.dumps(dict(
                    rank=rank, actor_id="t" + str(rank), transaction_id="txn", **runtime.workers[rank + 2])))
            runtime.probes, runtime.keepers, runtime.pg = [], [], None
            runtime.recorder = NS(finish=lambda *a: None)
            def deaths(rows, dashboard):
                events.append("deaths_" + str(len(rows)))
                return dict(confirmed=True, actor_death_observed=len(rows))
            with patch.object(driver, "terminate_actors", return_value=dict(confirmed=True)), \
                    patch.object(driver, "cleanup_native", return_value=dict(confirmed=True)), \
                    patch.object(driver, "confirm_deaths", deaths):
                runtime.cleanup()
            self.assertEqual(events, ["target_shutdown", "deaths_4", "source_shutdown", "deaths_2"])
            self.assertTrue(runtime.state["cleanup_confirmed"])
            self.assertFalse(runtime.state["cleanup_unconfirmed"])


class PackageTests(unittest.TestCase):
    def test_extracted_payload_dry_run_without_repo_runtime_or_HTTP(self):
        with tempfile.TemporaryDirectory() as folder:
            archive, extract = Path(folder) / "peer.tar.gz", Path(folder) / "payload"
            result = package(archive)
            extract.mkdir()
            with tarfile.open(archive) as tar:
                tar.extractall(extract, filter="data")
            manifest = json.loads((extract / "payload-manifest.json").read_text())
            self.assertEqual(manifest["maximum_GPU_demand"], 6)
            self.assertFalse(result["job_submitted"])
            process = subprocess.run([sys.executable, str(extract / manifest["entrypoint"]), "--dry-run"],
                                     cwd=extract, capture_output=True, text=True, timeout=20)
            self.assertEqual(process.returncode, 0, process.stderr)
            dry = json.loads(process.stdout)
            self.assertFalse(dry["formal_ready"])
            self.assertIsNone(dry["worker_registration_max_wait_s"])
            checked = subprocess.run([sys.executable, "-c",
                "import qwen_peer_experiment_gate as g; g.payload(); print('PAYLOAD_OK')"],
                cwd=extract, capture_output=True, text=True, timeout=20)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertIn("PAYLOAD_OK", checked.stdout)
            self.assertNotIn("torch", process.stderr)


if __name__ == "__main__":
    unittest.main()
