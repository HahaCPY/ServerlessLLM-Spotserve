"""CPU-only gate safety, worker ordering, evidence and protocol regressions."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "deploy/cscc-ray"))
from sllm.backends import ep4_load_gate as gate
import run_uploaded_ep4_load_gate as installer


class Trace:
    def __init__(self):
        self.events = []

    @contextlib.contextmanager
    def step(self, name, **details):
        self.events.append(("begin", name, details))
        yield
        self.events.append(("end", name, details))

    def emit(self, event, step, **details):
        self.events.append((event, step, details))


class GateTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ep4-load-gate-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.namespace = "ep4-probe-gate-test"

    def run_rank(self, rank, delay=0):
        time.sleep(delay)
        return gate.wait_after_load(self.root, self.namespace, rank, 4, 2, Trace(), poll_s=0.005)

    def test_fast_rank_cannot_release_without_all_four_markers(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            fast = [pool.submit(self.run_rank, rank) for rank in (1, 2, 3)]
            deadline = time.monotonic() + 1
            while len(list((self.root / "load-gate").glob("*.ready.json"))) < 3:
                if time.monotonic() > deadline:
                    self.fail("fast rank readiness not recorded")
                time.sleep(0.005)
            self.assertTrue(all(not future.done() for future in fast))
            slow = pool.submit(self.run_rank, 0, 0.03)
            rows = [future.result(timeout=3) for future in fast + [slow]]
        self.assertTrue(all(row["status"] == "passed" for row in rows))
        report = gate.collect_reports(self.root, self.namespace)
        self.assertTrue(report["all_released"])
        self.assertEqual(report["ready_ranks"], [0, 1, 2, 3])
        self.assertEqual(report["evidence_errors"], [])
        self.assertTrue(gate.require_release(self.root, self.namespace)["all_released"])

    def test_missing_rank_times_out_and_records_no_false_release(self):
        with self.assertRaisesRegex(TimeoutError, "missing_ranks"):
            gate.wait_after_load(self.root, self.namespace, 1, 4, 0.02, Trace(), poll_s=0.002)
        report = gate.collect_reports(self.root, self.namespace)
        self.assertFalse(report["all_released"])
        self.assertEqual(report["missing_ranks"], [0, 2, 3])
        self.assertEqual(report["ranks"][0]["status"], "blocked")

    def test_duplicate_marker_is_rejected_without_retry_or_overwrite(self):
        directory = self.root / "load-gate"
        directory.mkdir()
        path = directory / "rank-0.ready.json"
        path.write_text("existing evidence")
        with self.assertRaisesRegex(ValueError, "no_retry"):
            gate.wait_after_load(self.root, self.namespace, 0, 4, 1, Trace())
        self.assertEqual(path.read_text(), "existing evidence")

    def test_foreign_marker_is_not_used_for_release(self):
        directory = self.root / "load-gate"
        directory.mkdir()
        gate.write(directory / "rank-0.ready.json", {
            "namespace": "someone-else", "rank": 0, "size": 4, "weights_loaded": True,
        })
        with self.assertRaisesRegex(ValueError, "foreign"):
            gate.wait_after_load(self.root, self.namespace, 1, 4, 1, Trace())

    def test_invalid_protocol_is_rejected_before_writing(self):
        for timeout, rank, size in ((0, 0, 4), (-1, 0, 4), (float("nan"), 0, 4),
                                    (float("inf"), 0, 4), (1, 4, 4), (1, 0, 3)):
            with self.subTest(timeout=timeout, rank=rank, size=size), self.assertRaises(ValueError):
                gate.wait_after_load(self.root, self.namespace, rank, size, timeout, Trace())
        self.assertFalse((self.root / "load-gate").exists())

    def test_missing_and_invalid_reports_do_not_claim_success(self):
        self.assertFalse(gate.collect_reports(self.root, self.namespace)["all_released"])
        with self.assertRaisesRegex(RuntimeError, "not_verified"):
            gate.require_release(self.root, self.namespace)
        directory = self.root / "load-gate"
        directory.mkdir()
        (directory / "rank-0.result.json").write_text("not json")
        report = gate.collect_reports(self.root, self.namespace)
        self.assertFalse(report["all_released"])
        self.assertTrue(report["evidence_errors"])


class WorkerTests(unittest.TestCase):
    def test_gate_is_opt_in_after_successful_load_and_not_after_load_failure(self):
        events = []
        gpu = ModuleType("vllm.v1.worker.gpu_worker")
        class Worker:
            def __init__(self):
                self.parallel_config = SimpleNamespace(data_parallel_rank=0, data_parallel_size=4)
            def load_model(self, fail=False):
                events.append("original_load")
                if fail:
                    raise RuntimeError("original_load_failed")
                return "original-result"
        gpu.Worker = Worker
        modules = {name: ModuleType(name) for name in ("vllm", "vllm.v1", "vllm.v1.worker")}
        modules["vllm.v1.worker.gpu_worker"] = gpu
        with tempfile.TemporaryDirectory(prefix="ep4-gate-worker-") as output, \
                patch.dict(sys.modules, modules), patch.dict(os.environ, {
                    "SLLM_EP4_PROBE_DIR": output, "SLLM_EP4_PROBE_STACK_INTERVAL_S": "0",
                    "SLLM_EP4_PROBE_NAMESPACE": "ep4-probe-unit", gate.ENV_KEY: "0",
                }), contextlib.redirect_stdout(io.StringIO()):
            spec = importlib.util.spec_from_file_location("gate_worker_test", REPO / "sllm/backends/vllm_startup_probe.py")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            worker = module.InstrumentedWorker()
            self.addCleanup(worker._startup_trace.close)
            with patch.object(gate, "wait_after_load") as wait:
                self.assertEqual(worker.load_model(), "original-result")
                wait.assert_not_called()
            events.clear()
            with patch.dict(os.environ, {gate.ENV_KEY: "1500"}), \
                    patch.object(gate, "wait_after_load", side_effect=lambda *a, **k: events.append("gate")) as wait:
                self.assertEqual(worker.load_model(), "original-result")
                self.assertEqual(events, ["original_load", "gate"])
                self.assertEqual(wait.call_args.args[2:5], (0, 4, 1500.0))
                rows = [json.loads(line) for line in worker._startup_trace.events_path.read_text().splitlines()]
                self.assertEqual(rows[-1]["step"], "worker.load_model")
                self.assertEqual(rows[-1]["event"], "end")
                wait.reset_mock()
                with self.assertRaisesRegex(RuntimeError, "original_load_failed"):
                    worker.load_model(fail=True)
                wait.assert_not_called()
            worker._startup_trace.close()


class EvidenceTests(unittest.TestCase):
    def test_control_must_be_the_cleanly_completed_ungated_startup_failure(self):
        with tempfile.TemporaryDirectory(prefix="ep4-gate-control-") as directory:
            root = Path(directory)
            original = {"model": "example"}
            state = {"status": "blocked", "phase": "engine_startup", "requests_sent": 0,
                     "cleanup_errors": [], "completed_at": "test", "gpu_bundles": 4,
                     "error": "ncclUniqueId wait timeout after 600000ms",
                     "source_backend_config": original}
            (root / "probe-state.json").write_text(json.dumps(state))
            self.assertEqual(installer.validate_control(root, original), state)
            for update in ({"status": "running"}, {"requests_sent": 1},
                           {"source_backend_config": {}}, {"cleanup_errors": ["bad"]},
                           {"error": "different failure"}):
                with self.subTest(update=update), self.assertRaises(ValueError):
                    (root / "probe-state.json").write_text(json.dumps({**state, **update}))
                    installer.validate_control(root, original)

    def test_installer_checks_all_new_files_before_patch(self):
        with tempfile.TemporaryDirectory(prefix="ep4-gate-install-") as directory:
            root = Path(directory)
            repo, bundle = root / "repo", root / "bundle"
            for name in installer.PATCHED_FILES:
                target = repo / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("existing")
            for name in installer.NEW_FILES:
                target = bundle / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("new")
            with patch.object(installer.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
                self.assertTrue(installer.installation_plan(repo, bundle))
                run.assert_called_once()
            target = repo / installer.NEW_FILES[0]
            target.write_text("user changes")
            with patch.object(installer.subprocess, "run", side_effect=AssertionError("must not patch")), \
                    self.assertRaisesRegex(ValueError, "conflicting"):
                installer.installation_plan(repo, bundle)
            self.assertEqual(target.read_text(), "user changes")

    def test_installer_recognizes_applied_patch_but_does_not_force_conflicts(self):
        with tempfile.TemporaryDirectory(prefix="ep4-gate-applied-") as directory:
            repo, bundle = Path(directory) / "repo", Path(directory) / "bundle"
            for root, names in ((repo, installer.PATCHED_FILES), (bundle, installer.NEW_FILES)):
                for name in names:
                    target = root / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("test")
            with patch.object(installer.subprocess, "run", side_effect=[
                SimpleNamespace(returncode=1), SimpleNamespace(returncode=0),
            ]):
                self.assertFalse(installer.installation_plan(repo, bundle))
            with patch.object(installer.subprocess, "run", return_value=SimpleNamespace(returncode=1)), \
                    self.assertRaisesRegex(ValueError, "do not force"):
                installer.installation_plan(repo, bundle)

    def test_dry_run_records_gate_and_preserves_original_deadline_and_model(self):
        with tempfile.TemporaryDirectory(prefix="ep4-gate-dry-") as directory:
            root = Path(directory)
            source = root / "source"
            profiles = source / "generated/profiles"
            profiles.mkdir(parents=True)
            config = {"tensor_parallel_size": 1, "pipeline_parallel_size": 1,
                      "data_parallel_size": 4, "data_parallel_size_local": 1,
                      "enable_expert_parallel": True, "enforce_eager": True,
                      "enable_prefix_caching": False, "all2all_backend": "allgather_reducescatter",
                      "torch_dtype": "bfloat16", "data_parallel_backend": "ray"}
            deploy = profiles / "deploy.json"
            deploy.write_text(json.dumps({"backend_config": config}))
            (profiles / "tp1-pp1-dp4-ep4-r1-matrix.json").write_text(json.dumps({"runs": [{
                "name": "profile-tp1-pp1-dp4-ep4-r1-short-r1", "deploy_config": str(deploy),
                "ready_timeout_s": 1800,
            }]}))
            before = deploy.read_bytes()
            command = [sys.executable, str(REPO / "deploy/cscc-ray/run_ep4_startup_probe.py"),
                       "--source-output-dir", str(source), "--short-inference", "--dry-run"]
            output = root / "planned"
            result = subprocess.run(command + ["--output-dir", str(output),
                                    "--load-gate-timeout-s", "1500"], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = json.loads((output / "probe-state.json").read_text())
            self.assertEqual(state["startup_timeout_s"], 1800)
            self.assertEqual(state["diagnostic_intervention"]["timeout_s"], 1500)
            self.assertEqual(state["source_backend_config"], config)
            self.assertEqual(before, deploy.read_bytes())
            for value in ("-1", "1800", "nan", "inf"):
                result = subprocess.run(command + ["--output-dir", str(root / ("bad-" + value)),
                                        "--load-gate-timeout-s", value], capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)


if __name__ == "__main__":
    unittest.main()
