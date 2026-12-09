"""CPU-only control/payload/guard tests; not native GPU execution evidence."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import qwen_ep4_cold_control as control
import run_qwen_ep4_cold_control as driver
from fixed_history_logits import token_digest
from package_qwen_ep4_cold_control import package, helper_bytes, WORKSPACE
from run_qwen_fixed_history_logits import engine_arguments
from test_qwen_peer_submit import responses

SIGNATURE = "a" * 64


def measurement(size, delta=0):
    cases = dict(prompt=[0, 1], continuation16=[0, 1] + [2] * 16)
    return dict(cases=cases, measurements=[dict(case_id=case, repeat=repeat,
        ep_size=size, prefix_digest=token_digest(prefix), prefix_tokens=len(prefix),
        vocab_size=4, model_metadata_signature=SIGNATURE,
        history_kind="recomputed_token_prefix", logprobs_mode="raw_logits",
        chosen_token=2, logits=[delta, .5, 2., 1.], request_elapsed_s=.1,
        historical_KV_verified=False, formal_ready=False)
        for case, prefix in cases.items() for repeat in (0, 1)])


def reference():
    return dict(source=measurement(2), peer=measurement(4, .25))


class ControlTests(unittest.TestCase):
    def test_one_load_four_captures_no_peer_or_formal_claim(self):
        p = control.protocol()
        self.assertEqual((p["maximum_GPU_demand"], p["maximum_engine_loads"], p["captures"]), (4, 1, 4))
        self.assertEqual((p["source_EP2_loads_added"], p["NIXL_transfers_added"]), (0, 0))
        self.assertIsNone(p["worker_registration_max_wait_s"])
        self.assertEqual(p["pg_ready_timeout_s"], 600)
        self.assertFalse(p["automatic_retry"])
        self.assertFalse(p["formal_ready"])

    def test_peer_agrees_with_cold_without_claiming_root_cause(self):
        r = control.evaluate_control(reference(), measurement(4, .25), signature=SIGNATURE, vocab=4)
        self.assertEqual(r["classification"], "peer_matches_cold_EP4_and_EP2_EP4_difference_reproduced")
        self.assertTrue(r["peer_vs_cold_EP4_passed"])
        self.assertFalse(r["saved_EP2_vs_cold_EP4_passed"])
        self.assertFalse(r["root_cause_proven"])
        self.assertFalse(r["formal_ready"])
        self.assertEqual(len(r["comparisons"]), 10)

    def test_disagreement_not_mislabeled_as_NIXL_corruption(self):
        r = control.evaluate_control(reference(), measurement(4), signature=SIGNATURE, vocab=4)
        self.assertEqual(r["classification"], "cold_EP4_differs_from_saved_peer_EP4_unresolved")
        self.assertTrue(r["saved_EP2_vs_cold_EP4_passed"])
        self.assertFalse(r["peer_vs_cold_EP4_passed"])

    def test_cold_repeat_failure_is_unresolved(self):
        cold = measurement(4, .25)
        cold["measurements"][1]["logits"][0] = .5
        r = control.evaluate_control(reference(), cold, signature=SIGNATURE, vocab=4)
        self.assertEqual(r["classification"], "cold_EP4_repeat_failed_unresolved")

    def test_original_direction_and_tolerances_and_failure_count(self):
        a, b = measurement(4)["measurements"][0], measurement(4, .25)["measurements"][0]
        r = control.gated_compare(a, b, "test")
        self.assertEqual((r["rtol"], r["atol"]), (.02, .002))
        self.assertEqual(r["failed_logit_count"], 1)
        self.assertFalse(r["numeric_gate_passed"])

    def test_changed_prefix_or_missing_row_or_nonfinite_rejected(self):
        for kind in ("prefix", "missing", "nonfinite", "signature"):
            with self.subTest(kind=kind):
                cold = measurement(4)
                if kind == "prefix": cold["cases"]["prompt"] = [1, 0]
                if kind == "missing": cold["measurements"].pop()
                if kind == "nonfinite": cold["measurements"][0]["logits"][0] = float("nan")
                if kind == "signature": cold["measurements"][0]["model_metadata_signature"] = "b" * 64
                with self.assertRaises((RuntimeError, ValueError)):
                    control.evaluate_control(reference(), cold, signature=SIGNATURE, vocab=4)

    def test_load_saved_results_before_GPU_and_record_exact_hashes(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(control, "RESULTS", Path(folder)):
            directory = Path(folder) / control.REFERENCE_JOB
            (directory / "source").mkdir(parents=True)
            (directory / "target").mkdir()
            state = dict(package_revision=control.PEER_REVISION,
                failure_phase="peer_loaded_EP4_fixed_prefix_inference",
                native_model_owned_transfer_verified=True,
                cleanup_confirmed=True, cleanup_unconfirmed=False, cleanup_errors=[])
            (directory / "qwen-peer-experiment-state.json").write_text(json.dumps(state))
            for role, row in (("source", measurement(2)), ("target", measurement(4, .25))):
                (directory / role / "inference.json").write_text(json.dumps(row))
            before = {str(p): p.read_bytes() for p in directory.rglob("*.json")}
            r = control.load_reference(directory, signature=SIGNATURE, vocab=4)
            self.assertEqual(len(r["artifact_sha256"]), 3)
            self.assertEqual(before, {str(p): p.read_bytes() for p in directory.rglob("*.json")})
            state["cleanup_confirmed"] = False
            (directory / "qwen-peer-experiment-state.json").write_text(json.dumps(state))
            with self.assertRaisesRegex(RuntimeError, "cleanup_not_confirmed"):
                control.load_reference(directory, signature=SIGNATURE, vocab=4)

    def test_engine_config_is_same_r2_base_EP4_checkpoint_config(self):
        with tempfile.TemporaryDirectory() as folder:
            owner = object.__new__(driver.ColdFrontend)
            owner.output = Path(folder)
            owner.manifest_path = str(Path(folder) / "unused.json")
            ips = ["10.0.0." + str(i) for i in range(1, 5)]
            actual = driver.ColdFrontend.engine_args(owner, "/model", ips, 4)
            self.assertEqual(actual["worker_extension_cls"], driver.worker_rpc.EXTENSION)
            actual.pop("worker_extension_cls")
            actual.pop("additional_config")
            self.assertEqual(actual, engine_arguments("/model", ips, 4))
            self.assertNotIn("model_loader_extra_config", actual)
            self.assertEqual(actual["load_format"], "safetensors")
            with self.assertRaises(RuntimeError):
                driver.ColdFrontend.engine_args(owner, "/model", ips[:2], 4)

    def test_exact_four_native_deaths_are_required_even_if_registry_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            state = control.protocol()
            state.update(namespace="owned-test", internal_Dashboard="http://internal")
            runtime = driver.Runtime(NS(get=lambda *a, **k: None), NS(), {}, driver.Journal(folder, state))
            runtime.frontend = NS(shutdown=NS(remote=lambda: "shutdown-ref"))
            runtime.native_attempted = True
            runtime.recorder = NS(finish=lambda _: None)
            with patch.object(driver, "terminate_actors", return_value=dict(confirmed=True)), \
                 patch.object(driver, "cleanup_native", return_value=dict(confirmed=True)), \
                 patch.object(driver, "confirm_deaths", return_value=dict(confirmed=True)):
                runtime.cleanup()
            self.assertFalse(state["cleanup_confirmed"])
            self.assertTrue(state["cleanup_unconfirmed"])
            self.assertTrue(state["cleanup_errors"])

    def test_cleanup_success_requires_all_four_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            state = dict(control.protocol(), namespace="owned-test", internal_Dashboard="http://internal")
            runtime = driver.Runtime(NS(get=lambda *a, **k: None), NS(), {}, driver.Journal(folder, state))
            runtime.frontend = NS(shutdown=NS(remote=lambda: "shutdown-ref"))
            runtime.native_attempted = True
            runtime.identities = [dict(actor_id=str(i)) for i in range(4)]
            runtime.recorder = NS(finish=lambda _: None)
            with patch.object(driver, "terminate_actors", return_value=dict(confirmed=True)), \
                 patch.object(driver, "cleanup_native", return_value=dict(confirmed=True)), \
                 patch.object(driver, "confirm_deaths", return_value=dict(confirmed=True)):
                runtime.cleanup()
            self.assertTrue(state["cleanup_confirmed"])


class WaitTests(unittest.TestCase):
    def run_wait(self, *, registered_at, ready_at, cap=None, head_alive=True):
        clock = NS(now=0.)
        def now(): return clock.now
        def advance(delay): clock.now += delay
        def wait(refs, timeout):
            if clock.now >= ready_at:
                return refs, []
            advance(timeout)
            return [], refs
        ray = NS(is_initialized=lambda: True, wait=wait, get=lambda *a, **k: None)
        pg, state = NS(ready=lambda: "single-ready-ref"), dict(ray_head_node_id="head")
        mapping = {i: "node-" + str(i) for i in range(4)}
        def snapshot(*args):
            return dict(nodes=[dict(node_id="head", alive=head_alive)], time=clock.now)
        def workers(sample):
            return {str(i): {} for i in range(4 if sample["time"] >= registered_at else 3)}
        with patch.object(driver.diagnostics, "safe_snapshot", side_effect=snapshot), \
             patch.object(driver.diagnostics, "qualified_gpu_workers", side_effect=workers), \
             patch.object(driver.diagnostics, "verified_ready_bundles", return_value=mapping) as verify:
            result = driver.wait_four(ray, pg, state, lambda: None, NS(observe=lambda *a: None),
                cap=cap, clock=now, pause=advance)
            self.assertEqual(verify.call_args.args[1], 4)
        return result, state, clock.now

    def test_default_registration_can_exceed_1200_seconds(self):
        result, state, elapsed = self.run_wait(registered_at=1300, ready_at=1300)
        self.assertEqual(len(result), 4)
        self.assertGreaterEqual(elapsed, 1300)
        self.assertEqual(state["pg_ready_wait_elapsed_s"], 0)

    def test_three_workers_never_start_PG_deadline_early(self):
        with self.assertRaisesRegex(TimeoutError, "worker_registration_wait_limit"):
            self.run_wait(registered_at=100, ready_at=100, cap=15)

    def test_PG_deadline_is_600_after_four_register_not_optional_worker_cap(self):
        with self.assertRaisesRegex(TimeoutError, "placement_group_ready_timeout"):
            self.run_wait(registered_at=0, ready_at=1000, cap=5)

    def test_head_loss_stops_without_reconnect(self):
        with self.assertRaisesRegex(RuntimeError, "session_lost_no_reconnect"):
            self.run_wait(registered_at=0, ready_at=0, head_alive=False)


class PackageAndSubmitTests(unittest.TestCase):
    def client(self):
        client = ModuleType("cold_submit_cpu_test")
        exec(compile(helper_bytes(), "cold_submit_cpu_test", "exec"), client.__dict__)
        return client

    def args(self, folder):
        return NS(archive=Path(folder) / "archive.tar.gz", archive_sha256="a" * 64,
            ray_cli=Path("/fake/ray"), session_gpus=4, worker_registration_max_wait_s=None)

    def test_default_is_local_only_no_get(self):
        client = self.client()
        with contextlib.redirect_stdout(io.StringIO()), \
             patch.object(client, "validate_local", return_value=({}, {})), \
             patch.object(client, "submit_once", side_effect=AssertionError("no submit")):
            self.assertEqual(client.main(["--archive", "test", "--archive-sha256", "a" * 64]), 0)

    def test_exclusive_guard_before_HTTP_and_only_one_correct_entrypoint(self):
        client = self.client()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args, sequence, paths = self.args(folder), responses(), []
            root = Path(folder) / "guard"
            def get(path):
                self.assertTrue((root / args.archive_sha256 / "submission.json").is_file())
                paths.append(path)
                return next(sequence)
            with patch.object(client, "validate_local", return_value=({}, {})), \
                 patch.object(client.subprocess, "run", return_value=NS(returncode=0)) as run:
                self.assertEqual(client.submit_once(args, {}, get=get, state_root=root), 0)
                run.assert_called_once()
                argv = run.call_args.args[0]
                self.assertIn("run_qwen_ep4_cold_control.py", argv)
                self.assertNotIn("run_qwen_ep2_ep4_peer_experiment.py", argv)
                record = json.loads((root / args.archive_sha256 / "submission.json").read_text())
                self.assertEqual(record["experiment_maximum_GPU_demand"], 4)
                self.assertTrue(record["job_id"].startswith("qwen-EP4-cold-control-r1-"))
                with self.assertRaisesRegex(RuntimeError, "guard_exists"):
                    client.submit_once(args, {}, get=lambda _: self.fail("repeat HTTP"), state_root=root)
            self.assertEqual(len(paths), 5)

    def test_session_change_and_HTTP_failure_stop_without_CLI_or_retry(self):
        for mode in ("changed", "conflict", "HTTP"):
            client = self.client()
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                args = self.args(folder)
                sequence = responses(changed=mode == "changed", conflict=mode == "conflict")
                calls = []
                def get(path):
                    calls.append(path)
                    if mode == "HTTP": raise ConnectionError("CPU-only HTTP failure")
                    return next(sequence)
                root = Path(folder) / "guard"
                with patch.object(client, "validate_local", return_value=({}, {})), \
                     patch.object(client.subprocess, "run", side_effect=AssertionError("no submit")):
                    with self.assertRaises((RuntimeError, ConnectionError)):
                        client.submit_once(args, {}, get=get, state_root=root)
                self.assertTrue((root / args.archive_sha256 / "submission.json").is_file())
                if mode == "HTTP": self.assertEqual(calls, ["/api/version"])

    def test_archive_preserves_every_r2_member_and_validates_four_GPU_policy(self):
        client = self.client()
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            archive, helper = Path(folder) / "control.tar.gz", Path(folder) / "submit.py"
            built = package(archive, helper)
            with tarfile.open(WORKSPACE / "qwen-full-peer-ep2-ep4-inference-20261202-r2.tar.gz") as old, \
                 tarfile.open(archive) as new:
                for m in old.getmembers():
                    self.assertEqual(old.extractfile(m).read(), new.extractfile(m.name).read())
            self.assertEqual(hashlib.sha256(helper.read_bytes()).hexdigest(), built["submission_helper_sha256"])
            ca = Path(folder) / "dummy-ca"
            ca.write_text("not used for HTTP")
            headers = {"Authorization": "Bearer CPU_ONLY_NEVER_SENT", "X-CSCC-GPUs": "4",
                "X-CSCC-Gang": "true", "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": client.IMAGE}
            env = dict(RAY_ADDRESS=client.API, RAY_JOB_HEADERS=json.dumps(headers),
                       REQUESTS_CA_BUNDLE=str(ca), SSL_CERT_FILE=str(ca))
            with patch.object(client.ssl, "create_default_context"), \
                 patch.object(client.subprocess, "run", return_value=NS(returncode=0, stdout="ray, version 2.58.0")), \
                 patch.object(client, "make_get", side_effect=AssertionError("no HTTP")):
                files, returned = client.validate_local(archive, built["archive_sha256"], "/fake/ray", env, 4)
                self.assertEqual(returned["X-CSCC-GPUs"], "4")
                self.assertIn("run_qwen_ep4_cold_control.py", files)
                for quota in (2, 6, 8):
                    with self.assertRaisesRegex(RuntimeError, "four_GPU"):
                        client.validate_local(archive, built["archive_sha256"], "/fake/ray", env, quota)

    def test_extracted_payload_dry_run_and_integrity_without_runtime_imports(self):
        with tempfile.TemporaryDirectory() as folder:
            archive, helper = Path(folder) / "control.tar.gz", Path(folder) / "submit.py"
            package(archive, helper)
            extracted = Path(folder) / "payload"
            extracted.mkdir()
            with tarfile.open(archive) as tf:
                for m in tf.getmembers():
                    p = extracted / m.name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(tf.extractfile(m).read())
            script = (
                "import sys; import qwen_ep4_cold_control as c; c.payload(); "
                "import run_qwen_ep4_cold_control as d; assert d.main(['--dry-run']) == 0; "
                "assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))"
            )
            p = subprocess.run([sys.executable, "-S", "-B", "-c", script], cwd=extracted,
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout)["maximum_engine_loads"], 1)


if __name__ == "__main__":
    unittest.main()
