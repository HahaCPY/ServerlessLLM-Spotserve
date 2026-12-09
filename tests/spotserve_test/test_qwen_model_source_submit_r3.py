"""Model-source r3 preparation/single-submit tests: all HTTP/CLI actions are explicit fakes."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import submit_qwen_model_source_candidate_r3 as client
from package_qwen_loaded_tensor_candidate_r3 import package


def envelope(rows):
    return dict(result=True, data=dict(result=dict(total=len(rows), result=rows)))


class PreparationSubmitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "layout.tar.gz"
        # CPU fixture archive and fake CLI only; never executed as a GPU Job.
        with patch("package_qwen_loaded_tensor_candidate_r3.REVISION", client.REVISION):
            self.sha = package(self.archive)["sha256"]
        self.ray = self.root / "ray"
        self.ray.touch()
        self.ca = self.root / "ca.pem"
        self.ca.touch()  # SSL context itself is explicitly mocked below.
        self.env = dict(RAY_ADDRESS=client.API, REQUESTS_CA_BUNDLE=str(self.ca),
            SSL_CERT_FILE=str(self.ca), RAY_JOB_HEADERS=json.dumps({
                "Authorization": "Bearer fake-CPU-test-only",
                "X-CSCC-GPUs": "2", "X-CSCC-Gang": "true",
                "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": client.IMAGE}))
        self.nodes = [dict(node_id="fresh-head", state="ALIVE", is_head_node=True,
                          resources_total={})] + [dict(node_id=f"worker{i}", state="ALIVE",
            is_head_node=False, resources_total={"CPU": 6, "GPU": 1}) for i in range(2)]

    def run_submit(self, fault=None):
        http, cli = [], []
        def get(path):
            # The exclusive durable record must exist BEFORE the very first HTTP.
            self.assertEqual(len(self.records()), 1)
            self.assertFalse(self.records()[0]["cli_submit_started"])
            http.append(path)
            if fault == "connection_loss":
                raise TimeoutError("fake HTTP timeout; must not retry")
            if path == "/api/version":
                return dict(session_name=("changed" if fault == "identity" and http.count(path) == 2
                                          else "fresh-session"), ray_version="2.58.0")
            if path == "/api/jobs/":
                return [dict(status="RUNNING")] if fault == "job" else []
            if path.startswith("/api/v0/nodes"):
                return envelope(self.nodes if fault != "worker_delayed" else self.nodes[:1])
            if path.startswith("/api/v0/placement_groups"):
                if fault == "partial":
                    row = envelope([])
                    row["data"]["result"]["total"] = 1
                    return row
                return envelope([dict(state="CREATED")] if fault == "pg" else [])
            raise AssertionError(path)
        def run(command, **kwargs):
            cli.append(command)
            if command[-1] == "--version":
                return subprocess.CompletedProcess(command, 0, stdout="ray, version 2.58.0\n")
            if fault == "ambiguous":
                raise ConnectionError("fake CLI connection interrupted")
            return subprocess.CompletedProcess(command, 2 if fault == "submit_fail" else 0)
        with patch.object(client, "EXPECTED_SHA", self.sha), \
                patch.object(client.ssl, "create_default_context"), \
                patch.object(client, "make_get", side_effect=AssertionError("no actual HTTP")), \
                patch.object(client.subprocess, "run", side_effect=run), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                result = client.submit_once(self.archive, self.ray, self.env,
                    self.root / "guards", get=get)
            except Exception as exc:
                result = exc
        return result, http, cli

    def records(self):
        return [json.loads(p.read_text()) for p in (self.root / "guards").glob("*/submission.json")]

    def test_fresh_identity_is_discovered_and_used_once_without_manual_old_pin(self):
        result, http, cli = self.run_submit()
        self.assertEqual(result, 0)
        self.assertEqual(http.count("/api/version"), 2)
        submissions = [c for c in cli if "submit" in c]
        self.assertEqual(len(submissions), 1)
        cmd = submissions[0]
        self.assertEqual(cmd[cmd.index("--expected-head-node-id") + 1], "fresh-head")
        self.assertEqual(cmd[cmd.index("--address") + 1], client.API)
        self.assertEqual(cmd[cmd.index("--gpu-wait-timeout-s") + 1], "600")
        self.assertIn("run_qwen_loaded_tensor_candidate.py", cmd)
        self.assertNotIn("run_qwen_ep2_layout_probe.py", cmd)
        self.assertTrue(cmd[cmd.index("--submission-id") + 1].startswith("qwen-model-source-r3-"))
        workdir = Path(cmd[cmd.index("--working-dir") + 1])
        self.assertTrue((workdir / "sllm/spot/model_context.py").is_file())
        self.assertTrue((workdir / "qwen_loaded_tensor_rpc.py").is_file())
        self.assertNotIn("--worker-registration-timeout-s", cmd)
        self.assertEqual(self.records()[0]["session"], "fresh-session")
        self.assertEqual(self.records()[0]["status"], "CLI_acknowledged_submission")
        self.assertNotIn("fake-CPU-test-only", json.dumps(self.records()))

    def test_duplicate_guard_stops_before_any_HTTP_or_CLI(self):
        self.run_submit()
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(http, [])
        self.assertEqual(cli, [])
        self.assertEqual(len(self.records()), 1)

    def test_session_change_conflicts_or_incomplete_state_never_submit(self):
        # Each fault is an independent approved attempt in an isolated fixture.
        # A failed preparation intentionally consumes its own durable guard.
        for fault in ("identity", "job", "pg", "partial"):
            with self.subTest(fault=fault):
                self.setUp()
                result, _, cli = self.run_submit(fault)
                self.assertIsInstance(result, RuntimeError)
                self.assertFalse(any("submit" in c for c in cli))
                self.assertEqual(self.records()[0]["status"], "preflight_failed_no_CLI_submit_attempt")
                self.assertFalse(self.records()[0]["cli_submit_started"])
                _, http, cli = self.run_submit()
                self.assertEqual((http, cli), ([], []))

    def test_delayed_workers_are_left_to_existing_runner_no_extra_demand(self):
        result, _, cli = self.run_submit("worker_delayed")
        self.assertEqual(result, 0)
        self.assertEqual(sum("submit" in c for c in cli), 1)

    def test_HTTP_connection_loss_consumes_preparation_guard_and_never_retries_or_submits(self):
        result, http, cli = self.run_submit("connection_loss")
        self.assertIsInstance(result, TimeoutError)
        self.assertEqual(http, ["/api/version"])
        self.assertFalse(any("submit" in c for c in cli))
        self.assertEqual(self.records()[0]["status"], "preflight_failed_no_CLI_submit_attempt")
        _, retry_http, retry_cli = self.run_submit()
        self.assertEqual((retry_http, retry_cli), ([], []))

    def test_nonzero_CLI_result_keeps_guard_and_blocks_retry_before_HTTP(self):
        result, _, cli = self.run_submit("submit_fail")
        self.assertEqual(result, 2)
        self.assertEqual(sum("submit" in c for c in cli), 1)
        self.assertEqual(self.records()[0]["status"], "submission_outcome_needs_review")
        _, http, cli = self.run_submit()
        self.assertEqual((http, cli), ([], []))

    def test_ambiguous_submission_keeps_identity_and_guard_no_retry(self):
        result, _, cli = self.run_submit("ambiguous")
        self.assertIsInstance(result, ConnectionError)
        self.assertEqual(sum("submit" in c for c in cli), 1)
        self.assertEqual(self.records()[0]["status"], "submission_outcome_unknown")
        _, http, cli = self.run_submit()
        self.assertEqual((http, cli), ([], []))

    def test_bad_GPU_headers_or_archive_never_reaches_HTTP_or_submit(self):
        headers = json.loads(self.env["RAY_JOB_HEADERS"])
        headers["X-CSCC-GPUs"] = "8"
        self.env["RAY_JOB_HEADERS"] = json.dumps(headers)
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(http, [])
        self.assertFalse(any("submit" in c for c in cli))
        headers["X-CSCC-GPUs"] = "2"
        self.env["RAY_JOB_HEADERS"] = json.dumps(headers)
        self.archive.write_bytes(b"corrupted")
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(http, [])
        self.assertFalse(any("submit" in c for c in cli))

    def test_default_main_is_local_only_and_does_not_create_guard(self):
        with patch.object(client, "EXPECTED_SHA", self.sha), \
                patch.object(client.ssl, "create_default_context"), \
                patch.object(client, "make_get", side_effect=AssertionError("no HTTP")), \
                patch.object(client.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="ray, version 2.58.0\n")), \
                patch.object(client.Path, "home", return_value=self.root), \
                patch.object(client, "validate_local") as check, \
                patch.object(client.os, "umask"), \
                patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(client.main(["--archive", str(self.archive)]), 0)
            check.assert_called_once()
        self.assertFalse(self.records())

    def test_explicit_creation_flag_dispatches_exactly_one_guarded_workflow(self):
        with patch.object(client.Path, "home", return_value=self.root), \
                patch.dict(os.environ, self.env, clear=True), \
                patch.object(client.os, "umask"), \
                patch.object(client, "make_get", side_effect=AssertionError("no actual HTTP")), \
                patch.object(client, "submit_once", return_value=0) as submit:
            self.assertEqual(client.main(["--archive", str(self.archive),
                "--create-or-connect-and-submit"]), 0)
        submit.assert_called_once_with(self.archive,
            self.root / ".venvs/cscc-ray-client/bin/ray", self.env,
            self.root / ".local/state/cscc-qwen-model-source-candidate")

    def test_actual_frozen_release_SHA_nested_payload_and_revision_validate_locally(self):
        archive = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-startup-closure-20261129-r3.tar.gz"
        with patch.object(client.ssl, "create_default_context"), \
                patch.object(client.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="ray, version 2.58.0\n")), \
                patch.object(client, "make_get", side_effect=AssertionError("no HTTP")), \
                contextlib.redirect_stdout(io.StringIO()):
            files, headers = client.validate_local(archive, self.ray, self.env)
        self.assertEqual(len(files), 47)
        self.assertIn("sllm/spot/resident_peer_plan.py", files)
        manifest = json.loads(files["payload-manifest.json"])
        self.assertEqual(manifest["entrypoint"], "run_qwen_loaded_tensor_candidate.py")
        self.assertFalse(manifest["candidate_model_binding"])
        self.assertFalse(self.records())

    def test_old_r3_archive_is_rejected_without_HTTP_or_CLI_submission(self):
        self.archive = ROOT.parents[1] / "qwen-real-ep2-layout-probe-20261128-r3.tar.gz"
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual(http, [])
        self.assertFalse(any("submit" in c for c in cli))
        self.assertFalse(self.records())

    def test_missing_CA_path_stops_before_HTTP_and_does_not_consume_guard(self):
        self.env["REQUESTS_CA_BUNDLE"] = str(self.root / "missing.pem")
        self.env["SSL_CERT_FILE"] = self.env["REQUESTS_CA_BUNDLE"]
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertEqual((http, cli), ([], []))
        self.assertFalse(self.records())

    def test_old_r1_archive_is_rejected_without_HTTP_or_submission(self):
        self.archive = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-20261129-r1.tar.gz"
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertFalse(http or any("submit" in c for c in cli))
        self.assertFalse(self.records())

    def test_old_r1_and_separate_session_prepare_records_are_preserved(self):
        root = self.root / "guards"
        for name in ("model-source-r1-50dc99c17db20533", "model-source-r3-0d60261c74fa6c73"):
            directory = root / name
            directory.mkdir(parents=True)
            (directory / "session-prepare-attempt.json").write_text('{"preserve": true}')
        result, _, cli = self.run_submit()
        self.assertEqual(result, 0)
        self.assertEqual(sum("submit" in c for c in cli), 1)
        for path in root.glob("*/session-prepare-attempt.json"):
            self.assertEqual(json.loads(path.read_text()), {"preserve": True})
        self.assertTrue(next(root.glob("*/submission.json")).parent.name.startswith(
                        "model-source-r3-integrated-"))

    def test_frozen_runtime_dependency_and_package_revision_verified(self):
        with patch.object(client.ssl, "create_default_context"), \
                patch.object(client.subprocess, "run", return_value=subprocess.CompletedProcess(
                    [], 0, stdout="ray, version 2.58.0\n")), \
                contextlib.redirect_stdout(io.StringIO()):
            archive = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-startup-closure-20261129-r3.tar.gz"
            files, _ = client.validate_local(archive, self.ray, self.env)
        manifest = json.loads(files["payload-manifest.json"])
        self.assertEqual(manifest["package_revision"], client.PACKAGE_REVISION)
        self.assertEqual(manifest["sha256"][client.DEPENDENCY], client.DEPENDENCY_SHA)
        self.assertEqual(set(manifest["runtime_dependency"]["required_APIs"]), client.REQUIRED_APIS)

    def test_trace_auth_value_reflected_by_HTTP_error_is_redacted(self):
        import urllib.error
        error = urllib.error.HTTPError(client.API, 401, "unauthorized", {},
            io.BytesIO(b'Bearer fake-CPU-test-only / fake-CPU-test-only'))
        output = io.StringIO()
        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(client.Path, "home", return_value=self.root), \
                patch.object(client, "validate_local", side_effect=error), \
                patch.object(client.os, "umask"), \
                contextlib.redirect_stdout(output):
            self.assertEqual(client.main(["--archive", str(self.archive)]), 1)
        self.assertNotIn("fake-CPU-test-only", output.getvalue())
        self.assertIn("[REDACTED]", output.getvalue())

    def test_r2_release_and_wrong_contract_are_rejected_before_HTTP(self):
        old = self.archive
        self.archive = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-importfix-20261129-r2.tar.gz"
        result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertFalse(http or any("submit" in c for c in cli))
        self.assertFalse(self.records())
        self.archive = old
        with patch.object(client, "CONTRACT_SHA", "wrong-reviewed-contract"):
            result, http, cli = self.run_submit()
        self.assertIsInstance(result, RuntimeError)
        self.assertFalse(http or any("submit" in c for c in cli))
        self.assertFalse(self.records())

    def test_standalone_tool_is_identical_and_syntax_targets_Python311(self):
        import ast
        frozen = ROOT.parents[1] / "submit-qwen-model-source-r3-integrated.py"
        self.assertEqual(frozen.read_bytes(), Path(client.__file__).read_bytes())
        ast.parse(frozen.read_bytes(), feature_version=(3, 11))


    def test_no_GPU_driver_or_runtime_imported_by_client_module(self):
        import ast
        tree = ast.parse(Path(client.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse({n.name.split('.')[0] for n in node.names}
                                 & {"ray", "torch", "vllm", "nixl"})
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or '').split('.')[0],
                                 {"ray", "torch", "vllm", "nixl"})

    def test_explicit_workspace_cli_and_state_root_support_non_WSL_submission(self):
        ray_cli = self.root / "workspace-venv/bin/ray"
        state_root = self.root / "private-state"
        with patch.dict(os.environ, self.env, clear=True), \
                patch.object(client.Path, "home", return_value=self.root), \
                patch.object(client.os, "umask"), \
                patch.object(client, "submit_once", return_value=0) as submit:
            code = client.main(["--archive", str(self.archive),
                "--ray-cli", str(ray_cli), "--state-root", str(state_root),
                "--create-or-connect-and-submit"])
        self.assertEqual(code, 0)
        submit.assert_called_once_with(self.archive, ray_cli, self.env, state_root)


if __name__ == "__main__":
    unittest.main()

