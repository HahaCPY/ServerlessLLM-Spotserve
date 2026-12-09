"""CPU fake-HTTP/CLI only; never contact CSCC or create a real Session/Job."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import submit_qwen_peer_experiment as client
from package_qwen_peer_experiment import package


def reply(rows):
    return dict(result=True, data=dict(result=dict(total=len(rows), result=rows)))


def responses(*, conflict=False, changed=False):
    sequence = [dict(session_name="session-approved", ray_version="2.58.0"),
        [dict(status="RUNNING")] if conflict else [],
        reply([dict(node_id="head", is_head_node=True, state="ALIVE", resources_total=dict(CPU=8))]),
        reply([]), dict(session_name="session-other" if changed else "session-approved", ray_version="2.58.0")]
    return iter(sequence)


class SubmitTests(unittest.TestCase):
    def args(self, folder):
        return NS(archive=Path(folder) / "archive.tar.gz", archive_sha256="a" * 64,
            ray_cli=Path("/fake/ray"), session_gpus=6, worker_registration_max_wait_s=None)

    def test_no_HTTP_or_submission_without_explicit_flag(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), \
                patch.object(client, "validate_local", return_value=({}, {})), \
                patch.object(client, "submit_once", side_effect=AssertionError("must not submit")):
            code = client.main(["--archive", str(Path(folder) / "archive.tar.gz"), "--archive-sha256", "a" * 64])
            self.assertEqual(code, 0)

    def test_exclusive_guard_precedes_first_HTTP_and_one_CLI_invocation(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args = self.args(folder)
            sequence, paths = responses(), []
            root = Path(folder) / "guard-root"
            def get(path):
                self.assertTrue((root / args.archive_sha256 / "submission.json").is_file())
                paths.append(path)
                return next(sequence)
            with patch.object(client, "validate_local", return_value=({}, {})), \
                    patch.object(client.subprocess, "run", return_value=NS(returncode=0)) as command:
                self.assertEqual(client.submit_once(args, {}, get=get, state_root=root), 0)
                command.assert_called_once()
                argv = command.call_args.args[0]
                self.assertIn("run_qwen_ep2_ep4_peer_experiment.py", argv)
                self.assertNotIn("--worker-registration-timeout-s", argv)
                self.assertEqual(argv[argv.index("--expected-head-node-id") + 1], "head")
                record = json.loads((root / args.archive_sha256 / "submission.json").read_text())
                self.assertEqual(record["status"], "CLI_acknowledged_submission")
                with self.assertRaisesRegex(RuntimeError, "guard_exists"):
                    client.submit_once(args, {}, get=lambda _: self.fail("no repeat HTTP"), state_root=root)
            self.assertEqual(len(paths), 5)

    def test_preflight_conflicts_or_session_change_never_submit(self):
        for mode in ("conflict", "changed"):
            with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
                args = self.args(folder)
                sequence = responses(conflict=mode == "conflict", changed=mode == "changed")
                with patch.object(client, "validate_local", return_value=({}, {})), \
                        patch.object(client.subprocess, "run", side_effect=AssertionError("no CLI submit")):
                    with self.assertRaises(RuntimeError):
                        client.submit_once(args, {}, get=lambda _: next(sequence), state_root=Path(folder) / "guard")
                row = json.loads((Path(folder) / "guard" / args.archive_sha256 / "submission.json").read_text())
                self.assertFalse(row["CLI_submit_started"])

    def test_HTTP_failure_does_not_retry_and_retains_guard(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args, calls = self.args(folder), []
            def fail(path):
                calls.append(path)
                raise ConnectionError("CPU test HTTP failure")
            with patch.object(client, "validate_local", return_value=({}, {})), \
                    patch.object(client.subprocess, "run", side_effect=AssertionError("no CLI")):
                with self.assertRaises(ConnectionError):
                    client.submit_once(args, {}, get=fail, state_root=Path(folder) / "guard")
            self.assertEqual(calls, ["/api/version"])
            self.assertTrue((Path(folder) / "guard" / args.archive_sha256).is_dir())

    def test_ambiguous_CLI_failure_is_recorded_never_resubmitted(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            args, sequence = self.args(folder), responses()
            with patch.object(client, "validate_local", return_value=({}, {})), \
                    patch.object(client.subprocess, "run", return_value=NS(returncode=2)) as command:
                self.assertEqual(client.submit_once(args, {}, get=lambda _: next(sequence), state_root=Path(folder) / "guard"), 2)
                command.assert_called_once()
            row = json.loads((Path(folder) / "guard" / args.archive_sha256 / "submission.json").read_text())
            self.assertEqual(row["status"], "submission_outcome_needs_review")
            self.assertTrue(row["CLI_submit_started"])

    def test_real_package_validation_with_fake_CA_and_CLI_no_HTTP(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            archive = Path(folder) / "payload.tar.gz"
            built = package(archive)
            ca = Path(folder) / "test.pem"
            ca.write_text("CPU-only CA placeholder never sent")
            headers = {"Authorization": "Bearer CPU_TEST_NEVER_TRANSMITTED", "X-CSCC-GPUs": "6",
                "X-CSCC-Gang": "true", "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": client.IMAGE}
            env = dict(RAY_ADDRESS=client.API, RAY_JOB_HEADERS=json.dumps(headers), REQUESTS_CA_BUNDLE=str(ca), SSL_CERT_FILE=str(ca))
            with patch.object(client.ssl, "create_default_context"), \
                    patch.object(client.subprocess, "run", return_value=NS(returncode=0, stdout="ray, version 2.58.0")), \
                    patch.object(client, "make_get", side_effect=AssertionError("no HTTP")):
                files, returned = client.validate_local(archive, built["sha256"], "/fake/ray", env, 6)
                self.assertIn("sllm/vllm_qwen_peer_loader.py", files)
                self.assertEqual(returned["X-CSCC-GPUs"], "6")
                headers["X-CSCC-GPUs"] = "2"
                env["RAY_JOB_HEADERS"] = json.dumps(headers)
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    client.validate_local(archive, built["sha256"], "/fake/ray", env, 6)


if __name__ == "__main__":
    unittest.main()
