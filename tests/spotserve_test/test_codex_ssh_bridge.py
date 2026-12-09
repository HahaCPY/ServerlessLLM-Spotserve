"""Offline checks for SSH transport and reviewer-thread reuse; no model calls."""

import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "deploy/cscc-ray/coordination/codex_ssh_bridge.py"
SPEC = importlib.util.spec_from_file_location("codex_ssh_bridge_test", MODULE_PATH)
bridge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bridge)


class BridgeTests(unittest.TestCase):
    def request(self, root, action="ping", **overrides):
        request = {
            "action": action, "request_id": "request-1", "remote_repo": str(root),
            "channel": "f1-f2", "message": "", "allow_code_changes": False,
            "agent_timeout_s": 30,
        }
        request.update(overrides)
        return request

    def test_round_trip_bootstrap_and_untrusted_text_are_data(self):
        with tempfile.TemporaryDirectory() as directory:
            request = self.request(
                directory,
                message="中文\n'\"; $(touch SHOULD_NOT_EXIST); `false`\n",
            )
            command = shlex.split(bridge.REMOTE_BOOTSTRAP)
            command[0] = sys.executable
            result = subprocess.run(
                command, input=bridge.make_payload(request), capture_output=True,
                text=True, timeout=10, cwd=directory,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            response = json.loads(result.stdout)
            self.assertEqual(response["status"], "ack")
            self.assertEqual(response["request_id"], "request-1")
            self.assertFalse((Path(directory) / "SHOULD_NOT_EXIST").exists())
            self.assertFalse((Path(directory) / "results").exists())

    def test_missing_codex_blocks_without_starting_a_reviewer(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(bridge.shutil, "which", return_value=None):
                response = bridge.remote_handle(self.request(directory, "review"))
            self.assertEqual(response["status"], "blocked")
            self.assertFalse((Path(directory) / "results").exists())

    def test_reviewer_creates_then_resumes_one_thread_and_preserves_replies(self):
        calls = []

        def fake_codex(command, **kwargs):
            calls.append(command)
            self.assertEqual(command[command.index("--sandbox") + 1], "read-only")
            reply = Path(command[command.index("--output-last-message") + 1])
            reply.write_text("ACK: evidence reviewed", encoding="utf-8")
            return SimpleNamespace(
                returncode=0, stderr="",
                stdout=json.dumps({"type": "thread.started", "thread_id": "reviewer-1"}) + "\n",
            )

        with tempfile.TemporaryDirectory() as directory:
            with patch.object(bridge.shutil, "which", return_value="/fake/codex"), \
                 patch.object(bridge.subprocess, "run", side_effect=fake_codex):
                first = bridge.remote_handle(self.request(directory, "review"))
                second = bridge.remote_handle(self.request(
                    directory, "review", request_id="request-2", message="new evidence",
                ))
            self.assertEqual(first["status"], "completed")
            self.assertEqual(second["thread_id"], first["thread_id"])
            self.assertNotIn("resume", calls[0])
            self.assertIn("resume", calls[1])
            self.assertIn("reviewer-1", calls[1])
            root = Path(directory) / "results/codex-coordination/f1-f2"
            self.assertTrue((root / "request-1/response.json").is_file())
            self.assertTrue((root / "request-2/response.json").is_file())

    def test_invalid_channel_cannot_escape_the_results_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(bridge.shutil, "which", return_value="/fake/codex"):
                with self.assertRaises(ValueError):
                    bridge.remote_handle(self.request(directory, "review", channel="../escape"))
            self.assertFalse((Path(directory) / "results").exists())


if __name__ == "__main__":
    unittest.main()
