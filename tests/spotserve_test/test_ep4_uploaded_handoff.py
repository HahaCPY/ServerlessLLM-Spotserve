"""CPU-only safety gates for the uploaded WSL handoff."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "uploaded_ep4", REPO / "deploy/cscc-ray/run_uploaded_ep4_short.py"
)
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="ep4-handoff-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo, self.bundle = self.root / "repo", self.root / "bundle"
        self.runner = self.repo / "deploy/cscc-ray/run_ep4_startup_probe.py"
        self.runner.parent.mkdir(parents=True)
        self.runner.write_text("class EngineProbe:\n    pass\n")
        for name in handoff.FILES:
            path = self.bundle / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("handoff test contents\n")

    def test_unpatched_runner_requires_check_and_no_mutation(self):
        before = self.runner.read_bytes()
        with patch.object(handoff.subprocess, "run") as run:
            runner, needed = handoff.installation_plan(self.repo, self.bundle)
        self.assertTrue(needed)
        self.assertEqual(runner, self.runner)
        self.assertIn("--check", run.call_args.args[0])
        self.assertEqual(self.runner.read_bytes(), before)
        self.assertFalse((self.repo / handoff.FILES[0]).exists())

    def test_identical_installed_files_are_allowed(self):
        self.runner.write_text("class EngineProbe:\n    def short_inference(self): pass\n")
        for name in handoff.FILES:
            target = self.repo / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((self.bundle / name).read_bytes())
        with patch.object(handoff.subprocess, "run", side_effect=AssertionError("no patch needed")):
            _, needed = handoff.installation_plan(self.repo, self.bundle)
        self.assertFalse(needed)

    def test_different_user_file_is_not_overwritten(self):
        target = self.repo / handoff.FILES[0]
        target.parent.mkdir(parents=True)
        target.write_text("user changes\n")
        with self.assertRaisesRegex(ValueError, "refusing overwrite"):
            handoff.installation_plan(self.repo, self.bundle)
        self.assertEqual(target.read_text(), "user changes\n")

    def test_missing_handoff_file_is_rejected(self):
        (self.bundle / handoff.FILES[0]).unlink()
        with self.assertRaisesRegex(ValueError, "handoff file missing"):
            handoff.installation_plan(self.repo, self.bundle)

    def test_symlink_runner_is_rejected(self):
        original = self.runner.with_name("original.py")
        self.runner.rename(original)
        self.runner.symlink_to(original)
        with self.assertRaisesRegex(ValueError, "symlink"):
            handoff.installation_plan(self.repo, self.bundle)


if __name__ == "__main__":
    unittest.main()
