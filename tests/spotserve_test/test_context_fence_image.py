"""Thin-image source compatibility tests, not installed-wheel/GPU validation."""

import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/context_fence_image.py"
spec = importlib.util.spec_from_file_location("context_fence_image_test_driver", SCRIPT)
image = importlib.util.module_from_spec(spec)
spec.loader.exec_module(image)


class ImageGuardTests(unittest.TestCase):
    def test_describe_has_no_runtime_import_or_gpu_claim(self):
        process = subprocess.run([sys.executable, str(SCRIPT), "--describe", "--source-root", str(ROOT)],
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        row = json.loads(process.stdout)
        self.assertEqual(row["status"], "bundle_validated_no_runtime_check")
        self.assertFalse(row["engine_pause_resume_verified"])
        self.assertFalse(row["kv_recovery_verified"])
        self.assertFalse(row["formal_ready"])
        self.assertEqual(set(row["source_sha256"]), set(image.MODULES) | {image.PATCH, image.ELASTIC_METADATA})

    def test_apply_requires_explicit_build_guard_before_runtime_or_output(self):
        with tempfile.TemporaryDirectory(prefix="fence-image-guard-") as tmp:
            output = Path(tmp) / "not-created.json"
            with patch.dict(os.environ, {"SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD": "0"}):
                with self.assertRaisesRegex(RuntimeError, "image_build_only"):
                    image.main(["--apply", "--source-root", str(ROOT), "--output", str(output)])
            self.assertFalse(output.exists())

    def test_report_is_never_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="fence-image-report-") as tmp:
            output = Path(tmp) / "existing.json"
            output.write_text("original")
            with self.assertRaises(FileExistsError):
                image.main(["--describe", "--output", str(output)])
            self.assertEqual(output.read_text(), "original")

    def test_dockerfile_reuses_r8_and_never_reinstalls_binary_stack(self):
        source = (ROOT / "deploy/cscc-ray/Dockerfile.context-fence").read_text()
        self.assertIn("roce-r8-dp-names", source)
        self.assertIn("SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD=1", source)
        self.assertIn("/app/vllm_patch/check_patch.sh", source)
        self.assertIn("check_dp_placement_names.py", source)
        self.assertNotIn("pip install", source)
        self.assertNotIn("apt-get", source)
        self.assertTrue(source.rstrip().endswith("context_fence_image.py --check"))
        self.assertIn("USER ray", source)

    def test_bundle_targets_only_the_existing_four_engine_files(self):
        image.source_manifest(ROOT)
        self.assertEqual(set(image.MARKERS), {
            "v1/engine/__init__.py", "v1/engine/core.py",
            "v1/engine/core_client.py", "v1/engine/coordinator.py"})


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM 0.11.2 sources")
class ImagePatchCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="fence-r8-base-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.vllm = self.root / "vllm"
        self.sllm = self.root / "site/sllm"
        (self.sllm / "spot").mkdir(parents=True)
        fixture = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"])
        paths = {"v1/engine/core.py": "core.py", "v1/engine/__init__.py": "engine_init.py",
                 "v1/engine/core_client.py": "core_client.py", "v1/engine/coordinator.py": "coordinator.py"}
        for relative, original in paths.items():
            path = self.vllm / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(fixture / original, path)
        names = re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)',
                           (ROOT / "sllm_store/vllm_patch/patch.sh").read_text())
        # Simulate the deployed r8 stack BEFORE inventory/staging/fence hooks.
        for name in names:
            if name in ("runtime_model_context_inventory.patch", "runtime_retained_ep_staging.patch",
                        "runtime_context_fence.patch", "runtime_frozen_weight_stage.patch"):
                continue
            source = "".join(line for line in (ROOT / "sllm_store/vllm_patch" / name).read_text().splitlines(True)
                             if not line.startswith("diff --git "))
            blocks = re.split(r"(?=^--- )", source, flags=re.M)
            selected = "".join(block for block in blocks
                               if any("+++ b/vllm/" + path + "\n" in block for path in paths))
            if selected:
                result = image.patch_command(self.vllm, selected, dry_run=False)
                self.assertEqual(result.returncode, 0, name + result.stdout + result.stderr)

    def snapshots(self):
        return {name: (self.vllm / name).read_bytes() for name in image.MARKERS}

    def cli_environment(self):
        metadata = self.root / "vllm_patch"
        metadata.mkdir()
        original = subprocess.run(["git", "show", "HEAD:sllm_store/vllm_patch/runtime_elastic_ep.patch"],
                                  cwd=ROOT, text=True, capture_output=True, check=True).stdout
        (metadata / "runtime_elastic_ep.patch").write_text(original)
        return metadata

    def test_build_apply_and_readonly_check_keep_runtime_and_formal_flags_false(self):
        metadata = self.cli_environment()
        versions = {"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0+cu128"}
        arguments = ["--source-root", str(ROOT), "--metadata-root", str(metadata)]
        with patch.object(image, "version", side_effect=versions.__getitem__), \
                patch.object(image, "package_root", side_effect=lambda name: self.vllm if name == "vllm" else self.sllm):
            with patch.dict(os.environ, {"SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD": "1"}):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(image.main(["--apply", *arguments]), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["patch_action"], "applied")
            before = self.snapshots()
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(image.main(["--check", *arguments]), 0)
            report = json.loads(output.getvalue())
            self.assertEqual(self.snapshots(), before)
            self.assertEqual(report["status"], "source_support_present_runtime_unverified")
            self.assertTrue(report["elastic_patch_metadata_matches_bundle"])
            self.assertFalse(report["engine_pause_resume_verified"])
            self.assertFalse(report["kv_recovery_verified"])
            self.assertFalse(report["formal_ready"])

    def test_changed_base_elastic_executable_patch_is_rejected_before_install(self):
        metadata = self.cli_environment()
        path = metadata / "runtime_elastic_ep.patch"
        path.write_text(path.read_text() + "\n+unexpected_executable_change()\n")
        before = self.snapshots()
        with patch.dict(os.environ, {"SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD": "1"}), \
                patch.object(image, "version", side_effect={"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0"}.__getitem__), \
                patch.object(image, "package_root", side_effect=lambda name: self.vllm if name == "vllm" else self.sllm):
            with self.assertRaisesRegex(RuntimeError, "executable_changes_differ"):
                image.main(["--apply", "--source-root", str(ROOT), "--metadata-root", str(metadata)])
        self.assertEqual(self.snapshots(), before)

    def test_wrong_vllm_version_is_rejected_before_install(self):
        before = self.snapshots()
        with patch.dict(os.environ, {"SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD": "1"}), \
                patch.object(image, "version", side_effect={"ray": "2.58.0", "vllm": "0.11.3", "torch": "2.9.0"}.__getitem__):
            with self.assertRaisesRegex(RuntimeError, "requires_ray"):
                image.main(["--apply", "--source-root", str(ROOT)])
        self.assertEqual(self.snapshots(), before)

    def test_r8_like_stack_accepts_fence_only_and_second_install_is_idempotent(self):
        self.assertFalse(image.inspect_sources(self.vllm, self.sllm, ROOT)["all_source_checks_passed"])
        first = image.install_sources(self.vllm, self.sllm, ROOT)
        self.assertEqual(first["patch_action"], "applied")
        self.assertTrue(first["all_source_checks_passed"])
        before = self.snapshots()
        second = image.install_sources(self.vllm, self.sllm, ROOT)
        self.assertEqual(second["patch_action"], "already_applied")
        self.assertEqual(self.snapshots(), before)
        for relative in image.MARKERS:
            ast.parse((self.vllm / relative).read_text())

    def test_conflicting_control_byte_is_rejected_before_any_patch_or_module_copy(self):
        path = self.vllm / "v1/engine/__init__.py"
        path.write_text(path.read_text().replace('EXECUTOR_FAILED = b"\\x04"',
                       'EXECUTOR_FAILED = b"\\x04"\n    OTHER_CONTROL = b"\\x05"'))
        before = self.snapshots()
        with self.assertRaisesRegex(RuntimeError, "05_conflict"):
            image.install_sources(self.vllm, self.sllm, ROOT)
        self.assertEqual(self.snapshots(), before)
        self.assertFalse((self.sllm / "vllm_context_fence.py").exists())

    def test_incompatible_core_is_rejected_without_partial_source_changes(self):
        path = self.vllm / "v1/engine/core.py"
        path.write_text(path.read_text().replace("def execute_dummy_batch(self):", "def different_method(self):"))
        before = self.snapshots()
        with self.assertRaisesRegex(RuntimeError, "incompatible_no_retry"):
            image.install_sources(self.vllm, self.sllm, ROOT)
        self.assertEqual(self.snapshots(), before)
        self.assertFalse((self.sllm / "vllm_context_fence.py").exists())

    def test_module_corruption_is_not_reported_as_source_support(self):
        image.install_sources(self.vllm, self.sllm, ROOT)
        (self.sllm / "vllm_context_fence.py").write_text("FENCE_ABI = 999\n")
        self.assertFalse(image.inspect_sources(self.vllm, self.sllm, ROOT)["all_source_checks_passed"])

    def test_r8_elastic_reverse_check_survives_the_fence_with_context_only_metadata_update(self):
        original = subprocess.run(["git", "show", "HEAD:sllm_store/vllm_patch/runtime_elastic_ep.patch"],
                                  cwd=ROOT, text=True, capture_output=True, check=True).stdout
        old = self.root / "old-elastic.patch"
        old.write_text(original)
        self.assertEqual(image.executable_patch_lines(old),
                         image.executable_patch_lines(ROOT / image.ELASTIC_METADATA))
        image.install_sources(self.vllm, self.sllm, ROOT)
        source = "".join(line for line in (ROOT / image.ELASTIC_METADATA).read_text().splitlines(True)
                         if not line.startswith("diff --git "))
        selected = "".join(block for block in re.split(r"(?=^--- )", source, flags=re.M)
                           if any("+++ b/vllm/" + path + "\n" in block for path in image.MARKERS))
        result = image.patch_command(self.vllm, selected, reverse=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
