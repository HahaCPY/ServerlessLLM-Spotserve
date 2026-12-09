"""Pinned source/build guards, not a real image build or CUDA validation."""

from contextlib import redirect_stdout
import ast
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/frozen_weight_stage_image.py"
spec = importlib.util.spec_from_file_location("frozen_stage_image_test_driver", SCRIPT)
image = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(image)


class FrozenImageGuardTests(unittest.TestCase):
    def test_describe_is_source_only_and_never_enables_formal(self):
        process = subprocess.run([sys.executable, str(SCRIPT), "--describe", "--source-root", str(ROOT)],
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["status"], "bundle_validated_no_runtime_check")
        self.assertFalse(report["formal_ready"])
        self.assertFalse(report["kv_recovery_verified"])
        self.assertFalse(report["resize_committed"])

    def test_apply_is_rejected_before_package_or_file_mutation_without_build_guard(self):
        with patch.dict(os.environ, {"SPOTSERVE_FROZEN_WEIGHT_STAGE_IMAGE_BUILD": "0"}), \
                patch.object(image.base, "package_root", side_effect=AssertionError("must not locate package")):
            with self.assertRaisesRegex(RuntimeError, "image_build_only"):
                image.main(["--apply", "--source-root", str(ROOT)])

    def test_dockerfile_keeps_r9_binary_stack_and_nonroot_final_check(self):
        source = (ROOT / "deploy/cscc-ray/Dockerfile.frozen-weight-stage").read_text()
        self.assertIn("roce-r9-context-fence", source)
        self.assertIn("SPOTSERVE_FROZEN_WEIGHT_STAGE_IMAGE_BUILD=1", source)
        self.assertIn("USER ray", source)
        self.assertNotIn("pip install", source)
        self.assertNotIn("apt-get", source)
        self.assertTrue(source.rstrip().endswith("frozen_weight_stage_image.py --check"))


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "pinned vLLM 0.11.2 sources required")
class FrozenImagePatchTests(unittest.TestCase):
    def setUp(self):
        from test_context_fence_image import ImagePatchCompatibilityTests
        fixture = ImagePatchCompatibilityTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.vllm, self.sllm, self.root = fixture.vllm, fixture.sllm, fixture.root
        # The older thin-fence fixture intentionally copied only four engine
        # files. This image also patches the real WorkerBase from the same tag.
        worker = self.vllm / "v1/worker/worker_base.py"
        worker.parent.mkdir(parents=True)
        shutil.copyfile(Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"]) / "worker_base.py", worker)
        patch_root = ROOT / "sllm_store/vllm_patch"
        names = re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', (patch_root / "patch.sh").read_text())
        for name in names:
            if name in ("runtime_model_context_inventory.patch", "runtime_retained_ep_staging.patch",
                        "runtime_context_fence.patch", "runtime_frozen_weight_stage.patch"):
                continue
            text = "".join(line for line in (patch_root / name).read_text().splitlines(True)
                           if not line.startswith("diff --git "))
            selected = "".join(block for block in re.split(r"(?=^--- )", text, flags=re.M)
                               if "+++ b/vllm/v1/worker/worker_base.py\n" in block)
            if selected:
                result = image.base.patch_command(self.vllm, selected, dry_run=False)
                self.assertEqual(result.returncode, 0, name + result.stdout + result.stderr)
        image.base.install_sources(self.vllm, self.sllm, ROOT)
        self.metadata = self.root / "metadata"
        self.metadata.mkdir()
        shutil.copyfile(ROOT / image.base.ELASTIC_METADATA,
                        self.metadata / "runtime_elastic_ep.patch")

    def snapshots(self):
        return {relative: (self.vllm / relative).read_bytes() for relative in image.TARGETS}

    def test_r9_sequence_is_compatible_idempotent_and_preserves_source_fence_checks(self):
        self.assertFalse(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertTrue(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        self.assertTrue(image.base.inspect_sources(self.vllm, self.sllm, ROOT)["all_source_checks_passed"])
        before = self.snapshots()
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(before, self.snapshots())

    def test_old_loader_reverse_checks_and_original_core_methods_survive_staging(self):
        def methods(source):
            core = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.ClassDef) and node.name == "EngineCore")
            rows = [node for node in core.body if isinstance(node, ast.FunctionDef)]
            self.assertEqual(len(rows), len({node.name for node in rows}))
            return {node.name: ast.dump(node, include_attributes=False) for node in rows}

        original_methods = methods((self.vllm / "v1/engine/core.py").read_text())
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        installed = methods((self.vllm / "v1/engine/core.py").read_text())
        for name, original in original_methods.items():
            # Staging deliberately adds the existing DP dispatch barrier, but
            # must not change any original EngineCore method or loader hook.
            self.assertEqual(installed[name], original, name)
        source = "".join(line for line in (ROOT / "sllm_store/vllm_patch/sllm_load.patch").read_text().splitlines(True)
                         if not line.startswith("diff --git "))
        targets = ("v1/engine/core.py", "v1/engine/core_client.py")
        selected = "".join(block for block in re.split(r"(?=^--- )", source, flags=re.M)
                           if any("+++ b/vllm/" + path + "\n" in block for path in targets))
        before = self.snapshots()
        reverse = image.base.patch_command(self.vllm, selected, reverse=True)
        self.assertEqual(reverse.returncode, 0, reverse.stdout + reverse.stderr)
        forward = image.base.patch_command(self.vllm, selected)
        self.assertNotEqual(forward.returncode, 0, "installed loader must not accept duplicate installation")
        self.assertEqual(before, self.snapshots())

    def test_previous_engine_worker_patch_checks_do_not_regress(self):
        patch_root = ROOT / "sllm_store/vllm_patch"
        check_source = (patch_root / "check_patch.sh").read_text()
        array = check_source.split("PATCH_FILES=(", 1)[1].split(")", 1)[0]
        names = re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', array)
        targets = ("v1/engine/core.py", "v1/engine/core_client.py",
                   "v1/engine/coordinator.py", "v1/engine/__init__.py",
                   "v1/worker/worker_base.py")
        patches = {}
        for name in names:
            if name in (Path(relative).name for relative in image.PATCHES):
                continue
            source = "".join(line for line in (patch_root / name).read_text().splitlines(True)
                             if not line.startswith("diff --git "))
            selected = "".join(block for block in re.split(r"(?=^--- )", source, flags=re.M)
                               if any("+++ b/vllm/" + path + "\n" in block for path in targets))
            if selected:
                patches[name] = selected
        baseline = {name: image.base.patch_command(self.vllm, text, reverse=True).returncode
                    for name, text in patches.items()}
        self.assertEqual(baseline["sllm_load.patch"], 0)
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        before = self.snapshots()
        for name, text in patches.items():
            result = image.base.patch_command(self.vllm, text, reverse=True)
            # Existing KV overlap exceptions belong to check_patch.sh; this
            # increment must neither add a failure nor relax those exceptions.
            self.assertEqual(result.returncode, baseline[name],
                             name + result.stdout + result.stderr)
        self.assertEqual(before, self.snapshots())

    def test_later_patch_conflict_is_rejected_before_any_installed_patch_is_applied(self):
        path = self.vllm / "v1/engine/core.py"
        path.write_text(path.read_text().replace("def profile(self, is_start: bool = True):",
                                               "def different_profile(self, is_start: bool = True):"))
        before = self.snapshots()
        with self.assertRaisesRegex(RuntimeError, "incompatible_no_retry"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(before, self.snapshots())
        self.assertFalse((self.sllm / "vllm_frozen_weight_stage.py").exists())

    def test_readonly_cli_loads_matching_modules_and_leaves_formal_false(self):
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        before = self.snapshots()
        versions = {"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0+cu128"}
        with patch.object(image, "version", side_effect=versions.__getitem__), \
                patch.object(image.base, "package_root", side_effect=lambda name: self.vllm if name == "vllm" else self.sllm), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(image.main(["--check", "--source-root", str(ROOT),
                                         "--metadata-root", str(self.metadata)]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "frozen_weight_stage_source_present_runtime_unverified")
        self.assertFalse(report["formal_ready"])
        self.assertEqual(before, self.snapshots())

    def test_missing_r9_control_support_is_rejected_before_any_installed_mutation(self):
        path = self.vllm / "v1/engine/core.py"
        path.write_text(path.read_text().replace("def prepare_context_fence(", "def missing_fence("))
        before = self.snapshots()
        with self.assertRaisesRegex(RuntimeError, "requires_checked_r9"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(before, self.snapshots())


if __name__ == "__main__":
    unittest.main()
