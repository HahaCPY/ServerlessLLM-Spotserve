"""Pinned r10-r2 upgrade checks; not a CSCC image build or GPU proof."""

from contextlib import redirect_stdout
import ast
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/frozen_binding_image.py"
spec = importlib.util.spec_from_file_location("frozen_binding_image_test_driver", SCRIPT)
image = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(image)
R10 = Path(os.getenv("SPOTSERVE_R10_SOURCE_BUNDLE", ROOT.parents[1] /
                    "cscc-frozen-weight-stage-r10-build-context-20261112-r2.tar.gz"))


class BindingImageGuardTests(unittest.TestCase):
    def test_describe_and_build_guard_do_not_need_runtime_or_gpu(self):
        process = subprocess.run([sys.executable, str(SCRIPT), "--describe", "--source-root", str(ROOT)],
                                 capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(json.loads(process.stdout)["formal_ready"])
        with patch.dict(os.environ, {"SPOTSERVE_FROZEN_BINDING_IMAGE_BUILD": "0"}):
            with self.assertRaisesRegex(RuntimeError, "image_build_only"):
                image.main(["--apply", "--source-root", str(ROOT)])

    def test_dockerfile_keeps_binary_stack_old_checks_and_nonroot_check(self):
        text = (ROOT / "deploy/cscc-ray/Dockerfile.frozen-binding").read_text()
        self.assertIn("roce-r10-frozen-stage-r2", text)
        for command in ("context_fence_image.py --check", "frozen_weight_stage_image.py --check",
                        "/app/vllm_patch/check_patch.sh", "check_dp_placement_names.py"):
            self.assertIn(command, text)
        self.assertIn("USER ray", text)
        self.assertNotIn("pip install", text)
        self.assertNotIn("apt-get", text)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE") and R10.is_file(),
                     "requires pinned vLLM sources and immutable r10-r2 source archive")
class BindingImageUpgradeTests(unittest.TestCase):
    def setUp(self):
        from test_frozen_weight_stage_image import FrozenImagePatchTests
        fixture = FrozenImagePatchTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.vllm, self.sllm, self.metadata = fixture.vllm, fixture.sllm, fixture.metadata
        self.old_source = fixture.root / "r10-source"
        self.assertEqual(hashlib.sha256(R10.read_bytes()).hexdigest(),
                         "2c85051a15f660feae4c5ba4c615d585c9e25f6c8d64a12266d2e3ae317ad1fe")
        with tarfile.open(R10, "r:gz") as archive:
            for name in image.previous.manifest(ROOT):
                member = archive.getmember(name)
                self.assertTrue(member.isfile())
                target = self.old_source / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
        image.previous.install(self.vllm, self.sllm, self.old_source, self.metadata)
        self.assertTrue(image.previous.inspect(self.vllm, self.sllm, self.old_source,
                                              self.metadata)["all_source_checks_passed"])
        for name, digest in image.R10_REPLACEMENTS.items():
            self.assertEqual(image.base.sha256(self.old_source / name), digest)

    def snapshot(self):
        return {str(root): {str(path.relative_to(root)): path.read_bytes()
                            for path in root.rglob("*") if path.is_file()}
                for root in (self.vllm, self.sllm, self.metadata)}

    def test_exact_r10_upgrade_readonly_cli_and_idempotence(self):
        self.assertFalse(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertTrue(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        before = self.snapshot()
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)
        versions = {"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0+cu128"}
        with patch.object(image.previous, "version", side_effect=versions.__getitem__), \
                patch.object(image.base, "package_root", side_effect=lambda name:
                             self.vllm if name == "vllm" else self.sllm), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(image.main(["--check", "--source-root", str(ROOT),
                                         "--metadata-root", str(self.metadata)]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "frozen_binding_source_present_runtime_unverified")
        self.assertFalse(report["formal_ready"])
        self.assertEqual(self.snapshot(), before)

    def test_old_worker_methods_and_all_inherited_patch_checks_unchanged(self):
        worker = self.vllm / "v1/worker/worker_base.py"

        def methods():
            cls = next(node for node in ast.parse(worker.read_text()).body
                       if isinstance(node, ast.ClassDef) and node.name == "WorkerBase")
            return {node.name: ast.dump(node, include_attributes=False)
                    for node in cls.body if isinstance(node, ast.FunctionDef)}

        old_methods = methods()
        patch_root = ROOT / "sllm_store/vllm_patch"
        array = (patch_root / "check_patch.sh").read_text().split("PATCH_FILES=(", 1)[1].split(")", 1)[0]
        selected = {}
        targets = (*image.base.MARKERS, "v1/worker/worker_base.py")
        for name in re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', array):
            text = "".join(line for line in (patch_root / name).read_text().splitlines(True)
                           if not line.startswith("diff --git "))
            blocks = "".join(block for block in re.split(r"(?=^--- )", text, flags=re.M)
                             if any("+++ b/vllm/" + target + "\n" in block for target in targets))
            if blocks:
                selected[name] = blocks
        baseline = {name: image.base.patch_command(self.vllm, text, reverse=True).returncode
                    for name, text in selected.items()}
        self.assertEqual(baseline["sllm_load.patch"], 0)
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        installed = methods()
        for name, old in old_methods.items():
            self.assertEqual(installed[name], old, name)
        for name, text in selected.items():
            self.assertEqual(image.base.patch_command(self.vllm, text, reverse=True).returncode,
                             baseline[name], name)
        self.assertNotEqual(image.base.patch_command(self.vllm, (ROOT / image.PATCH).read_text()).returncode, 0)

    def test_unknown_source_and_patch_conflict_are_rejected_without_mutation(self):
        path = self.sllm / "vllm_frozen_weight_stage.py"
        path.write_text(path.read_text() + "\n# unrecognized installed edit\n")
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "unknown_installed_module"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)

    def test_unknown_inventory_helper_is_not_overwritten_by_ep1_upgrade(self):
        path = self.sllm / "vllm_model_context.py"
        path.write_text(path.read_text() + "\n# unrecognized inventory variant\n")
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "unknown_installed_module.*vllm_model_context"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)

    def test_missing_worker_anchor_is_rejected_before_any_module_copy(self):
        path = self.vllm / "v1/worker/worker_base.py"
        path.write_text(path.read_text().replace("def add_lora(", "def different_add_lora("))
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "binding_patch_incompatible"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)


if __name__ == "__main__":
    unittest.main()
