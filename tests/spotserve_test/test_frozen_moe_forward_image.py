"""Exact r12 build upgrade fixtures, not Docker/CSCC or native-GPU evidence."""

from contextlib import redirect_stdout
import ast
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/frozen_moe_forward_image.py"
spec = importlib.util.spec_from_file_location("frozen_moe_image_test", SCRIPT)
image = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(image)
R12 = ROOT.parents[1] / "cscc-joint-topology-r12-build-context-20261113-r1.tar.gz"


class MoeImageStaticTests(unittest.TestCase):
    def test_describe_build_guard_and_no_binary_stack_change(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--describe", "--source-root", str(ROOT)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "bundle_validated_no_runtime_check")
        self.assertFalse(report["full_model_forward_tested"])
        self.assertFalse(report["formal_ready"])
        with patch.dict(os.environ, {"SPOTSERVE_FROZEN_MOE_FORWARD_IMAGE_BUILD": "0"}):
            with self.assertRaisesRegex(RuntimeError, "image_build_only"):
                image.main(["--apply", "--source-root", str(ROOT)])
        docker = (ROOT / "deploy/cscc-ray/Dockerfile.frozen-moe-forward").read_text()
        self.assertIn("@sha256:0611efc117a8d038693d4bcef2524fbab44aa1fbbcd7c80a33d3f24a74e78552", docker)
        for command in ("joint_topology_probe_image.py --check", "frozen_binding_image.py --check",
                        "frozen_weight_stage_image.py --check", "context_fence_image.py --check",
                        "/app/vllm_patch/check_patch.sh", "check_dp_placement_names.py", "USER ray"):
            self.assertIn(command, docker)
        self.assertNotIn("pip install", docker)
        self.assertNotIn("apt-get", docker)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE") and R12.is_file(),
                     "pinned vLLM sources and immutable r12 required")
class MoeImageUpgradeTests(unittest.TestCase):
    def setUp(self):
        from test_joint_topology_probe_image import JointImageUpgradeTests
        fixture = JointImageUpgradeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.vllm, self.sllm, self.metadata, self.root = fixture.vllm, fixture.sllm, fixture.metadata, fixture.root
        self.old_source = self.root / "r12-immutable-source"
        self.assertEqual(hashlib.sha256(R12.read_bytes()).hexdigest(),
                         "a7c810186e6706966e9b80e6774df89939264e95a89ab724d4a5ec6871d01a72")
        with tarfile.open(R12) as archive:
            for name in image.previous.manifest(ROOT):
                member = archive.getmember(name)
                self.assertTrue(member.isfile())
                target = self.old_source / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
        image.previous.install(self.vllm, self.sllm, self.old_source, self.metadata)
        self.assertTrue(image.previous.inspect(self.vllm, self.sllm, self.old_source, self.metadata)["all_source_checks_passed"])

    def snapshot(self):
        return {str(root): {str(path.relative_to(root)): path.read_bytes()
                           for path in root.rglob("*") if path.is_file()}
                for root in (self.vllm, self.sllm, self.metadata)}

    def test_upgrade_idempotence_readonly_check_and_preserved_legacy_methods(self):
        worker = self.vllm / "v1/worker/worker_base.py"
        def methods():
            node = next(row for row in ast.parse(worker.read_text()).body
                        if isinstance(row, ast.ClassDef) and row.name == "WorkerBase")
            return {row.name: ast.dump(row, include_attributes=False) for row in node.body
                    if isinstance(row, ast.FunctionDef)}
        before = methods()
        self.assertFalse(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
        self.assertTrue(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        after = methods()
        self.assertEqual(set(after) - set(before), {"probe_frozen_context_moe_forward"})
        for name, old in before.items():
            self.assertEqual(after[name], old, name)
        saved = self.snapshot()
        image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
        self.assertEqual(self.snapshot(), saved)
        versions = {"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0+cu128"}
        with patch.object(image.previous.previous.previous, "version", side_effect=versions.__getitem__), \
                patch.object(image.base, "package_root", side_effect=lambda name: self.vllm if name == "vllm" else self.sllm), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(image.main(["--check", "--source-root", str(ROOT), "--metadata-root", str(self.metadata)]), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "frozen_moe_forward_source_present_runtime_unverified")
        self.assertFalse(report["formal_ready"])
        self.assertEqual(self.snapshot(), saved)
        for name in (*image.inherited_patches(), image.PATCH):
            self.assertEqual(image.base.patch_command(self.vllm, (ROOT / name).read_text(), reverse=True).returncode, 0, name)

    def test_unknown_new_module_or_patch_metadata_is_not_overwritten(self):
        for target in (self.sllm / "vllm_frozen_moe_forward.py", self.metadata / Path(image.PATCH).name):
            target.write_text("unrecognized source\n")
            before = self.snapshot()
            with self.assertRaisesRegex(RuntimeError, "unknown"):
                image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
            self.assertEqual(self.snapshot(), before)
            target.unlink()

    def test_changed_or_symlinked_predecessor_is_not_overwritten(self):
        target = self.sllm / "vllm_frozen_weight_stage.py"
        original = target.read_bytes()
        target.write_text("# foreign source\n")
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "predecessor"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
        self.assertEqual(self.snapshot(), before)
        target.unlink()
        real = self.root / "external-stage.py"
        real.write_bytes(original)
        target.symlink_to(real)
        with self.assertRaisesRegex(RuntimeError, "predecessor_module"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
        self.assertEqual(real.read_bytes(), original)

    def test_missing_patch_anchor_fails_before_any_installed_write(self):
        worker = self.vllm / "v1/worker/worker_base.py"
        worker.write_text(worker.read_text().replace('"""Clean up resources held by the worker."""',
                                                     '"""unknown shutdown body"""'))
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "patch_incompatible"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata, self.old_source)
        self.assertEqual(self.snapshot(), before)


class MoePackageTests(unittest.TestCase):
    def test_allowlisted_archive_has_root_dockerfile_no_md_and_refuses_overwrite(self):
        spec = importlib.util.spec_from_file_location("moe_package_test", ROOT / "scripts/package_frozen_moe_forward_image.py")
        package = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(package)
        with tempfile.TemporaryDirectory(prefix="moe-package-") as tmp:
            target = Path(tmp) / "context.tar.gz"
            report = package.package(target)
            with tarfile.open(target) as archive:
                rows = archive.getmembers()
                names = {row.name for row in rows}
                self.assertTrue({"Dockerfile", "deploy/cscc-ray/run_native_frozen_moe_forward_canary.py",
                                 "sllm/vllm_frozen_moe_forward.py"} <= names)
                self.assertTrue(all(row.isfile() and not row.name.endswith(".md")
                                    and not row.name.startswith("/") and ".." not in Path(row.name).parts for row in rows))
                self.assertEqual(len(rows), report["files"])
            saved = target.read_bytes()
            with self.assertRaises(FileExistsError):
                package.package(target)
            self.assertEqual(target.read_bytes(), saved)
