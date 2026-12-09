"""Exact immutable r11 source upgrade; no Docker build or GPU evidence."""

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
SCRIPT = ROOT / "deploy/cscc-ray/joint_topology_probe_image.py"
spec = importlib.util.spec_from_file_location("joint_probe_image_test_driver", SCRIPT)
image = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(image)
R11 = ROOT.parents[1] / "cscc-frozen-binding-r11-build-context-20261112-r1.tar.gz"


class JointImageStaticTests(unittest.TestCase):
    def test_describe_and_apply_guard_need_no_runtime_and_do_not_enable_formal(self):
        result = subprocess.run([sys.executable, str(SCRIPT), "--describe", "--source-root", str(ROOT)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report["status"], "bundle_validated_no_runtime_check")
        self.assertFalse(report["formal_ready"])
        with patch.dict(os.environ, {"SPOTSERVE_JOINT_PROBE_IMAGE_BUILD": "0"}):
            with self.assertRaisesRegex(RuntimeError, "image_build_only"):
                image.main(["--apply", "--source-root", str(ROOT)])

    def test_dockerfile_pins_approved_binary_stack_and_retains_old_checks(self):
        source = (ROOT / "deploy/cscc-ray/Dockerfile.joint-topology-probe").read_text()
        self.assertIn("@sha256:f27868bdd6852c92e611cb4c9cb95041748f764578ea069df5378d9b391565a4", source)
        for command in ("joint_topology_probe_image.py --check", "frozen_binding_image.py --check",
                        "frozen_weight_stage_image.py --check", "context_fence_image.py --check",
                        "/app/vllm_patch/check_patch.sh", "check_dp_placement_names.py", "USER ray"):
            self.assertIn(command, source)
        self.assertNotIn("pip install", source)
        self.assertNotIn("apt-get", source)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE") and R11.is_file(),
                     "requires immutable r11 and pinned vLLM sources")
class JointImageUpgradeTests(unittest.TestCase):
    def setUp(self):
        import test_frozen_binding_image as baseline
        fixture = baseline.BindingImageUpgradeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.vllm, self.sllm, self.metadata, self.root = fixture.vllm, fixture.sllm, fixture.metadata, fixture.old_source.parent
        self.r11_source = self.root / "r11-source"
        self.assertEqual(hashlib.sha256(R11.read_bytes()).hexdigest(),
                         "65bc8f9bc1507a58c0dfc587164939a91a543b7effbdb203c93a421247a95660")
        with tarfile.open(R11) as archive:
            for name in image.previous.manifest(ROOT):
                entry = archive.getmember(name)
                self.assertTrue(entry.isfile())
                target = self.r11_source / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(entry).read())
        image.previous.install(self.vllm, self.sllm, self.r11_source, self.metadata)
        self.assertTrue(image.previous.inspect(self.vllm, self.sllm, self.r11_source,
                                              self.metadata)["all_source_checks_passed"])

    def snapshot(self):
        return {str(root): {str(path.relative_to(root)): path.read_bytes()
                           for path in root.rglob("*") if path.is_file()}
                for root in (self.vllm, self.sllm, self.metadata)}

    def test_declared_predecessor_hashes_match_immutable_archive(self):
        for name, digest in image.R11_HASHES.items():
            self.assertEqual(image.base.sha256(self.r11_source / name), digest, name)

    def test_exact_upgrade_idempotence_and_readonly_check(self):
        self.assertFalse(image.inspect(self.vllm, self.sllm, ROOT, self.metadata)["all_source_checks_passed"])
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        report = image.inspect(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertTrue(report["all_source_checks_passed"], report)
        before = self.snapshot()
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)
        versions = {"ray": "2.58.0", "vllm": "0.11.2", "torch": "2.9.0+cu128"}
        with patch.object(image.previous.previous, "version", side_effect=versions.__getitem__), \
                patch.object(image.base, "package_root", side_effect=lambda name:
                             self.vllm if name == "vllm" else self.sllm), \
                redirect_stdout(io.StringIO()) as output:
            self.assertEqual(image.main(["--check", "--source-root", str(ROOT),
                                         "--metadata-root", str(self.metadata)]), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["status"], "joint_probe_source_present_runtime_unverified")
        self.assertFalse(result["formal_ready"])
        self.assertEqual(self.snapshot(), before)

    def test_unknown_existing_or_new_module_is_not_overwritten(self):
        for name in ("vllm_frozen_weight_stage.py", "vllm_candidate_control_group.py"):
            target = self.sllm / name
            content = target.read_bytes() if target.exists() else None
            try:
                target.write_text("# unsupported installed variant\n")
                before = self.snapshot()
                with self.assertRaisesRegex(RuntimeError, "unknown_module_no_overwrite"):
                    image.install(self.vllm, self.sllm, ROOT, self.metadata)
                self.assertEqual(self.snapshot(), before)
            finally:
                if content is None:
                    target.unlink()
                else:
                    target.write_bytes(content)

    def test_incompatible_optional_patch_is_rejected_without_any_installed_write(self):
        source = self.root / "bad-joint-source"
        for name in image.manifest(ROOT):
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, path)
        patch_path = source / image.PATCHES[-1]
        patch_path.write_text(patch_path.read_text().replace("self.stats_update_interval_ms = min_stats_update_interval_ms",
                                                           "self.unavailable_anchor = missing"))
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "patch_incompatible_no_retry"):
            image.install(self.vllm, self.sllm, source, self.metadata)
        self.assertEqual(self.snapshot(), before)

    def test_unknown_new_patch_metadata_is_not_overwritten(self):
        target = self.metadata / Path(image.PATCHES[0]).name
        target.write_text("unrecognized patch metadata\n")
        before = self.snapshot()
        with self.assertRaisesRegex(RuntimeError, "unknown_patch_metadata_no_overwrite"):
            image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(self.snapshot(), before)

    def test_all_old_worker_methods_and_existing_reverse_checks_survive(self):
        worker = self.vllm / "v1/worker/worker_base.py"
        old = ast.dump(ast.parse(worker.read_text()), include_attributes=False)
        image.install(self.vllm, self.sllm, ROOT, self.metadata)
        self.assertEqual(ast.dump(ast.parse(worker.read_text()), include_attributes=False), old)
        for name in (*image.previous.previous.PATCHES, image.base.PATCH, image.previous.PATCH, *image.PATCHES):
            self.assertEqual(image.base.patch_command(self.vllm, (ROOT / name).read_text(), reverse=True).returncode, 0, name)


class JointPackageTests(unittest.TestCase):
    def test_tar_contains_only_allowlisted_regular_sources_and_refuses_overwrite(self):
        spec = importlib.util.spec_from_file_location("package_joint_probe_test",
            ROOT / "scripts/package_joint_topology_probe_image.py")
        package = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(package)
        with tempfile.TemporaryDirectory(prefix="joint-package-") as tmp:
            output = Path(tmp) / "context.tar.gz"
            report = package.package(output)
            with tarfile.open(output) as archive:
                members = archive.getmembers()
                names = {entry.name for entry in members}
                self.assertIn("Dockerfile", names)
                self.assertIn("deploy/cscc-ray/run_native_joint_topology_probe.py", names)
                self.assertIn("sllm/spot/joint_topology_probe.py", names)
                self.assertTrue(all(entry.isfile() and not entry.name.endswith(".md")
                                    and not entry.name.startswith("/") and ".." not in Path(entry.name).parts
                                    for entry in members))
                self.assertEqual(len(members), report["files"])
            before = output.read_bytes()
            with self.assertRaises(FileExistsError):
                package.package(output)
            self.assertEqual(output.read_bytes(), before)
