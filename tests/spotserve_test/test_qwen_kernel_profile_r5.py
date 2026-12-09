"""r5 source-only policy correction; all runtime/GPU evidence remains unverified."""

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "deploy/cscc-ray")]
import inspect_qwen_candidate_kernel as old_gate
import inspect_qwen_candidate_kernel_r5 as gate
import qwen_loaded_import_gate_r5 as startup
import package_qwen_loaded_tensor_candidate_r5 as builder
import qwen_startup_dependency_audit as audit


def upstream(name):
    return subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
                                    "show", gate.PIN + ":vllm/" + name])


class SourceProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen-r5-source-CPU-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.files = {n: upstream(n) for n in gate.EXPECTED}
        raw_patch = (ROOT / "sllm_store/vllm_patch/runtime_sparse_a2a.patch").read_bytes()
        self.assertEqual(audit.sha(raw_patch), gate.PATCH_PROVENANCE["runtime_sparse_a2a.patch"])
        self.files[gate.CONFIG_FILE] = audit.apply_file_hunks(self.files[gate.CONFIG_FILE], raw_patch, gate.CONFIG_FILE)
        for name, raw in self.files.items():
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)

    def installed(self, version="0.11.2", **kw):
        with patch.object(gate, "package_root", return_value=self.root), \
                patch.object(gate, "version", return_value=version):
            return gate.inspect(**kw)

    def test_exact_reconstruction_matches_supplied_Head_complete_three_file_evidence(self):
        observed = {
            gate.KERNEL_FILE: "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829",
            gate.CONFIG_FILE: "742f8ead74fa2fb9a90b8222e6d50fa595a63fb0eb3d86a321de1da4b4fbbd89",
            gate.ALIGN_FILE: "4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6",
        }
        self.assertEqual({n: audit.sha(raw) for n, raw in self.files.items()}, observed)
        self.assertEqual(gate.EXPECTED, observed)
        report = self.installed()
        gate.require_installed(report)
        self.assertEqual(report["matched_source_profile"], gate.PATCHED_PROFILE)
        self.assertEqual(report["reviewed_patch_sha256"], gate.PATCH_PROVENANCE)
        self.assertFalse(report["GPU_requests_added"] or report["formal_ready"])

    def test_reproduces_real_r4_failure_then_r5_complete_profile_passes_source_only(self):
        old = old_gate.inspect(self.root)
        self.assertEqual(old["status"], "blocked_kernel_sources")
        self.assertIn("unreviewed_kernel_source:" + gate.CONFIG_FILE, old["error"])
        new = gate.inspect(self.root)
        self.assertEqual(new["status"], "passed_pinned_kernel_source_only")
        self.assertEqual(len(new["sources"]), 3)
        with self.assertRaises(RuntimeError): gate.require_installed(new)  # Offline != installed.
        self.assertEqual(old_gate.EXPECTED[gate.CONFIG_FILE],
                         "b799674d7f4dcc1d98771e4f8f2bf807cff97d86c9d68c9c972c2243333c104c")

    def test_only_sparse_property_added_all_other_config_AST_identical(self):
        proof = builder.verify_kernel_profile_provenance(startup.load_contract(ROOT / "deploy/cscc-ray"))
        self.assertTrue(proof["all_other_config_AST_unchanged"])
        self.assertEqual(proof["reconstructed_config_sha256"], gate.EXPECTED[gate.CONFIG_FILE])
        self.assertEqual(proof["config_AST_delta"], "only_FusedMoEParallelConfig.use_spotserve_sparse_kernels")

    def test_default_patched_runtime_does_not_silently_accept_upstream(self):
        (self.root / gate.CONFIG_FILE).write_bytes(upstream(gate.CONFIG_FILE))
        self.assertEqual(self.installed()["status"], "blocked_kernel_sources")
        report = self.installed(allowed_profiles=(gate.UPSTREAM_PROFILE,))
        self.assertEqual(report["matched_source_profile"], gate.UPSTREAM_PROFILE)
        self.assertEqual(report["reviewed_patch_sha256"], {})
        with self.assertRaises(RuntimeError): gate.require_installed(report)

    def test_unknown_edit_to_each_of_three_files_is_still_blocked_and_all_hashes_saved(self):
        for name, raw in self.files.items():
            with self.subTest(file=name):
                p = self.root / name
                p.write_bytes(raw + b"\n# unreviewed mutation\n")
                report = self.installed()
                self.assertEqual(report["status"], "blocked_kernel_sources")
                self.assertEqual(set(report["sources"]), set(gate.EXPECTED))
                self.assertTrue(all("sha256" in r for r in report["sources"].values()))
                with self.assertRaises(RuntimeError): gate.require_installed(report)
                p.write_bytes(raw)

    def test_missing_file_and_symlink_collect_all_three_records_and_fail_closed(self):
        p = self.root / gate.CONFIG_FILE
        p.unlink()
        for kind in ("missing", "symlink"):
            if kind == "symlink": p.symlink_to(self.root / gate.ALIGN_FILE)
            with self.subTest(kind=kind):
                report = self.installed()
                self.assertEqual(report["status"], "blocked_kernel_sources")
                self.assertIn(gate.CONFIG_FILE, report["source_errors"])
                self.assertEqual(set(report["sources"]), set(gate.EXPECTED))
                self.assertIn("sha256", report["sources"][gate.ALIGN_FILE])
            if p.is_symlink(): p.unlink()

    def test_wrong_version_origin_profile_provenance_or_partial_tuple_is_not_authorization(self):
        report = self.installed()
        mutations = (
            ("status", "blocked_kernel_sources"), ("vllm_version", "0.11.3"),
            ("source_origin", "explicit_offline_fixture"), ("pinned_commit", "unknown"),
            ("allowed_source_profiles", [gate.UPSTREAM_PROFILE, gate.PATCHED_PROFILE]),
            ("matched_source_profile", gate.UPSTREAM_PROFILE), ("reviewed_patch_sha256", {}),
            ("source_errors", [gate.ALIGN_FILE]), ("sources", {}),
            ("GPU_requests_added", True), ("formal_ready", True))
        for key, value in mutations:
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                gate.require_installed({**copy.deepcopy(report), key: value})
        for version in (None, "0.11.3"):
            self.assertEqual(self.installed(version)["status"], "blocked_kernel_sources")

    def test_partial_or_forged_per_file_hash_report_cannot_pass_by_profile_name(self):
        for kind in ("missing", "extra", "error", "bad_sha"):
            report = self.installed()
            if kind == "missing": del report["sources"][gate.ALIGN_FILE]
            elif kind == "extra": report["sources"]["unknown.py"] = {}
            elif kind == "error": report["sources"][gate.ALIGN_FILE]["error"] = "read failed"
            else: report["sources"][gate.CONFIG_FILE]["sha256"] = old_gate.EXPECTED[gate.CONFIG_FILE]
            with self.subTest(kind=kind), self.assertRaises(RuntimeError): gate.require_installed(report)

    def test_named_profile_arguments_not_arbitrary_hashes_or_duplicates(self):
        for profiles in ((), ("unknown",), (gate.PATCHED_PROFILE,) * 2, {}, "anything"):
            with self.subTest(value=profiles), self.assertRaises(ValueError):
                gate.inspect(self.root, allowed_profiles=profiles)

    def test_isolated_no_site_CLI_no_GPU_runtime_imports(self):
        code = f'''import sys; sys.path.insert(0, {str(ROOT / 'deploy/cscc-ray')!r})
import inspect_qwen_candidate_kernel_r5 as gate
r = gate.inspect({str(self.root)!r})
assert r['matched_source_profile'] == gate.PATCHED_PROFILE
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
'''
        child = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                               capture_output=True, text=True, timeout=15)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen-r5-package-CPU-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "r5.tar.gz"
        self.info = builder.package(self.archive)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        with tarfile.open(self.archive) as tf:
            self.assertTrue(all(m.isfile() and not Path(m.name).is_absolute()
                                and ".." not in Path(m.name).parts for m in tf.getmembers()))
            tf.extractall(self.payload, filter="data")
        self.manifest = json.loads((self.payload / "payload-manifest.json").read_text())

    def child(self, code):
        code = f"import sys; sys.path.insert(0, {str(self.payload)!r})\n" + code
        result = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_exclusive_output_all_hashes_and_Python311_grammar(self):
        self.assertEqual(audit.sha(self.archive.read_bytes()), self.info["sha256"])
        self.assertEqual(self.info["member_count"], 49)
        self.assertEqual(len(self.manifest["sha256"]), 48)
        with self.assertRaises(FileExistsError): builder.package(self.archive)
        for name, sha in self.manifest["sha256"].items():
            raw = (self.payload / name).read_bytes()
            self.assertEqual(audit.sha(raw), sha)
            if name.endswith(".py"): ast.parse(raw, filename=name, feature_version=(3, 11))

    def test_r4_runtime_wire_NIXL_compute_cleanup_all_byte_identical(self):
        frozen = ROOT.parents[1] / "qwen-real-model-source-detached-kernel-20261130-r4.tar.gz"
        self.assertEqual(audit.sha(frozen.read_bytes()), "c7c7907ded152d221d91150e8bdf30ddb79fa5e5806bbd2d4aaa3feb2c110c30")
        changed = {"README.md", "payload-manifest.json", "qwen_loaded_import_gate_r4.py", "inspect_qwen_candidate_kernel.py"}
        with tarfile.open(frozen) as tf:
            self.assertEqual({m.name for m in tf.getmembers()}, {p.relative_to(self.payload).as_posix()
                             for p in self.payload.rglob("*") if p.is_file()})
            for member in tf.getmembers():
                if member.name not in changed:
                    self.assertEqual(tf.extractfile(member).read(), (self.payload / member.name).read_bytes(), member.name)
        self.assertTrue(self.manifest["reused_r4_runtime_unchanged"])
        self.assertEqual(self.manifest["wire_protocol_revision"], "qwen_model_source_candidate_r4_detached_kernel")

    def test_manifest_policy_exact_profile_deadlines_budget_and_no_GPU_claims(self):
        m = self.manifest
        self.assertEqual(m["package_revision"], startup.PACKAGE_REVISION)
        self.assertEqual(m["kernel_source_profile"], gate.PATCHED_PROFILE)
        self.assertEqual(m["kernel_source_sha256"], gate.EXPECTED)
        self.assertEqual(m["kernel_patch_sha256"], gate.PATCH_PROVENANCE)
        self.assertTrue(m["kernel_profile_provenance"]["all_other_config_AST_unchanged"])
        self.assertEqual((m["maximum_GPU_demand"], m["maximum_engine_loads"], m["additional_GPU_Actors_for_transfer"]), (2, 1, 0))
        self.assertEqual((m["pg_ready_timeout_s"], m["kernel_RPC_timeout_s"], m["kernel_utility_timeout_s"]), (600, 180, 150))
        self.assertEqual((m["kernel_rtol"], m["kernel_atol"]), (.02, .002))
        self.assertEqual(m["explicit_kernel_buffer_budget_bytes"], 32 * 1024**2)
        self.assertIsNone(m["worker_registration_default_max_wait_s"])
        self.assertFalse(m["formal_ready"] or m["job_submitted"] or m["candidate_model_binding"] or m["automatic_retry"])

    def test_extracted_r5_imports_bind_new_policy_and_correct_identity_no_runtime(self):
        self.child('''
import run_qwen_loaded_tensor_candidate as runner
import inspect_qwen_candidate_kernel as gate
import qwen_candidate_kernel_probe as helper
import qwen_loaded_tensor_protocol_r4 as protocol
assert helper.source_gate is gate and protocol.kernel_sources is gate and runner.kernel_sources is gate
assert runner.verify_payload()
assert runner.protocol()['package_revision'] == 'qwen_model_source_candidate_r5_reviewed_sparse_config'
assert runner.protocol()['kernel_RPC_timeout_s'] == 180
assert gate.EXPECTED[gate.CONFIG_FILE].startswith('742f8ead')
assert runner.main(['--dry-run', '--metadata-report', '/unused', '--output-dir', '/unused']) == 0
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
''')

    def test_Head_source_check_accepts_complete_profile_not_arbitrary_observed_sha(self):
        from test_qwen_startup_closure_r3 import source_fixture
        contract = json.loads((self.payload / startup.CONTRACT_FILE).read_text())
        installed = self.root / "explicit-CPU-synthetic-import-sites"
        source_fixture(installed, contract)
        for name in gate.EXPECTED:
            raw = upstream(name)
            if name == gate.CONFIG_FILE:
                raw = audit.apply_file_hunks(raw,
                    (ROOT / "sllm_store/vllm_patch/runtime_sparse_a2a.patch").read_bytes(), name)
            p = installed / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        self.child(f'''
from pathlib import Path
import qwen_loaded_import_gate_r4 as startup
import inspect_qwen_candidate_kernel as gate
startup.package_root = lambda name: Path({str(installed)!r})
r = startup.inspect()
assert r['module_count'] == 21 and r['isolated_constructor']['fence_phase'] == 'open'
gate.package_root = lambda name: Path({str(installed)!r})
gate.version = lambda name: '0.11.2'
report = gate.inspect()
gate.require_installed(report)
assert report['matched_source_profile'] == gate.PATCHED_PROFILE
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
''')

    def test_standalone_packager_no_PYTHONPATH_site_or_runtime_imports(self):
        environment = {k: v for k, v in os.environ.items() if k in ("PATH", "LANG", "LC_ALL")}
        child = subprocess.run(["/usr/bin/python3", "-S", str(ROOT / "scripts/package_qwen_loaded_tensor_candidate_r5.py"),
            "--output", str(self.root / "standalone.tar.gz")], cwd=self.root, env=environment,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
        self.assertEqual(json.loads(child.stdout)["package_revision"], startup.PACKAGE_REVISION)

    def test_provenance_drift_blocks_packaging_before_archive_creation(self):
        contract = startup.load_contract(ROOT / "deploy/cscc-ray")
        for fn, value in (("apply_file_hunks", b"# unreviewed config\n"), ("sha", "wrong")):
            with self.subTest(fn=fn), patch.object(audit, fn, return_value=value):
                with self.assertRaises(RuntimeError): builder.verify_kernel_profile_provenance(contract)


if __name__ == "__main__":
    unittest.main()
