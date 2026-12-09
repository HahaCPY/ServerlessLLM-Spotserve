"""CPU-only r1 failure reproduction and r2 dependency/runtime boundary checks."""

import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "deploy/cscc-ray"), str(ROOT / "scripts")]
import qwen_loaded_import_gate as gate
import run_qwen_loaded_tensor_candidate as r1
import run_qwen_loaded_tensor_candidate_r2 as r2
import test_qwen_loaded_tensor_candidate as original_tests
from package_qwen_loaded_tensor_candidate_r2 import package
from test_qwen_layout_source_profiles import PIN, apply_reviewed_file_hunks


class ImportFixTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "r2.tar.gz"
        self.report = package(self.archive)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        with tarfile.open(self.archive) as tf:
            self.assertTrue(all(m.isfile() and not Path(m.name).is_absolute()
                                and ".." not in Path(m.name).parts for m in tf.getmembers()))
            tf.extractall(self.payload, filter="data")
        self.manifest = json.loads((self.payload / "payload-manifest.json").read_text())

    def run_python(self, code, no_site=False, expected=0):
        result = subprocess.run([sys.executable, *(["-S"] if no_site else []), "-c", code],
                                cwd=self.payload, capture_output=True, text=True, timeout=40)
        self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
        return result

    def test_r1_shadow_reproduces_missing_module_despite_external_copy(self):
        frozen = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-20261129-r1.tar.gz"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                         "50dc99c17db205332406297b5b8ebd0cc926c09f33b1e9c36baafb9e727ffcc5")
        root = self.root / "r1"
        root.mkdir()
        with tarfile.open(frozen) as tf:
            tf.extractall(root, filter="data")
        self.run_python(f'''
import sys, importlib.util, importlib.machinery
sys.path[:0] = [{str(root)!r}, {str(ROOT)!r}]
import sllm
assert sllm.__file__ == {str(root / 'sllm/__init__.py')!r}
assert importlib.util.find_spec({gate.MODULE!r}) is None
assert importlib.machinery.PathFinder.find_spec({gate.MODULE!r}, [{str(ROOT / 'sllm')!r}])
try:
    from sllm.vllm_expert_remap import record_all_to_all_collective
except ModuleNotFoundError as e:
    assert e.name == {gate.MODULE!r}
else:
    raise AssertionError('r1 failure not reproduced')
''', no_site=True)

    def test_manifest_integrity_and_entire_dependency_is_unchanged(self):
        self.assertEqual(len(self.manifest["sha256"]), 26)
        self.assertEqual(self.manifest["package_revision"], gate.PACKAGE_REVISION)
        self.assertEqual(self.manifest["revision"], r1.loaded.REVISION)
        for name, checksum in self.manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((self.payload / name).read_bytes()).hexdigest(), checksum)
        self.assertEqual((self.payload / gate.MEMBER).read_bytes(), (ROOT / gate.MEMBER).read_bytes())
        self.assertEqual(self.manifest["maximum_GPU_demand"], 2)
        self.assertEqual(self.manifest["additional_GPU_Actors_for_transfer"], 0)
        self.assertEqual(self.manifest["pg_ready_timeout_s"], 600)
        self.assertIsNone(self.manifest["worker_registration_default_max_wait_s"])
        self.assertFalse(self.manifest["candidate_model_binding"] or self.manifest["formal_ready"])
        with self.assertRaises(FileExistsError):
            package(self.archive)

    def test_all_other_frozen_r1_payload_members_unchanged(self):
        frozen = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-20261129-r1.tar.gz"
        with tarfile.open(frozen) as tf:
            for member in tf.getmembers():
                if member.name not in ("README.md", "payload-manifest.json",
                                       "run_qwen_loaded_tensor_candidate.py"):
                    self.assertEqual((self.payload / member.name).read_bytes(),
                                     tf.extractfile(member).read(), member.name)

    def test_gate_works_without_torch_ray_vllm_nixl_and_no_site_dryrun(self):
        self.run_python('''
import sys, json
import qwen_loaded_import_gate as gate
r = gate.inspect()
assert r['status'] == 'passed_pinned_runtime_dependency_source_only'
assert all(r['required_API_definitions'].values())
assert not any(n in sys.modules for n in ('torch', 'ray', 'vllm', 'nixl'))
import run_qwen_loaded_tensor_candidate as runner
assert runner.verify_payload()
assert runner.main(['--dry-run', '--metadata-report', '/unused', '--output-dir', '/unused']) == 0
assert not any(n in sys.modules for n in ('torch', 'ray', 'vllm', 'nixl'))
''', no_site=True)

    def test_gate_missing_file_and_tampered_hash_fail_closed_with_saved_evidence(self):
        for mode in ("missing", "tamper"):
            path = self.payload / gate.MEMBER
            path.write_bytes((ROOT / gate.MEMBER).read_bytes())
            if mode == "missing":
                path.unlink()
            else:
                path.write_bytes(path.read_bytes() + b"\n# tampered\n")
            self.run_python('''
import qwen_loaded_import_gate as gate
report = {}
try:
    gate.inspect(on_report=report.update)
except RuntimeError:
    assert report['status'] == 'blocked_runtime_dependency' and report['error']
else:
    raise AssertionError('gate should block')
''', no_site=True)

    def test_unexpected_image_origin_rejected_even_with_correct_payload_bytes(self):
        self.run_python(f'''
import sys
sys.path.insert(0, {str(ROOT)!r})
import qwen_loaded_import_gate as gate
try:
    gate.inspect()
except RuntimeError as e:
    assert 'not_resolved_from_verified_payload' in str(e)
else:
    raise AssertionError('external module incorrectly accepted')
''', no_site=True)

    def test_old_manifest_or_missing_pin_rejected(self):
        for key in ("package_revision", "sha256"):
            manifest = dict(self.manifest)
            manifest.pop(key)
            (self.payload / "payload-manifest.json").write_text(json.dumps(manifest))
            self.run_python('''
import qwen_loaded_import_gate as gate
try:
    gate.inspect()
except RuntimeError:
    pass
else:
    raise AssertionError('manifest must block')
''', no_site=True)

    def test_missing_API_rejected_even_if_test_pin_matches(self):
        self.run_python('''
import hashlib, json
from pathlib import Path
import qwen_loaded_import_gate as gate
p = Path(gate.MEMBER)
p.write_text('def record_all_to_all_collective(): pass\\n')
gate.EXPECTED_SHA256 = hashlib.sha256(p.read_bytes()).hexdigest()
m = json.loads(Path('payload-manifest.json').read_text())
m['sha256'][gate.MEMBER] = gate.EXPECTED_SHA256
Path('payload-manifest.json').write_text(json.dumps(m))
try:
    gate.inspect()
except RuntimeError as e:
    assert 'required_API_missing' in str(e)
else:
    raise AssertionError('API must block')
''', no_site=True)

    def test_actual_reviewed_dispatch_combine_import_real_module_trace_off_and_on(self):
        name = "distributed/device_communicators/cuda_communicator.py"
        upstream = subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
                                            "show", PIN + ":vllm/" + name])
        raw = apply_reviewed_file_hunks(upstream, name, "runtime_moe_metadata.patch")
        cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef)
                   and n.name == "CudaCommunicator")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("dispatch", "combine")]
        self.assertEqual(len(methods), 2)
        code = "from __future__ import annotations\n" + "\n".join(ast.unparse(n) for n in methods)
        self.run_python(f'''
import os, importlib, sys
import torch
import torch.distributed as dist
torch.cuda._lazy_init = lambda: (_ for _ in ()).throw(AssertionError('CUDA forbidden'))
dist.init_process_group = lambda *a, **k: (_ for _ in ()).throw(AssertionError('distributed forbidden'))
import qwen_loaded_import_gate as gate
gate.inspect()
m = importlib.import_module(gate.MODULE)
assert all(callable(getattr(m, n)) for n in gate.REQUIRED_APIS)
assert not dist.is_initialized()
assert not any(n in sys.modules for n in ('ray', 'vllm', 'nixl'))
ns = {{}}
exec({code!r}, ns)
class Manager:
    internode = False
    def dispatch(self, h, r, sequence):
        return h + 1, r + 2
    def combine(self, h, sequence):
        return h + 3
class CPUCommunicator:
    all2all_manager = Manager()
owner = CPUCommunicator()
h, r = torch.zeros(2), torch.zeros(3)
for enabled in (False, True):
    os.environ['VLLM_SPOTSERVE_A2A_TRACE'] = '1' if enabled else '0'
    m.reset_all_to_all_counters()
    out, router = ns['dispatch'](owner, h, r)
    result = ns['combine'](owner, out)
    assert torch.equal(result, h + 4) and torch.equal(router, r + 2)
    counts = m.get_all_to_all_counters()
    assert counts['collective_calls'] == (2 if enabled else 0)
    assert counts['observed_input_bytes'] == (28 if enabled else 0)
    assert counts['observed_output_bytes'] == (28 if enabled else 0)
''')

    def test_all_patch_sllm_import_APIs_are_included(self):
        raw = (ROOT / "sllm_store/vllm_patch/runtime_moe_metadata.patch").read_text()
        imports = []
        for line in raw.splitlines():
            if line.startswith("+") and "from sllm." in line:
                node = ast.parse(line[1:].strip()).body[0]
                self.assertEqual(node.module, gate.MODULE)
                imports.extend(n.name for n in node.names)
        self.assertEqual(set(imports), set(gate.REQUIRED_APIS))


class RunnerIsolationTests(unittest.TestCase):
    def test_main_gate_failure_saves_reason_without_Ray_or_model_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def blocked(**kw):
                kw["on_report"](dict(status="blocked_runtime_dependency", error="missing module"))
                raise RuntimeError("missing module")
            with patch.object(r2, "PERSONAL_RESULTS", root), \
                    patch.object(r2, "verify_payload", return_value={}), \
                    patch.object(gate, "inspect", side_effect=blocked), \
                    patch.object(r2, "load_metadata") as model, \
                    patch.dict(sys.modules, {"ray": None}), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = r2.main(["--metadata-report", "/unused", "--output-dir", str(root / "result"),
                                "--expected-head-node-id", "approved"])
                model.assert_not_called()
            self.assertEqual(code, 2)
            state = json.loads((root / "result/qwen-loaded-candidate-state.json").read_text())
            self.assertEqual(state["failure_phase"], "installed_Head_source_gate")
            self.assertEqual(state["head_loader_source_report"]["runtime_import_gate"]["error"],
                             "missing module")
            self.assertFalse(state["native_model_load_verified"] or state["READ_may_be_active"])
            self.assertEqual(state["package_revision"], gate.PACKAGE_REVISION)

    def test_transfer_wait_cleanup_and_actor_functions_AST_identical(self):
        def functions(path):
            tree = ast.parse(path.read_bytes())
            return {n.name: ast.dump(n, include_attributes=False) for n in tree.body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        left = functions(Path(r1.__file__))
        right = functions(Path(r2.__file__))
        for name in left:
            if name not in ("protocol", "verify_payload", "source_check"):
                self.assertEqual(left[name], right[name], name)

    def test_head_and_probe_fail_before_loader_when_dependency_gate_blocks(self):
        for probe in (False, True):
            saved = {}
            with patch.object(gate, "inspect", side_effect=RuntimeError("dependency missing")), \
                    patch.object(r2.sources, "inspect") as loader, \
                    patch.object(r2, "write_json", side_effect=lambda p, r: saved.update(r)):
                with self.assertRaisesRegex(RuntimeError, "dependency missing"):
                    if probe:
                        object.__new__(r2.Probe).inspect("model", "metadata", "epoch", 0, "/result")
                    else:
                        r2.source_check(on_report=saved.update)
                loader.assert_not_called()
            self.assertIn("runtime_import_gate", saved)

    def test_successful_dependency_report_persisted_without_relaxing_loader_gate(self):
        from test_qwen_ep2_layout_probe import source_report
        for valid in (False, True):
            saved = {}
            with patch.object(gate, "inspect", side_effect=lambda **kw:
                              kw["on_report"]({"status": "source_only"})), \
                    patch.object(r2.sources, "inspect", return_value=source_report()), \
                    patch.object(r2.sources, "installed_profile_matches", return_value=valid):
                if valid:
                    r2.source_check(saved.update)
                else:
                    with self.assertRaisesRegex(RuntimeError, "source_gate_blocked"):
                        r2.source_check(saved.update)
            self.assertEqual(saved["runtime_import_gate"]["status"], "source_only")


class R2LifecycleTests(original_tests.LifecycleTests):
    """Replay existing real CPU model-view + FakeRay/NIXL lifecycle through r2."""
    def setUp(self):
        replacement = patch.object(original_tests, "runner", r2)
        replacement.start()
        self.addCleanup(replacement.stop)


if __name__ == "__main__":
    unittest.main()
