"""CPU-only frozen r2 failure, r3 closure, actual constructor AST and lifecycle.

Only the Coordinator source is reconstructed exactly. Other vLLM source files
are explicitly synthetic import-site fixtures, NOT a full Image reconstruction.
"""

import ast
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
import qwen_startup_dependency_audit as audit
import qwen_loaded_import_gate_r3 as gate
import run_qwen_loaded_tensor_candidate_r2 as r2
import run_qwen_loaded_tensor_candidate_r3 as r3
import test_qwen_loaded_tensor_candidate as original_tests
import test_qwen_loaded_import_fix as original_gate_tests
from package_qwen_loaded_tensor_candidate_r3 import package


def source_fixture(root, contract):
    """Static import scanner fixtures; never execute these synthetic modules."""
    for name in contract["installed_vllm_audit_targets"]:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# CPU static import-site fixture; NOT actual Image source\n")
    for patch_name in audit.PATCHES:
        target = None
        for line in (ROOT / "sllm_store/vllm_patch" / patch_name).read_text().splitlines():
            if line.startswith("+++ b/vllm/"):
                target = line[len("+++ b/vllm/"):]
            elif (target is not None and line.startswith("+") and not line.startswith("+++")
                  and line[1:].strip().startswith(("from sllm.", "import sllm."))):
                path = root / target
                path.write_text(path.read_text() + line[1:].strip() + "\n")
    (root / "v1/engine/coordinator.py").write_bytes(audit.coordinator_source(ROOT))


class StartupClosureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen-r3-tests-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.archive = self.root / "r3.tar.gz"
        self.packaged = package(self.archive)
        self.payload = self.root / "payload"
        self.payload.mkdir()
        with tarfile.open(self.archive) as tf:
            self.assertTrue(all(m.isfile() and not Path(m.name).is_absolute()
                                and ".." not in Path(m.name).parts for m in tf.getmembers()))
            tf.extractall(self.payload, filter="data")
        self.contract = json.loads((self.payload / gate.CONTRACT_FILE).read_text())
        self.manifest = json.loads((self.payload / "payload-manifest.json").read_text())
        self.installed = self.root / "synthetic-import-site-fixtures"
        source_fixture(self.installed, self.contract)
        self.coordinator = self.installed / "v1/engine/coordinator.py"

    def python(self, code, python=None, site=False):
        code = "import sys; sys.path.insert(0, " + repr(str(self.payload)) + ")\n" + code
        child_env = {k: v for k, v in os.environ.items()
                     if k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH")}
        result = subprocess.run([python or sys.executable, "-I", *([] if site else ["-S"]),
                                 "-c", code], cwd=self.payload, env=child_env,
                                capture_output=True, text=True, timeout=40)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def gate_code(self):
        return f'''
from pathlib import Path
import qwen_loaded_import_gate_r3 as gate
gate.package_root = lambda name: Path({str(self.installed)!r})
'''

    def test_manifest_hashes_complete_closure_no_overwrite_and_Python311_grammar(self):
        self.assertEqual(self.packaged["member_count"], 47)
        self.assertEqual(len(self.manifest["sha256"]), 46)
        self.assertEqual(len(self.contract["modules"]), 21)
        self.assertEqual(len(self.contract["patch_sha256"]), 16)
        self.assertEqual(len(self.contract["installed_vllm_audit_targets"]), 23)
        for name, checksum in self.manifest["sha256"].items():
            data = (self.payload / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), checksum)
            if name.endswith(".py"):
                ast.parse(data, filename=name, feature_version=(3, 11))
        self.assertEqual(self.manifest["package_revision"], gate.PACKAGE_REVISION)
        self.assertEqual(self.manifest["engine_startup_timeout_s"], 1800)
        self.assertEqual(self.manifest["pg_ready_timeout_s"], 600)
        self.assertIsNone(self.manifest["worker_registration_default_max_wait_s"])
        self.assertFalse(self.manifest["candidate_model_binding"] or self.manifest["formal_ready"])
        with self.assertRaises(FileExistsError):
            package(self.archive)

    def test_all_existing_sllm_bytes_unchanged_and_absolute_relative_import_graph_closed(self):
        for name, row in self.contract["modules"].items():
            self.assertEqual((self.payload / row["path"]).read_bytes(), (ROOT / row["path"]).read_bytes())
            for edge in row["imports"]:
                self.assertIn(edge["module"], self.contract["modules"])
                self.assertTrue(set(edge["names"]) <= set(self.contract["modules"][edge["module"]]["exports"]))
        adapter = self.contract["modules"]["sllm.spot.frozen_weight_stage_adapter"]
        self.assertIn("sllm.spot.retained_ep_adapter", {r["module"] for r in adapter["imports"]})

    def test_frozen_r2_gate_passes_but_both_Coordinator_imports_fail_without_GPU(self):
        frozen = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-importfix-20261129-r2.tar.gz"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                         "0d60261c74fa6c73bef3afef81560f8f548ad00db2e6943d313a9102ce5c3042")
        old = self.root / "r2"
        old.mkdir()
        with tarfile.open(frozen) as tf:
            tf.extractall(old, filter="data")
        self.python(f'''
sys.path.insert(0, {str(old)!r})
import importlib
import qwen_loaded_import_gate as old_gate
assert old_gate.inspect()['status'] == 'passed_pinned_runtime_dependency_source_only'
for name in ('sllm.vllm_context_fence', 'sllm.vllm_coordinator_idle_tail'):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as e:
        assert e.name == name
    else:
        raise AssertionError('frozen r2 unexpectedly contains dependency')
assert not any(n in sys.modules for n in ('torch', 'ray', 'vllm', 'nixl'))
''')

    def test_full_gate_with_actual_constructor_and_synthetic_import_sites_no_runtime(self):
        result = self.python(self.gate_code() + '''
import json, os
os.environ['RAY_JOB_HEADERS'] = 'MUST_NOT_REACH_CHILD'
os.environ['CSCC_API_KEY'] = 'MUST_NOT_REACH_CHILD'
report = gate.inspect()
assert report['status'] == gate.SUCCESS
assert report['module_count'] == 21
assert len(report['installed_vllm_sources']) == 23
assert report['isolated_constructor']['final_fence_class'].endswith('.CoordinatorIdleTailFence')
assert not report['isolated_constructor']['sllm_classes_replaced']
assert not report['native_engine_startup_verified'] or report['GPU_requests_added']
assert not any(n in sys.modules for n in ('torch', 'ray', 'vllm', 'nixl'))
print(json.dumps(report))
''')
        self.assertNotIn("MUST_NOT_REACH_CHILD", result.stdout + result.stderr)

    def test_missing_Coordinator_idle_tail_relative_or_sparse_dependency_blocks(self):
        for name in ("sllm.vllm_context_fence", "sllm.vllm_coordinator_idle_tail",
                     "sllm.spot.retained_ep_adapter", "sllm.vllm_sparse_a2a"):
            path = self.payload / self.contract["modules"][name]["path"]
            raw = path.read_bytes()
            path.unlink()
            try:
                self.python(self.gate_code() + '''
saved = {}
try:
    gate.inspect(on_report=saved.update)
except RuntimeError as e:
    assert 'missing_or_symlink' in str(e)
    assert saved['error'] and saved['status'] == 'blocked_reviewed_startup_dependencies'
else:
    raise AssertionError('missing dependency accepted')
''')
            finally:
                path.write_bytes(raw)

    def test_dependency_hash_tamper_and_wrong_resolution_block(self):
        path = self.payload / "sllm/vllm_context_fence.py"
        path.write_bytes(path.read_bytes() + b"\n# unreviewed\n")
        self.python(self.gate_code() + '''
try:
    gate.inspect()
except RuntimeError as e:
    assert 'startup_module_hash_mismatch' in str(e)
else:
    raise AssertionError('tampered dependency accepted')
''')
        path.write_bytes((ROOT / "sllm/vllm_context_fence.py").read_bytes())
        self.python(self.gate_code() + f'''
sys.path.insert(0, {str(ROOT)!r})
try:
    gate.inspect()
except RuntimeError as e:
    assert 'not_from_verified_payload' in str(e)
else:
    raise AssertionError('Image/repo fallback accepted')
''')

    def test_actual_Image_unknown_module_or_API_blocks_before_child(self):
        path = self.installed / "v1/engine/core.py"
        raw = path.read_bytes()
        for code, expected in (("from sllm.new_unreviewed_hook import missing", "new_unreviewed_hook"),
                               ("from sllm.vllm_context_fence import new_API", "new_API")):
            path.write_bytes(raw + (code + "\n").encode())
            self.python(self.gate_code() + f'''
gate.subprocess.run = lambda *a, **k: (_ for _ in ()).throw(AssertionError('must stop before child'))
try:
    gate.inspect()
except RuntimeError as e:
    assert 'unreviewed_installed_sllm_dependency' in str(e) and {expected!r} in str(e)
else:
    raise AssertionError('unreviewed Image dependency accepted')
''')

    def test_unreviewed_constructor_missing_source_and_child_timeout_fail_closed(self):
        raw = self.coordinator.read_bytes()
        self.coordinator.write_bytes(raw.replace(b"set_process_title(\"DPCoordinator\")",
                                                b"set_process_title(\"UNREVIEWED\")"))
        self.python(self.gate_code() + '''
try:
    gate.inspect()
except RuntimeError as e:
    assert 'unreviewed_installed_Coordinator_AST' in str(e)
else:
    raise AssertionError('unreviewed constructor accepted')
''')
        self.coordinator.write_bytes(raw)
        self.python(self.gate_code() + '''
import subprocess
def timeout(*a, **k):
    assert k['timeout'] == 20
    raise subprocess.TimeoutExpired('isolated probe', 20)
gate.subprocess.run = timeout
saved = {}
try:
    gate.inspect(on_report=saved.update)
except subprocess.TimeoutExpired:
    assert 'TimeoutExpired' in saved['error']
else:
    raise AssertionError('unbounded child wait')
''')
        self.coordinator.unlink()
        self.python(self.gate_code() + '''
try:
    gate.inspect()
except RuntimeError as e:
    assert 'installed_startup_source_missing' in str(e)
else:
    raise AssertionError('missing installed source accepted')
''')

    def test_child_error_or_nonacknowledgement_is_not_success(self):
        for code in ("SimpleNamespace(returncode=1, stderr='CPU fixture child failure', stdout='')",
                     "SimpleNamespace(returncode=0, stderr='', stdout='{}')"):
            self.python(self.gate_code() + f'''
from types import SimpleNamespace
gate.subprocess.run = lambda *a, **k: {code}
saved = {{}}
try:
    gate.inspect(on_report=saved.update)
except RuntimeError:
    assert saved['status'] == 'blocked_reviewed_startup_dependencies'
else:
    raise AssertionError('child failure incorrectly passed')
''')

    def test_contract_tamper_and_wrong_manifest_revision_rejected(self):
        path = self.payload / gate.CONTRACT_FILE
        raw = path.read_bytes()
        path.write_bytes(raw + b"\n")
        self.python(self.gate_code() + '''
try:
    gate.inspect()
except RuntimeError as e:
    assert 'contract_hash_mismatch' in str(e)
else:
    raise AssertionError('contract tamper accepted')
''')
        path.write_bytes(raw)
        manifest = dict(self.manifest, package_revision="r2")
        (self.payload / "payload-manifest.json").write_text(json.dumps(manifest))
        self.python(self.gate_code() + '''
try:
    gate.inspect()
except RuntimeError as e:
    assert 'wrong_startup_payload_revision' in str(e)
else:
    raise AssertionError('old revision accepted')
''')

    def test_cross_Python_constructor_probe_and_stable_AST_fingerprint(self):
        program = self.gate_code() + f'''
import json
contract = gate.load_contract(Path({str(self.payload)!r}))
gate.checked_constructor(Path({str(self.coordinator)!r}), contract)
result = gate.inspect()
assert result['isolated_constructor']['fence_phase'] == 'open'
print(json.dumps(dict(version=sys.version_info[:2], constructor=contract['coordinator_constructor_AST_sha256'])))
'''
        results = [json.loads(self.python(program, python=python).stdout)
                   for python in (sys.executable, "/usr/bin/python3")]
        self.assertEqual(results[0]["constructor"], results[1]["constructor"])
        self.assertNotEqual(results[0]["version"], results[1]["version"])

    def test_actual_full_module_import_and_required_API_values_CPU_torch_only(self):
        self.python('''
import importlib, json
from pathlib import Path
import torch
import torch.distributed as dist
torch.cuda._lazy_init = lambda: (_ for _ in ()).throw(AssertionError('CUDA forbidden'))
dist.init_process_group = lambda *a, **k: (_ for _ in ()).throw(AssertionError('distributed forbidden'))
import qwen_loaded_import_gate_r3 as gate
contract = gate.load_contract(Path.cwd())
for name in contract['modules']:
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve() == (Path.cwd() / contract['modules'][name]['path'])
for row in contract['patch_imports']:
    module = importlib.import_module(row['module'])
    assert all(callable(getattr(module, n)) for n in row['names'])
assert not dist.is_initialized()
assert not any(n in sys.modules for n in ('ray', 'vllm', 'nixl'))
''', site=True)

    def test_dryrun_integrity_no_runtime_and_old_r2_payload_unchanged_members(self):
        self.python('''
import json
import run_qwen_loaded_tensor_candidate as runner
assert runner.verify_payload()
assert runner.protocol()['package_revision'] == 'qwen_model_source_candidate_r3_reviewed_startup_closure'
assert runner.main(['--dry-run', '--metadata-report', '/unused', '--output-dir', '/unused']) == 0
assert not any(n in sys.modules for n in ('torch', 'ray', 'vllm', 'nixl'))
''')
        frozen = ROOT.parents[1] / "qwen-real-model-source-nixl-candidate-importfix-20261129-r2.tar.gz"
        with tarfile.open(frozen) as tf:
            for member in tf.getmembers():
                if member.name not in ("README.md", "payload-manifest.json",
                                       "run_qwen_loaded_tensor_candidate.py", "qwen_loaded_import_gate.py"):
                    self.assertEqual((self.payload / member.name).read_bytes(), tf.extractfile(member).read(), member.name)


class AuditUnitTests(unittest.TestCase):
    def test_runner_main_transfer_cleanup_classes_AST_unchanged(self):
        def funcs(path):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(path.read_bytes()).body
                    if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        self.assertEqual(funcs(Path(r2.__file__)), funcs(Path(r3.__file__)))

    def test_relative_imports_dynamic_imports_and_generic_type_params_fail_closed(self):
        rows = audit.internal_imports(ast.parse("from .model_context import ModelContextError"),
                                     "sllm.spot.adapter")
        self.assertEqual(rows, [dict(module="sllm.spot.model_context", names=["ModelContextError"])])
        for code in ("from sllm.spot.model_context import *", "importlib.import_module('sllm.unknown')"):
            with self.assertRaises(RuntimeError):
                audit.internal_imports(ast.parse(code), "sllm.spot.adapter")
        node = ast.parse("class C: pass").body[0]
        node._fields = (*node._fields, "type_params") if "type_params" not in node._fields else node._fields
        node.type_params = [ast.Name(id="T", ctx=ast.Load())]
        with self.assertRaisesRegex(RuntimeError, "generic"):
            audit.AST_sha(node)

    def test_reviewed_contract_rebuilt_exactly_and_packager_refuses_source_drift(self):
        contract = gate.load_contract(ROOT / "deploy/cscc-ray")
        self.assertEqual(audit.build_contract(ROOT, contract["roots"], []), contract)
        with patch.object(audit, "build_contract", return_value={}):
            with tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "must-not-exist.tar.gz"
                with self.assertRaisesRegex(RuntimeError, "contract_drift"):
                    package(output)
                self.assertFalse(output.exists())


class R3LifecycleTests(original_tests.LifecycleTests):
    """Actual CPU model views with explicitly FakeRay/NIXL, not GPU proof."""
    def setUp(self):
        replacement = patch.object(original_tests, "runner", r3)
        replacement.start()
        self.addCleanup(replacement.stop)


class R3PreModelGateIntegrationTests(original_gate_tests.RunnerIsolationTests):
    """Head/Probe/main persist failures before metadata, Ray or model access."""
    def setUp(self):
        for name, value in (("r2", r3), ("gate", gate)):
            replacement = patch.object(original_gate_tests, name, value)
            replacement.start()
            self.addCleanup(replacement.stop)


if __name__ == "__main__":
    unittest.main()
