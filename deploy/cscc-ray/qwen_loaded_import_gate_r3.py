"""Read-only reviewed import-closure + isolated CPU Coordinator constructor gate.

No Image patching, local Ray runtime, GPU allocation, sockets or model load.
The constructor probe executes the checked actual initializer AST, with only
ZMQ Context/process-title side effects replaced; all sllm classes are REAL.
This is not an actual Coordinator network handshake or native engine test.
"""

import argparse
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    # -I -S deliberately removes cwd/PYTHONPATH/site; add only this payload.
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen_startup_dependency_audit as audit
from inspect_qwen_runtime_contract import package_root

PACKAGE_REVISION = "qwen_model_source_candidate_r3_reviewed_startup_closure"
CONTRACT_FILE = "qwen_loaded_startup_contract_r3.json"
CONTRACT_SHA256 = "2ed60aeee9af1b7370b7cbb266fffde9ed0a1d6f5183eefbe6fe16aa35889ba0"
SUCCESS = "passed_reviewed_dependency_closure_and_isolated_constructor_only"


def load_contract(root):
    path = root / CONTRACT_FILE
    if path.is_symlink() or audit.sha(path.read_bytes()) != CONTRACT_SHA256:
        raise RuntimeError("startup_contract_hash_mismatch")
    contract = json.loads(path.read_bytes())
    if contract.get("schema") != 1 or len(contract.get("modules", {})) != 21:
        raise RuntimeError("reviewed_startup_contract_required")
    return contract


def payload_audit(root, contract):
    manifest = json.loads((root / "payload-manifest.json").read_text())
    if (manifest.get("package_revision") != PACKAGE_REVISION
            or manifest.get("startup_dependency_contract_sha256") != CONTRACT_SHA256):
        raise RuntimeError("wrong_startup_payload_revision_or_contract")
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        path = root / name
        if path.is_symlink() or path.resolve() != path or path.read_bytes() != (
                b'"""Isolated canary payload; no serving initialization."""\n'):
            raise RuntimeError("isolated_payload_initializer_required:" + name)
    result = {}
    for name, expected in contract["modules"].items():
        relative = audit.module_path(name)
        if expected["path"] != relative or manifest["sha256"].get(relative) != expected["sha256"]:
            raise RuntimeError("startup_module_manifest_pin_mismatch:" + name)
        path = root / relative
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise RuntimeError("startup_module_missing_or_symlink:" + name)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != path:
            raise RuntimeError("startup_module_not_from_verified_payload:" + name)
        raw = path.read_bytes()
        if audit.sha(raw) != expected["sha256"]:
            raise RuntimeError("startup_module_hash_mismatch:" + name)
        tree = ast.parse(raw)
        if (sorted(audit.exports(tree)) != expected["exports"]
                or audit.internal_imports(tree, name) != expected["imports"]):
            raise RuntimeError("startup_module_API_or_import_graph_mismatch:" + name)
        for edge in expected["imports"]:
            if (edge["module"] not in contract["modules"] or not set(edge["names"]) <= set(
                    contract["modules"][edge["module"]]["exports"])):
                raise RuntimeError("startup_dependency_closure_incomplete:" + name)
        result[name] = dict(origin=str(path), sha256=expected["sha256"])
    return result


def installed_audit(vllm_root, contract):
    result = {}
    for relative in contract["installed_vllm_audit_targets"]:
        path = vllm_root / relative
        if (path.is_symlink() or not path.is_file()
                or not path.resolve().is_relative_to(vllm_root.resolve())):
            raise RuntimeError("installed_startup_source_missing_or_symlink:" + relative)
        raw = path.read_bytes()
        fullname = "vllm." + relative[:-3].replace("/", ".")
        imports = audit.internal_imports(ast.parse(raw), fullname)
        for edge in imports:
            known = contract["modules"].get(edge["module"])
            missing = edge["names"] if known is None else sorted(
                set(edge["names"]) - set(known["exports"]))
            if known is None or missing:
                raise RuntimeError("unreviewed_installed_sllm_dependency:" + relative + ":"
                                   + edge["module"] + ":" + ",".join(missing))
        result[relative] = dict(sha256=audit.sha(raw), sllm_imports=imports)
    coordinator = vllm_root / "v1/engine/coordinator.py"
    checked_constructor(coordinator, contract)
    return result


def checked_constructor(path, contract):
    state, constructor = audit.coordinator_ASTs(path.read_bytes())
    for node, key in ((constructor, "coordinator_constructor_AST_sha256"),
                      (state, "coordinator_engine_state_AST_sha256")):
        if audit.AST_sha(node) != contract[key]:
            raise RuntimeError("unreviewed_installed_Coordinator_AST:" + key)
    return state, constructor


def coordinator_probe(root, path):
    """Run in -I -S child. No stubs replace sllm imports/classes/functions."""
    contract = load_contract(root)
    payload_audit(root, contract)
    state, constructor = checked_constructor(path, contract)
    class CPUContext:
        def term(self):
            pass
    namespace = dict(zmq=SimpleNamespace(Context=CPUContext), set_process_title=lambda _: None)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), state, constructor], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    owner = SimpleNamespace()
    namespace["__init__"](owner, engine_count=2)
    fence = owner._spotserve_context_fence
    if (type(fence).__name__ != "CoordinatorIdleTailFence" or fence.phase != "open"
            or fence.active is not None or fence.error is not None or len(owner.engines) != 2):
        raise RuntimeError("isolated_Coordinator_initial_state_invalid")
    forbidden = [n for n in ("torch", "ray", "vllm", "nixl") if n in sys.modules]
    if forbidden:
        raise RuntimeError("isolated_constructor_imported_runtime:" + ",".join(forbidden))
    if any("CSCC" in name or name == "RAY_JOB_HEADERS" for name in os.environ):
        raise RuntimeError("credentials_must_not_be_passed_to_constructor_probe")
    owner.ctx.term()
    return dict(status="passed_isolated_real_sllm_constructor_only", engine_count=2,
                final_fence_class=type(fence).__module__ + "." + type(fence).__name__,
                fence_phase=fence.phase, sllm_classes_replaced=False,
                ZMQ_context_and_process_title="CPU_probe_substitutes_no_sockets",
                actual_Coordinator_process_or_handshake_verified=False, GPU_requests_added=False)


def inspect(root=None, on_report=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    report = dict(status="blocked_reviewed_startup_dependencies", formal_ready=False,
        GPU_requests_added=False, native_engine_startup_verified=False,
        scope="reviewed_import_closure_and_CPU_constructor_not_CUDA_NIXL_or_full_Image_proof")
    try:
        contract = load_contract(root)
        report["contract_sha256"] = CONTRACT_SHA256
        report["modules"] = payload_audit(root, contract)
        report["module_count"] = len(report["modules"])
        vllm_root = package_root("vllm")
        if vllm_root is None:
            raise RuntimeError("installed_vllm_source_required_for_startup_audit")
        report["installed_vllm_sources"] = installed_audit(vllm_root, contract)
        child_env = {k: v for k, v in os.environ.items()
                     if k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "SYSTEMROOT")}
        command = [sys.executable, "-I", "-S", str(root / "qwen_loaded_import_gate_r3.py"),
                   "--coordinator-probe", "--coordinator-source", str(vllm_root / "v1/engine/coordinator.py")]
        child = subprocess.run(command, env=child_env, cwd=root, capture_output=True,
                               text=True, timeout=20, check=False)
        if child.returncode:
            report["constructor_probe_error"] = child.stderr[-6000:]
            raise RuntimeError("isolated_Coordinator_constructor_failed")
        report["isolated_constructor"] = json.loads(child.stdout)
        if report["isolated_constructor"].get("status") != "passed_isolated_real_sllm_constructor_only":
            raise RuntimeError("isolated_Coordinator_probe_not_acknowledged")
        report["status"] = SUCCESS
        return report
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if on_report is not None:
            on_report(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coordinator-probe", action="store_true", required=True)
    parser.add_argument("--coordinator-source", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(coordinator_probe(Path(__file__).resolve().parent, args.coordinator_source)))
    except Exception as exc:
        print(type(exc).__name__ + ": " + str(exc), file=sys.stderr)
        raise SystemExit(1)
