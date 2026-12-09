"""Reuse reviewed r5 startup source/constructor checks, with a new payload identity."""

import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from types import SimpleNamespace

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import qwen_loaded_import_gate_r5 as reviewed

REVISION = "qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract"


def payload(root=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    manifest = json.loads((root / "payload-manifest.json").read_text())
    if (manifest.get("package_revision") != REVISION
            or manifest.get("entrypoint") != "run_qwen_ep2_ep4_peer_experiment.py"
            or manifest.get("startup_dependency_contract_sha256") != reviewed.CONTRACT_SHA256):
        raise RuntimeError("wrong_full_peer_experiment_payload")
    for name, expected in manifest["sha256"].items():
        path = root / name
        if (PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
                or path.is_symlink() or not path.resolve().is_relative_to(root)
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise RuntimeError("payload_member_integrity_failed:" + name)
    contract = reviewed.load_contract(root)
    for name, row in contract["modules"].items():
        relative = reviewed.audit.module_path(name)
        spec = importlib.util.find_spec(name)
        if (row["path"] != relative or manifest["sha256"].get(relative) != row["sha256"]
                or spec is None or Path(spec.origin).resolve() != root / relative):
            raise RuntimeError("reviewed_startup_module_identity_changed:" + name)
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        if (root / name).read_bytes() != b'"""Isolated canary payload; no serving initialization."""\n':
            raise RuntimeError("isolated_package_initializer_required")
    return manifest, contract


def constructor_probe(root, path):
    _, contract = payload(root)
    state, constructor = reviewed.checked_constructor(path, contract)
    class CPUContext:
        def term(self):
            pass
    namespace = dict(zmq=SimpleNamespace(Context=CPUContext), set_process_title=lambda _: None)
    tree = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), state, constructor], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), str(path), "exec"), namespace)
    for size in (2, 4):
        owner = SimpleNamespace()
        namespace["__init__"](owner, engine_count=size)
        fence = owner._spotserve_context_fence
        if type(fence).__name__ != "CoordinatorIdleTailFence" or fence.phase != "open" or len(owner.engines) != size:
            raise RuntimeError("reviewed_real_Coordinator_constructor_failed")
        owner.ctx.term()
    if any(name in sys.modules for name in ("torch", "vllm", "ray", "nixl")):
        raise RuntimeError("isolated_constructor_must_not_initialize_runtime")
    return dict(status="passed_isolated_constructor_only", EP_sizes=[2, 4], GPU_verified=False)


def inspect():
    root = Path(__file__).resolve().parent
    manifest, contract = payload(root)
    vllm = reviewed.package_root("vllm")
    if vllm is None:
        raise RuntimeError("installed_vllm_source_required")
    sources = reviewed.installed_audit(vllm, contract)
    from sllm.vllm_qwen_peer_loader import require_runtime_sources, PINS
    require_runtime_sources()
    environment = {k: v for k, v in os.environ.items()
                   if k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "SYSTEMROOT")}
    process = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).resolve()),
        "--constructor-probe", str(vllm / "v1/engine/coordinator.py")], env=environment,
        cwd=root, capture_output=True, text=True, timeout=20, check=False)
    if process.returncode:
        raise RuntimeError("isolated_constructor_failed:" + process.stderr[-4000:])
    return dict(status="passed_pinned_source_and_constructor_only",
        package_revision=manifest["package_revision"], pinned_kernel_sources=PINS,
        installed_startup_sources=sources, constructor=json.loads(process.stdout),
        actual_native_startup_or_CUDA_verified=False, formal_ready=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--constructor-probe", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(constructor_probe(Path(__file__).resolve().parent, args.constructor_probe)))
