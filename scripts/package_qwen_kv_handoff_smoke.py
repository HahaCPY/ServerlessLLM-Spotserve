#!/usr/bin/env python3
"""Build a self-contained six-GPU live-KV smoke; no network or submission."""

import argparse
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_startup_dependency_audit as audit
import package_qwen_peer_experiment as peer_package
import qwen_kv_core_overlay as overlay
from qwen_kv_smoke_gate import REVISION, ENTRYPOINT


def file_section(raw, filename):
    """Old patches sometimes omit diff --git; select by their file headers."""
    lines = raw.decode().splitlines(keepends=True)
    header = "--- a/vllm/" + filename + "\n"
    if header not in lines:
        return None
    start = lines.index(header)
    end = next((i for i in range(start + 1, len(lines))
                if lines[i].startswith(("diff --git ", "--- a/vllm/"))), len(lines))
    return "".join(lines[start:end]).encode()


def reconstruct(filename):
    raw = subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
        "show", audit.PIN + ":vllm/" + filename])
    for name in audit.PATCHES:
        section = file_section((ROOT / "sllm_store/vllm_patch" / name).read_bytes(), filename)
        if section is not None:
            raw = overlay.apply_hunks(raw, section)
    return raw


def sources():
    mapping, contract = peer_package.source_map()
    new_roots = ("sllm.spot.qwen_kv_release", "sllm.spot.qwen4_source_fence",
        "sllm.spot.qwen4_target_client", "sllm.spot.qwen4_target_scheduler",
        "sllm.spot.nixl_handoff_scheduler", "sllm.spot.nixl_handoff_connector",
        "sllm.vllm_qwen4_source", "sllm.vllm_qwen4_target", "sllm.vllm_qwen_ep4_target")
    closure = audit.closure(ROOT, set(contract["modules"]) | set(new_roots))
    mapping.update({row["path"]: row["path"] for row in closure.values()})
    for name in (ENTRYPOINT, "qwen_kv_core_overlay.py", "qwen_kv_smoke_runtime.py",
                 "qwen_kv_smoke_worker.py", "qwen_kv_smoke_gate.py", "qwen_kv_smoke.py"):
        mapping[name] = "deploy/cscc-ray/" + name
    for name in ("runtime_qwen4_source.patch", "runtime_qwen4_target.patch"):
        mapping[name] = "sllm_store/vllm_patch/" + name
    mapping["README.md"] = "deploy/cscc-ray/QWEN_KV_HANDOFF_SMOKE.md"
    return mapping, contract


def package(output, helper_output, bootstrap_output=None):
    mapping, contract = sources()
    files = {}
    for name, source in mapping.items():
        path = ROOT / source
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("regular_payload_file_required:" + source)
        files[name] = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(files[name], filename=name)
    for row in contract["modules"].values():
        if audit.sha(files[row["path"]]) != row["sha256"]:
            raise RuntimeError("reviewed_startup_dependency_changed:" + row["path"])
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated canary payload; no serving initialization."""\n'
    original = reconstruct("v1/engine/core.py")
    if audit.sha(original) != overlay.EXPECTED:
        raise RuntimeError("reviewed_Image_core_reconstruction_drift")
    patched = original
    for name in ("runtime_qwen4_source.patch", "runtime_qwen4_target.patch"):
        patched = overlay.apply_hunks(patched, files[name])
    old = b"from sllm.vllm_qwen4_source import source_control"
    if patched.count(old) != 1:
        raise RuntimeError("source_utility_hook_not_unique")
    patched = patched.replace(old, b"from sllm.spot.qwen_kv_release import source_control", 1)
    ast.parse(patched)
    # Also audit the imports added to the executable core, not just imports in
    # the archived modules. This avoids another GPU-time missing-module error.
    for edge in audit.internal_imports(ast.parse(patched), "vllm.v1.engine.core"):
        name = audit.module_path(edge["module"])
        if name not in files or not set(edge["names"]) <= audit.exports(ast.parse(files[name])):
            raise RuntimeError("KV_overlay_import_closure_missing:" + name)
    manifest = dict(package_revision=REVISION, entrypoint=ENTRYPOINT,
        sha256={name: audit.sha(data) for name, data in files.items()},
        startup_dependency_contract_sha256=peer_package.reviewed.CONTRACT_SHA256,
        KV_overlay_source_sha256=audit.sha(patched),
        KV_connector_source_sha256=audit.sha(reconstruct("distributed/kv_transfer/kv_connector/v1/nixl_connector.py")),
        maximum_GPU_demand=6, maximum_engine_loads=2, source_EP=2, target_EP=4,
        pg_ready_timeout_s=600, worker_registration_default_max_wait_s=None,
        automatic_retry=False, target_checkpoint_fallback_allowed=False,
        installed_Image_files_modified=False, formal_ready=False, job_submitted=False)
    files["payload-manifest.json"] = json.dumps(manifest, indent=2).encode()
    with Path(output).open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, data in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mode, item.mtime = len(data), 0o644, 0
                archive.addfile(item, io.BytesIO(data))
    helper = (ROOT / "scripts/submit_qwen_peer_experiment.py").read_text()
    replacements = {
        'REVISION = "qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract"':
            'REVISION = ' + repr(REVISION),
        'run_qwen_ep2_ep4_peer_experiment.py': ENTRYPOINT,
        'cscc-qwen-peer-inference': 'cscc-qwen-kv-handoff-smoke',
        'qwen-peer-EP2-EP4-r2-': 'qwen-KV-handoff-r2-',
        'LOCAL_FULL_PEER_EXPERIMENT_CHECKS': 'LOCAL_QWEN_KV_SMOKE_CHECKS',
        'timeout=120) as response:': 'timeout=240) as response:',
    }
    for old, new in replacements.items():
        if old not in helper:
            raise RuntimeError("submission_helper_template_changed:" + old)
        helper = helper.replace(old, new)
    ast.parse(helper)
    with Path(helper_output).open("x") as stream:
        stream.write(helper)
    result = dict(archive=str(Path(output).resolve()), archive_sha256=audit.sha(Path(output).read_bytes()),
        submission_helper=str(Path(helper_output).resolve()),
        submission_helper_sha256=audit.sha(Path(helper_output).read_bytes()),
        member_count=len(files), KV_overlay_source_sha256=audit.sha(patched),
        KV_connector_source_sha256=manifest["KV_connector_source_sha256"],
        maximum_GPU_demand=6, job_submitted=False, formal_ready=False)
    if bootstrap_output is not None:
        bootstrap = (ROOT / "scripts/qwen_kv_wsl_bootstrap.py").read_text()
        for old, new in {
                "__QWEN_ARCHIVE_SHA__": result["archive_sha256"],
                "__QWEN_HELPER_SHA__": result["submission_helper_sha256"],
                "__QWEN_ARCHIVE_NAME__": Path(output).name,
                "__QWEN_HELPER_NAME__": Path(helper_output).name}.items():
            if bootstrap.count(old) != 1:
                raise RuntimeError("bootstrap_marker_not_unique:" + old)
            bootstrap = bootstrap.replace(old, new)
        ast.parse(bootstrap)
        with Path(bootstrap_output).open("x") as stream:
            stream.write(bootstrap)
        result.update(bootstrap=str(Path(bootstrap_output).resolve()),
                      bootstrap_sha256=audit.sha(Path(bootstrap_output).read_bytes()))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission-helper-output", type=Path, required=True)
    parser.add_argument("--bootstrap-output", type=Path)
    args = parser.parse_args()
    print(json.dumps(package(args.output, args.submission_helper_output, args.bootstrap_output), indent=2))
