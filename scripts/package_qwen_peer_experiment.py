#!/usr/bin/env python3
"""Independent six-GPU full-model peer/inference payload; no submission/network."""

import argparse
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_loaded_import_gate_r5 as reviewed
import qwen_startup_dependency_audit as audit
from qwen_peer_experiment_gate import REVISION


def source_map():
    contract = reviewed.load_contract(ROOT / "deploy/cscc-ray")
    files = {row["path"]: row["path"] for row in contract["modules"].values()}
    files.update({name: "deploy/cscc-ray/" + name for name in (
        "run_qwen_ep2_ep4_peer_experiment.py", "qwen_peer_experiment.py",
        "qwen_peer_experiment_worker.py", "qwen_peer_experiment_install.py", "qwen_peer_experiment_gate.py",
        "qwen_ep2_baseline_runtime.py", "run_qwen_ep2_baseline.py", "qwen_ep2_topology_rpc.py",
        "qwen_ep2_bf16_export.py", "run_qwen_fixed_history_logits.py", "run_native_context_fence_canary.py",
        "inspect_qwen_numerics_model.py", "inspect_qwen_runtime_contract.py", "weight_node_diagnostics.py",
        "topology_evidence.py", "qwen_loaded_import_gate_r5.py", reviewed.CONTRACT_FILE)})
    files.update({name: name for name in (
        "sllm/spot/qwen_peer_load.py", "sllm/spot/resident_lease.py",
        "sllm/vllm_nixl_handoff.py", "sllm/vllm_qwen_peer_loader.py")})
    files.update({"fixed_history_logits.py": "scripts/fixed_history_logits.py",
        "qwen_startup_dependency_audit.py": "scripts/qwen_startup_dependency_audit.py",
        "README.md": "deploy/cscc-ray/QWEN_PEER_INFERENCE_EXPERIMENT.md"})
    return files, contract


def package(output):
    sources, contract = source_map()
    files = {}
    for name, relative in sources.items():
        path = ROOT / relative
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("regular_payload_source_required:" + relative)
        files[name] = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(files[name], filename=name)
    for row in contract["modules"].values():
        if audit.sha(files[row["path"]]) != row["sha256"]:
            raise RuntimeError("reviewed_r5_startup_dependency_changed:" + row["path"])
    # Statically traverse every sllm edge, including the new loader. Reject
    # missing transitive modules/APIs rather than waiting for a GPU import error.
    modules = {name[:-3].replace("/", "."): ast.parse(data) for name, data in files.items()
               if name.startswith("sllm/") and name.endswith(".py")}
    for name, tree in modules.items():
        for edge in audit.internal_imports(tree, name):
            target = modules.get(edge["module"])
            if target is None or not set(edge["names"]) <= audit.exports(target):
                raise RuntimeError("incomplete_peer_runtime_import_closure:" + name + ":" + edge["module"])
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated canary payload; no serving initialization."""\n'
    manifest = dict(package_revision=REVISION, entrypoint="run_qwen_ep2_ep4_peer_experiment.py",
        sha256={n: audit.sha(data) for n, data in files.items()},
        startup_dependency_contract_sha256=reviewed.CONTRACT_SHA256,
        maximum_GPU_demand=6, source_EP=2, target_EP=4, maximum_engine_loads=2,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        target_checkpoint_fallback_allowed=False, automatic_retry=False,
        Image_source_gate_required=True, Image_files_modified=False,
        KV_handoff_verified=False, formal_ready=False, job_submitted=False)
    files["payload-manifest.json"] = json.dumps(manifest, indent=2).encode()
    # Deterministic gzip header, no overwrite of old r5/r6 or previous exports.
    with Path(output).open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, data in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mode, item.mtime = len(data), 0o644, 0
                archive.addfile(item, io.BytesIO(data))
    return dict(archive=str(Path(output).resolve()), member_count=len(files),
        sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(), package_revision=REVISION,
        maximum_GPU_demand=6, job_submitted=False, formal_ready=False)


def export_submit_helper(output):
    data = (ROOT / "scripts/submit_qwen_peer_experiment.py").read_bytes()
    ast.parse(data)
    with Path(output).open("xb") as stream:
        stream.write(data)
    return dict(path=str(Path(output).resolve()), sha256=hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission-helper-output", type=Path)
    args = parser.parse_args()
    result = package(args.output)
    if args.submission_helper_output:
        result["submission_helper"] = export_submit_helper(args.submission_helper_output)
    print(json.dumps(result, indent=2))
