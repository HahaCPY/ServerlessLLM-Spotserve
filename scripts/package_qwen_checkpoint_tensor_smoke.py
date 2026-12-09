#!/usr/bin/env python3
"""Package a separate two-GPU real-checkpoint tensor test; never submit."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "qwen_real_expert_tensor_smoke_r1"
SOURCES = {name: "deploy/cscc-ray/" + name for name in (
    "run_qwen_checkpoint_tensor_smoke.py", "qwen_checkpoint_tensor_plan.py",
    "qwen_checkpoint_tensor_core.py", "qwen4_weight_smoke_core.py",
    "qwen_ep2_baseline_runtime.py", "weight_node_diagnostics.py", "topology_evidence.py",
    "inspect_qwen_numerics_model.py", "run_qwen_fixed_history_logits.py")}
SOURCES.update({"README.md": "deploy/cscc-ray/QWEN_CHECKPOINT_TENSOR_SMOKE.md",
    "sllm/spot/model_context.py": "sllm/spot/model_context.py",
    "sllm/spot/resident_peer_plan.py": "sllm/spot/resident_peer_plan.py"})


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if not path.is_file() or path.is_symlink():
            raise ValueError("regular_source_required:" + source)
        files[name] = path.read_bytes()
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated diagnostic payload, no serving initialization."""\n'
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps(dict(revision=REVISION, sha256=hashes,
        maximum_GPU_demand=2, maximum_model_engine_loads=0, selected_payload_byte_limit=64 * 1024**2,
        scope="selected_real_checkpoint_expert_tensors_not_live_model_migration",
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        image_build_required=False, job_submitted=False, formal_ready=False), indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
    return dict(archive=str(Path(output).resolve()), files=sorted(files),
        sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(), job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(p.parse_args().output), indent=2))
