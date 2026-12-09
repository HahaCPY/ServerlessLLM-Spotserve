#!/usr/bin/env python3
"""Exclusive stdlib-built uploaded payload; never build an image or submit."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "run_qwen8_weight_node_canary.py": "deploy/cscc-ray/run_qwen8_weight_node_canary.py",
    "weight_node_diagnostics.py": "deploy/cscc-ray/weight_node_diagnostics.py",
    "topology_evidence.py": "deploy/cscc-ray/topology_evidence.py",
    **{p: p for p in (
        "sllm/spot/model_context.py", "sllm/spot/resident_peer_plan.py", "sllm/spot/resident_lease.py",
        "sllm/spot/qwen8_transition_plan.py", "sllm/spot/qwen8_weight_endpoint.py",
        "sllm/vllm_model_context.py", "sllm/vllm_context_fence.py", "sllm/vllm_nixl_handoff.py",
        "sllm/vllm_qwen8_weight_stage.py")},
}


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular_owned_source_required:" + source)
        files[name] = path.read_bytes()
    # Isolate this diagnostic subset from installed serving-package initializers.
    files["sllm/__init__.py"] = files["sllm/spot/__init__.py"] = b'"""Isolated uploaded weight diagnostic, not the installed serving package."""\n'
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps({"sha256": hashes,
        "canary_revision": "r6_cleanup_and_cross_host_evidence",
        "worker_registration_default_max_wait_s": None,
        "pg_ready_timeout_s": 600,
        "scope": "tiny_eight_GPU_CUDA_NIXL_weight_transport_not_Qwen_KV_or_formal",
        "generated_package_initializers": ["sllm/__init__.py", "sllm/spot/__init__.py"],
        "image_build_required": False, "job_submitted": False, "formal_ready": False}, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return {"archive": str(Path(output).resolve()), "sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            "files": sorted(files), "source_sha256": hashes, "job_submitted": False, "formal_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
