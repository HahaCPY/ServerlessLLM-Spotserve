#!/usr/bin/env python3
"""Package the independent four-GPU smoke payload; never submit a Ray job."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "run_qwen4_weight_smoke.py": "deploy/cscc-ray/run_qwen4_weight_smoke.py",
    "qwen4_weight_smoke_core.py": "deploy/cscc-ray/qwen4_weight_smoke_core.py",
    "qwen4_weight_smoke_runtime.py": "deploy/cscc-ray/qwen4_weight_smoke_runtime.py",
    "weight_node_diagnostics.py": "deploy/cscc-ray/weight_node_diagnostics.py",
    "topology_evidence.py": "deploy/cscc-ray/topology_evidence.py",
}


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular_owned_source_required:" + source)
        files[name] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps({
        "sha256": hashes, "canary_revision": "qwen4_weight_smoke_r1",
        "worker_registration_default_max_wait_s": None, "pg_ready_timeout_s": 600,
        "scope": "four_GPU_two_source_two_target_CUDA_NIXL_weight_smoke_not_EP2_to_EP4",
        "image_build_required": False, "job_submitted": False, "formal_ready": False,
    }, indent=2).encode()
    output = Path(output)
    with output.open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return dict(archive=str(output.resolve()), sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                files=sorted(files), source_sha256=hashes, job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
