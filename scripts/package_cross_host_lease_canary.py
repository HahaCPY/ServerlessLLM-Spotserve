#!/usr/bin/env python3
"""Package a control-only Ray diagnostic; never build an image or submit a job."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def package(output):
    files = {"run_cross_host_lease_canary.py": (ROOT / "deploy/cscc-ray/run_cross_host_lease_canary.py").read_bytes(),
             "lease_protocol.py": (ROOT / "sllm/spot/resident_lease.py").read_bytes(),
             "topology_evidence.py": (ROOT / "deploy/cscc-ray/topology_evidence.py").read_bytes()}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps({"sha256": hashes,
        "scope": "verified_cross_host_control_existing_GPU_workers_no_GPU_demand_or_CUDA"}, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
    return {"archive": str(Path(output).resolve()), "sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            "files": sorted(files), "source_sha256": hashes, "image_build_required": False,
            "GPU_job_submitted": False, "formal_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
