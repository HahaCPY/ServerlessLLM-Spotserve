#!/usr/bin/env python3
"""Exclusive diagnostic payload only; no image build, submission or model copy."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def package(output, *, gpu_runner=False):
    sources = {
        "inspect_qwen_numerics_model.py": ROOT / "deploy/cscc-ray/inspect_qwen_numerics_model.py",
        "fixed_history_logits.py": ROOT / "scripts/fixed_history_logits.py",
    }
    if gpu_runner:
        sources.update({
            "run_qwen_fixed_history_logits.py": ROOT / "deploy/cscc-ray/run_qwen_fixed_history_logits.py",
            "run_native_context_fence_canary.py": ROOT / "deploy/cscc-ray/run_native_context_fence_canary.py",
            "topology_evidence.py": ROOT / "deploy/cscc-ray/topology_evidence.py",
        })
    for path in sources.values():
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular_owned_source_required:" + str(path))
    files = {name: path.read_bytes() for name, path in sources.items()}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps({
        "scope": ("Qwen_fixed_prefix_EP2_EP4_raw_logits_diagnostic_not_handoff_or_formal"
                  if gpu_runner else "metadata_preflight_now_raw_logits_capture_helper_not_GPU_runner"),
        "sha256": hashes, "image_build_required": False,
        "GPU_requests_added_by_preflight": False, "formal_ready": False,
        "contains_opt_in_four_GPU_runner": gpu_runner,
    }, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return {"archive": str(Path(output).resolve()), "sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            "source_sha256": hashes, "files": sorted(files), "image_build_required": False,
            "job_submitted": False, "formal_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-runner", action="store_true")
    args = parser.parse_args()
    print(json.dumps(package(args.output, gpu_runner=args.gpu_runner), indent=2))
