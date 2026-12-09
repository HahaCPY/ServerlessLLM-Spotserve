#!/usr/bin/env python3
"""Exclusive allowlisted r13 build context; no build, submit or Markdown."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def package(output):
    sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
    try:
        import frozen_moe_forward_image as image
        names = set(image.manifest(ROOT))
    finally:
        sys.path.pop(0)
    names.update("deploy/cscc-ray/" + name for name in (
        "frozen_moe_forward_image.py", "joint_topology_probe_image.py", "frozen_binding_image.py",
        "frozen_weight_stage_image.py", "context_fence_image.py", "check_dp_placement_names.py",
        "run_native_frozen_moe_forward_canary.py", "run_native_frozen_weight_stage_canary.py",
        "run_native_context_fence_canary.py"))
    files = {name: ROOT / name for name in names}
    files["Dockerfile"] = ROOT / "deploy/cscc-ray/Dockerfile.frozen-moe-forward"
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or name.endswith(".md"):
            raise RuntimeError("moe_forward_package_missing_symlink_or_markdown:" + name)
    with Path(output).open("xb") as target, tarfile.open(fileobj=target, mode="w:gz") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = len(data), 0o644, 0
            archive.addfile(entry, io.BytesIO(data))
    return {"archive": str(Path(output).resolve()), "files": len(files),
            "bytes": Path(output).stat().st_size, "sha256": hashlib.sha256(Path(output).read_bytes()).hexdigest(),
            "scope": "build_context_only_not_image_or_native_GPU_validation", "formal_ready": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
