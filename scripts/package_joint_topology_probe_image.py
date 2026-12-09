#!/usr/bin/env python3
"""Package an exclusive new image context; never build, submit or include MD."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "deploy/cscc-ray"


def package(output):
    sys.path.insert(0, str(SCRIPTS))
    try:
        import joint_topology_probe_image as image
        names = set(image.manifest(ROOT))
    finally:
        sys.path.pop(0)
    names.update("deploy/cscc-ray/" + name for name in (
        "joint_topology_probe_image.py", "frozen_binding_image.py", "frozen_weight_stage_image.py",
        "context_fence_image.py", "check_dp_placement_names.py", "run_native_joint_topology_probe.py",
        "run_native_frozen_weight_stage_canary.py", "run_native_context_fence_canary.py"))
    files = {name: ROOT / name for name in names}
    files["Dockerfile"] = SCRIPTS / "Dockerfile.joint-topology-probe"
    for name, path in files.items():
        if not path.is_file() or path.is_symlink() or name.endswith(".md"):
            raise RuntimeError("package_source_missing_symlink_or_markdown:" + name)
    # Exclusive output prevents accidentally overwriting a tested artifact.
    with Path(output).open("xb") as target, tarfile.open(fileobj=target, mode="w:gz") as archive:
        for name, path in sorted(files.items()):
            data = path.read_bytes()
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode, entry.mtime = len(data), 0o644, 0
            archive.addfile(entry, io.BytesIO(data))
    digest = hashlib.sha256(Path(output).read_bytes()).hexdigest()
    return {"archive": str(Path(output).resolve()), "sha256": digest,
            "bytes": Path(output).stat().st_size, "files": len(files),
            "scope": "build_context_only_not_image_or_gpu_validation", "formal_ready": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.output), indent=2))


if __name__ == "__main__":
    main()
