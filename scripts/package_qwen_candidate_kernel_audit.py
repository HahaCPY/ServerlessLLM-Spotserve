#!/usr/bin/env python3
"""Exclusive stdlib-only read-only source audit artifact, NOT a GPU package."""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "inspect_qwen_candidate_kernel.py": "deploy/cscc-ray/inspect_qwen_candidate_kernel.py",
    "inspect_qwen_runtime_contract.py": "deploy/cscc-ray/inspect_qwen_runtime_contract.py",
    "README.md": "deploy/cscc-ray/QWEN_CANDIDATE_KERNEL_SOURCE_AUDIT.md",
}


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("regular_source_required:" + source)
        files[name] = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(files[name], filename=name, feature_version=(3, 11))
    manifest = dict(revision="qwen_detached_kernel_source_audit_only_r1",
        scope="installed_source_files_and_distribution_metadata_not_GPU_execution",
        GPU_requests_added=False, job_submitted=False, formal_ready=False,
        sha256={n: hashlib.sha256(raw).hexdigest() for n, raw in files.items()})
    files["payload-manifest.json"] = json.dumps(manifest, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as tf:
        for name, raw in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(raw), 0o644, 0
            tf.addfile(item, io.BytesIO(raw))
    return dict(archive=str(Path(output).resolve()), member_count=len(files),
                sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
                GPU_requests_added=False, job_submitted=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
