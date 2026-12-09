#!/usr/bin/env python3
"""Prepare a read-only diagnostic overlay from exact known cached vLLM sources.

Never modify installed sources or a running container. The generated two-file
overlay is mounted only into a new disposable native correctness container.
This is not a replacement for a production image or formal readiness gate.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

EXPECTED = {
    "v1/engine/core.py": "fe49240e3777ba7617f6d31325d68f9f474f7f22fce3dd22eb684b72a5e6d6d3",
    "v1/engine/core_client.py": "dcee5a1a8e901f00bab067dcb2fbb388b6f4c69f476854ef5875e10025a060ee",
}


def prepare(source, destination, patch_path, *, expected_sources=None):
    expected = EXPECTED if expected_sources is None else expected_sources
    if destination.exists():
        raise FileExistsError("refusing_to_overwrite_single_core_overlay")
    for name, digest in expected.items():
        path = source / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("unknown_cached_engine_source_no_patch:" + name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="single-core-overlay-", dir=destination.parent) as temporary:
        target = Path(temporary)
        for name in expected:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target / name)
        command = ["patch", "--batch", "--forward", "--fuzz=0", "--no-backup-if-mismatch",
                   "-p2", "-d", str(target)]
        patch_text = patch_path.read_text()
        check = subprocess.run(command + ["--dry-run"], input=patch_text, text=True,
                               capture_output=True, timeout=15)
        if check.returncode:
            raise RuntimeError("single_core_overlay_incompatible:" + check.stdout + check.stderr)
        applied = subprocess.run(command, input=patch_text, text=True, capture_output=True, timeout=15)
        if applied.returncode:
            raise RuntimeError("single_core_overlay_apply_failed:" + applied.stdout + applied.stderr)
        hashes = {}
        for name in expected:
            ast.parse((target / name).read_text())
            hashes[name] = hashlib.sha256((target / name).read_bytes()).hexdigest()
        shutil.copytree(target, destination)
    report = {"scope": "single_core_source_pause_diagnostic_overlay_not_production_image",
              "original_source_sha256": expected, "overlay_source_sha256": hashes,
              "patch_sha256": hashlib.sha256(patch_path.read_bytes()).hexdigest(),
              "formal_ready": False, "kv_recovery_verified": False}
    (destination / "overlay-manifest.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--patch", type=Path, default=Path(__file__).resolve().parents[1] /
                        "sllm_store/vllm_patch/runtime_single_core_source_fence.patch")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.patch), indent=2))
