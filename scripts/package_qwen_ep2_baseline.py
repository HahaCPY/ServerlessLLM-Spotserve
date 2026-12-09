#!/usr/bin/env python3
"""Build an isolated real-Qwen EP2 baseline payload; never submit or build images."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {name: "deploy/cscc-ray/" + name for name in (
    "run_qwen_ep2_baseline.py", "qwen_ep2_baseline_runtime.py", "qwen_ep2_topology_rpc.py",
    "qwen_ep2_bf16_export.py",
    "run_qwen_fixed_history_logits.py", "run_native_context_fence_canary.py",
    "inspect_qwen_numerics_model.py", "weight_node_diagnostics.py", "topology_evidence.py")}
SOURCES["fixed_history_logits.py"] = "scripts/fixed_history_logits.py"
SOURCES["README.md"] = "deploy/cscc-ray/QWEN_EP2_BASELINE.md"


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if path.is_symlink() or not path.is_file():
            raise ValueError("regular_source_required:" + source)
        files[name] = path.read_bytes()
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    files["payload-manifest.json"] = json.dumps(dict(
        revision="real_qwen_EP2_baseline_r3_bf16_numpy_export", entrypoint="run_qwen_ep2_baseline.py",
        scope="real_Qwen_EP2_cold_load_fixed_prefix_inference_baseline",
        maximum_GPU_demand=2, maximum_engine_loads=1, sha256=hashes,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        weight_migration_verified=False, formal_ready=False,
        image_build_required=False, job_submitted=False), indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return dict(archive=str(Path(output).resolve()),
        sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        files=sorted(files), job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
