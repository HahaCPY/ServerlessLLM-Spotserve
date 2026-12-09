#!/usr/bin/env python3
"""Separate model-owned expert candidate payload. Never build Image or submit."""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile

from package_qwen_ep2_layout_probe import SOURCES as LAYOUT_SOURCES

ROOT = Path(__file__).resolve().parents[1]
REVISION = "qwen_EP2_model_owned_expert_NIXL_candidate_r1"
SOURCES = {k: v for k, v in LAYOUT_SOURCES.items()
           if k not in ("run_qwen_ep2_layout_probe.py", "README.md")}
SOURCES.update({name: "deploy/cscc-ray/" + name for name in (
    "run_qwen_loaded_tensor_candidate.py", "qwen_loaded_tensor_core.py",
    "qwen_loaded_tensor_protocol.py", "qwen_loaded_tensor_rpc.py",
    "qwen_checkpoint_tensor_core.py", "qwen4_weight_smoke_core.py")})
SOURCES.update({"README.md": "deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE.md",
    "sllm/spot/model_context.py": "sllm/spot/model_context.py",
    "sllm/spot/resident_peer_plan.py": "sllm/spot/resident_peer_plan.py"})


def package(output):
    files = {}
    for name, source in SOURCES.items():
        path = ROOT / source
        if not path.is_file() or path.is_symlink():
            raise ValueError("regular_candidate_payload_source_required:" + source)
        data = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(data.decode(), filename=name)
        files[name] = data
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated canary payload; no serving initialization."""\n'
    manifest = dict(revision=REVISION, entrypoint="run_qwen_loaded_tensor_candidate.py",
        sha256={n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
        maximum_GPU_demand=2, maximum_engine_loads=1, additional_GPU_Actors_for_transfer=0,
        source_rank=0, source_expert=0, target_candidate_rank=1, candidate_model_binding=False,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        automatic_retry=False, selected_projection_byte_limit=64 * 1024**2,
        user_inference_requests=0, source_checkpoint_reconstruction=False,
        scope="private_idle_EP2_model_owned_selected_expert_to_independent_CUDA_candidate_only",
        image_build_required=False, job_submitted=False, formal_ready=False)
    files["payload-manifest.json"] = json.dumps(manifest, indent=2).encode()
    with Path(output).open("xb") as stream, tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for name, data in sorted(files.items()):
            item = tarfile.TarInfo(name)
            item.size, item.mode, item.mtime = len(data), 0o644, 0
            archive.addfile(item, io.BytesIO(data))
    return dict(archive=str(Path(output).resolve()), files=sorted(files),
                sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
                job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
