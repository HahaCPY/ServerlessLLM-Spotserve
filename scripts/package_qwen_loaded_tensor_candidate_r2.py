#!/usr/bin/env python3
"""Build a separate r2 dependency fix; no Image build, network or submission."""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

from package_qwen_loaded_tensor_candidate import ROOT, REVISION, SOURCES as R1_SOURCES

sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen_loaded_import_gate as gate

SOURCES = dict(R1_SOURCES)
SOURCES.update({
    "run_qwen_loaded_tensor_candidate.py": "deploy/cscc-ray/run_qwen_loaded_tensor_candidate_r2.py",
    "qwen_loaded_import_gate.py": "deploy/cscc-ray/qwen_loaded_import_gate.py",
    gate.MEMBER: gate.MEMBER,
    "README.md": "deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R2.md",
})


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
    if hashlib.sha256(files[gate.MEMBER]).hexdigest() != gate.EXPECTED_SHA256:
        raise ValueError("unreviewed_runtime_dependency_bytes")
    for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
        files[name] = b'"""Isolated canary payload; no serving initialization."""\n'
    manifest = dict(revision=REVISION, package_revision=gate.PACKAGE_REVISION,
        entrypoint="run_qwen_loaded_tensor_candidate.py",
        sha256={n: hashlib.sha256(d).hexdigest() for n, d in files.items()},
        runtime_dependency=dict(module=gate.MODULE, sha256=gate.EXPECTED_SHA256,
                                required_APIs=gate.REQUIRED_APIS),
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
                package_revision=gate.PACKAGE_REVISION, job_submitted=False, formal_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(json.dumps(package(parser.parse_args().output), indent=2))
