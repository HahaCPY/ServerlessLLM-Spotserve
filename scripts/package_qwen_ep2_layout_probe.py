#!/usr/bin/env python3
"""Exclusive isolated layout-probe archive; no image build or Job submission."""

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REVISION = "qwen_EP2_loaded_expert_layout_probe_r3"
SOURCES = {name: "deploy/cscc-ray/" + name for name in (
    "run_qwen_ep2_layout_probe.py", "qwen_ep2_layout_rpc.py", "inspect_qwen_runtime_contract.py",
    "qwen_checkpoint_tensor_plan.py", "inspect_qwen_numerics_model.py",
    "run_qwen_ep2_baseline.py", "qwen_ep2_baseline_runtime.py", "qwen_ep2_topology_rpc.py",
    "qwen_ep2_bf16_export.py", "run_qwen_fixed_history_logits.py",
    "run_native_context_fence_canary.py", "weight_node_diagnostics.py", "topology_evidence.py",
)}
SOURCES["fixed_history_logits.py"] = "scripts/fixed_history_logits.py"
SOURCES["README.md"] = "deploy/cscc-ray/QWEN_EP2_LAYOUT_PROBE.md"


def package(output):
    files = {}
    for name, relative in SOURCES.items():
        path = ROOT / relative
        if not path.is_file() or path.is_symlink():
            raise ValueError("regular_layout_probe_source_required:" + relative)
        data = path.read_bytes()
        if name.endswith(".py"):
            ast.parse(data.decode(), filename=name)
        files[name] = data
    files["payload-manifest.json"] = json.dumps(dict(
        revision=REVISION, entrypoint="run_qwen_ep2_layout_probe.py",
        sha256={name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        maximum_GPU_demand=2, maximum_engine_loads=1, user_inference_requests=0,
        engine_internal_warmup_may_execute=True, automatic_retry=False,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        loader_source_profiles=["upstream_vllm_0_11_2", "spotserve_loader_elastic_ep_moe_metadata_v1"],
        loader_source_policy="one_complete_reviewed_SHA_tuple_same_Head_and_all_workers",
        backend_guard_revision="cuda_non_rocm_nullable_aiter_v1",
        scope="fresh_real_Qwen_EP2_selected_loaded_layout_not_runtime_rebinding",
        image_build_required=False, job_submitted=False, formal_ready=False), indent=2).encode()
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
