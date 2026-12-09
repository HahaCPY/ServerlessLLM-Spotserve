#!/usr/bin/env python3
"""One-layer native kernel reproduction; no engine, KV, or benchmark rerun."""

import argparse
import hashlib
import json
from pathlib import Path
import traceback


def reproduce(model_dir, report):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, fused_topk

    torch.cuda.set_device(0)
    model_dir = Path(model_dir)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    def weight(suffix):
        name = "model.layers.0.block_sparse_moe." + suffix
        with safe_open(model_dir / index[name], framework="pt", device="cpu") as file:
            value = file.get_tensor(name)
        if value.dtype != torch.bfloat16:
            raise ValueError("BF16_weights_required")
        return value.to("cuda:0")
    a = report["layer_traces"]["source"]["rows"]["00.block_sparse_moe"][0]
    b = report["layer_traces"]["target"]["rows"]["00.block_sparse_moe"][0]
    if a["input"] != b["input"]:
        raise ValueError("identical_recorded_input_required")
    x = torch.tensor(a["input"], device="cuda:0", dtype=torch.bfloat16).view(1, 1536)
    w1, w2, gate = weight("input_linear.weight"), weight("output_linear.weight"), weight("router.layer.weight")
    if w1.shape != (40, 1024, 1536) or w2.shape != (40, 1536, 512) or gate.shape != (40, 1536):
        raise ValueError("exact_Granite_layer0_shape_required")
    gates, ids, _ = fused_topk(x, F.linear(x, gate), 8, True)
    def calculate(first, last, mapping):
        return fused_experts(x.clone(), w1[first:last], w2[first:last], gates, ids,
                             global_num_experts=40, expert_map=mapping)
    full = calculate(0, 40, None)
    partials = []
    for rank in (0, 1):
        mapping = torch.full((40,), -1, dtype=torch.int32, device="cuda:0")
        mapping[20*rank:20*(rank+1)] = torch.arange(20, dtype=torch.int32, device="cuda:0")
        partials.append(calculate(20*rank, 20*(rank+1), mapping))
    grouped = partials[0] + partials[1]
    source = torch.tensor(a["output"], device="cuda:0", dtype=torch.bfloat16).view_as(full)
    target = torch.tensor(b["output"], device="cuda:0", dtype=torch.bfloat16).view_as(full)
    def error(observed, expected):
        delta = observed.float() - expected.float()
        return {"exact": torch.equal(observed, expected), "max_abs": delta.abs().max().item(),
                "rms": delta.square().mean().sqrt().item()}
    return {"status": "measured_single_layer_native_grouping_only",
            "scope": "same_input_same_weights_native_fused_experts_single_GPU_simulated_two_rank_combine_not_NCCL_or_engine",
            "engine_runs": 0, "formal_ready": False, "native_top8": ids.cpu().tolist(),
            "source_vs_native_full40": error(source, full),
            "target_vs_native_20_plus_20": error(target, grouped),
            "native_full_vs_native_grouped": error(full, grouped),
            "reproduces_both_observed_outputs_exactly": torch.equal(source, full) and torch.equal(target, grouped),
            "checkpoint_fingerprint": report["checkpoint_fingerprint"],
            "cross_EP_numerical_acceptance_established": False,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--trace-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.trace_report)
    try:
        result = reproduce(args.model_dir, json.loads(path.read_text()))
    except Exception as exc:
        result = {"status": "blocked", "error": repr(exc), "traceback": traceback.format_exc(), "formal_ready": False}
    result["trace_report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with Path(args.output).open("x") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    raise SystemExit(2 if result["status"] == "blocked" else 0)
