#!/usr/bin/env python3
"""CPU-only actual-input layer-0 reference, not a tolerance or F1/F2 result."""

import argparse
import hashlib
import json
from pathlib import Path


def audit(model_dir, report):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from scripts.check_granite_handoff_boundary import compare_layer_traces

    torch.set_num_threads(4)
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text())
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    if not (config["model_type"] == "granitemoe" and config["hidden_size"] == 1536
            and config["num_local_experts"] == 40 and config["num_experts_per_tok"] == 8
            and config["intermediate_size"] == 512 and config["hidden_act"] == "silu"):
        raise ValueError("exact_plain_Granite_geometry_required")
    def weight(suffix):
        name = "model.layers.0.block_sparse_moe." + suffix
        with safe_open(model_dir / index[name], framework="pt", device="cpu") as file:
            value = file.get_tensor(name)
        if value.dtype != torch.bfloat16:
            raise ValueError("BF16_checkpoint_weights_required")
        return value

    traces = report["layer_traces"]
    a = traces["source"]["rows"]["00.block_sparse_moe"][0]
    b = traces["target"]["rows"]["00.block_sparse_moe"][0]
    if a["input"] != b["input"]:
        raise ValueError("identical_observed_layer0_inputs_required")
    x = torch.tensor(a["input"], dtype=torch.float32).view(1, -1)
    w1, w2, gate = weight("input_linear.weight"), weight("output_linear.weight"), weight("router.layer.weight")
    logits32 = F.linear(x, gate.float())
    # The native gate uses a BF16 output, then FP32 top-k/softmax.
    logits_bf16 = F.linear(x.to(torch.bfloat16), gate).float()
    scores, ids = logits_bf16.topk(8, dim=-1)
    gates = scores.softmax(dim=-1)
    native_parts, fp32_parts = [], []
    for expert, routing in zip(ids[0].tolist(), gates[0]):
        first32 = F.linear(x, w1[expert].float())
        left, right = first32.chunk(2, dim=-1)
        fp32_parts.append(F.linear(F.silu(left) * right, w2[expert].float()) * routing)
        # The native kernels store a BF16 first projection, BF16 SwiGLU,
        # and BF16 weighted second projection before expert summation.
        first = first32.to(torch.bfloat16).float()
        left, right = first.chunk(2, dim=-1)
        activated = (F.silu(left) * right).to(torch.bfloat16).float()
        native_parts.append((F.linear(activated, w2[expert].float()) * routing).to(torch.bfloat16).float())
    parts = torch.cat(native_parts)
    summed = parts.sum(0).to(torch.bfloat16).float()
    rank0 = parts[ids[0] < 20].sum(0).to(torch.bfloat16).float()
    rank1 = parts[ids[0] >= 20].sum(0).to(torch.bfloat16).float()
    grouped = (rank0 + rank1).to(torch.bfloat16).float()
    fp32 = torch.cat(fp32_parts).sum(0)
    source, target = torch.tensor(a["output"]), torch.tensor(b["output"])
    def error(observed, reference):
        delta = observed - reference
        return {"exact": torch.equal(observed, reference), "max_abs": delta.abs().max().item(),
                "rms": delta.square().mean().sqrt().item(),
                "reference_rms": reference.square().mean().sqrt().item()}
    # Separate the native BF16 gate decision from a continuous FP32 router.
    full_scores, full_ids = logits32.topk(8, dim=-1)
    continuous_parts = []
    for expert, routing in zip(full_ids[0].tolist(), full_scores.softmax(-1)[0]):
        first = F.linear(x, w1[expert].float())
        left, right = first.chunk(2, dim=-1)
        continuous_parts.append(F.linear(F.silu(left) * right, w2[expert].float()) * routing)
    full32 = torch.cat(continuous_parts).sum(0)
    comparison = report["result"]["boundary_comparison"]
    return {"scope": "CPU_actual_layer0_input_reference_not_end_to_end_accuracy_acceptance",
            "status": "measured_not_tolerance_accepted", "GPU_runs": 0, "formal_ready": False,
            "checkpoint_fingerprint": report["checkpoint_fingerprint"],
            "layer_trace_same_history_audit": compare_layer_traces(traces["source"], traces["target"],
                same_history_steps=len(comparison["same_history_steps"])),
            "native_gate_top8": ids[0].tolist(), "FP32_gate_top8": full_ids[0].tolist(),
            "source_vs_FP32_experts_native_gate": error(source, fp32),
            "target_vs_FP32_experts_native_gate": error(target, fp32),
            "source_vs_fully_FP32": error(source, full32), "target_vs_fully_FP32": error(target, full32),
            "source_vs_emulated_single_sum": error(source, summed),
            "target_vs_emulated_two_rank_sum": error(target, grouped),
            "observed_EP1_EP2_difference": error(source, target),
            "emulated_single_vs_two_rank_sum_difference": error(summed, grouped),
            "caveat": "CPU emulation does not claim identical GEMM accumulation to GPU Triton. No tolerance is inferred from one example."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--trace-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    path = Path(args.trace_report)
    result = audit(args.model_dir, json.loads(path.read_text()))
    result["trace_report_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with Path(args.output).open("x") as file:
        json.dump(result, file, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != "layer_trace_same_history_audit"}, indent=2))
