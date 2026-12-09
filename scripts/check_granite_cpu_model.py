#!/usr/bin/env python3
"""Strict local HF CPU load/finite-forward check, never a GPU/KV recovery gate."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import time
import traceback
from importlib.metadata import version


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--checkpoint-report", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("refusing_to_overwrite_CPU_model_report")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
        raise RuntimeError("CPU_check_requires_explicitly_hidden_GPUs")
    started = time.monotonic()
    report = {"status": "running", "scope": "HF_CPU_checkpoint_load_and_finite_forward_only",
              "GPU_inference_verified": False, "runtime_transition_verified": False,
              "kv_recovery_verified": False, "formal_ready": False}
    code = 2
    try:
        root = Path(args.model_dir)
        checkpoint = json.loads(Path(args.checkpoint_report).read_text())
        if (checkpoint.get("content_fingerprinted") is not True
                or checkpoint.get("architecture") != "GraniteMoeForCausalLM"
                or hashlib.sha256((root / "config.json").read_bytes()).hexdigest()
                != checkpoint["identity"]["config_sha256"]):
            raise RuntimeError("CPU_model_requires_matching_fingerprinted_checkpoint")
        import torch
        from transformers import AutoModelForCausalLM

        if torch.cuda.is_available():
            raise RuntimeError("CPU_check_must_not_have_GPU_access")
        torch.set_num_threads(4)
        report["versions"] = {name: version(name) for name in ("torch", "transformers")}
        report["checkpoint_fingerprint"] = checkpoint["fingerprint"]
        report["phase"] = "CPU_model_load"
        print("CPU_MODEL_PHASE:", report["phase"], flush=True)
        model, loading = AutoModelForCausalLM.from_pretrained(
            root, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16, attn_implementation="eager",
            output_loading_info=True,
        )
        errors = {key: loading.get(key, []) for key in
                  ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
        if any(errors.values()):
            raise RuntimeError("strict_HF_loading_failed:" + json.dumps(errors))
        model.eval()
        parameters = list(model.parameters())
        if (type(model).__name__ != "GraniteMoeForCausalLM"
                or any(p.device.type != "cpu" or p.dtype != torch.bfloat16 for p in parameters)
                or sum(p.numel() * p.element_size() for p in parameters) != checkpoint["tensor_bytes"]):
            raise RuntimeError("CPU_model_architecture_dtype_device_or_parameter_coverage_mismatch")
        report["phase"] = "CPU_finite_forward"
        print("CPU_MODEL_PHASE:", report["phase"], flush=True)
        inputs = torch.tensor([[10, 11, 12, 13]], dtype=torch.long, device="cpu")
        with torch.inference_mode():
            result = model(inputs, use_cache=False)
        if (tuple(result.logits.shape) != (1, 4, model.config.vocab_size)
                or not bool(torch.isfinite(result.logits).all())):
            raise RuntimeError("CPU_forward_shape_or_finiteness_failed")
        report.update(status="passed_HF_CPU_model_only", phase="completed", strict_load=True,
                      tensor_bytes=checkpoint["tensor_bytes"], finite_logits=True,
                      logits_shape=list(result.logits.shape),
                      greedy_next_token_id=int(result.logits[0, -1].argmax().item()))
        code = 0
    except Exception as exc:
        report.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        report["peak_CPU_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as stream:
            json.dump(report, stream, indent=2)
        print("CPU_MODEL_STATUS:", report["status"], flush=True)
        print("CPU_MODEL_REPORT:", output, flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
