#!/usr/bin/env python3
"""Bounded, isolated NCCL/native Granite correctness checks, never F1/F2 results.

For EP inference, launch one offline frontend per DP rank, following the pinned
vLLM 0.11.2 data_parallel.py example. TP=PP=1; DP ranks jointly own MoE experts.
Run in a disposable container: terminating it must also clean its engine children.
"""

import argparse
from datetime import timedelta
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import socket
import time
import traceback


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def nccl_rank(rank, args, port, directory):
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    try:
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                                rank=rank, world_size=4, timeout=timedelta(seconds=120))
        cases = []
        for dtype in (torch.float32, torch.bfloat16):
            value = torch.full((1024,), rank + 1, dtype=dtype, device=f"cuda:{rank}")
            dist.all_reduce(value)
            torch.cuda.synchronize()
            if not torch.equal(value, torch.full_like(value, 10)):
                raise AssertionError("four_rank_NCCL_all_reduce_value_mismatch")
            cases.append({"dtype": str(dtype), "exact_all_reduce": True})
        props = torch.cuda.get_device_properties(rank)
        row = {"rank": rank, "GPU_uuid": str(props.uuid), "GPU_name": props.name,
               "cases": cases, "status": "passed_four_GPU_NCCL_only"}
        (directory / f"rank-{rank}.json").write_text(json.dumps(row, indent=2))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def worker_inventory(worker):
    import torch
    from vllm.distributed import get_ep_group
    from vllm.model_executor.layers.fused_moe import FusedMoE

    model = worker.model_runner.model
    layers = [module for module in model.modules() if isinstance(module, FusedMoE)]
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return {"model_class": type(model).__name__, "GPU_uuid": str(props.uuid),
            "GPU_name": props.name, "ep_rank": get_ep_group().rank_in_group,
            "ep_size": get_ep_group().world_size, "fused_moe_layers": len(layers),
            "local_experts": sorted({int(module.local_num_experts) for module in layers}),
            "global_experts": sorted({int(module.global_num_experts) for module in layers}),
            "weight_dtypes": sorted({str(module.w13_weight.dtype) for module in layers}),
            "weight_devices": sorted({module.w13_weight.device.type for module in layers})}


class GraniteDiagnosticWorker:
    """Named RPC avoids enabling pickle fallback for a callable utility RPC."""

    def granite_diagnostic_inventory(self):
        return worker_inventory(self)


def inference_rank(rank, args, port, directory):
    os.environ.update(VLLM_DP_RANK=str(rank), VLLM_DP_RANK_LOCAL=str(rank),
                      VLLM_DP_SIZE=str(args.ep_size), VLLM_DP_MASTER_IP="127.0.0.1",
                      VLLM_DP_MASTER_PORT=str(port))
    from vllm import LLM, SamplingParams

    started = time.monotonic()
    llm = LLM(model=args.model_dir, dtype="bfloat16", tensor_parallel_size=1,
              pipeline_parallel_size=1, enable_expert_parallel=True,
              distributed_executor_backend="uni", trust_remote_code=False,
              enforce_eager=True, compilation_config=0, seed=17,
              max_model_len=128, max_num_seqs=4, max_num_batched_tokens=128,
              kv_cache_memory_bytes=268435456, gpu_memory_utilization=0.75,
              enable_prefix_caching=False, disable_custom_all_reduce=True,
              worker_extension_cls="check_granite_gpu_model.GraniteDiagnosticWorker",
              all2all_backend="allgather_reducescatter", disable_log_stats=True)
    try:
        inventories = llm.collective_rpc("granite_diagnostic_inventory", timeout=60)
        if len(inventories) != 1:
            raise AssertionError("expected_one_TP1_worker_per_DP_rank")
        inventory = inventories[0]
        if not (inventory["model_class"] == "GraniteMoeForCausalLM"
                and inventory["ep_size"] == args.ep_size and inventory["ep_rank"] == rank
                and inventory["fused_moe_layers"] == 32
                and inventory["local_experts"] == [40 // args.ep_size]
                and inventory["global_experts"] == [40]
                and inventory["weight_dtypes"] == ["torch.bfloat16"]
                and inventory["weight_devices"] == ["cuda"]):
            raise AssertionError("native_Granite_EP_inventory_mismatch:" + json.dumps(inventory))
        initialization_seconds = time.monotonic() - started
        output = llm.generate([{"prompt_token_ids": [10, 11, 12, 13]}], SamplingParams(
            temperature=0, max_tokens=64, ignore_eos=True, logprobs=1), use_tqdm=False)[0]
        tokens = list(output.outputs[0].token_ids)
        if len(tokens) != 64 or tokens[0] != 14:
            raise AssertionError("native_decode_length_or_HF_CPU_first_token_mismatch")
        import math
        if not all(math.isfinite(value.logprob) for step in output.outputs[0].logprobs
                   for value in step.values()):
            raise AssertionError("nonfinite_native_decode_logprob")
        row = {"rank": rank, "status": "passed_native_Granite_cold_inference_only",
               "inventory": inventory, "token_ids": tokens, "finite_logprobs": True,
               "HF_CPU_first_token_matches": True,
               "initialization_seconds_not_benchmark": round(initialization_seconds, 3),
               "total_seconds_not_benchmark": round(time.monotonic() - started, 3)}
        (directory / f"rank-{rank}.json").write_text(json.dumps(row, indent=2))
        # Allow DP engine idle coordination to finish before closing frontends.
        time.sleep(1)
    finally:
        llm.llm_engine.engine_core.shutdown()


def rank_entry(rank, args, port, directory):
    try:
        (nccl_rank if args.mode == "nccl" else inference_rank)(rank, args, port, directory)
    except Exception as exc:
        (directory / f"rank-{rank}-error.json").write_text(json.dumps(
            {"rank": rank, "error": repr(exc), "traceback": traceback.format_exc()}, indent=2))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("nccl", "inference"), required=True)
    parser.add_argument("--ep-size", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--model-dir")
    parser.add_argument("--checkpoint-report")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--timeout-s", type=float, default=600)
    args = parser.parse_args(argv)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {"status": "running", "mode": args.mode, "ep_size": args.ep_size,
             "scope": "isolated_cold_GPU_correctness_not_resident_recovery_or_F1_F2",
             "runtime_transition_verified": False, "kv_recovery_verified": False,
             "formal_ready": False,
             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    children = []
    try:
        if args.mode == "inference":
            identity = json.loads(Path(args.checkpoint_report).read_text())
            if (identity.get("content_fingerprinted") is not True
                    or hashlib.sha256((Path(args.model_dir) / "config.json").read_bytes()).hexdigest()
                    != identity["identity"]["config_sha256"]):
                raise RuntimeError("matching_fingerprinted_Granite_checkpoint_required")
            state["checkpoint_fingerprint"] = identity["fingerprint"]
        import torch
        if torch.cuda.device_count() != 4:
            raise RuntimeError("diagnostic_requires_exactly_four_visible_GPUs")
        state["versions"] = {name: version(name) for name in ("torch", "vllm", "transformers")}
        count = 4 if args.mode == "nccl" else args.ep_size
        context = mp.get_context("spawn")
        port = free_port()
        for rank in range(count):
            proc = context.Process(target=rank_entry, args=(rank, args, port, directory))
            proc.start()
            children.append(proc)
        deadline = started + args.timeout_s
        while any(proc.is_alive() for proc in children):
            if (any(proc.exitcode not in (None, 0) for proc in children)
                    or any(directory.glob("rank-*-error.json"))):
                raise RuntimeError("rank_failed_inspect_rank_error_reports")
            if time.monotonic() >= deadline:
                raise TimeoutError("bounded_GPU_correctness_deadline_exceeded")
            time.sleep(0.5)
        if any(proc.exitcode != 0 for proc in children):
            raise RuntimeError("rank_failed_inspect_rank_error_reports")
        rows = [json.loads((directory / f"rank-{rank}.json").read_text()) for rank in range(count)]
        uuids = [row.get("GPU_uuid", row.get("inventory", {}).get("GPU_uuid")) for row in rows]
        if len(set(uuids)) != count:
            raise AssertionError("worker_GPU_ownership_not_distinct")
        if args.mode == "inference" and any(row["token_ids"] != rows[0]["token_ids"] for row in rows):
            raise AssertionError("DP_rank_greedy_outputs_differ")
        state.update(status="passed_" + args.mode + "_correctness_only", workers=rows)
    except Exception as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        for proc in children:
            if proc.is_alive():
                proc.terminate()
        for proc in children:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
        state["elapsed_seconds"] = round(time.monotonic() - started, 3)
        state["child_exitcodes"] = [proc.exitcode for proc in children]
        (directory / "gpu-model-state.json").write_text(json.dumps(state, indent=2))
        print("GPU_CORRECTNESS_STATUS:", state["status"], flush=True)
    return 0 if state["status"].startswith("passed_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
