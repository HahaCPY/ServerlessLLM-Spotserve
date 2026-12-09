#!/usr/bin/env python3
"""One EP1-resident -> new EP2 native model check; not a serving resize or F1/F2."""

import argparse
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import socket
import time
import traceback
import uuid
from zoneinfo import ZoneInfo


def target_rank(rank, args, port, directory, transaction, fingerprint):
    os.environ.update(CUDA_VISIBLE_DEVICES="2,3", VLLM_DP_RANK=str(rank),
                      VLLM_DP_RANK_LOCAL=str(rank), VLLM_DP_SIZE="2",
                      VLLM_DP_MASTER_IP="127.0.0.1", VLLM_DP_MASTER_PORT=str(port))
    llm = None
    try:
        from vllm import LLM, SamplingParams

        model = directory / "target-model-metadata"
        if any(model.glob("*.safetensors")) or any(model.glob("*.bin")):
            raise RuntimeError("target_directory_must_not_contain_checkpoint_weights")
        llm = LLM(model=str(model), dtype="bfloat16", tensor_parallel_size=1,
                  pipeline_parallel_size=1, enable_expert_parallel=True,
                  distributed_executor_backend="uni", enforce_eager=True,
                  compilation_config=0, enable_prefix_caching=False, enable_eplb=False,
                  trust_remote_code=False, seed=17, max_model_len=128, max_num_seqs=2,
                  max_num_batched_tokens=128, kv_cache_memory_bytes=268435456,
                  gpu_memory_utilization=.75, disable_custom_all_reduce=True,
                  all2all_backend="allgather_reducescatter", disable_log_stats=True,
                  load_format="spotserve_resident_peer",
                  model_loader_extra_config={"manifest_path": str(directory / "source-manifest.json"),
                    "transaction_id": transaction, "model_fingerprint": fingerprint},
                  worker_extension_cls="sllm.vllm_resident_peer.ResidentPeerWorker")
        receipts = llm.collective_rpc("resident_peer_receipt", timeout=30)
        if len(receipts) != 1 or receipts[0]["ep_rank"] != rank or receipts[0]["ep_size"] != 2:
            raise RuntimeError("target_worker_rank_receipt_mismatch")
        output = llm.generate([{"prompt_token_ids": [10, 11, 12, 13]}], SamplingParams(
            temperature=0, max_tokens=64, ignore_eos=True, detokenize=False), use_tqdm=False)[0]
        tokens = list(output.outputs[0].token_ids)
        reference = json.loads(Path(args.reference_report).read_text())["workers"][0]["token_ids"]
        if len(tokens) != 64 or tokens != reference:
            raise RuntimeError("resident_peer_target_full_model_output_mismatch")
        row = {"status": "passed_native_EP2_peer_weights_only", "rank": rank,
               "weight_receipt": receipts[0], "exact_64_token_match": True, "token_ids": tokens,
               "reference": args.reference_report, "target_model_directory_has_no_checkpoint_files": True,
               "source_engine_resized": False, "kv_recovery_verified": False, "formal_ready": False}
        (directory / f"target-{rank}.json").write_text(json.dumps(row, indent=2))
        time.sleep(1)  # Native DP idle coordination before owned frontend shutdown.
    except Exception as exc:
        (directory / f"target-{rank}-error.json").write_text(json.dumps(
            {"error": repr(exc), "traceback": traceback.format_exc()}, indent=2))
        raise
    finally:
        if llm is not None:
            llm.llm_engine.engine_core.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "checkpoint-report", "reference-report", "output-dir"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "phase": "preflight", "cleanup_errors": [],
             "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
             "scope": "real_EP1_resident_GPU_to_new_EP2_weights_not_KV_or_serving_resize_or_F1_F2",
             "formal_ready": False, "kv_recovery_verified": False, "resize_committed": False}
    source, children, started = None, [], time.monotonic()

    def progress(phase, **details):
        state.update(phase=phase, **details)
        (directory / "resident-peer-state.json").write_text(json.dumps(state, indent=2))
        print("RESIDENT_PEER_PHASE:", phase, flush=True)

    try:
        import torch

        if torch.cuda.device_count() != 4:
            raise RuntimeError("requires_all_four_authorized_GPUs_visible")
        checkpoint = json.loads(Path(args.checkpoint_report).read_text())
        reference = json.loads(Path(args.reference_report).read_text())
        config_sha = hashlib.sha256((Path(args.model_dir) / "config.json").read_bytes()).hexdigest()
        if (checkpoint.get("content_fingerprinted") is not True
                or config_sha != checkpoint["identity"]["config_sha256"]
                or reference.get("checkpoint_fingerprint") != checkpoint["fingerprint"]
                or reference.get("status") != "passed_inference_correctness_only"
                or len(reference.get("workers", [{}])[0].get("token_ids", [])) != 64):
            raise RuntimeError("matching_fingerprinted_checkpoint_and_passed_reference_required")
        transaction, fingerprint = uuid.uuid4().hex, checkpoint["fingerprint"]
        metadata = directory / "target-model-metadata"
        metadata.mkdir()
        for path in Path(args.model_dir).iterdir():
            if (path.is_file() and (path.suffix == ".json" or path.name in ("merges.txt", "vocab.txt", "tokenizer.model"))
                    and not path.name.endswith(".index.json")):
                shutil.copyfile(path, metadata / path.name)
        state.update(transaction_id=transaction, checkpoint_fingerprint=fingerprint,
                     versions={name: version(name) for name in ("torch", "vllm", "nixl")},
                     target_metadata_files=sorted(path.name for path in metadata.iterdir()),
                     source_sha256={name: hashlib.sha256((Path("/repo") / name).read_bytes()).hexdigest()
                                    for name in ("sllm/vllm_resident_peer.py", "sllm/spot/resident_peer_plan.py",
                                                 "scripts/check_granite_resident_peer.py")})
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        from vllm import LLM

        progress("source_EP1_startup")
        source = LLM(model=args.model_dir, dtype="bfloat16", tensor_parallel_size=1,
                     pipeline_parallel_size=1, enable_expert_parallel=True, enforce_eager=True,
                     distributed_executor_backend="uni", trust_remote_code=False,
                     compilation_config=0, enable_prefix_caching=False, enable_eplb=False,
                     seed=17, max_model_len=128, max_num_seqs=2, max_num_batched_tokens=128,
                     kv_cache_memory_bytes=268435456, gpu_memory_utilization=.75,
                     disable_custom_all_reduce=True, disable_log_stats=True,
                     worker_extension_cls="sllm.vllm_resident_peer.ResidentPeerWorker")
        rows = source.collective_rpc("export_resident_peer_weights", timeout=90,
                                    args=(transaction, fingerprint, config_sha))
        if len(rows) != 1:
            raise RuntimeError("one_pinned_EP1_source_required")
        with (directory / "source-manifest.json").open("x") as output:
            json.dump(rows[0], output)
        progress("source_pinned_starting_checkpoint_free_EP2", source_owner=rows[0]["inventory"]["owner"],
                 source_GPU=rows[0]["inventory"]["device"])
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        context = mp.get_context("spawn")
        for rank in range(2):
            process = context.Process(target=target_rank,
                args=(rank, args, port, directory, transaction, fingerprint))
            process.start()
            children.append(process)
        deadline = time.monotonic() + 360
        while any(process.is_alive() for process in children):
            if (any(process.exitcode not in (None, 0) for process in children)
                    or any(directory.glob("target-*-error.json"))):
                raise RuntimeError("peer_target_failed_inspect_target_error_report_no_retry")
            if time.monotonic() >= deadline:
                raise TimeoutError("native_peer_target_bounded_deadline_exceeded")
            time.sleep(.25)
        if any(process.exitcode != 0 for process in children):
            raise RuntimeError("peer_target_process_failed")
        source_check = source.collective_rpc("inspect_resident_peer_source", timeout=90, args=(transaction,))
        targets = [json.loads((directory / f"target-{rank}.json").read_text()) for rank in range(2)]
        devices = [rows[0]["inventory"]["device"]] + [row["weight_receipt"]["target_GPU"] for row in targets]
        if len(set(devices)) != 3 or len(source_check) != 1 or not source_check[0]["source_weights_and_allocations_unchanged"]:
            raise RuntimeError("resident_peer_source_or_target_identity_not_preserved")
        # Every full logical source weight must be required by at least one
        # target; replicated attention/embedding weights must reach both.
        source_names = {row["shard"]["name"] for row in rows[0]["inventory"]["shards"]}
        target_names = [{receipt["name"] for receipt in row["weight_receipt"]["receipts"]} for row in targets]
        from sllm.spot.resident_peer_plan import EXPERT

        dense = {name for name in source_names if EXPERT.fullmatch(name) is None}
        experts = source_names - dense
        if (set.union(*target_names) != source_names or set.intersection(*target_names) != dense
                or len(experts) != 32 * 40 * 2):
            raise RuntimeError("full_model_EP2_expert_or_nonrouted_coverage_invalid")
        state.update(status="passed_real_EP1_resident_to_new_EP2_weights_only", phase="completed",
                     source_check=source_check, target_reports=[f"target-{rank}.json" for rank in range(2)],
                     distinct_GPU_workers=3, exact_64_tokens_both_ranks=True,
                     target_unique_peer_bytes=[row["weight_receipt"]["unique_peer_bytes"] for row in targets],
                     target_shard_counts=[row["weight_receipt"]["logical_shard_count"] for row in targets],
                     routed_expert_weight_shards_covered=len(experts), nonrouted_shards_per_target=len(dense),
                     target_model_directory_has_no_checkpoint_files=True,
                     new_target_engines_created=True, source_engine_resized=False,
                     checkpoint_free_target_weight_initialization_verified=True)
    except Exception as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        for process in children:
            if process.is_alive():
                process.terminate()
        for process in children:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        if source is not None:
            try:
                source.llm_engine.engine_core.shutdown()
            except Exception as exc:
                state["cleanup_errors"].append(repr(exc))
        state.update(child_exitcodes=[process.exitcode for process in children],
                     elapsed_including_startup_and_inference_s=round(time.monotonic() - started, 3),
                     completed_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
        if state["cleanup_errors"] and state["status"].startswith("passed_"):
            state["status"] = "cleanup_needs_review"
        (directory / "resident-peer-state.json").write_text(json.dumps(state, indent=2))
        print("RESIDENT_PEER_STATUS:", state["status"], flush=True)
    return 0 if state["status"].startswith("passed_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
