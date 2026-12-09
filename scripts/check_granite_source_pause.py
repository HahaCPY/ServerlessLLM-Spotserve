#!/usr/bin/env python3
"""Real Granite single-core source pause/continuation; NOT a recovery benchmark."""

import argparse
import asyncio
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback
import uuid
from zoneinfo import ZoneInfo


class SingleCoreCanaryWorker:
    def source_pause_inventory(self):
        import torch

        model = self.model_runner.model
        rows = [(name, list(value.shape), str(value.dtype), str(value.device), value.data_ptr())
                for name, value in model.named_parameters(remove_duplicate=False)]
        return {"GPU_uuid": str(torch.cuda.get_device_properties(self.device).uuid),
                "model_class": type(model).__name__, "parameter_bindings": len(rows),
                "allocation_metadata_digest": hashlib.sha256(json.dumps(rows).encode()).hexdigest(),
                "weight_tensor_content_hashed": False}


async def exercise(engine, params_factory, prompt, *, output_tokens=128, pause_after=16,
                   hold_s=1.0, timeout_s=180.0, progress=None):
    from sllm.vllm_single_core_fence import SingleCoreSourceFence

    emit = progress or (lambda *args: None)
    tasks = []

    async def collect(name, count, first=None, observed=None, short=False):
        tokens, finished = [], False
        async for output in engine.generate(
                {"prompt_token_ids": [10, 11, 12, 13] if short else prompt},
                params_factory(count), name):
            if len(output.outputs) != 1:
                raise RuntimeError("source_pause_requires_one_output_per_request")
            new = list(output.outputs[0].token_ids)
            if new[:len(tokens)] != tokens:
                raise RuntimeError("source_pause_output_prefix_changed")
            tokens, finished = new, output.finished
            if observed is not None:
                observed[:] = tokens
            if first is not None and len(tokens) >= pause_after:
                first.set()
        if not finished or len(tokens) != count:
            raise RuntimeError("source_pause_incomplete_output")
        return tokens

    async def run():
        emit("uninterrupted_4k_reference", {})
        before = await engine.engine_core.collective_rpc_async("source_pause_inventory", timeout=30)
        reference = await collect("single-core-reference", output_tokens)
        observed, first = [], asyncio.Event()
        active = asyncio.create_task(collect("single-core-paused", output_tokens, first, observed))
        seen = asyncio.create_task(first.wait())
        tasks.extend((active, seen))
        done, _ = await asyncio.wait((active, seen), timeout=60, return_when=asyncio.FIRST_COMPLETED)
        if active in done:
            await active
            raise RuntimeError("request_completed_before_pause_inconclusive")
        if seen not in done:
            raise TimeoutError("no_initial_tokens_before_pause")
        fence = SingleCoreSourceFence(engine.engine_core, uuid.uuid4().hex)
        row = await fence.pause()
        emit("source_frozen", {"frozen": row})
        requests = row["source_snapshot"]["requests"]
        if len(requests) != 1:
            raise RuntimeError("source_pause_requires_one_live_source_request")
        request = requests[0]
        if (not 0 < len(request["output_token_ids"]) < output_tokens
                or request["all_token_ids"][:len(prompt)] != prompt
                or request["num_computed_tokens"] < len(prompt)
                or request["all_token_ids"][request["num_computed_tokens"]:] != request["pending_token_ids"]
                or not any(request["kv_block_ids"])):
            raise RuntimeError("source_pause_computed_prefix_or_live_KV_invalid")
        newcomer = asyncio.create_task(collect("single-core-blocked-newcomer", 8, short=True))
        tasks.append(newcomer)
        await asyncio.sleep(.1)  # Drain outputs already delivered before freeze ACK.
        quiet_tokens = list(observed)
        await asyncio.sleep(hold_s)
        held = await fence.inspect()
        if (active.done() or newcomer.done() or observed != quiet_tokens
                or held["metadata_digest"] != row["metadata_digest"]
                or held["source_snapshot"] != row["source_snapshot"]):
            raise RuntimeError("source_pause_or_admission_or_metadata_not_stable")
        newcomer.cancel()
        cancelled = (await asyncio.gather(newcomer, return_exceptions=True))[0]
        if not isinstance(cancelled, asyncio.CancelledError):
            raise RuntimeError("blocked_newcomer_was_not_cancelled")
        await fence.resume_source()
        actual = await active
        if actual != reference:
            raise RuntimeError("source_pause_exact_continuation_mismatch")
        reopened = await collect("single-core-reopened", 8, short=True)
        after = await engine.engine_core.collective_rpc_async("source_pause_inventory", timeout=30)
        if before != after:
            raise RuntimeError("source_model_parameter_bindings_changed")
        return {"exact_output_token_match": True, "reference_token_ids": reference,
                "resumed_token_ids": actual, "prompt_tokens": len(prompt),
                "output_tokens": output_tokens, "frozen": row,
                "source_KV_block_metadata_stable": True, "new_admission_blocked": True,
                "admission_reopened_tokens": len(reopened), "weight_allocations_unchanged": True,
                "worker_inventory": before, "source_only": True,
                "KV_tensor_bytes_compared": False, "target_owned_kv_ack": False,
                "resize_committed": False, "kv_recovery_verified": False, "formal_ready": False}

    try:
        return await asyncio.wait_for(run(), timeout=timeout_s)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--checkpoint-report", required=True)
    parser.add_argument("--overlay-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    state = {"status": "running", "scope": "real_Granite_EP1_source_pause_only_not_handoff_or_F1_F2",
             "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(), "phase": "source_preflight",
             "kv_recovery_verified": False, "resize_committed": False, "formal_ready": False,
             "cleanup_errors": []}
    engine = None

    def save():
        (directory / "source-pause-state.json").write_text(json.dumps(state, indent=2))

    def progress(phase, details):
        state.update(phase=phase, **details)
        save()
        print("SOURCE_PAUSE_PHASE:", phase, flush=True)

    async def run():
        nonlocal engine
        import torch
        import vllm.v1.engine.core
        import vllm.v1.engine.core_client
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.config import CompilationConfig
        from vllm.config.compilation import CompilationMode
        from vllm.sampling_params import SamplingParams
        from vllm.v1.engine.async_llm import AsyncLLM

        if torch.cuda.device_count() != 4:
            raise RuntimeError("requires_all_four_authorized_GPUs_visible")
        identity = json.loads(Path(args.checkpoint_report).read_text())
        if (identity.get("content_fingerprinted") is not True
                or hashlib.sha256((Path(args.model_dir) / "config.json").read_bytes()).hexdigest()
                != identity["identity"]["config_sha256"]):
            raise RuntimeError("matching_real_Granite_checkpoint_required")
        overlay = json.loads(Path(args.overlay_manifest).read_text())
        for module, name in ((vllm.v1.engine.core, "core.py"), (vllm.v1.engine.core_client, "core_client.py")):
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != overlay["overlay_source_sha256"]["v1/engine/" + name]:
                raise RuntimeError("native_source_overlay_not_loaded:" + name)
        state.update(checkpoint_fingerprint=identity["fingerprint"], overlay=overlay,
                     source_sha256={name: hashlib.sha256((Path("/repo") / name).read_bytes()).hexdigest()
                                    for name in ("sllm/vllm_single_core_fence.py", "sllm/vllm_context_fence.py",
                                                 "sllm/spot/context_fence_adapter.py")},
                     versions={name: version(name) for name in ("torch", "vllm", "ray")})
        progress("native_EP1_startup", {})
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=args.model_dir, dtype="bfloat16", seed=17, trust_remote_code=False,
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            distributed_executor_backend="uni", enable_expert_parallel=True,
            enforce_eager=True, compilation_config=CompilationConfig(mode=CompilationMode.NONE),
            enable_prefix_caching=False,
            enable_eplb=False, enable_dbo=False, async_scheduling=False,
            max_model_len=4352, max_num_seqs=2, max_num_batched_tokens=4096,
            kv_cache_memory_bytes=1073741824, gpu_memory_utilization=.75,
            disable_custom_all_reduce=True, disable_log_stats=True,
            worker_extension_cls="check_granite_source_pause.SingleCoreCanaryWorker"))
        prompt = [10, 11, 12, 13] * 1024
        result = await exercise(engine, lambda count: SamplingParams(
            temperature=0, max_tokens=count, ignore_eos=True, detokenize=False), prompt,
            progress=progress, timeout_s=360)
        state.update(status="passed_real_Granite_EP1_source_pause_only", phase="completed", result=result)

    async def owned_run():
        nonlocal engine
        try:
            await run()
        finally:
            if engine is not None:
                try:
                    engine.shutdown()
                except Exception as exc:
                    state["cleanup_errors"].append(repr(exc))
                engine = None

    try:
        asyncio.run(owned_run())
    except Exception as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        if engine is not None:
            try:
                engine.shutdown()
            except Exception as exc:
                state["cleanup_errors"].append(repr(exc))
        if state["cleanup_errors"] and state["status"].startswith("passed_"):
            state["status"] = "cleanup_needs_review"
        state.update(elapsed_seconds=round(time.monotonic() - started, 3),
                     completed_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
        save()
        print("SOURCE_PAUSE_STATUS:", state["status"], flush=True)
    return 0 if state["status"].startswith("passed_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
