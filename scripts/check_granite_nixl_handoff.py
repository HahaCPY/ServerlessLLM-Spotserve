#!/usr/bin/env python3
"""One real EP1 NIXL handoff, source exit, exact continuation; not F1/F2."""

import argparse
import asyncio
from datetime import datetime
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import shutil
import time
import traceback
import uuid
from zoneinfo import ZoneInfo


async def exercise(source, target, fingerprint, progress):
    from sllm.spot.context_fence_adapter import admission_fence
    from sllm.vllm_nixl_handoff import ABI, KEY, digest
    from sllm.spot.resident_lease import LEASE_PROTOCOL, descriptor_duration, local_deadline
    from vllm.sampling_params import SamplingParams

    transaction = uuid.uuid4().hex
    prompt, output_count = [10, 11, 12, 13] * 1024, 128
    tasks, source_outputs, target_outputs = [], [], []
    shutting_source_down = False

    async def utility(engine, action, payload=None):
        return await asyncio.wait_for(engine.engine_core.call_utility_async(
            "nixl_handoff_control", action, transaction, payload or {}), timeout=30)

    async def collect(engine, name, tokens, count, observed=None, ready=None, extra=None):
        result, finished = [], False
        async for output in engine.generate({"prompt_token_ids": tokens}, SamplingParams(
                temperature=0, max_tokens=count, ignore_eos=True, detokenize=False,
                extra_args=extra), name):
            if len(output.outputs) != 1:
                raise RuntimeError("handoff_requires_one_greedy_output")
            current = list(output.outputs[0].token_ids)
            if current[:len(result)] != result:
                raise RuntimeError("handoff_output_prefix_changed")
            result, finished = current, output.finished
            if observed is not None:
                observed[:] = result
            if ready is not None and len(result) >= 16:
                ready.set()
        if not finished or len(result) != count:
            raise RuntimeError("handoff_incomplete_output")
        return result

    try:
        capabilities = [await utility(engine, "capabilities") for engine in (source, target)]
        identities = [row["identity"] for row in capabilities]
        if (any(row["abi"] != ABI or row.get("lease_protocol") != LEASE_PROTOCOL for row in capabilities)
                or len({row["engine_id"] for row in identities}) != 2
                or len({row["gpu_uuid"] for row in identities}) != 2):
            raise RuntimeError("handoff_distinct_native_GPU_workers_required")
        progress("both_engines_initialized", {"worker_identities": identities})
        reference = await collect(source, "handoff-reference", prompt, output_count)
        ready = asyncio.Event()
        active = asyncio.create_task(collect(source, "handoff-source", prompt, output_count,
                                             source_outputs, ready))
        seen = asyncio.create_task(ready.wait())
        tasks.extend((active, seen))
        done, _ = await asyncio.wait((active, seen), timeout=60,
                                     return_when=asyncio.FIRST_COMPLETED)
        if active in done:
            await active
            raise RuntimeError("source_completed_before_freeze_inconclusive")
        if seen not in done:
            raise TimeoutError("source_initial_tokens_missing")
        fence = admission_fence(source.engine_core)
        async with fence.lock:
            if fence.transaction is not None:
                raise RuntimeError("source_admission_already_claimed")
            fence.transaction, fence.phase = transaction, "quiescing"
            fence.gate.clear()
            freeze_started = time.monotonic()
            exported = await utility(source, "freeze_export", {"model_fingerprint": fingerprint})
        fence.phase = "frozen"
        request = exported["snapshot"]["requests"][0]
        frozen_output = request["output_token_ids"]
        if (request["all_token_ids"] != prompt + frozen_output
                or not 0 < len(frozen_output) < output_count):
            raise RuntimeError("frozen_source_prefix_invalid")
        progress("source_frozen_waiting_for_target_KV", {"export": exported})
        destination = asyncio.create_task(collect(
            target, "handoff-target", request["all_token_ids"], output_count - len(frozen_output),
            target_outputs, extra={"kv_transfer_params": exported["kv_transfer_params"],
                                   KEY: exported["descriptor"]}))
        tasks.append(destination)
        deadline = local_deadline(freeze_started, descriptor_duration(exported["descriptor"]))
        while True:
            if destination.done():
                await destination
                raise RuntimeError("target_decoded_before_receive_commit")
            if active.done():
                await active
                raise RuntimeError("source_exited_before_target_ACK")
            if time.monotonic() >= deadline:
                raise TimeoutError("native_target_KV_ACK_not_received_within_grace")
            receipt = await utility(target, "target_receipt")
            if receipt["status"] == "target_owned_received_held":
                break
            if receipt["status"] not in ("not_admitted", "receiving"):
                raise RuntimeError("native_target_receive_rejected:" + json.dumps(receipt))
            await asyncio.sleep(.02)
        if target_outputs or destination.done():
            raise RuntimeError("target_not_held_before_ACK")
        authorization = await utility(source, "authorize_source_release", {"receipt": receipt})
        progress("target_KV_received_held_source_release_authorized", {
            "receipt": receipt, "release_authorization": authorization})
        processes = list(source.engine_core.resources.engine_manager.processes)
        if not processes or any(not process.is_alive() for process in processes):
            raise RuntimeError("source_process_identity_missing_before_shutdown")
        shutting_source_down = True
        source.shutdown()
        exited = [{"pid": process.pid, "exitcode": process.exitcode,
                   "alive": process.is_alive()} for process in processes]
        if any(row["alive"] for row in exited):
            raise RuntimeError("source_process_still_alive_no_target_commit")
        source_dead_at = time.monotonic()
        if target_outputs:
            raise RuntimeError("target_decoded_before_source_exit_and_commit")
        commit = await utility(target, "commit_target", {"receipt_digest": digest(receipt)})
        if commit["status"] != "target_committed":
            raise RuntimeError("target_commit_not_acknowledged")
        committed_at = time.monotonic()
        actual = frozen_output + await destination
        if actual != reference:
            raise RuntimeError("handoff_exact_128_token_continuation_mismatch")
        return {"exact_output_token_match": True, "reference_token_ids": reference,
                "resumed_token_ids": actual, "prompt_tokens": len(prompt),
                "output_tokens": output_count, "frozen_output_tokens": len(frozen_output),
                "worker_identities": identities, "receipt": receipt,
                "release_authorization": authorization, "source_processes_after_shutdown": exited,
                "source_dead_monotonic_s": source_dead_at, "target_committed_monotonic_s": committed_at,
                "target_ACK_before_decode": True, "source_exited_before_target_commit": True,
                "target_KV_owned_not_source_lease": True,
                "grace_seconds": 30.0,
                "freeze_to_release_authorized_seconds": authorization["authorized_monotonic_s"] - freeze_started,
                "kv_recovery_verified": True,
                "scope": "single_host_EP1_native_NIXL_KV_only_preinitialized_models",
                "checkpoint_fallback_allowed": False, "weight_resize_tested": False,
                "resize_committed": False, "formal_ready": False}
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        # Source shutdown deliberately interrupts its original output stream.
        # Earlier errors are never swallowed by the normal success path above.
        if shutting_source_down:
            progress("owned_tasks_closed", {"source_output_task_end": type(results[0]).__name__})


async def exercise_joining(source, target, manifest, reference_path, progress, *, diagnose_mismatch=False,
                           native_KV_oracle=False):
    from sllm.spot.resident_handoff_adapter import ResidentHandoffAdapter
    from sllm.vllm_nixl_handoff import KEY
    from vllm.sampling_params import SamplingParams

    saved = json.loads(Path(reference_path).read_text())
    if (saved.get("checkpoint_fingerprint") != manifest["model_fingerprint"]
            or saved.get("status") != "passed_real_Granite_EP1_NIXL_handoff_only"):
        raise RuntimeError("joining_requires_matching_saved_4K_reference")
    reference = saved["result"]["reference_token_ids"]
    prompt, seen, observed, tasks = [10, 11, 12, 13] * 1024, asyncio.Event(), [], []
    if len(reference) != 128:
        raise RuntimeError("joining_saved_reference_not_128_tokens")

    async def collect(engine, request_id, tokens, count, *, extra=None, rank=None, notify=False):
        output_tokens, finished = [], False
        async for row in engine.generate({"prompt_token_ids": tokens}, SamplingParams(
                temperature=0, max_tokens=count, ignore_eos=True, detokenize=False, extra_args=extra),
                request_id, data_parallel_rank=rank):
            current = list(row.outputs[0].token_ids)
            if current[:len(output_tokens)] != output_tokens:
                raise RuntimeError("joining_output_prefix_changed")
            output_tokens, finished = current, row.finished
            if notify:
                observed[:] = output_tokens
                if len(output_tokens) >= 16:
                    seen.set()
        if not finished or len(output_tokens) != count:
            raise RuntimeError("joining_incomplete_output")
        return output_tokens

    adapter = ResidentHandoffAdapter(source.engine_core, target.engine_core, manifest)
    released = False
    route = {"owner": "source", "epoch": 0}
    try:
        # Native DP communication/first-decode startup warmup is preparation,
        # not an additional benchmark or measured recovery. Its cost is not
        # hidden in a claimed end-to-end latency: formal_ready remains false.
        progress("joining_target_native_startup_warmup", {})
        await collect(target, "joining-startup-warmup", [10, 11, 12, 13], 1, rank=0)
        progress("joining_source_active_before_transaction", {})
        active = asyncio.create_task(collect(source, "joining-active-source", prompt, 128, notify=True))
        ready = asyncio.create_task(seen.wait())
        tasks.extend((active, ready))
        done, _ = await asyncio.wait((active, ready), timeout=120, return_when=asyncio.FIRST_COMPLETED)
        if active in done:
            await active
            raise RuntimeError("joining_source_completed_before_transaction")
        if ready not in done:
            raise TimeoutError("joining_source_first_decode_not_ready")

        def admit(export, rank):
            snapshot = export["snapshot"]["requests"][0]
            task = asyncio.create_task(collect(target, "joining-resumed-target", snapshot["all_token_ids"],
                128 - len(snapshot["output_token_ids"]), rank=rank,
                extra={"kv_transfer_params": export["kv_transfer_params"], KEY: export["descriptor"]}))
            tasks.append(task)
            return task

        async def publish(transaction, owner):
            if route != {"owner": "source", "epoch": 0}:
                raise RuntimeError("joining_local_route_epoch_changed")
            route.update(owner=owner, epoch=1, transaction_id=transaction)
            return {"status": "target_active", "transaction_id": transaction, "target_owner": owner}

        async def release(transaction):
            nonlocal released
            processes = list(source.engine_core.resources.engine_manager.processes)
            source.shutdown()
            if not processes or any(process.is_alive() for process in processes):
                raise RuntimeError("joining_source_release_not_observed")
            released = True
            return {"status": "source_released", "transaction_id": transaction}

        progress("joining_weight_KV_transaction", {})
        started = time.monotonic()
        kv_audit, native_oracle_tokens = None, None

        async def audit(current):
            nonlocal kv_audit, native_oracle_tokens
            before, after = await asyncio.gather(current.source_control("prefix_content_digest"),
                                                 current.target_control(current.rank, "prefix_content_digest"))
            kv_audit = {"source": before, "target": after, "byte_exact": before == after}
            progress("joining_KV_content_audit", {"KV_content_audit": kv_audit})
            if before != after:
                raise RuntimeError("joining_native_received_KV_tensor_bytes_mismatch")
            if native_KV_oracle:
                descriptor = current.export["descriptor"]
                if (descriptor["all_tokens_count"] + descriptor["block_size"] - 1) // descriptor["block_size"] != len(descriptor["source_block_ids"]):
                    raise RuntimeError("native_KV_oracle_ineligible_pending_token_block_boundary_no_retry")
                snapshot = current.export["snapshot"]["requests"][0]
                # Same historical KV and same EP2 shape; no SpotServe descriptor
                # means both connector matching and scheduler receive/decode use
                # their ordinary native implementations, without hold/commit.
                progress("joining_native_no_hold_KV_oracle", {})
                native_oracle_tokens = await collect(target, "joining-native-no-hold-KV-oracle",
                    snapshot["all_token_ids"], 128 - len(snapshot["output_token_ids"]),
                    rank=current.rank, extra={"kv_transfer_params": current.export["kv_transfer_params"]})
                after_oracle = await current.target_control(current.rank, "prefix_content_digest")
                progress("joining_native_KV_oracle_captured", {
                    "native_no_hold_KV_oracle_tokens": native_oracle_tokens,
                    "primary_KV_unchanged_after_oracle": after_oracle == before,
                    "native_oracle_scope": "same_historical_KV_same_EP2_native_no_SpotServe_hold_commit"})
                if after_oracle != before:
                    raise RuntimeError("native_oracle_changed_primary_held_KV")

        result = await adapter.execute(notice_deadline=started + 30, admit_target=admit,
                                       publish_target=publish, release_source=release,
                                       audit_KV_content=audit if diagnose_mismatch else None)
        frozen_output = adapter.export["snapshot"]["requests"][0]["output_token_ids"]
        resumed = await adapter.target_task
        actual = frozen_output + resumed
        progress("joining_output_comparison", {"transaction_result": result,
            "transaction_events": adapter.transaction.events, "native_target_KV_receipt": adapter.receipt,
            "frozen_output_tokens": frozen_output, "actual_output_tokens": actual,
            "reference_output_tokens": reference, "frozen_prefix_matches_EP1_reference":
                frozen_output == reference[:len(frozen_output)],
            "native_no_hold_KV_oracle_matches_restored_prefix":
                None if native_oracle_tokens is None else resumed[:len(native_oracle_tokens)] == native_oracle_tokens,
            "first_difference": next((i for i, (a, b) in enumerate(zip(actual, reference)) if a != b), None)})
        if diagnose_mismatch and not native_KV_oracle and actual != reference:
            # One causal control, only after a mismatch: recompute the SAME
            # frozen token prefix on EP2, without attaching any restore state.
            # This distinguishes EP-shape output differences from KV movement.
            progress("joining_plain_EP2_counterfactual_same_prefix", {})
            normal = await collect(target, "joining-plain-EP2-counterfactual",
                                   adapter.export["snapshot"]["requests"][0]["all_token_ids"],
                                   len(resumed), rank=adapter.rank)
            progress("joining_counterfactual_comparison", {
                "counterfactual_EP2_output_tokens": normal,
                "restored_EP2_matches_plain_EP2": resumed == normal,
                "restored_vs_plain_EP2_first_difference": next(
                    (i for i, (a, b) in enumerate(zip(resumed, normal)) if a != b), None)})
        if not released or actual != reference:
            raise RuntimeError("joining_released_source_target_exact_continuation_failed")
        return {"status": "passed_native_weight_KV_transaction_local_route_only",
                "transaction": result, "transaction_events": adapter.transaction.events,
                "weight_manifest_digest": manifest["manifest_digest"],
                "native_target_KV_receipt": adapter.receipt, "local_route": route,
                "source_process_exited_after_target_commit": True, "exact_128_token_match": True,
                "reference_token_ids": reference, "resumed_token_ids": actual,
                "KV_content_audit": kv_audit,
                "source_frozen_output_tokens": len(frozen_output),
                "prompt_tokens": len(prompt), "output_tokens": 128,
                "transaction_seconds_including_remaining_decode_not_formal_latency": time.monotonic() - started,
                "notice_budget_includes_cold_target_preparation": False,
                "startup_warmup_requests": 1, "router_scope": "local_callback_epoch_not_HTTP_roundrobin",
                "native_abort_path_tested": False, "formal_ready": False}
    finally:
        progress("joining_transaction_final_state", {"adapter_status": adapter.status,
            "native_transaction_status": adapter.transaction.status if adapter.transaction else None,
            "source_released": released, "local_route": route})
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model-dir", "checkpoint-report", "overlay-manifest", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--joining-peer", action="store_true")
    parser.add_argument("--reference-report")
    parser.add_argument("--diagnose-output-mismatch", action="store_true")
    parser.add_argument("--native-KV-oracle", action="store_true")
    parser.add_argument("--abort-boundary", action="store_true",
                        help="New duration-protocol fixed-history/received-abort diagnostic, not old exact-output retry")
    parser.add_argument("--layer-trace", action="store_true", help="Only with --abort-boundary: two eager decode steps")
    args = parser.parse_args(argv)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "phase": "preflight", "cleanup_errors": [],
             "scope": "real_Granite_EP1_native_NIXL_handoff_not_resize_or_F1_F2",
             "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
             "kv_recovery_verified": False, "resize_committed": False, "formal_ready": False}
    engines, started = [], time.monotonic()
    if args.joining_peer:
        if not args.reference_report and not args.abort_boundary:
            parser.error("--joining-peer requires --reference-report")
        state["scope"] = "native_peer_weights_and_EP2_KV_transaction_local_route_not_HTTP_or_F1_F2"
    if args.abort_boundary:
        if not args.joining_peer:
            parser.error("--abort-boundary requires --joining-peer")
        state["scope"] = "fixed_history_logprob_measurement_and_native_received_abort_not_F1_F2"
    if args.layer_trace and not args.abort_boundary:
        parser.error("--layer-trace requires --abort-boundary")

    def progress(phase, details):
        state.update(phase=phase, **details)
        (directory / "nixl-handoff-state.json").write_text(json.dumps(state, indent=2))
        print("NIXL_HANDOFF_PHASE:", phase, flush=True)

    async def run():
        import torch
        import vllm.v1.engine.core
        import vllm.v1.engine.core_client
        from vllm.config import CompilationConfig, KVTransferConfig
        from vllm.config.compilation import CompilationMode
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        if torch.cuda.device_count() != 4:
            raise RuntimeError("all_four_authorized_GPUs_must_be_visible")
        checkpoint = json.loads(Path(args.checkpoint_report).read_text())
        if (checkpoint.get("content_fingerprinted") is not True
                or hashlib.sha256((Path(args.model_dir) / "config.json").read_bytes()).hexdigest()
                != checkpoint["identity"]["config_sha256"]):
            raise RuntimeError("fingerprinted_real_Granite_checkpoint_required")
        overlay = json.loads(Path(args.overlay_manifest).read_text())
        for module in (vllm.v1.engine.core, vllm.v1.engine.core_client):
            name = "v1/engine/" + Path(module.__file__).name
            if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != overlay["overlay_source_sha256"][name]:
                raise RuntimeError("native_overlay_not_loaded:" + name)
        state.update(checkpoint_fingerprint=checkpoint["fingerprint"], overlay=overlay,
                     versions={name: version(name) for name in ("vllm", "torch", "nixl")},
                     source_sha256={name: hashlib.sha256((Path("/repo") / name).read_bytes()).hexdigest()
                                    for name in ("sllm/vllm_nixl_handoff.py", "sllm/spot/nixl_handoff_scheduler.py",
                                                 "sllm/spot/nixl_handoff_connector.py",
                                                 "sllm/vllm_resident_peer.py", "sllm/spot/resident_peer_plan.py",
                                                 "sllm/spot/resident_handoff_adapter.py",
                                                 "sllm/spot/resident_lease.py",
                                                 "scripts/check_granite_handoff_boundary.py",
                                                 "scripts/granite_boundary_trace_worker.py",
                                                 "scripts/check_granite_nixl_handoff.py")})
        # Ports are reserved simultaneously, then released immediately before
        # startup. All sockets live in this disposable network namespace.
        sockets = [socket.socket() for _ in range(2)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        ports = [sock.getsockname()[1] for sock in sockets]
        if args.joining_peer:
            extra_socket = socket.socket()
            extra_socket.bind(("127.0.0.1", ports[1] + 1))
            sockets.append(extra_socket)
        for sock in sockets:
            sock.close()
        try:
            manifest = None
            for index, role in enumerate(("kv_producer", "kv_consumer")):
                progress("native_engine_startup_" + str(index), {})
                os.environ["CUDA_VISIBLE_DEVICES"] = "2,3" if args.joining_peer and index else str(index)
                os.environ["VLLM_NIXL_SIDE_CHANNEL_HOST"] = "127.0.0.1"
                os.environ["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(ports[index])
                options = {}
                model_path = args.model_dir
                if args.joining_peer and index:
                    options.update(data_parallel_size_local=2, data_parallel_backend="mp",
                        load_format="spotserve_resident_peer", all2all_backend="allgather_reducescatter",
                        model_loader_extra_config={"manifest_path": str(directory / "source-manifest.json"),
                            "transaction_id": manifest["transaction_id"], "model_fingerprint": checkpoint["fingerprint"]})
                    model_path = str(directory / "target-model-metadata")
                engines.append(AsyncLLM.from_engine_args(AsyncEngineArgs(
                    model=model_path, dtype="bfloat16", seed=17, trust_remote_code=False,
                    tensor_parallel_size=1, pipeline_parallel_size=1,
                    data_parallel_size=2 if args.joining_peer and index else 1,
                    distributed_executor_backend="uni", enable_expert_parallel=True,
                    enforce_eager=True, compilation_config=CompilationConfig(mode=CompilationMode.NONE),
                    enable_prefix_caching=False, enable_eplb=False, enable_dbo=False,
                    async_scheduling=False, max_model_len=4352, max_num_seqs=2,
                    max_num_batched_tokens=4096, kv_cache_memory_bytes=1073741824,
                    gpu_memory_utilization=.75, disable_custom_all_reduce=True, disable_log_stats=True,
                    scheduler_cls="sllm.spot.nixl_handoff_scheduler.NixlHandoffScheduler",
                    worker_extension_cls=("granite_boundary_trace_worker.BoundaryTraceWorker" if args.layer_trace
                                          else "sllm.vllm_resident_peer.ResidentPeerWorker" if args.joining_peer
                                          else "sllm.vllm_nixl_handoff.NixlHandoffWorker"),
                    additional_config={"spotserve_checkpoint_fingerprint": checkpoint["fingerprint"]},
                    kv_transfer_config=KVTransferConfig(
                        kv_connector="SpotServeNixlConnector", kv_role=role, kv_buffer_device="cuda",
                        kv_connector_module_path="sllm.spot.nixl_handoff_connector",
                        engine_id=uuid.uuid4().hex, kv_connector_extra_config={"num_threads": 1}), **options)))
                if args.joining_peer and not index:
                    progress("joining_exporting_pinned_resident_weights", {})
                    rows = await engines[0].engine_core.collective_rpc_async("export_resident_peer_weights",
                        timeout=90, args=(uuid.uuid4().hex, checkpoint["fingerprint"], checkpoint["identity"]["config_sha256"]))
                    if len(rows) != 1:
                        raise RuntimeError("one_resident_source_manifest_required")
                    manifest = rows[0]
                    with (directory / "source-manifest.json").open("x") as output:
                        json.dump(manifest, output)
                    metadata = directory / "target-model-metadata"
                    metadata.mkdir()
                    for path in Path(args.model_dir).iterdir():
                        if (path.is_file() and (path.suffix == ".json" or path.name in ("merges.txt", "vocab.txt", "tokenizer.model"))
                                and not path.name.endswith(".index.json")):
                            shutil.copyfile(path, metadata / path.name)
            if args.abort_boundary:
                from check_granite_handoff_boundary import exercise_boundary
                result = await asyncio.wait_for(exercise_boundary(engines[0], engines[1], manifest,
                                                                  progress, layer_trace=args.layer_trace), timeout=240)
                state.update(status="passed_native_abort_boundary_measurement_only", phase="completed", result=result)
            elif args.joining_peer:
                result = await asyncio.wait_for(exercise_joining(engines[0], engines[1], manifest,
                    args.reference_report, progress, diagnose_mismatch=args.diagnose_output_mismatch,
                    native_KV_oracle=args.native_KV_oracle), timeout=360)
                state.update(status="passed_real_Granite_peer_weights_EP2_KV_local_transaction_only",
                             phase="completed", kv_recovery_verified=True, result=result)
            else:
                result = await asyncio.wait_for(exercise(engines[0], engines[1], checkpoint["fingerprint"],
                                                         progress), timeout=240)
                state.update(status="passed_real_Granite_EP1_NIXL_handoff_only", phase="completed",
                             kv_recovery_verified=True, result=result)
        finally:
            for engine in engines:
                try:
                    engine.shutdown()
                except Exception as exc:
                    state["cleanup_errors"].append(repr(exc))

    try:
        asyncio.run(run())
    except Exception as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        if state["cleanup_errors"] and state["status"].startswith("passed_"):
            state["status"] = "cleanup_needs_review"
        state.update(elapsed_seconds=round(time.monotonic() - started, 3),
                     completed_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
        (directory / "nixl-handoff-state.json").write_text(json.dumps(state, indent=2))
        print("NIXL_HANDOFF_STATUS:", state["status"], flush=True)
    return 0 if state["status"].startswith("passed_") else 2


if __name__ == "__main__":
    raise SystemExit(main())
