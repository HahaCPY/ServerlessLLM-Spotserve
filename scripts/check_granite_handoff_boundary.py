"""Fixed-history EP1/EP2 sampling and native precommit abort; not F1/F2.

Uses the existing isolated engine setup. Only this diagnostic requests top-20
logprobs. It does not change production tolerances, routing or readiness gates.
"""

import asyncio
import math
import time


class ReceivedAbortProbe(RuntimeError):
    """Deliberate failure only after target-owned KV has been verified."""


def compare_same_history(source_tokens, source_probs, target_tokens, target_probs):
    """Compare only steps whose input history is identical, never later steps.

    Logprobs are normalized log probabilities, not raw logits. Reporting their
    difference and top-two margins is diagnostic evidence, not a pass tolerance.
    """
    if not (len(source_tokens) >= len(target_tokens) == len(target_probs) > 0
            and len(source_probs) >= len(target_tokens)):
        raise ValueError("boundary_sample_coverage_missing")
    rows = []
    for index, target_token in enumerate(target_tokens):
        a, b = source_probs[index], target_probs[index]
        if (not a or not b or any(not math.isfinite(v) for v in (*a.values(), *b.values()))
                or source_tokens[index] not in a or target_token not in b):
            raise ValueError("finite_selected_token_logprobs_required")
        common = set(a) & set(b)
        if not common:
            raise ValueError("no_comparable_topk_logprobs")
        def margin(values):
            ordered = sorted(values.values(), reverse=True)
            if len(ordered) < 2:
                raise ValueError("top_two_logprobs_required")
            return ordered[0] - ordered[1]
        rows.append({"step": index, "input_history_identical": True,
                     "source_token": source_tokens[index], "target_token": target_token,
                     "top1_matches": source_tokens[index] == target_token,
                     "source_top1_top2_margin": margin(a), "target_top1_top2_margin": margin(b),
                     "common_topk_count": len(common),
                     "max_abs_common_logprob_difference": max(abs(a[k] - b[k]) for k in common),
                     "source_topk": a, "target_topk": b})
        if source_tokens[index] != target_token:
            break
    return {"scope": "fixed_history_top20_logprobs_not_full_logits_or_tolerance_acceptance",
            "same_history_steps": rows,
            "first_difference": next((r["step"] for r in rows if not r["top1_matches"]), None)}


def compare_layer_traces(source, target, *, same_history_steps=2):
    a, b = source["rows"], target["rows"]
    if set(a) != set(b) or len(a) != 64:
        raise ValueError("all_32_attention_and_MoE_layer_traces_required")
    if same_history_steps not in (1, 2):
        raise ValueError("one_or_two_verified_same_history_steps_required")
    summary = []
    execution_order = sorted(a, key=lambda name: (int(name[:2]), 0 if "self_attn" in name else 1))
    for step in range(same_history_steps):
        for name in execution_order:
            if len(a[name]) != 2 or len(b[name]) != 2:
                raise ValueError("two_decode_steps_per_component_required")
            row = {"step": step, "component": name}
            if a[name][step].get("positions") != b[name][step].get("positions"):
                raise ValueError("attention_decode_positions_not_identical")
            for side in ("input", "output"):
                x, y = a[name][step][side], b[name][step][side]
                if len(x) != 1536 or len(y) != 1536 or not all(math.isfinite(v) for v in x + y):
                    raise ValueError("finite_Granite_hidden_states_required")
                delta = [u - v for u, v in zip(x, y)]
                row[side + "_exact"] = x == y
                row[side + "_max_abs"] = max(abs(v) for v in delta)
                row[side + "_rms_difference"] = math.sqrt(sum(v*v for v in delta) / len(delta))
            summary.append(row)
    return {"components": summary, "excluded_steps_after_different_token": 2 - same_history_steps,
            "first_nonexact_component_per_step": [
        next((row for row in summary if row["step"] == step and not row["output_exact"]), None)
        for step in range(same_history_steps)]}


async def exercise_boundary(source, target, manifest, progress, *, layer_trace=False):
    from sllm.spot.context_fence_adapter import admission_fence
    from sllm.spot.resident_handoff_adapter import ResidentHandoffAdapter
    from sllm.vllm_nixl_handoff import KEY
    from vllm.sampling_params import SamplingParams

    prompt, output_count = [10, 11, 12, 13] * 1024, 128
    ready, observed, tasks = asyncio.Event(), [], []
    source_logprobs, oracle = [], None
    adapter = ResidentHandoffAdapter(source.engine_core, target.engine_core, manifest)

    async def collect(engine, name, tokens, count, *, rank=None, extra=None, notify=False):
        generated, probabilities, finished = [], [], False
        async for row in engine.generate({"prompt_token_ids": tokens}, SamplingParams(
                temperature=0, max_tokens=count, ignore_eos=True, detokenize=False,
                logprobs=20, extra_args=extra), name, data_parallel_rank=rank):
            if len(row.outputs) != 1:
                raise RuntimeError("boundary_single_output_required")
            completion = row.outputs[0]
            current = list(completion.token_ids)
            if current[:len(generated)] != generated or completion.logprobs is None:
                raise RuntimeError("boundary_stable_tokens_and_logprobs_required")
            generated = current
            probabilities = [{int(k): float(v.logprob) for k, v in step.items()}
                             for step in completion.logprobs]
            finished = row.finished
            if notify:
                observed[:] = generated
                source_logprobs[:] = probabilities
                if len(generated) >= 16:
                    ready.set()
        if not finished or len(generated) != count or len(probabilities) != count:
            raise RuntimeError("boundary_incomplete_sample")
        return generated, probabilities

    def forbid(*_args):
        raise RuntimeError("abort_diagnostic_must_never_publish_or_release_source")

    try:
        if layer_trace:
            await source.engine_core.collective_rpc_async("boundary_trace_install", timeout=30, args=("source",))
            for core in target.engine_core.core_engines:
                await target.engine_core._call_utility_async("collective_rpc", "boundary_trace_install", 30,
                                                            ("target",), None, engine=core)
        progress("boundary_target_startup_warmup", {})
        await collect(target, "boundary-warmup", [10, 11, 12, 13], 1, rank=0)
        progress("boundary_source_generation_and_precommit_receive", {})
        active = asyncio.create_task(collect(source, "boundary-source", prompt, output_count, notify=True))
        seen = asyncio.create_task(ready.wait())
        tasks.extend((active, seen))
        done, _ = await asyncio.wait((active, seen), timeout=120, return_when=asyncio.FIRST_COMPLETED)
        if active in done or seen not in done:
            raise RuntimeError("boundary_source_not_active_at_probe")

        def admit(export, rank):
            snapshot = export["snapshot"]["requests"][0]
            task = asyncio.create_task(collect(target, "boundary-held", snapshot["all_token_ids"],
                output_count - len(snapshot["output_token_ids"]), rank=rank,
                extra={"kv_transfer_params": export["kv_transfer_params"], KEY: export["descriptor"]}))
            tasks.append(task)
            return task

        async def audit(current):
            nonlocal oracle
            descriptor = current.export["descriptor"]
            if (descriptor["all_tokens_count"] + descriptor["block_size"] - 1) // descriptor["block_size"] != len(descriptor["source_block_ids"]):
                raise RuntimeError("boundary_pending_token_block_boundary_ineligible_no_retry")
            before, received = await asyncio.gather(current.source_control("prefix_content_digest"),
                current.target_control(current.rank, "prefix_content_digest"))
            if before != received:
                raise RuntimeError("boundary_historical_KV_not_byte_exact")
            snapshot = current.export["snapshot"]["requests"][0]
            oracle = await collect(target, "boundary-native-EP2-oracle", snapshot["all_token_ids"], 2,
                rank=current.rank, extra={"kv_transfer_params": current.export["kv_transfer_params"]})
            after = await current.target_control(current.rank, "prefix_content_digest")
            if after != before:
                raise RuntimeError("boundary_oracle_changed_primary_held_KV")
            progress("boundary_received_KV_verified_injecting_certain_precommit_abort", {
                "historical_KV_byte_exact": True, "KV_content_audit": before,
                "native_EP2_oracle_tokens": oracle[0], "native_EP2_oracle_topk": oracle[1],
                "held_KV_unchanged_after_oracle": True})
            raise ReceivedAbortProbe("intentional_received_precommit_abort")

        try:
            await adapter.execute(notice_deadline=time.monotonic() + 30, admit_target=admit,
                publish_target=forbid, release_source=forbid, audit_KV_content=audit)
        except ReceivedAbortProbe:
            pass
        else:
            raise RuntimeError("native_received_abort_not_exercised")
        fence = admission_fence(source.engine_core)
        if (adapter.transaction.status != "aborted" or not fence.gate.is_set()
                or fence.phase != "open" or adapter.commit_sent or oracle is None):
            raise RuntimeError("native_received_abort_did_not_reopen_source")
        frozen = adapter.export["snapshot"]["requests"][0]["output_token_ids"]
        tokens, probabilities = await asyncio.wait_for(active, timeout=60)
        if tokens[:len(frozen)] != frozen:
            raise RuntimeError("source_abort_changed_already_emitted_prefix")
        # The original source stream resumes on its own preserved state. The
        # ordinary EP2 oracle used exactly that same frozen KV and pending token.
        comparison = compare_same_history(tokens[len(frozen):], probabilities[len(frozen):], *oracle)
        layer_comparison = None
        if layer_trace:
            source_rows = await source.engine_core.collective_rpc_async("boundary_trace_fetch", timeout=30)
            target_rows = await target.engine_core._call_utility_async("collective_rpc", "boundary_trace_fetch", 30,
                (), None, engine=target.engine_core.core_engines[adapter.rank])
            if len(source_rows) != 1 or len(target_rows) != 1:
                raise RuntimeError("one_native_worker_trace_per_rank_required")
            progress("boundary_layer_activations_captured", {"layer_traces": {
                "source": source_rows[0], "target": target_rows[0]}})
            layer_comparison = compare_layer_traces(source_rows[0], target_rows[0],
                same_history_steps=len(comparison["same_history_steps"]))
        # One fresh request proves admission actually reopened, not only a flag.
        await collect(source, "boundary-source-readmitted", [10, 11, 12, 13], 1)
        return {"status": "passed_native_received_abort_and_fixed_history_measurement_only",
                "source_resumed": True, "source_new_admission_executed": True,
                "source_original_request_completed": True, "target_held_request_cancelled": adapter.target_task.cancelled(),
                "source_output_tokens": tokens, "frozen_output_count": len(frozen),
                "transaction_status": adapter.transaction.status, "transaction_events": adapter.transaction.events,
                "target_receipt": adapter.receipt, "source_lease_protocol": adapter.export["descriptor"]["lease_protocol"],
                "boundary_comparison": comparison, "source_released": False, "target_committed": False,
                "layer_comparison": layer_comparison,
                "cross_EP_numerical_acceptance_established": False,
                "router_scope": "no_router_publish_abort_probe_only", "formal_ready": False}
    finally:
        progress("boundary_final_state", {"adapter_status": adapter.status,
            "transaction_status": adapter.transaction.status if adapter.transaction else None,
            "commit_sent": adapter.commit_sent, "source_admission_phase": admission_fence(source.engine_core).phase})
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
