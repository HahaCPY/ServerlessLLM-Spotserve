"""Bounded direct-backend functional smoke; not a numerical/performance test."""

import asyncio
from datetime import datetime
import inspect
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 64
REQUEST_TIMEOUT_S = 120
INFERENCE_TIMEOUT_S = 300


def protocol():
    return {
        "warmup_requests": 1, "validation_requests": 4, "concurrency": 1,
        "prompt_tokens": PROMPT_TOKENS, "output_tokens": OUTPUT_TOKENS,
        "temperature": 0.0, "seed": 0, "ignore_eos": True,
        "request_timeout_s": REQUEST_TIMEOUT_S,
        "inference_timeout_s": INFERENCE_TIMEOUT_S,
        "scope": "direct_backend_response_shape_and_token_counts_only",
        "not_verified": ["semantic_or_numerical_correctness", "HTTP_router_FCFS",
                         "recovery", "elastic_resize", "formal_performance"],
    }


def write_report(output, report):
    path = Path(output) / "short-inference-results.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def prompt_ids(tokenizer, variant):
    text = (
        "Explain why clear experimental controls are useful in computer systems research. "
        if variant == "A" else
        "Describe how a distributed inference service processes a short user request. "
    )
    tokens = list(tokenizer.encode(text, add_special_tokens=False))
    if not tokens:
        raise ValueError("empty_tokenizer_encoding")
    return (tokens * ((PROMPT_TOKENS + len(tokens) - 1) // len(tokens)))[:PROMPT_TOKENS]


def validate_response(response, inputs, vocabulary_size):
    if not isinstance(response, dict) or response.get("error") or response.get("preempted"):
        raise ValueError("backend_returned_error_or_invalid_response")
    choices = response.get("choices", [])
    if len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected_single_choice")
    text = choices[0].get("message", {}).get("content")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty_generated_text")
    tokens = response.get("_spotserve_token_ids")
    if not isinstance(tokens, list) or len(tokens) != OUTPUT_TOKENS:
        raise ValueError("output_token_count_mismatch")
    if any(type(token) is not int or not 0 <= token < vocabulary_size for token in tokens):
        raise ValueError("invalid_output_token_id")
    if response.get("_spotserve_prompt_token_ids") != inputs:
        raise ValueError("prompt_token_ids_mismatch")
    usage = response.get("usage", {})
    expected = {"prompt_tokens": PROMPT_TOKENS, "completion_tokens": OUTPUT_TOKENS,
                "total_tokens": PROMPT_TOKENS + OUTPUT_TOKENS}
    if any(usage.get(key) != value for key, value in expected.items()):
        raise ValueError("usage_token_count_mismatch")
    return {"text": text, "output_token_ids": tokens, "usage": usage,
            "finish_reason": choices[0].get("finish_reason")}


async def run_short_inference(backend, output, namespace):
    from sllm.backends.startup_probe_trace import StartupTrace

    report = {"status": "running", "protocol": protocol(), "requests": []}
    write_report(output, report)
    trace = StartupTrace(output, "backend-inference", stack_interval=120)
    try:
        with trace.step("inference.get_tokenizer"):
            tokenizer = backend.engine.get_tokenizer()
            if inspect.isawaitable(tokenizer):
                tokenizer = await asyncio.wait_for(tokenizer, timeout=30)
        vocabulary_size = len(tokenizer)
        prompts = {variant: prompt_ids(tokenizer, variant) for variant in ("A", "B")}
        for index, variant in enumerate(("A", "A", "B", "A", "B")):
            request_id = f"{namespace}-request-{index}"
            row = {
                "index": index, "kind": "warmup" if index == 0 else "validation",
                "variant": variant, "request_id": request_id, "status": "started",
                "prompt_token_ids": prompts[variant],
                "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
            }
            report["requests"].append(row)
            write_report(output, report)
            started = time.monotonic()
            try:
                with trace.step("inference.generate", index=index, kind=row["kind"]):
                    response = await asyncio.wait_for(backend.generate({
                        "model": "ep4-short-inference", "request_id": request_id,
                        "input_tokens": list(prompts[variant]),
                        "max_tokens": OUTPUT_TOKENS, "temperature": 0.0,
                        "seed": 0, "ignore_eos": True, "n": 1,
                        "_spotserve_return_token_ids": True,
                    }), timeout=REQUEST_TIMEOUT_S)
                row.update(validate_response(response, prompts[variant], vocabulary_size))
                row.update(status="passed", elapsed_s=round(time.monotonic() - started, 6))
            except BaseException as exc:
                row.update(status="failed", error=repr(exc),
                           elapsed_s=round(time.monotonic() - started, 6))
                write_report(output, report)
                try:
                    pending = backend.engine.abort(request_id)
                    if inspect.isawaitable(pending):
                        await asyncio.wait_for(pending, timeout=5)
                except Exception as abort_error:
                    row["abort_error"] = repr(abort_error)
                raise
            finally:
                write_report(output, report)
        checked = report["requests"][1:]
        repeatability = {
            "A": checked[0]["output_token_ids"] == checked[2]["output_token_ids"],
            "B": checked[1]["output_token_ids"] == checked[3]["output_token_ids"],
        }
        report.update(status="passed", requests_sent=5, warmup_passed=1,
                      validation_passed=4, repeatability_observation=repeatability,
                      repeatability_is_pass_gate=False)
        return {key: report[key] for key in (
            "status", "requests_sent", "warmup_passed", "validation_passed",
            "repeatability_observation", "repeatability_is_pass_gate",
        )}
    except BaseException as exc:
        report.update(status="blocked", error=repr(exc))
        raise
    finally:
        report["requests_sent"] = len(report["requests"])
        write_report(output, report)
        trace.close()
