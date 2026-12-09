"""One-token raw-logit measurements; no runtime patch, model load or pass gate.

Recomputed equal token prefixes are not identical historical KV. This helper
deliberately rejects historical-KV labels without a separate native experiment.
"""

import hashlib
import json
import math


def token_digest(tokens):
    if not isinstance(tokens, list) or not tokens or any(type(x) is not int or x < 0 for x in tokens):
        raise ValueError("nonempty_explicit_token_prefix_required")
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


async def capture_next_token(engine, prefix, *, case_id, repeat, model_metadata_signature,
                             params_factory=None):
    config = engine.vllm_config
    model, parallel = config.model_config, config.parallel_config
    vocab = model.hf_config.vocab_size
    prefix_hash = token_digest(prefix)
    if (config.cache_config.enable_prefix_caching is not False
            or config.kv_transfer_config is not None or config.speculative_config is not None
            or model.logprobs_mode != "raw_logits" or type(vocab) is not int or not 2 <= vocab <= 262144
            or model.max_logprobs < vocab
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size not in (1, 2, 4) or not parallel.enable_expert_parallel
            or not isinstance(case_id, str) or not case_id or type(repeat) is not int or repeat not in (0, 1)
            or not isinstance(model_metadata_signature, str) or len(model_metadata_signature) != 64
            or any(token >= vocab for token in prefix)):
        raise ValueError("native_raw_logits_full_vocab_TP1_PP1_EP_config_required")
    if params_factory is None:
        from vllm import SamplingParams
        params_factory = SamplingParams
    params = params_factory(temperature=0, max_tokens=1, ignore_eos=True, detokenize=False,
                            logprobs=vocab, seed=17)
    # No kv_transfer_params or restore descriptor: this is an intentional
    # prefix-recompute control, never a historical-KV or handoff success.
    final = None
    async for output in engine.generate({"prompt_token_ids": list(prefix)}, params,
            "%s-ep%d-r%d" % (case_id, parallel.data_parallel_size, repeat), data_parallel_rank=0):
        if final is not None:
            raise ValueError("native_output_after_finished")
        if output.finished:
            final = output
    if (final is None or list(final.prompt_token_ids) != prefix or len(final.outputs) != 1):
        raise ValueError("native_output_prompt_or_completion_invalid")
    choice = final.outputs[0]
    if (len(choice.token_ids) != 1 or choice.finish_reason != "length"
            or not isinstance(choice.logprobs, list) or len(choice.logprobs) != 1
            or not isinstance(choice.logprobs[0], dict)
            or set(choice.logprobs[0]) != set(range(vocab))):
        raise ValueError("one_token_and_full_vocabulary_required_not_top_k")
    vector = [float(choice.logprobs[0][index].logprob) for index in range(vocab)]
    chosen = choice.token_ids[0]
    if (not all(math.isfinite(value) for value in vector) or type(chosen) is not int
            or chosen not in range(vocab) or vector[chosen] != max(vector)):
        raise ValueError("finite_raw_logits_and_greedy_argmax_required")
    return {"case_id": case_id, "repeat": repeat, "ep_size": parallel.data_parallel_size,
            "prefix_digest": prefix_hash, "prefix_tokens": len(prefix), "vocab_size": vocab,
            "model_metadata_signature": model_metadata_signature, "history_kind": "recomputed_token_prefix",
            "logprobs_mode": "raw_logits", "chosen_token": chosen, "logits": vector,
            "tensor_contents_verified_by_metadata_signature": False,
            "historical_KV_verified": False, "formal_ready": False}


def compare(left, right):
    for key in ("case_id", "prefix_digest", "prefix_tokens", "vocab_size", "model_metadata_signature"):
        if left.get(key) is None or left.get(key) != right.get(key):
            raise ValueError("incomparable_measurements:" + key)
    for record in (left, right):
        vector, vocab, chosen = record.get("logits"), record.get("vocab_size"), record.get("chosen_token")
        if (record.get("history_kind") != "recomputed_token_prefix" or record.get("logprobs_mode") != "raw_logits"
                or record.get("historical_KV_verified") is not False or record.get("formal_ready") is not False
                or type(record.get("ep_size")) is not int or record["ep_size"] not in (1, 2, 4)
                or type(vocab) is not int or not 2 <= vocab <= 262144
                or not isinstance(vector, list) or len(vector) != vocab
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in vector)
                or type(chosen) is not int or chosen not in range(vocab) or vector[chosen] != max(vector)):
            raise ValueError("invalid_or_mislabelled_raw_logit_measurement")
    a, b = left["logits"], right["logits"]
    delta = [abs(x - y) for x, y in zip(a, b)]
    order_a = sorted(range(len(a)), key=lambda i: (-a[i], i))[:5]
    order_b = sorted(range(len(b)), key=lambda i: (-b[i], i))[:5]
    return {"status": "measured_only_no_tolerance_or_correctness_gate",
            "case_id": left["case_id"], "left_ep_size": left["ep_size"], "right_ep_size": right["ep_size"],
            "prefix_digest": left["prefix_digest"], "chosen_tokens_equal": left["chosen_token"] == right["chosen_token"],
            "left_chosen_token": left["chosen_token"], "right_chosen_token": right["chosen_token"],
            "left_top5": order_a, "right_top5": order_b,
            "left_top1_margin": a[order_a[0]] - a[order_a[1]],
            "right_top1_margin": b[order_b[0]] - b[order_b[1]],
            "max_absolute_delta": max(delta), "mean_absolute_delta": sum(delta) / len(delta),
            "rms_delta": math.sqrt(sum(x * x for x in delta) / len(delta)),
            "exact_value_matches": sum(x == 0 for x in delta),
            "historical_KV_verified": False, "root_cause_proven": False, "formal_ready": False}
