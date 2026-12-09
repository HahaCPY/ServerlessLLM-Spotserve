"""Single non-streaming request ownership for the prepared resident pilot.

This is a frontend contract, not proof of native transport or model correctness.
It accepts only explicit-token, greedy, single-sequence requests. No replay is
permitted after an uncertain handoff. The native adapter still owns KV proofs.
"""

import asyncio
import copy

from sllm.vllm_nixl_handoff import KEY, digest


class ResidentRequestError(ValueError):
    """Terminal frontend error; deliberately bypasses the legacy retry path."""


def _tokens(value):
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


class ResidentRequestResult:
    def __init__(self, router, entry, source, target, transaction_id):
        self.router, self.entry = router, entry
        self.source, self.target, self.transaction_id = source, target, transaction_id
        self.request = copy.deepcopy(entry["request_data"])
        self.request_id = entry["request_id"]
        self.target_request_id = self.request_id + ":resident:" + transaction_id
        self.outcome = asyncio.get_running_loop().create_future()
        self.prefix = self.export_digest = None
        self.client_detached = False

    @classmethod
    async def claim(cls, router, source, target, transaction_id, request_id):
        async with router.inflight_requests_lock:
            entry = router.inflight_requests.get(request_id)
            siblings = [row for row in router.inflight_requests.values() if row["instance"] is source]
            if (entry is None or len(siblings) != 1 or entry["instance"] is not source
                    or source.concurrency != 1 or entry.get("backend_completed")
                    or entry.get("resident_result_owner") is not None
                    or entry.get("backend_task") is None or entry["backend_task"].done()):
                raise ResidentRequestError("resident_request_requires_one_owned_live_source_request")
            request = entry["request_data"]
            allowed = {"request_id", "model", "input_tokens", "max_tokens", "temperature",
                       "ignore_eos", "n", "stream", "skip_special_tokens", "seed",
                       "_spotserve_return_token_ids"}
            if (entry["action"] != "generate" or set(request) - allowed
                    or request.get("request_id") != request_id
                    or request.get("model", router.model_name) != router.model_name
                    or not _tokens(request.get("input_tokens")) or not request["input_tokens"]
                    or type(request.get("max_tokens")) is not int or request["max_tokens"] <= 0
                    or request.get("temperature", 1) != 0 or request.get("ignore_eos") is not True
                    or request.get("n", 1) != 1 or request.get("stream", False) is not False):
                raise ResidentRequestError("resident_request_only_explicit_token_greedy_nonstream_single_sequence")
            owner = cls(router, entry, source, target, transaction_id)
            entry["resident_result_owner"] = owner
            entry["resident_claim_signal"].set()
            return owner

    def admission_request(self, export):
        rows = export.get("snapshot", {}).get("requests", [])
        descriptor = export.get("descriptor", {})
        if (export.get("transaction_id") != self.transaction_id
                or descriptor.get("transaction_id") != self.transaction_id
                or descriptor.get("source_request_id") != self.request_id
                or len(rows) != 1 or rows[0].get("request_id") != self.request_id):
            raise ResidentRequestError("resident_request_export_identity_mismatch")
        row, prompt = rows[0], self.request["input_tokens"]
        prefix, restored = row.get("output_token_ids"), row.get("all_token_ids")
        computed = descriptor.get("computed_tokens")
        if (not _tokens(prefix) or not prefix or not _tokens(restored)
                or restored != prompt + prefix or len(prefix) >= self.request["max_tokens"]
                or descriptor.get("all_tokens_count") != len(restored)
                or descriptor.get("all_tokens_digest") != digest(restored)
                or descriptor.get("snapshot_digest") != digest(export["snapshot"])
                or type(computed) is not int or computed != len(restored) - 1
                or row.get("num_computed_tokens") != computed
                or row.get("pending_token_ids") != restored[computed:]
                or descriptor.get("computed_prefix_digest") != digest(restored[:computed])
                or not isinstance(export.get("kv_transfer_params"), dict)):
            raise ResidentRequestError("resident_request_export_prefix_or_budget_mismatch")
        self.prefix, self.export_digest = list(prefix), digest(descriptor)
        request = copy.deepcopy(self.request)
        request.pop("stream", None)
        request.pop("n", None)
        request.update(request_id=self.target_request_id, input_tokens=list(restored),
            max_tokens=self.request["max_tokens"] - len(prefix), model=self.router.model_name,
            _spotserve_committed_output_tokens=list(prefix),
            _spotserve_original_prompt_tokens=len(prompt), _spotserve_return_token_ids=True,
            extra_args={"kv_transfer_params": copy.deepcopy(export["kv_transfer_params"]),
                        KEY: copy.deepcopy(descriptor)})
        return request

    def completed_response(self, response):
        """The backend reconstructs text from full token IDs, not text fragments."""
        if self.prefix is None or not isinstance(response, dict):
            raise ResidentRequestError("resident_request_target_response_missing")
        tokens = response.get("_spotserve_token_ids")
        prompt = self.request["input_tokens"]
        choices, usage = response.get("choices"), response.get("usage")
        if ("error" in response or response.get("preempted")
                or response.get("id") != self.target_request_id
                or response.get("model") != self.router.model_name
                or response.get("object") != "chat.completion"
                or not _tokens(tokens) or tokens[:len(self.prefix)] != self.prefix
                or not len(self.prefix) < len(tokens) <= self.request["max_tokens"]
                or response.get("_spotserve_prompt_token_ids") != prompt
                or not isinstance(choices, list) or len(choices) != 1
                or not isinstance(choices[0], dict) or choices[0].get("index") != 0
                or choices[0].get("finish_reason") != "length"
                or len(tokens) != self.request["max_tokens"]
                or choices[0].get("message", {}).get("role") != "assistant"
                or not isinstance(choices[0].get("message", {}).get("content"), str)
                or choices[0].get("logprobs") is not None
                or usage != {"prompt_tokens": len(prompt), "completion_tokens": len(tokens),
                             "total_tokens": len(prompt) + len(tokens)}):
            raise ResidentRequestError("resident_request_target_identity_prefix_completion_or_usage_mismatch")
        result = copy.deepcopy(response)
        result["id"] = self.request_id
        if not self.request.get("_spotserve_return_token_ids", False):
            result.pop("_spotserve_token_ids", None)
            result.pop("_spotserve_prompt_token_ids", None)
        return result

    def resolve(self, kind, value=None):
        # Store values rather than exceptions: client cancellation must not
        # cancel the transaction or leave an unobserved Future exception.
        if not self.outcome.done():
            self.outcome.set_result((kind, value))


async def call_with_resident_result(router, entry, call):
    """Race source completion against an explicit, lock-owned handoff claim."""
    async with router.inflight_requests_lock:
        if entry.get("backend_task") is not None:
            raise ResidentRequestError("resident_request_backend_attempt_already_owned")
        source = asyncio.create_task(call())
        entry["backend_task"] = source
    signal = asyncio.create_task(entry["resident_claim_signal"].wait())
    try:
        await asyncio.wait((source, signal), return_when=asyncio.FIRST_COMPLETED)
        async with router.inflight_requests_lock:
            entry["backend_completed"] = source.done()
            owner = entry.get("resident_result_owner")
        if owner is None:
            return await source
        kind, value = await asyncio.shield(owner.outcome)
        if kind == "source":
            return await source
        if kind == "target":
            return value
        raise ResidentRequestError(value)
    except asyncio.CancelledError:
        owner = entry.get("resident_result_owner")
        if owner is not None:
            owner.client_detached = True
        raise
    finally:
        signal.cancel()
        await asyncio.gather(signal, return_exceptions=True)
        # Never infer native teardown from cancelling a frontend/Ray await.
        # Keep detached source awaits visible until they actually terminate.
        pending = getattr(router, "_resident_pending_source_calls", None)
        if pending is None:
            pending = router._resident_pending_source_calls = set()
        def observed(task):
            pending.discard(task)
            if not task.cancelled():
                task.exception()
        if source.done():
            observed(source)
        elif entry.get("resident_result_owner") is None:
            # Preserve the ordinary request's cancellation semantics.
            source.cancel()
            await asyncio.gather(source, return_exceptions=True)
        else:
            pending.add(source)
            source.add_done_callback(observed)
