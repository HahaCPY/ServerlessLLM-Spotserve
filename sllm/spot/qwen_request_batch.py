"""Original HTTP ownership for a prepared Qwen EP2 -> EP4 request batch.

The caller closes source admission first and binds exports to actual native
source identities/manifests. This frontend component never performs transport,
commits a router epoch, releases source allocations, or advertises readiness.
The outer transaction must verify held KV, commit and publication before it
delivers target responses. Unknown outcomes must fail without token replay.
"""

import copy

from sllm.spot.resident_request_result import (
    ResidentRequestError, ResidentRequestResult, _tokens,
)
from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import _transaction
from sllm.vllm_nixl_handoff import KEY, digest, validate_descriptor


def _require(condition, reason):
    if not condition:
        raise ResidentRequestError("qwen_request_batch_" + reason)


def _sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _request_supported(router, entry):
    request = entry["request_data"]
    allowed = {"request_id", "model", "messages", "input_tokens", "max_tokens",
               "temperature", "ignore_eos", "n", "stream", "skip_special_tokens",
               "seed", "_spotserve_return_token_ids"}
    tokens, messages = request.get("input_tokens"), request.get("messages")
    explicit = _tokens(tokens) and bool(tokens) and messages is None
    chat = (tokens is None and isinstance(messages, list) and bool(messages)
            and all(isinstance(row, dict) and set(row) == {"role", "content"}
                    and isinstance(row["role"], str)
                    and row["role"] in {"system", "user", "assistant"}
                    and isinstance(row["content"], str) for row in messages))
    _require(entry["action"] == "generate" and not set(request) - allowed
             and request.get("request_id") == entry["request_id"]
             and request.get("model", router.model_name) == router.model_name
             and (explicit or chat)
             and type(request.get("max_tokens")) is int and request["max_tokens"] > 0
             and type(request.get("temperature", 1)) in (int, float)
             and request.get("temperature", 1) == 0 and request.get("ignore_eos") is True
             and type(request.get("n", 1)) is int and request.get("n", 1) == 1
             and request.get("stream", False) is False,
             "requires_greedy_nonstream_single_sequence_chat_or_tokens")


class QwenRequestBatch:
    def __init__(self, router, source, target, transaction_id, owners):
        self.router, self.source, self.target = router, source, target
        self.transaction_id, self.owners = transaction_id, owners
        self.phase = "claimed"

    @classmethod
    async def claim(cls, router, source, target, transaction_id, request_ids):
        """Claim the exact affected-instance set atomically, before freezing.

        Caller holds source admission closed. No await occurs between validating
        all entries and publishing their owners/signals. Other instances' HTTP
        tasks and accounting are untouched; target capacity is the caller's job.
        """
        try:
            _transaction(transaction_id)
        except ModelContextError as exc:
            raise ResidentRequestError("qwen_request_batch_invalid_transaction") from exc
        _require(isinstance(request_ids, (list, tuple)) and bool(request_ids)
                 and all(isinstance(rid, str) and rid for rid in request_ids)
                 and len(set(request_ids)) == len(request_ids), "unique_request_ids_required")
        _require(source is not target and source.ready is False,
                 "distinct_target_and_closed_source_admission_required")
        async with router.inflight_requests_lock:
            entries = {rid: entry for rid, entry in router.inflight_requests.items()
                       if entry["instance"] is source}
            _require(set(entries) == set(request_ids)
                     and type(source.concurrency) is int
                     and source.concurrency == len(entries), "exact_live_source_request_set_required")
            owners = {}
            for rid in request_ids:
                entry = entries[rid]
                _require(entry["request_id"] == rid and not entry.get("backend_completed")
                         and entry.get("resident_result_owner") is None
                         and entry.get("backend_task") is not None
                         and not entry["backend_task"].done()
                         and entry.get("resident_claim_signal") is not None,
                         "request_already_completed_claimed_or_not_running")
                _request_supported(router, entry)
                owner = ResidentRequestResult(router, entry, source, target, transaction_id)
                _require(owner.target_request_id not in router.inflight_requests,
                         "target_request_id_collision")
                owners[rid] = owner
            batch = cls(router, source, target, transaction_id, owners)
            for owner in owners.values():
                owner.entry["resident_result_owner"] = owner
            for owner in owners.values():
                owner.entry["resident_claim_signal"].set()
            return batch

    def prepare_admissions(self, source_reports, *, source_identities,
                           source_manifest_digests, model_fingerprint):
        """Use frozen source tokens, never a fresh chat-template/tokenizer run.

        The two identities and manifest digests must come from the caller's
        actor-bound source/weight handshake, not from untrusted HTTP fields.
        Empty source ranks still report. This checks frontend coverage and wire
        identity, not native completion or target ownership.
        """
        _require(self.phase == "claimed", "admissions_are_single_use")
        _require(isinstance(source_reports, list) and len(source_reports) == 2
                 and isinstance(source_identities, list) and len(source_identities) == 2
                 and isinstance(source_manifest_digests, list) and len(source_manifest_digests) == 2
                 and all(_sha(value) for value in source_manifest_digests)
                 and len(set(source_manifest_digests)) == 2 and _sha(model_fingerprint),
                 "two_bound_source_identities_and_manifests_required")
        prepared, seen_gpus, seen_engines = {}, set(), set()
        for rank, (report, identity) in enumerate(zip(source_reports, source_identities)):
            _require(isinstance(report, dict) and isinstance(identity, dict), "source_report_required")
            geometry = identity.get("parallel", {})
            _require(geometry == dict(ep_size=2, ep_rank=rank, tp_size=1, pp_size=1)
                     and all(type(value) is int for value in geometry.values())
                     and isinstance(identity.get("gpu_uuid"), str) and identity["gpu_uuid"]
                     and identity["gpu_uuid"] not in seen_gpus
                     and isinstance(identity.get("engine_id"), str) and identity["engine_id"]
                     and identity["engine_id"] not in seen_engines, "source_rank_owner_identity_mismatch")
            seen_gpus.add(identity["gpu_uuid"])
            seen_engines.add(identity["engine_id"])
            exports = report.get("exports")
            _require(report.get("status") == "source_held_exported"
                     and report.get("transaction_id") == self.transaction_id
                     and type(report.get("ep_size")) is int and report["ep_size"] == 2
                     and type(report.get("dp_rank")) is int and report["dp_rank"] == rank
                     and isinstance(exports, list) and type(report.get("request_count")) is int
                     and report["request_count"] == len(exports) and _sha(report.get("snapshot_digest")),
                     "all_source_rank_reports_required")
            provenance = identity.get("qwen_peer_source", {})
            _require(isinstance(provenance, dict)
                     and provenance.get("transaction_id") == self.transaction_id
                     and provenance.get("model_fingerprint") == model_fingerprint
                     and provenance.get("manifest_digest") == source_manifest_digests[rank]
                     and type(provenance.get("ep_rank")) is int and provenance["ep_rank"] == rank
                     and provenance.get("gpu_uuid") == identity["gpu_uuid"]
                     and isinstance(provenance.get("owner"), str) and provenance["owner"],
                     "source_weight_publication_mismatch")
            for export in exports:
                _require(isinstance(export, dict) and export.get("source_identity") == identity,
                         "export_not_from_bound_source")
                try:
                    descriptor = validate_descriptor(export.get("descriptor"))
                except ModelContextError as exc:
                    raise ResidentRequestError("qwen_request_batch_invalid_native_descriptor") from exc
                rid = descriptor["source_request_id"]
                _require(rid in self.owners and rid not in prepared
                         and descriptor["transaction_id"] == self.transaction_id
                         and descriptor["model_fingerprint"] == model_fingerprint
                         and descriptor["source_engine_id"] == identity["engine_id"]
                         and descriptor["source_gpu_uuid"] == identity["gpu_uuid"]
                         and descriptor.get("weight_manifest_digest") == source_manifest_digests[rank]
                         and descriptor["snapshot_digest"] == report["snapshot_digest"],
                         "export_transaction_request_or_snapshot_mismatch")
                prepared[rid] = self._prepare_request(self.owners[rid], export, descriptor)
        _require(set(prepared) == set(self.owners), "complete_frozen_request_coverage_required")
        # Nothing is admitted and no owner is partially rebound if validation
        # of another request/rank fails. Callers may then reconcile the source.
        for rid, (_, prompt, prefix, descriptor_digest) in prepared.items():
            owner = self.owners[rid]
            owner.request["input_tokens"] = prompt
            owner.prefix, owner.export_digest = prefix, descriptor_digest
        self.phase = "prepared"
        return {rid: row[0] for rid, row in prepared.items()}

    def _prepare_request(self, owner, export, descriptor):
        row, params = export.get("request_snapshot", {}), export.get("kv_transfer_params")
        _require(isinstance(row, dict), "frozen_request_snapshot_required")
        prefix, tokens = row.get("output_token_ids"), row.get("all_token_ids")
        _require(row.get("request_id") == owner.request_id and _tokens(prefix) and bool(prefix)
                 and _tokens(tokens) and len(tokens) > len(prefix)
                 and tokens[-len(prefix):] == prefix and len(prefix) < owner.request["max_tokens"],
                 "frozen_output_prefix_or_budget_mismatch")
        prompt, computed = tokens[:-len(prefix)], descriptor["computed_tokens"]
        _require((owner.request.get("input_tokens") is None or owner.request["input_tokens"] == prompt)
                 and descriptor["all_tokens_count"] == len(tokens)
                 and descriptor["all_tokens_digest"] == digest(tokens)
                 and computed == len(tokens) - 1
                 and type(row.get("num_computed_tokens")) is int and row["num_computed_tokens"] == computed
                 and row.get("pending_token_ids") == tokens[computed:]
                 and descriptor["computed_prefix_digest"] == digest(tokens[:computed])
                 and row.get("kv_block_ids") == [descriptor["source_block_ids"]],
                 "frozen_prompt_computed_prefix_or_blocks_mismatch")
        _require(isinstance(params, dict) and params.get("do_remote_prefill") is True
                 and params.get("remote_engine_id") == descriptor["source_engine_id"]
                 and params.get("remote_request_id") == owner.request_id
                 and type(params.get("remote_num_tokens")) is int
                 and params.get("remote_num_tokens") == computed
                 and params.get("remote_block_ids") == descriptor["source_block_ids"],
                 "native_KV_parameters_mismatch_no_recompute")
        request = copy.deepcopy(owner.request)
        for key in ("messages", "n", "stream"):
            request.pop(key, None)
        request.update(request_id=owner.target_request_id, model=self.router.model_name,
            input_tokens=list(tokens), max_tokens=owner.request["max_tokens"] - len(prefix),
            _spotserve_committed_output_tokens=list(prefix), _spotserve_original_prompt_tokens=len(prompt),
            _spotserve_return_token_ids=True,
            extra_args={"kv_transfer_params": copy.deepcopy(params), KEY: copy.deepcopy(descriptor)})
        return request, list(prompt), list(prefix), digest(descriptor)

    def complete(self, request_id, response):
        """After the outer transaction commits/publishes, finish this HTTP once.

        This method deliberately supplies no KV receipt or release permit.
        Target completion is independent per request, not ordered by batch ID.
        """
        _require(self.phase == "prepared" and request_id in self.owners,
                 "prepared_owned_request_required")
        owner = self.owners[request_id]
        _require(not owner.outcome.done(), "request_outcome_already_resolved")
        try:
            result = owner.completed_response(response)
        except (ResidentRequestError, AttributeError, KeyError, TypeError) as exc:
            owner.resolve("failed", "qwen_request_batch_invalid_target_response_no_replay")
            if isinstance(exc, ResidentRequestError):
                raise
            raise ResidentRequestError("qwen_request_batch_malformed_target_response_no_replay") from exc
        owner.resolve("target", result)
        return result

    def fail(self, reason):
        """Terminal HTTP failure only: never cancel targets or reopen source."""
        _require(isinstance(reason, str) and bool(reason), "failure_reason_required")
        self.phase = "failed"
        for owner in self.owners.values():
            owner.resolve("failed", "qwen_request_batch_handoff_failed_no_replay:" + reason)
