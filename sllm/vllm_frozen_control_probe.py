"""Narrow candidate-Core lifecycle behind the existing frozen utility.

No worker RPC, serving activation, source resume or group-release authority is
introduced here. The image must also install the candidate resume guard.
"""

from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import CandidateCoreControlGroup, ControlGroupSpec
from sllm.vllm_frozen_weight_stage import _frozen, inspect_frozen_idle_tail


def frozen_control_probe(core, transaction_id, metadata_digest, action, payload):
    if (action not in ("control_prepare", "control_probe", "control_bind", "control_discard")
            or not isinstance(payload, dict)):
        raise ModelContextError("frozen_control_probe_invalid_action_or_payload")
    _frozen(core, transaction_id, metadata_digest)
    if action == "control_prepare":
        if set(payload) != {"target_size", "host", "port", "timeout_s", "descriptor_id"}:
            raise ModelContextError("frozen_control_probe_requires_explicit_descriptor")
        spec = ControlGroupSpec(transaction_id, payload["target_size"], payload["host"],
                                payload["port"], payload["timeout_s"])
        if spec.identity != payload["descriptor_id"]:
            raise ModelContextError("frozen_control_probe_descriptor_mismatch")
        idle = inspect_frozen_idle_tail(core, transaction_id, metadata_digest,
                                       {"target_size": spec.target_size})
        if core.dp_rank >= spec.target_size and not idle["idle"]:
            raise ModelContextError("frozen_control_probe_departing_core_not_idle")
        candidate = CandidateCoreControlGroup(core, spec, metadata_digest)
        return candidate.prepare()
    ledger = getattr(core, "_spotserve_candidate_control_groups", None)
    candidate = ledger.get("active") if isinstance(ledger, dict) else None
    if (set(payload) != {"descriptor_id"} or not isinstance(candidate, CandidateCoreControlGroup)
            or candidate.core is not core or candidate.spec.transaction_id != transaction_id
            or ledger.get("transaction_id") != transaction_id
            or candidate.source_digest != metadata_digest
            or payload["descriptor_id"] != candidate.spec.identity):
        raise ModelContextError("frozen_control_probe_owned_candidate_required")
    operation = {"control_probe": candidate.probe, "control_bind": candidate.probe_binding,
                 "control_discard": candidate.discard}[action]
    return operation()
