"""Single synchronous coordinator membership binding/rollback diagnostic.

The opt-in native patch invokes this only on its existing ordered frontend
control channel. No target frame or START_DP_WAVE is published, no old engine
is removed, and the native loop's cached four-rank counts remain untouched.
This is not an activation, Core/worker ACK, KV transfer or serving commit.
"""

import copy

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import CONTROL_MARKER, CoordinatorContextFence, _transaction


class CoordinatorIdleTailFence(CoordinatorContextFence):
    """Opt-in receipt extension; leave the immutable r9/r10 base untouched."""

    def capabilities(self):
        result = super().capabilities()
        probe = getattr(self, "_spotserve_idle_tail_probe", None)
        if probe is not None:
            result["idle_tail_probe"] = copy.deepcopy(probe)
        return result


def _counts(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(isinstance(row, list) and len(row) == 2
                    and all(type(count) is int and count >= 0 for count in row) for row in value))


def handle_idle_tail_probe(coordinator, message, current_wave, engines_running, last_step_counts):
    """Return False for other controls; a recognized probe is never replayed.

    The frontend already forwards three-field context controls. Old images
    reject this new dict action without treating it as a normal new request.
    A successful receipt is published later via ordinary source capability
    frames, after all original identities and fence state have been restored.
    """
    if (not isinstance(message, (list, tuple)) or len(message) != 3
            or message[0] != CONTROL_MARKER or not isinstance(message[1], dict)
            or message[1].get("action") != "probe_idle_tail"):
        return False
    fence = coordinator._spotserve_context_fence
    payload, tx = message[1], message[2]
    previous = getattr(fence, "_spotserve_idle_tail_probe", None)
    try:
        if previous is not None and not isinstance(previous, dict):
            raise ModelContextError("coordinator_probe_previous_outcome_requires_reconciliation")
        _transaction(tx)
        size, wave, descriptor = (payload.get(key) for key in ("target_size", "source_wave", "descriptor_id"))
        if (set(payload) != {"action", "target_size", "source_wave", "descriptor_id"}
                or type(size) is not int or size not in (2, 3)
                or type(wave) is not int or wave < 0 or type(current_wave) is not int or wave != current_wave
                or not isinstance(descriptor, str) or len(descriptor) != 64
                or any(char not in "0123456789abcdef" for char in descriptor)
                or fence.active != tx or fence.phase != "holding" or fence.error is not None
                or engines_running is not False
                or (previous is not None and previous.get("transaction_id") == tx)):
            raise ModelContextError("coordinator_probe_requires_new_owned_idle_source_descriptor")
        original = coordinator.engines
        if not isinstance(original, list) or len(original) != 4 or len({id(row) for row in original}) != 4:
            raise ModelContextError("coordinator_probe_requires_original_four_engine_identities")
        count_refs = [row.request_counts for row in original]
        original_engines = tuple(original)
        counts = coordinator._get_engine_counts(do_copy=True)
        if (not _counts(counts, 4) or not _counts(count_refs, 4) or len({id(row) for row in count_refs}) != 4
                or (last_step_counts is not None and not _counts(last_step_counts, 4))
                or any(any(row) for row in counts[size:])
                or (last_step_counts is not None and any(any(row) for row in last_step_counts[size:]))):
            raise ModelContextError("coordinator_probe_departing_engine_current_or_cached_counts_not_idle")
        cached = None if last_step_counts is None else [list(row) for row in last_step_counts]
        record = {"status": "binding_entered", "transaction_id": tx, "descriptor_id": descriptor,
                  "target_size": size, "source_wave": wave,
                  "scope": "coordinator_membership_binding_rollback_not_serving_cutover",
                  "coordinator_membership_changed": False, "resize_committed": False,
                  "core_group_readiness_verified": False, "worker_installation_verified": False,
                  "target_owned_kv_ack": False, "serving_topology_activated": False,
                  "kv_recovery_verified": False, "formal_ready": False}
        fence._spotserve_idle_tail_probe = record
        fence.phase = "coordinator_binding_probe"
        target = original[:size]
        coordinator.engines = target
        error = None
        try:
            observed = coordinator._get_engine_counts(do_copy=True)
            if observed != counts[:size] or not _counts(observed, size):
                raise ModelContextError("coordinator_probe_native_target_counts_mismatch")
        except BaseException as exc:
            error = exc
        if (coordinator.engines is not target or fence.active != tx
                or fence.phase != "coordinator_binding_probe" or fence.error is not None
                or fence._spotserve_idle_tail_probe is not record
                or len(original) != 4 or any(row is not saved for row, saved in zip(original, original_engines))
                or any(row.request_counts is not ref or ref != count
                       for row, ref, count in zip(original, count_refs, counts))
                or last_step_counts != cached):
            raise ModelContextError("coordinator_probe_unknown_binding_ownership_keep_source_closed")
        coordinator.engines = original
        fence.phase = "holding"
        if error is not None:
            raise error
        record.update(status="binding_rolled_back", source_membership_restored=True,
                      source_count_references_restored=True, cached_counts_unchanged=True,
                      candidate_engine_count=len(observed), source_engine_count=len(original),
                      candidate_frame_published=False, wave_started=False)
    except BaseException as exc:
        # No retry or resume after a rejected/uncertain control. Do not replace
        # an existing proof with a fabricated second successful acknowledgement.
        if not isinstance(previous, dict) or previous.get("transaction_id") != tx:
            fence._spotserve_idle_tail_probe = {
                "status": "reconciliation_required", "transaction_id": tx,
                "error": str(exc), "resize_committed": False,
                "kv_recovery_verified": False, "formal_ready": False}
        else:
            previous["replay_rejected"] = True
        fence.error = str(exc)
        fence.phase = "reconciliation_required"
        if not isinstance(exc, Exception):
            raise
    return True
