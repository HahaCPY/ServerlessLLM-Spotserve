"""One required live-KV smoke; no cross-EP numeric equality or formal matrix."""

import time

from qwen_peer_experiment import Journal, validate_waits
from qwen_kv_smoke_gate import REVISION

PASS = "passed_Qwen_EP2_to_EP4_native_KV_handoff_smoke_only"


def protocol():
    return dict(package_revision=REVISION, status="dry_run_not_executed", phase="not_started",
        scope="one_active_Qwen_request_KV_handoff_source_exit_then_target_decode",
        maximum_GPU_demand=6, maximum_engine_loads=2, source_EP=2, target_EP=4,
        source_cold_checkpoint_loads=1, target_checkpoint_fallback_bytes=0,
        worker_registration_max_wait_s=None, pg_ready_timeout_s=600,
        automatic_retry=False, native_model_owned_transfer_verified=False,
        source_request_preparation_timeout_s=120, source_request_preparation_RPC_timeout_s=150,
        frozen_KV_grace_s=30, source_request_preparation_verified=False,
        target_owned_KV_verified=False, source_actor_retirement_verified=False,
        target_native_inference_verified=False, formal_ready=False,
        active_model_rebound=False, gpu_transition_verified=False,
        serving_route_committed=False, cleanup_confirmed=False, cleanup_unconfirmed=True,
        cleanup_errors=[], cross_host_validation=dict(status="unverified",
            reason="trusted_physical_host_mapping_not_provided"))


def execute(runtime, journal, *, signature, vocab):
    s = journal.state
    journal.run("six_worker_registration_and_reservation", runtime.prepare)
    journal.run("source_EP2_native_cold_load", runtime.start_source)
    journal.run("publish_full_model_source_weights", runtime.publish)
    journal.run("target_EP4_native_peer_model_load", runtime.start_target)
    weights = journal.run("full_target_model_receipts", runtime.receipts)
    if weights.get("weight_coverage_verified") is not True:
        raise RuntimeError("qwen_KV_smoke_full_peer_weight_coverage_required")
    s["native_model_owned_transfer_verified"] = True
    s["logical_peer_bytes"] = weights["logical_peer_bytes"]
    identities = journal.run("native_source_overlay_and_peer_identity", runtime.source_identity)
    s["native_source_identities"] = identities
    journal.run("prepare_target_KV_ownership", runtime.prepare_target)
    prepared = journal.run("source_request_prepare_first_tokens", runtime.prepare_request)
    if (prepared.get("status") != "source_active_first_tokens_ready"
            or type(prepared.get("output_tokens")) is not int or prepared["output_tokens"] < 8
            or prepared.get("frozen") is not False or prepared.get("KV_grace_started") is not False):
        raise RuntimeError("qwen_KV_smoke_live_source_preparation_not_confirmed")
    s["source_request_preparation"] = prepared
    s["source_request_preparation_verified"] = True
    journal.save()
    # First-token preparation is outside this unchanged 30s safety deadline.
    # It still covers freeze/export/receive/retirement/commit; no remote clocks.
    deadline = time.monotonic() + 30
    frozen = journal.run("source_request_decode_and_freeze", runtime.freeze)
    s["source_frozen_request"] = frozen
    journal.save()
    received = journal.run("native_KV_receive_and_hold", lambda: runtime.receive(frozen, deadline))
    s["target_owned_KV_verified"] = True
    s["KV_receiver_evidence"] = received
    journal.save()
    permits = journal.run("both_source_rank_release_permits", lambda: runtime.permit(received, deadline))
    s["source_retirement_permits"] = permits
    journal.save()
    retirement = journal.run("observe_owned_source_actor_retirement", lambda: runtime.retire(deadline))
    s["source_actor_retirement_verified"] = True
    s["source_retirement_evidence"] = retirement
    journal.save()
    completed = journal.run("commit_EP4_and_complete_original_prefix", lambda: runtime.complete(deadline))
    if (completed.get("status") != "target_completed_after_source_retirement"
            or completed.get("historical_KV_received") is not True
            or completed.get("recompute_fallback_used") is not False
            or completed.get("total_output_tokens") != frozen["total_output_tokens"]):
        raise RuntimeError("qwen_KV_smoke_native_continuation_not_confirmed")
    s.update(target_native_inference_verified=True, KV_handoff_verified=True,
             historical_KV_verified=True, completion=completed, status=PASS, phase="completed")
    journal.save()
