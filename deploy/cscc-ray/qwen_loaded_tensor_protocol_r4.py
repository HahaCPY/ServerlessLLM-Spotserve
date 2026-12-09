"""r4 single READ + detached kernel; uncertainty persisted BEFORE dispatch."""

import copy
import json
import math
import inspect_qwen_candidate_kernel as kernel_sources
import qwen_candidate_kernel_probe as kernel
from pathlib import Path
import time
import uuid

import qwen_checkpoint_tensor_core as transport
from qwen_loaded_tensor_core import REVISION, validate_manifest
from qwen_ep2_baseline_runtime import terminate_actors
from run_qwen_fixed_history_logits import remove_reservation

RPC_REVISION = "qwen_model_source_candidate_r4_detached_kernel"
KERNEL_RPC_TIMEOUT_S = 180
KERNEL_UTILITY_TIMEOUT_S = 150


def execute(call, payload, workers, state, save, phase, check_engine):
    """call(action request) is a monitored named Frontend RPC, never a new Actor."""
    identities = [{k: r[k] for k in ("actor_id", "ray_node_id", "gpu_uuid")} for r in workers]
    request = dict(revision=REVISION, protocol_revision=RPC_REVISION, layout_payload=payload, transaction=uuid.uuid4().hex,
                   source=identities[0], target=identities[1])
    plan, expected = payload["plans"][0], payload["expected"][0]

    def action(name):
        state["candidate_action"] = name
        save()
        result = call(dict(copy.deepcopy(request), action=name))
        # Reject malformed replies BEFORE retaining them in durable state.
        # A NaN/Tensor/oversized reply must not poison finally/save and prevent
        # receiver-first reconciliation of an uncertain kernel or READ.
        try:
            if len(json.dumps(result, allow_nan=False).encode()) > 1024**2:
                raise ValueError("candidate_reply_exceeds_1MiB")
        except (TypeError, ValueError) as exc:
            raise RuntimeError("bounded_finite_JSON_candidate_reply_required") from exc
        if (not isinstance(result, list) or len(result) != 2
                or any(not isinstance(r, dict) for r in result)
                or [r.get("rank") for r in result] != [0, 1]
                or any(r.get("revision") != REVISION or r.get("protocol_revision") != RPC_REVISION
                       or r.get("action") != name
                       or r.get("error") is not None for r in result)):
            raise RuntimeError("complete_model_owned_candidate_phase_evidence_required")
        state.setdefault("candidate_phase_results", {})[name] = result
        save()
        return [r["result"] for r in result]

    check_engine()
    phase("bind_endpoints_inside_existing_EP2_workers_no_new_GPU_Actors")
    bound = action("bind")
    if any(r.get("bound") is not True or r.get("identity") != identities[i]
           or r.get("projection_digests") != payload["expected"][i] for i, r in enumerate(bound)):
        raise RuntimeError("bound_loaded_worker_identity_or_checkpoint_hash_changed")
    phase("publish_actual_model_owned_CUDA_views_no_checkpoint_reconstruction")
    manifest, idle = action("publish")
    if idle != dict(idle=True):
        raise RuntimeError("target_must_not_publish_a_second_source")
    context = validate_manifest(plan, manifest, expected, *identities)
    request["manifest"] = manifest
    state["source_manifest"] = manifest
    save()
    check_engine()
    phase("NIXL_READ_into_independent_candidate_on_existing_rank1_GPU")
    state["READ_may_be_active"] = True  # Persist BEFORE sending the only READ request.
    save()
    started = time.monotonic()
    idle, receipts = action("receive")
    if idle != dict(idle=True):
        raise RuntimeError("source_must_not_allocate_a_target_candidate")
    state["weight_receipts"] = receipts
    state["transfer_stage_elapsed_s"] = time.monotonic() - started
    state["transfer_checks"] = transport.validate_receipts(plan, manifest, receipts, *identities)
    # DONE plus verified contents, not just API completion, closes the uncertain READ.
    state["READ_may_be_active"] = False
    save()
    check_engine()
    request["receipts"] = receipts
    state.update(native_model_owned_transfer_verified=True, peer_bytes=context.peer_bytes,
                 candidate_checkpoint_fallback_bytes=context.checkpoint_bytes)
    phase("detached_received_Expert_kernel_fixed_reference_no_model_rebinding")
    state.update(kernel_may_be_active=True, kernel_RPC_timeout_s=KERNEL_RPC_TIMEOUT_S)
    save()  # Even immediate dispatch failure/KeyboardInterrupt remains uncertain.
    kernel_started = time.monotonic()
    try:
        idle, report = action("kernel_probe")
        state["detached_kernel_report"] = report
        save()
        if idle != dict(idle=True):
            raise RuntimeError("source_must_remain_idle_during_detached_target_kernel")
        validate_kernel_report(report, request)
        state.update(kernel_may_be_active=False, detached_kernel_verified=True)
        save()
    finally:
        state["kernel_RPC_elapsed_s"] = time.monotonic() - kernel_started
        save()
    check_engine()
    phase("discard_completed_detached_probe_refs_before_candidate_discard")
    idle, discarded = action("kernel_discard")
    if idle != dict(idle=True) or discarded != dict(detached_probe_refs_discarded=True,
            original_received_candidate_discarded=False, external_aliases_or_VRAM_release_verified=False):
        raise RuntimeError("detached_probe_refs_discard_unconfirmed")
    state["detached_probe_discard_verified"] = True
    save()
    phase("receiver_ACK_then_source_deregistration_model_owners_still_held")
    source, idle = action("close")
    if (idle != dict(idle=True) or source.get("source_checkpoint_bytes") != 0
            or any(source.get(k) is not True for k in (
                "source_contents_and_allocations_preserved", "source_pins_held",
                "source_publication_closed", "selected_source_contents_and_owners_preserved",
                "source_model_and_buffer_owners_held"))):
        raise RuntimeError("model_owned_source_ACK_or_preservation_unconfirmed")
    idle, discarded = action("discard")
    if idle != dict(idle=True) or discarded != dict(candidate_buffers_discarded=True):
        raise RuntimeError("independent_candidate_discard_unconfirmed")
    source_after, idle = action("audit")
    if (idle != dict(idle=True) or any(source_after.get(k) is not True for k in (
            "selected_source_contents_and_owners_preserved", "source_model_and_buffer_owners_held",
            "source_publication_closed"))):
        raise RuntimeError("source_owner_lifetime_after_candidate_discard_unconfirmed")
    check_engine()
    state.update(native_model_owned_transfer_verified=True,
        selected_source_preservation_verified=True, candidate_discard_verified=True,
        peer_bytes=context.peer_bytes, candidate_checkpoint_fallback_bytes=context.checkpoint_bytes)
    save()



def validate_kernel_report(report, request):
    """Strict actual-CUDA evidence; a CPU test report cannot satisfy this gate."""
    p, manifest = request["layout_payload"]["plans"][0], request["manifest"]
    if not isinstance(report, dict):
        raise RuntimeError("complete_native_detached_kernel_evidence_required")
    true_flags = ("native_kernel_verified", "receipt_contract_verified", "device_completion_confirmed",
                  "safe_to_discard_candidate", "probe_buffers_retained",
                  "received_candidate_unchanged", "packed_buffers_unchanged")
    false_flags = ("kernel_may_be_active", "native_NIXL_executed_by_probe", "active_model_rebound",
                   "process_groups_changed", "expert_ownership_changed", "full_model_forward_verified",
                   "gpu_transition_verified", "formal_ready")
    if (report.get("revision") != kernel.REVISION
            or report.get("status") != "passed_detached_kernel_contract_only"
            or report.get("execution_scope") != "native_CUDA_low_level_fused_experts_only"
            or any(report.get(k) is not True for k in true_flags)
            or any(report.get(k) is not False for k in false_flags)
            or report.get("cleanup_unconfirmed") is not True
            or report.get("kernel_call_count") != len(kernel.CASES)
            or report.get("rtol") != kernel.RTOL or report.get("atol") != kernel.ATOL
            or report.get("global_expert") != p["expert"] or report.get("layer") != p["layer"]
            or report.get("selected_bytes") != p["selected_bytes"]
            or report.get("plan_digest") != p["plan_digest"]
            or report.get("transaction_id") != request["transaction"]
            or report.get("source") != request["source"] or report.get("target") != request["target"]):
        raise RuntimeError("native_detached_kernel_identity_or_completion_unconfirmed")
    kernel_sources.require_installed(report.get("kernel_source_report", {}))
    expected_checks = transport.validate_receipts(p, manifest, request["receipts"],
                                                 request["source"], request["target"])
    if report.get("receipt_checks") != expected_checks:
        raise RuntimeError("detached_kernel_receipt_checks_mismatch")
    expected_extra_bytes = p["selected_bytes"] + 60 * 4 + sum(kernel.CASES) * (p["hidden_size"] * 4 + 8)
    if (type(report.get("explicit_extra_buffer_bytes")) is not int
            or report["explicit_extra_buffer_bytes"] != expected_extra_bytes
            or expected_extra_bytes > 32 * 1024**2):
        raise RuntimeError("detached_kernel_explicit_buffer_budget_unconfirmed")
    memory = report.get("memory_gate", {})
    if (memory.get("minimum_free_GPU_bytes") != 512 * 1024**2
            or memory.get("explicit_buffer_budget_bytes") != 32 * 1024**2
            or type(memory.get("free_GPU_bytes")) is not int
            or type(memory.get("total_GPU_bytes")) is not int
            or not 512 * 1024**2 <= memory["free_GPU_bytes"] <= memory["total_GPU_bytes"]
            or memory.get("native_workspace_or_JIT_peak_guaranteed") is not False):
        raise RuntimeError("detached_kernel_memory_headroom_unconfirmed")
    cases = report.get("cases")
    if not isinstance(cases, list) or len(cases) != len(kernel.CASES):
        raise RuntimeError("complete_detached_kernel_cases_required")
    for row, count in zip(cases, kernel.CASES):
        if (not isinstance(row, dict) or row.get("case") != "tokens_" + str(count)
                or type(row.get("tokens")) is not int or row["tokens"] != count
                or row.get("compared_elements") != count * p["hidden_size"]
                or row.get("output_dtype") != "torch.bfloat16"
                or row.get("reference_dtype") != "torch.float32" or row.get("all_finite") is not True):
            raise RuntimeError("detached_kernel_case_geometry_or_finiteness_unconfirmed")
        for key in ("input_sha256", "output_sha256", "reference_sha256"):
            value = row.get(key)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise RuntimeError("detached_kernel_case_digest_required")
        metrics = [row.get(k) for k in ("max_absolute_delta", "mean_absolute_delta", "rms_delta")]
        if (any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in metrics)
                or any(v > metrics[0] + 1e-12 for v in metrics[1:])):
            raise RuntimeError("finite_detached_kernel_error_metrics_required")


def actor_observation(actor_id, dashboard, timeout_s=3):
    # Internal current-cluster Dashboard, NOT the CSCC auto-provisioning proxy.
    from ray.util.state import get_actor
    row = get_actor(actor_id, address=dashboard, timeout=timeout_s)
    if row is None:
        return dict(actor_id=actor_id, state="UNKNOWN_NOT_FOUND")
    return {k: getattr(row, k, None) for k in ("actor_id", "node_id", "state")}


def require_live_workers(workers, dashboard, *, observe=None):
    observe = observe or actor_observation
    rows = [observe(w["actor_id"], dashboard) for w in workers]
    if any(r.get("actor_id") != w["actor_id"] or r.get("node_id") != w["ray_node_id"]
           or r.get("state") != "ALIVE" for r, w in zip(rows, workers)):
        raise RuntimeError("actual_GPU_worker_State_API_identity_or_liveness_unconfirmed")
    return rows


def reconcile_uncertain_receiver(ray, output, namespace, target, dashboard, *,
        observe=None, clock=time.monotonic, pause=time.sleep, timeout_s=30):
    """No explicit source/Frontend shutdown until exact target GPU Actor is DEAD.

    Native/platform cascading teardown is outside this application's control.
    UNKNOWN/absent/API failure is NOT death evidence. Never release source pins
    via RPC to 'fix' an uncertain READ. Return false and persist uncertainty.
    """
    record = dict(confirmed=False, errors=[], target_GPU_actor=target, observations=[])
    observe = observe or actor_observation
    try:
        owner = json.loads((Path(output) / "owned-resources.json").read_text())
        core_name = namespace + "-core-1"
        groups = [name for name in owner["placement_groups"]
                  if name.startswith(namespace + "-dp_rank_1_")]
        if owner.get("namespace") != namespace or core_name not in owner["actors"] or len(groups) != 1:
            raise RuntimeError("owned_receiver_core_and_PG_manifest_required")
        try:
            actor = ray.get_actor(core_name, namespace=namespace)
        except ValueError:
            record["target_core_absent"] = True
        else:
            record["target_core_cleanup"] = terminate_actors(ray, [actor])
        try:
            pg = ray.util.get_placement_group(groups[0])
        except ValueError:
            record["target_PG_absent"] = True
        else:
            record["target_PG_cleanup"] = remove_reservation(ray, pg)
            if not record["target_PG_cleanup"]["acknowledged_removed"]:
                raise RuntimeError("receiver_PG_removal_unconfirmed")
        deadline = clock() + timeout_s
        while clock() < deadline:
            row = observe(target["actor_id"], dashboard, timeout_s=3)
            record["observations"].append(row)
            if row.get("actor_id") == target["actor_id"] and row.get("state") == "DEAD":
                record["confirmed"] = True
                return record
            pause(min(.5, max(0, deadline - clock())))
        record["errors"].append("exact_receiver_GPU_actor_death_unconfirmed_keep_source")
    except Exception as exc:
        record["errors"].append(type(exc).__name__ + ":" + str(exc))
    return record


def confirm_GPU_deaths(workers, dashboard, *, observe=None,
        clock=time.monotonic, pause=time.sleep, timeout_s=30):
    observe = observe or actor_observation
    pending = {w["actor_id"] for w in workers}
    record = dict(confirmed=False, observations=[], actor_death_observed=0,
                  owned_GPU_actor_count=len(pending), errors=[])
    deadline = clock() + timeout_s
    try:
        while pending and clock() < deadline:
            for actor_id in tuple(pending):
                row = observe(actor_id, dashboard, timeout_s=3)
                record["observations"].append(row)
                if row.get("actor_id") == actor_id and row.get("state") == "DEAD":
                    pending.remove(actor_id)
            if pending:
                pause(min(.5, max(0, deadline - clock())))
    except Exception as exc:
        record["errors"].append(type(exc).__name__ + ":" + str(exc))
    record["actor_death_observed"] = len(workers) - len(pending)
    record["confirmed"] = not pending and not record["errors"]
    if pending:
        record["errors"].append("exact_GPU_actor_deaths_unconfirmed")
    return record
