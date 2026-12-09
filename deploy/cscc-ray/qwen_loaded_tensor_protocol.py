"""Driver-side single transfer and receiver-first uncertain-READ reconciliation."""

import copy
import json
from pathlib import Path
import time
import uuid

import qwen_checkpoint_tensor_core as transport
from qwen_loaded_tensor_core import REVISION, validate_manifest
from qwen_ep2_baseline_runtime import terminate_actors
from run_qwen_fixed_history_logits import remove_reservation


def execute(call, payload, workers, state, save, phase, check_engine):
    """call(action request) is a monitored named Frontend RPC, never a new Actor."""
    identities = [{k: r[k] for k in ("actor_id", "ray_node_id", "gpu_uuid")} for r in workers]
    request = dict(revision=REVISION, layout_payload=payload, transaction=uuid.uuid4().hex,
                   source=identities[0], target=identities[1])
    plan, expected = payload["plans"][0], payload["expected"][0]

    def action(name):
        state["candidate_action"] = name
        save()
        result = call(dict(copy.deepcopy(request), action=name))
        if (len(result) != 2 or [r.get("rank") for r in result] != [0, 1]
                or any(r.get("revision") != REVISION or r.get("action") != name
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
