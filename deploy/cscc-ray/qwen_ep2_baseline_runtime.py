"""EP2 diagnostic waiting/cleanup, no connection or GPU work at import time."""

import json
from pathlib import Path
import time

import weight_node_diagnostics as diagnostics


def observe(recorder, sample, ray):
    try:
        recorder.observe(sample, ray)
    except Exception as exc:
        recorder.errors.append(dict(file="baseline_observation", error_type=type(exc).__name__))


def wait_rpc(ray, reference, timeout_s, state, save, recorder, *, clock=time.monotonic):
    """Retain diagnostics during a long model-load/inference RPC; never resubmit."""
    started = clock()
    deadline = started + timeout_s
    while True:
        now = clock()
        sample = diagnostics.safe_snapshot(ray, None, now - started)
        sample["experiment_phase"] = state["phase"]
        observe(recorder, sample, ray)
        state["last_RPC_snapshot"] = sample
        state["active_RPC_elapsed_s"] = now - started
        save()
        remaining = max(0, deadline - clock())
        ready, _ = ray.wait([reference], timeout=min(10, remaining))
        if ready:
            return ray.get(reference, timeout=max(0, deadline - clock()))
        if clock() >= deadline:
            raise TimeoutError(state["phase"] + "_RPC_timeout_no_retry")


def wait_ready(ray, pg, state, save, recorder, *, worker_max_wait_s=None,
               pg_timeout_s=600, clock=time.monotonic):
    started = clock()
    worker_deadline = None if worker_max_wait_s is None else started + worker_max_wait_s
    pg_started = None
    ref = pg.ready()
    node_errors = 0
    state["worker_registration_started_at"] = diagnostics.utc_now()
    while True:
        now = clock()
        sample = diagnostics.safe_snapshot(ray, pg, now - started)
        state["last_snapshot"] = sample
        state["worker_registration_elapsed_s"] = round(
            (pg_started if pg_started is not None else now) - started, 3)
        state["pg_ready_wait_elapsed_s"] = 0 if pg_started is None else round(now - pg_started, 3)
        workers = diagnostics.qualified_gpu_workers(sample)
        node_errors = node_errors + 1 if workers is None else 0
        observe(recorder, sample, ray)
        if not ray.is_initialized() or node_errors >= 3:
            save()
            raise RuntimeError("ray_session_or_node_observation_unavailable")
        head = state.get("ray_head_node_id")
        if workers is not None and head and not any(
                n.get("node_id") == head and n.get("alive") for n in sample["nodes"]):
            save()
            raise RuntimeError("approved_Ray_head_no_longer_alive")
        if any(row.get("alive") and row.get("GPU_total", 0) > 1
               for row in sample.get("nodes") or []):
            save()
            raise RuntimeError("one_GPU_per_Ray_node_required")
        if pg_started is None and workers is not None and len(workers) >= 2:
            pg_started = now
            state.update(pg_ready_wait_started_at=diagnostics.utc_now(),
                         registered_GPU_nodes_at_transition=len(workers),
                         worker_node_ids_at_transition=sorted(workers))
        state["phase"] = "worker_registration" if pg_started is None else "placement_group_ready"
        save()
        ready, _ = ray.wait([ref], timeout=0)
        if ready:
            ray.get(ref, timeout=0)
            mapping = diagnostics.verified_ready_bundles(sample, 2)
            if mapping is not None:
                state["pg_bundle_node_mapping_at_ready"] = mapping
                recorder.success(sample)
                save()
                return mapping
        now = clock()
        deadline = worker_deadline if pg_started is None else pg_started + pg_timeout_s
        if deadline is not None and now >= deadline:
            reason = "worker_registration_wait_limit_reached" if pg_started is None else "placement_group_ready_timeout"
            state.update(phase=reason, stop_reason=reason)
            recorder.event(reason.upper(), sample)
            recorder._save("failure-summary.json", dict(status="blocked", phase=reason,
                required_GPU_workers=2, evidence=sample, root_cause="UNKNOWN"))
            save()
            raise TimeoutError(reason)
        # Wait at most 10s between durable observations; no additional tasks.
        delay = min(10, max(0, deadline - now)) if deadline is not None else 10
        if ready:
            time.sleep(delay)
        else:
            ray.wait([ref], timeout=delay)


def verify_ready(ray, pg, expected):
    sample = diagnostics.safe_snapshot(ray, pg, 0)
    if diagnostics.verified_ready_bundles(sample, 2) != expected:
        raise RuntimeError("PG_or_worker_changed_before_probe_creation")
    return sample


def terminate_actors(ray, actors, *, timeout_s=30, clock=time.monotonic, pause=time.sleep):
    """A kill request alone is not proof of death; inspect built-in readiness RPC."""
    rows = []
    for actor in actors:
        row = dict(actor_id=str(getattr(actor, "_actor_id", "unknown")),
                   kill_requested=False, death_observed=False)
        try:
            ray.kill(actor, no_restart=True)
            row["kill_requested"] = True
        except Exception as exc:
            row["kill_error"] = repr(exc)
        rows.append(row)
    pending = set(range(len(actors)))
    deadline = clock() + timeout_s
    while pending and clock() < deadline:
        for i in tuple(pending):
            remaining = deadline - clock()
            if remaining <= 0:
                break
            try:
                ray.get(actors[i].__ray_ready__.remote(), timeout=min(.2, remaining))
                rows[i]["last_observation"] = "actor_still_responding"
            except ray.exceptions.RayActorError:
                rows[i].update(death_observed=True, last_observation="RayActorError")
                pending.remove(i)
            except Exception as exc:
                rows[i]["last_observation"] = type(exc).__name__
        if pending and clock() < deadline:
            pause(min(.2, deadline - clock()))
    return dict(owned_actor_count=len(actors), actor_death_observed=len(actors) - len(pending),
                actor_cleanup=rows, confirmed=not pending)


def cleanup_native(ray, output, namespace):
    """Use only the experiment's persisted vLLM core/PG ownership manifest."""
    from run_qwen_fixed_history_logits import remove_reservation
    path = Path(output) / "owned-resources.json"
    if not path.is_file():
        return dict(confirmed=False, errors=["native_ownership_manifest_missing"], groups=[])
    record = json.loads(path.read_text())
    if (record.get("namespace") != namespace
            or any(not name.startswith(namespace + "-core-") for name in record["actors"])
            or any(not name.startswith(namespace + "-dp_rank_") for name in record["placement_groups"])):
        raise RuntimeError("native_resource_ownership_mismatch")
    actors, absent = [], []
    for name in record["actors"]:
        try:
            actors.append(ray.get_actor(name, namespace=namespace))
        except ValueError:
            absent.append(name)
    deaths = terminate_actors(ray, actors)
    groups, errors = [], []
    if not deaths["confirmed"]:
        errors.append("native_actor_death_unconfirmed")
    for name in record["placement_groups"]:
        try:
            group = ray.util.get_placement_group(name)
        except ValueError:
            groups.append(dict(name=name, absent_from_registry=True))
            continue
        try:
            groups.append(dict(name=name, **remove_reservation(ray, group)))
        except Exception as exc:
            groups.append(dict(name=name, acknowledged_removed=False))
            errors.append(repr(exc))
    return dict(confirmed=not errors, actors=deaths, absent_named_actors=absent,
                groups=groups, errors=errors)
