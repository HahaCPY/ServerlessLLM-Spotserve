"""Bounded PG wait after unbounded worker registration, for one four-bundle PG."""

from datetime import datetime, timezone
import signal
import time

import weight_node_diagnostics as diagnostics

COUNT = 4


def raise_on_interrupt(signum, state, persist=None):
    state.update(stop_reason=signal.Signals(signum).name + "_user_or_platform_cancellation",
                 phase="cancelled", status="cleanup_unconfirmed", cleanup_confirmed=False)
    if persist is not None:
        persist()
    raise KeyboardInterrupt(state["stop_reason"])


def wait_one_pg(ray, pg, pg_timeout_s, state, save, recorder):
    started = time.monotonic()
    ref = pg.ready()
    ready_seen = False
    pg_deadline = None
    node_api_failures = 0
    state["worker_registration_started_at"] = datetime.now(timezone.utc).isoformat()
    state["worker_registration_elapsed_s"] = 0
    state["pg_ready_wait_elapsed_s"] = 0

    def persist(sample, ending=None):
        try:
            recorder.observe(sample, ray, force_kubernetes=ending == "timeout")
            if ending == "timeout":
                recorder.timeout(sample, pg_timeout_s, stage="placement_group_ready")
            elif ending == "ready":
                recorder.success(sample)
        except Exception as exc:
            recorder.errors.append(dict(file="diagnostic_observation", error_type=type(exc).__name__))
        save(sample)

    while True:
        now = time.monotonic()
        sample = diagnostics.safe_snapshot(ray, pg, now - started)
        try:
            connected = ray.is_initialized()
        except Exception:
            connected = False
        if not connected:
            state.update(phase="ray_session_unavailable", stop_reason="ray_driver_disconnected",
                         status="cleanup_unconfirmed", cleanup_confirmed=False)
            persist(sample)
            raise RuntimeError("ray_driver_disconnected_during_worker_or_PG_wait")
        node_api_failures = node_api_failures + 1 if sample.get("nodes") is None else 0
        if node_api_failures >= 3:
            state.update(phase="ray_session_unavailable", stop_reason="ray_node_api_unavailable_three_times",
                         status="cleanup_unconfirmed", cleanup_confirmed=False)
            persist(sample)
            raise RuntimeError(state["stop_reason"])
        nodes = sample.get("nodes") or []
        if any(n.get("alive") and n.get("GPU_total", 0) > 1 for n in nodes):
            state["phase"] = "unsupported_runtime_layout"
            persist(sample)
            raise RuntimeError("unsupported_runtime_layout_one_GPU_per_Ray_node_required")
        workers = diagnostics.qualified_gpu_workers(sample)
        count = len(workers) if workers is not None else None
        if state.get("registered_GPU_nodes_initial") is None:
            state["registered_GPU_nodes_initial"] = sample.get("registered_GPU_nodes")
        state["registered_GPU_nodes_last_observed"] = sample.get("registered_GPU_nodes")
        if pg_deadline is None:
            state["worker_registration_elapsed_s"] = round(now - started, 3)
            if count is not None and count >= COUNT:
                state["worker_first_four_at"] = datetime.now(timezone.utc).isoformat()
                state["worker_first_four_elapsed_s"] = state["worker_registration_elapsed_s"]
                state["worker_node_ids_at_transition"] = sorted(workers)
                state["registered_GPU_nodes_at_transition"] = count
                state["pg_ready_wait_started_at"] = datetime.now(timezone.utc).isoformat()
                state["phase"] = "placement_group_ready_wait"
                pg_deadline = now + pg_timeout_s
        if pg_deadline is not None:
            state["pg_ready_wait_elapsed_s"] = round(now - (pg_deadline - pg_timeout_s), 3)
        sample["wait_phase"] = "worker_registration" if pg_deadline is None else "placement_group_ready_wait"
        sample["worker_registration_elapsed_s"] = state["worker_registration_elapsed_s"]
        sample["pg_ready_wait_elapsed_s"] = state["pg_ready_wait_elapsed_s"]
        try:
            ready, _ = ray.wait([ref], timeout=0)
        except Exception as exc:
            state.update(phase="ray_session_unavailable", stop_reason="ray_wait_failed:" + type(exc).__name__)
            persist(sample)
            raise
        if ready or ready_seen:
            ray.get(ref, timeout=0)
            ready_seen = True
            mapping = diagnostics.verified_ready_bundles(sample, COUNT)
            if mapping is not None and pg_deadline is not None:
                state["pg_bundle_node_mapping_at_ready"] = mapping
                persist(sample, "ready")
                return mapping
            assigned = {row.get("ray_node_id") for row in (sample.get("bundle_allocations") or [])
                        if row.get("assigned") and row.get("ray_node_id")}
            if pg_deadline is not None and workers is not None and assigned - workers.keys():
                state.update(phase="PG_ready_worker_lost", stop_reason="PG_ready_but_worker_lost")
                persist(sample)
                raise RuntimeError(state["stop_reason"])
        now = time.monotonic()
        if pg_deadline is not None and now >= pg_deadline:
            final = diagnostics.safe_snapshot(ray, pg, now - started)
            final["wait_phase"] = "placement_group_ready_wait"
            state.update(phase="placement_group_ready_timeout", placement_group_ready_timeout=True,
                         pg_ready_wait_elapsed_s=round(now - (pg_deadline - pg_timeout_s), 3), status="blocked")
            persist(final, "timeout")
            raise TimeoutError("placement_group_ready_timeout:eligible_GPU_worker_nodes=" + str(count))
        persist(sample)
        pause = min(diagnostics.INTERVAL_S, max(0, pg_deadline - now)) if pg_deadline is not None else diagnostics.INTERVAL_S
        if ready_seen:
            time.sleep(pause)
        else:
            try:
                ready, _ = ray.wait([ref], timeout=pause)
            except Exception as exc:
                state.update(phase="ray_session_unavailable", stop_reason="ray_wait_failed:" + type(exc).__name__)
                persist(sample)
                raise
            ready_seen = bool(ready)


def verify_ready_before_actors(ray, pg, mapping):
    sample = diagnostics.safe_snapshot(ray, pg, 0)
    if diagnostics.verified_ready_bundles(sample, COUNT) != mapping:
        raise RuntimeError("PG_ready_but_runtime_nodes_or_bundles_changed_before_actors")
    return sample


def cleanup(ray, actors, pg):
    errors, dead = [], 0
    deadline = time.monotonic() + 30
    for actor in actors:
        try:
            ray.kill(actor, no_restart=True)
        except Exception as exc:
            errors.append("owned_actor_kill:" + repr(exc))
    for actor in actors:
        try:
            ray.get(actor.ping.remote(), timeout=max(.001, deadline - time.monotonic()))
            errors.append("owned_actor_still_alive")
        except ray.exceptions.RayActorError:
            dead += 1
        except Exception as exc:
            errors.append("owned_actor_death_unconfirmed:" + type(exc).__name__)
    removed = pg is None
    if pg is not None:
        try:
            ray.util.remove_placement_group(pg)
            while ray.util.placement_group_table(pg).get("state") != "REMOVED":
                if time.monotonic() >= deadline:
                    raise TimeoutError("owned_PG_removal_not_acknowledged")
                time.sleep(.2)
            removed = True
        except Exception as exc:
            errors.append("owned_PG_cleanup:" + repr(exc))
    return dict(owned_actor_count=len(actors), actor_death_observed=dead,
        PG_removal_acknowledged=removed,
        scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation", errors=errors)
