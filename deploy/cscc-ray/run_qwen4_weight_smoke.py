#!/usr/bin/env python3
"""Four distinct GPU Ray nodes: 2-source/2-target NIXL smoke, NOT EP2->EP4."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid
from datetime import datetime, timezone

import qwen4_weight_smoke_core as core
import qwen4_weight_smoke_runtime as runtime
import weight_node_diagnostics as diagnostics


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def protocol():
    return dict(scope="four_GPU_two_source_two_target_CUDA_NIXL_weight_smoke_not_EP2_to_EP4",
        gpu_workers=4, placement="STRICT_SPREAD", GPU_per_actor=1, CPU_per_actor=1,
        source_actor_ranks=list(core.SOURCES), target_actor_ranks=list(core.TARGETS),
        synthetic_weight=dict(shape=list(core.SHAPE), dtype=core.DTYPE,
            bytes_per_source=core.BYTES_PER_WEIGHT, read_edges=4,
            expected_transferred_bytes=4 * core.BYTES_PER_WEIGHT,
            generator="rank_offset_arange_mod_251"),
        model_checkpoint=None, requested_topology="topology_agnostic",
        observed_host_count=None, observed_ray_node_count=None, observed_gpu_count=None,
        topology_verified=False, host_identity_verified=False, gpu_isolation_verified=False,
        native_engine_ranks_tested=False, kv_handoff_verified=False, resize_committed=False,
        expert_shard_repartition_verified=False, sentinel_preservation_verified=False,
        formal_ready=False, automatic_retry=False, worker_registration_timeout=False,
        placement_group_ready_timeout=False, cleanup_confirmed=None, cleanup_errors=[], checks={})


def _verify_payload(root):
    manifest = json.loads((root / "payload-manifest.json").read_text())
    if manifest.get("canary_revision") != "qwen4_weight_smoke_r1":
        raise RuntimeError("wrong_uploaded_canary_revision")
    for name, expected in manifest["sha256"].items():
        file = root / name
        if file.is_symlink() or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise RuntimeError("uploaded_payload_hash_mismatch_no_Ray_init:" + name)
    return manifest


def _observe_actors(ray, pg, actors, epoch, attestations, initial=None):
    import topology_evidence as topology
    rows = ray.get([actor.identity.remote(epoch, rank) for rank, actor in enumerate(actors)], timeout=60)
    rows = topology.bind_engine_bundles(
        [topology.attach_host(row, attestations) for row in rows],
        [ray.util.placement_group_table(pg)])
    table = ray.util.placement_group_table(pg)
    mapping = {entry["bundle_index"]: entry["ray_node_id"] for entry in topology.bundle_allocations(table)}
    result = topology.validate(rows, epoch=epoch, count=4, stage="weight_smoke_actor",
        requested="topology_agnostic", expected=initial, expected_nodes=mapping)
    topology.require(result)
    if result["observed_ray_node_count"] != 4 or not result["gpu_isolation_verified"]:
        raise RuntimeError("four_independent_physical_GPUs_and_Ray_nodes_required")
    return rows, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--host-attestations", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.gpu_wait_timeout_s) or not 0 < args.gpu_wait_timeout_s <= 600:
        parser.error("PG_ready_timeout_must_be_positive_and_at_most_600_seconds")
    state = protocol()
    if args.dry_run:
        print(json.dumps(dict(state, status="dry_run_no_cluster_or_GPU_contact"), indent=2))
        return 0
    root = Path(__file__).resolve().parent
    manifest = _verify_payload(root)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "weight-smoke-state.json"
    recorder = diagnostics.Recorder(output)
    state.update(status="running", started_at=datetime.now(timezone.utc).isoformat(),
        topology_epoch="weight-smoke-" + uuid.uuid4().hex,
        payload_sha256=manifest["sha256"])
    state["storage_evidence"] = diagnostics.storage_evidence(output,
        personal_storage=diagnostics.PERSONAL_STORAGE)
    epoch = state["topology_epoch"]
    driver_started = time.monotonic()
    ray, pg, actors = None, None, []

    def phase(name):
        state["phase"] = name
        state.setdefault("phase_history", []).append(dict(
            phase=name, driver_elapsed_s=round(time.monotonic() - driver_started, 3)))
        write_json(path, state)
        print("WEIGHT_SMOKE_PHASE:", name, flush=True)

    def cancelled(signum, frame):
        # Persist uncertainty before unwinding: a later platform SIGKILL may
        # prevent the owned-PG cleanup acknowledgement from being written.
        runtime.raise_on_interrupt(signum, state, persist=lambda: write_json(path, state))

    old_term = signal.signal(signal.SIGTERM, cancelled)
    old_int = signal.signal(signal.SIGINT, cancelled)
    try:
        phase("persistent_storage_preflight")
        storage = state["storage_evidence"]
        if not (storage["documented_personal_storage_path"]
                and storage["dedicated_personal_storage_mount"]):
            raise RuntimeError("shared_personal_storage_mount_not_verified_no_GPU_request")
        import ray
        import topology_evidence as topology
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
        if ray.__version__ != "2.58.0":
            raise RuntimeError("pinned_Ray_2_58_0_required")
        attestations = topology.host_attestations(args.host_attestations)
        ray.init(address="auto", namespace=epoch)
        write_json(path, state)
        state["storage_evidence"]["driver_write_read_verified"] = path.is_file() and bool(path.read_bytes())
        state["resources_before_reservation"] = topology.resource_snapshot(ray, epoch)
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_exist_do_not_interfere")
        pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 4,
            strategy="STRICT_SPREAD", name=epoch)
        phase("worker_registration")

        def progress(sample):
            state["reservation_snapshot_before_cleanup"] = sample
            write_json(path, state)

        mapping = runtime.wait_one_pg(ray, pg, args.gpu_wait_timeout_s, state, progress, recorder)
        phase("PG_ready_pre_actor_validation")
        runtime.verify_ready_before_actors(ray, pg, mapping)
        state["pg_bundle_node_mapping_at_ready"] = mapping
        state["bundle_allocations"] = topology.bundle_allocations(ray.util.placement_group_table(pg))
        remote = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0,
                            max_task_retries=0)(core.WeightSmokeActor)
        for rank in range(4):
            actors.append(remote.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=rank)).remote())
        phase("actual_actor_GPU_and_topology_validation")
        rows, result = _observe_actors(ray, pg, actors, epoch, attestations)
        state["topology_initial"] = result
        state["resources_after_reservation"] = topology.resource_snapshot(ray, epoch)
        write_json(path, state)
        phase("synthetic_source_publication")
        transaction = "smoke-" + uuid.uuid4().hex
        manifests_list = ray.get([actors[rank].publish.remote(transaction, epoch, rank)
            for rank in core.SOURCES], timeout=60)
        manifests = dict(zip(core.SOURCES, manifests_list))
        state["source_manifests"] = manifests
        write_json(path, state)
        fresh, result = _observe_actors(ray, pg, actors, epoch, attestations, initial=rows)
        topology.verify_capacity(state["resources_after_reservation"],
            topology.resource_snapshot(ray, epoch), [row["ray_node_id"] for row in fresh])
        state["topology_before_transfer"] = result
        phase("CUDA_NIXL_two_source_to_two_target_READ")
        transfer_started = time.monotonic()
        receipt_groups = ray.get([actors[rank].receive.remote(transaction, epoch, rank, manifests)
            for rank in core.TARGETS], timeout=60)
        state["weight_migration_elapsed_s"] = round(time.monotonic() - transfer_started, 3)
        receipts = [receipt for group in receipt_groups for receipt in group]
        state["weight_receipts"] = receipts
        write_json(path, state)
        fresh, result = _observe_actors(ray, pg, actors, epoch, attestations, initial=rows)
        state["topology_final"] = result
        try:
            checks = core.validate_receipts(manifests, receipts, transaction, epoch, fresh)
        except RuntimeError:
            state["verification_failed"] = True
            raise
        phase("receiver_ACK_then_source_transport_deregistration")
        closed = ray.get([actors[rank].close_after_receipts.remote(receipts)
            for rank in core.SOURCES], timeout=30)
        discarded = ray.get([actors[rank].discard.remote() for rank in core.TARGETS], timeout=30)
        checks["source_publications_closed_pins_held"] = all(
            row["publication_closed"] and row["source_buffer_still_pinned"] for row in closed)
        checks["target_candidate_buffers_discarded"] = all(
            row["candidate_buffers_discarded"] for row in discarded)
        if not all(v is True for k, v in checks.items() if k != "transferred_bytes"):
            raise RuntimeError("weight_smoke_audit_failed")
        state["checks"] = checks
        for key in ("observed_host_count", "observed_ray_node_count", "observed_gpu_count",
                    "topology_verified", "host_identity_verified", "gpu_isolation_verified"):
            state[key] = result[key]
        state.update(status="passed_tiny_CUDA_NIXL_weight_smoke_only", phase="completed")
    except BaseException as exc:
        state.update(status="failed" if state.get("verification_failed") else "blocked",
                     error=repr(exc), traceback=traceback.format_exc())
        if isinstance(exc, KeyboardInterrupt) and state.get("stop_reason"):
            state["status"] = "cancelled"
        if ray is not None and pg is not None:
            try:
                final = diagnostics.safe_snapshot(ray, pg, time.monotonic() - driver_started)
                final["wait_phase"] = state.get("phase")
                recorder.observe(final, ray, force_kubernetes=True)
                recorder.event("CANARY_STOPPED", final)
            except Exception as diagnostic_exc:
                recorder.errors.append(dict(file="terminal_diagnostic_observation",
                                            error_type=type(diagnostic_exc).__name__))
        if not isinstance(exc, TimeoutError) or recorder.previous is None:
            recorder._save("failure-summary.json", dict(status="failed_before_PG_ready_or_later",
                error_type=type(exc).__name__, phase=state.get("phase"),
                stop_reason=state.get("stop_reason"),
                note="Kubernetes_root_cause_not_inferred_from_Ray_only_evidence"))
        if hasattr(exc, "result"):
            state["topology_failure"] = exc.result
            state["status"] = exc.result["status"]
    finally:
        if ray is not None:
            try:
                connected = ray.is_initialized()
            except Exception:
                connected = False
            if connected:
                try:
                    state["cleanup"] = runtime.cleanup(ray, actors, pg)
                except Exception as exc:
                    state["cleanup"] = dict(owned_actor_count=len(actors), actor_death_observed=0,
                        PG_removal_acknowledged=False, errors=["owned_cleanup_unconfirmed:" + type(exc).__name__],
                        scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation")
                state["cleanup_errors"].extend(state["cleanup"]["errors"])
                state["cleanup_confirmed"] = (state["cleanup"]["PG_removal_acknowledged"]
                    and state["cleanup"]["actor_death_observed"] == len(actors)
                    and not state["cleanup_errors"])
                if not state["cleanup"]["PG_removal_acknowledged"]:
                    state["status"] = "cleanup_unconfirmed"
                elif state["cleanup_errors"]:
                    state["status"] = "cleanup_needs_review"
                try:
                    ray.shutdown()
                except Exception as exc:
                    state["cleanup_errors"].append("Ray_shutdown:" + type(exc).__name__)
                    if state["status"] != "cleanup_unconfirmed":
                        state["status"] = "cleanup_needs_review"
            elif pg is not None or actors:
                state["cleanup"] = dict(owned_actor_count=len(actors), actor_death_observed=0,
                    PG_removal_acknowledged=False, errors=["Ray_connection_lost_cleanup_unconfirmed"],
                    scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation")
                state["cleanup_errors"].extend(state["cleanup"]["errors"])
                state["cleanup_confirmed"] = False
                state["status"] = "cleanup_unconfirmed"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        recorder.finish(state.get("cleanup"))
        state["diagnostic_errors"] = recorder.errors
        write_json(path, state)
        signal.signal(signal.SIGTERM, old_term)
        signal.signal(signal.SIGINT, old_int)
        print("WEIGHT_SMOKE_RESULT:", path, flush=True)
        print("WEIGHT_SMOKE_STATUS:", state["status"], flush=True)
        print("WEIGHT_SMOKE_SUMMARY:", json.dumps({k: state.get(k) for k in (
            "status", "phase", "error", "checks", "observed_ray_node_count",
            "observed_gpu_count", "cleanup_confirmed", "cleanup_errors")}), flush=True)
    return 0 if state["status"] == "passed_tiny_CUDA_NIXL_weight_smoke_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
