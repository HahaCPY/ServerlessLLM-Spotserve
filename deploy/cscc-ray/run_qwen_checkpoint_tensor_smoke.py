#!/usr/bin/env python3
"""Bounded real checkpoint tensor smoke: one Source -> one Target, NOT EP resize."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid

import weight_node_diagnostics as diagnostics
from qwen_checkpoint_tensor_plan import REVISION, make_plan, read_selected_payloads
import qwen_checkpoint_tensor_core as core
from qwen_ep2_baseline_runtime import wait_ready, verify_ready, wait_rpc, terminate_actors
from run_qwen_fixed_history_logits import write_json, remove_reservation, topology

PERSONAL_RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")
PASS = "passed_selected_real_checkpoint_tensor_NIXL_only"


def protocol():
    return dict(revision=REVISION, scope="selected_real_checkpoint_expert_tensors_not_live_model_migration",
        status="dry_run_not_executed", phase="not_started", maximum_GPU_demand=2,
        maximum_GPU_actors=2, actual_GPU_actor_count=0, source_actors=1, target_actors=1, placement="STRICT_SPREAD",
        maximum_model_engine_loads=0, worker_registration_max_wait_s=None,
        pg_ready_timeout_s=600, automatic_retry=False, native_tensor_transfer_verified=False,
        source_preservation_verified=False, weight_migration_verified=False,
        active_model_rebound=False, gpu_transition_verified=False, formal_ready=False,
        full_model_payload_read=False, checkpoint_publisher_authenticity_verified=False,
        cross_host_validation=dict(status="blocked", reason="trusted_physical_host_mapping_not_provided"),
        cleanup_confirmed=False, cleanup_unconfirmed=True, cleanup_errors=[])


def verify_payload():
    root = Path(__file__).resolve().parent
    m = json.loads((root / "payload-manifest.json").read_text())
    if m.get("revision") != REVISION:
        raise RuntimeError("wrong_checkpoint_tensor_payload_revision")
    for name, expected in m["sha256"].items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("checkpoint_tensor_payload_hash_mismatch:" + name)
    return m["sha256"]


def cleanup_owned(ray, actors, pg, mapping):
    """Observe receiver death BEFORE releasing a possibly published source."""
    rows, errors = [], []
    for rank in reversed(range(len(actors))):
        record = terminate_actors(ray, [actors[rank]])
        rows.extend(dict(r, rank=rank, role="source" if rank == 0 else "target",
                         ray_node_id=mapping.get(rank)) for r in record["actor_cleanup"])
        if not record["confirmed"]:
            errors.append("owned_actor_death_unconfirmed:" + str(rank))
            break  # Do not explicitly drop source buffers/PG while READ might be active.
    removed = pg is None
    if pg is not None and not errors:
        try:
            removed = remove_reservation(ray, pg)["acknowledged_removed"]
        except Exception as exc:
            errors.append("PG_cleanup_unconfirmed:" + repr(exc))
    return dict(owned_actor_count=len(actors), actor_death_observed=sum(r["death_observed"] for r in rows),
        actor_cleanup=rows, PG_removal_acknowledged=removed, errors=errors,
        confirmed=not errors and removed,
        scope="owned_actors_and_PG_only_not_Session_GPU_deallocation")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    p.add_argument("--metadata-report", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--expert", type=int, default=0)
    p.add_argument("--expected-head-node-id")
    p.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    p.add_argument("--worker-registration-max-wait-s", type=float)
    p.add_argument("--inspect-only", action="store_true", help="Headers + <=64MiB selected CPU payload hashing; no Ray imports")
    p.add_argument("--dry-run", action="store_true", help="No model, storage or Ray access")
    args = p.parse_args(argv)
    if args.gpu_wait_timeout_s != 600 or (args.worker_registration_max_wait_s is not None and (
            not math.isfinite(args.worker_registration_max_wait_s) or args.worker_registration_max_wait_s <= 0)):
        p.error("PG timeout must remain 600; optional registration limit must be finite and positive")
    s = protocol()
    s["worker_registration_max_wait_s"] = args.worker_registration_max_wait_s
    if args.dry_run:
        print(json.dumps(s, indent=2))
        return 0
    if not args.inspect_only and not args.expected_head_node_id:
        p.error("existing approved Head identity required; do not create a Session")
    out = args.output_dir.resolve()
    if not out.is_relative_to(PERSONAL_RESULTS.resolve()):
        p.error("output must be inside personal persistent results")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "checkpoint-tensor-state.json"
    recorder = diagnostics.Recorder(out)
    ray, pg, actors, workers, mapping = None, None, [], [], {}
    epoch, nonce = "qwen-real-tensor-" + uuid.uuid4().hex, uuid.uuid4().hex
    s.update(status="running", started_at=diagnostics.utc_now(), topology_epoch=epoch, error=None)

    def save():
        write_json(path, s)

    def phase(name):
        s["phase"] = name
        save()
        print("CHECKPOINT_TENSOR_PHASE:", name, flush=True)

    def interrupted(signum, frame):
        s.update(stop_reason=signal.Signals(signum).name + "_user_or_platform_cancellation",
                 cleanup_unconfirmed=True, cleanup_confirmed=False)
        save()
        raise KeyboardInterrupt(s["stop_reason"])

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    save()
    try:
        s["payload_sha256"] = verify_payload()
        phase("CPU_checkpoint_selection_and_selected_payload_hashes")
        plan = make_plan(args.model, args.metadata_report, args.layer, args.expert)
        s["selection"] = plan
        raw = read_selected_payloads(plan)
        expected = {name: hashlib.sha256(data).hexdigest() for name, data in raw.items()}
        s["checkpoint_payload_digests"] = expected
        s["selected_checkpoint_payload_hashed"] = True
        del raw
        write_json(out / "checkpoint-selection.json", dict(plan=plan, selected_payload_sha256=expected))
        if args.inspect_only:
            s.update(status="passed_CPU_checkpoint_selection_only", phase="CPU_selection_completed",
                     GPU_requests_added=False)
            return 0
        import ray
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
        if ray.__version__ != "2.58.0":
            raise RuntimeError("pinned_Ray_2_58_0_required")
        ray.init(address="auto", namespace=epoch)
        heads = [n["NodeID"] for n in ray.nodes() if n.get("Alive")
                 and n.get("Resources", {}).get("node:__internal_head__")]
        if heads != [args.expected_head_node_id]:
            raise RuntimeError("approved_existing_Head_identity_mismatch")
        s["ray_head_node_id"] = heads[0]
        if any(t.get("state") != "REMOVED" for t in ray.util.placement_group_table().values()):
            raise RuntimeError("other_active_PG_present")
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_present")
        pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 2, strategy="STRICT_SPREAD", name=epoch)
        phase("worker_registration")
        mapping = wait_ready(ray, pg, s, save, recorder, worker_max_wait_s=args.worker_registration_max_wait_s)
        verify_ready(ray, pg, mapping)
        cls = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(core.CheckpointTensorActor)
        for rank, role in enumerate(("source", "target")):
            actors.append(cls.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=rank)).remote(role))
            s["actual_GPU_actor_count"] = len(actors)

        def observe():
            verify_ready(ray, pg, mapping)
            references = [a.inspect.remote(epoch, rank, str(out), nonce) for rank, a in enumerate(actors)]
            deadline = time.monotonic() + 60
            rows = [wait_rpc(ray, ref, max(.001, deadline - time.monotonic()), s, save, recorder)
                    for ref in references]
            rows = topology().bind_engine_bundles([topology().attach_host(r, {}) for r in rows],
                                                   [ray.util.placement_group_table(pg)])
            report = topology().validate(rows, epoch=epoch, count=2, stage="checkpoint_tensor_actor",
                                          expected_nodes=mapping, expected=workers or None)
            topology().require(report)
            return rows, report

        phase("actor_GPU_topology_and_shared_storage")
        workers, s["topology_initial"] = observe()
        s["workers"] = workers
        for rank in range(2):
            if json.loads((out / f"tensor-worker-storage-{rank}.json").read_text()) != dict(nonce=nonce, rank=rank):
                raise RuntimeError("actor_driver_persistent_storage_not_shared")
        identities = [{k: r[k] for k in ("actor_id", "ray_node_id", "gpu_uuid")} for r in workers]
        phase("real_checkpoint_source_CPU_to_CUDA_publication")
        manifest = wait_rpc(ray, actors[0].publish.remote(plan, uuid.uuid4().hex, epoch, identities[1]),
                            120, s, save, recorder)
        s["source_manifest"] = manifest
        context = core.context_plan(plan, manifest, *identities)
        if {r["name"]: r["digest"] for r in manifest["tensors"]} != expected:
            raise RuntimeError("source_checkpoint_payload_changed_since_driver_CPU_hash")
        observe()
        phase("native_CUDA_NIXL_selected_tensor_READ")
        started = time.monotonic()
        receipts = wait_rpc(ray, actors[1].receive.remote(plan, manifest, epoch), 60, s, save, recorder)
        s.update(weight_receipts=receipts, transfer_elapsed_s=time.monotonic() - started)
        s["checks"] = core.validate_receipts(plan, manifest, receipts, *identities)
        write_json(out / "weight-receipts.json", receipts)
        _, s["topology_after_transfer"] = observe()
        phase("receiver_ACK_then_source_deregistration_pins_held")
        s["source_preservation"] = wait_rpc(ray, actors[0].close_after_receipts.remote(receipts),
                                          60, s, save, recorder)
        s["target_discard"] = wait_rpc(ray, actors[1].discard.remote(receipts), 60, s, save, recorder)
        if (s["source_preservation"] != dict(source_contents_and_allocations_preserved=True,
                source_pins_held=True, source_publication_closed=True, source_checkpoint_bytes=plan["selected_bytes"])
                or s["target_discard"] != dict(candidate_buffers_discarded=True)):
            raise RuntimeError("source_preservation_or_target_discard_unconfirmed")
        s.update(status=PASS, phase="completed", native_tensor_transfer_verified=True,
                 source_preservation_verified=True, peer_bytes=context.peer_bytes)
    except BaseException as exc:
        s.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        s["failure_phase"] = s["phase"] if s["status"] == "blocked" else None
        passed = s["status"] == PASS
        s["cleanup_unconfirmed"] = True
        save()
        for sig in previous:
            signal.signal(sig, signal.SIG_IGN)
        if ray is not None:
            try:
                s["cleanup"] = cleanup_owned(ray, actors, pg, mapping)
                s["cleanup_errors"].extend(s["cleanup"]["errors"])
            except Exception as exc:
                s["cleanup_errors"].append("owned_cleanup_unconfirmed:" + repr(exc))
            try:
                ray.shutdown()
            except Exception as exc:
                s["cleanup_errors"].append("Ray_shutdown:" + repr(exc))
        s["cleanup_scope"] = "owned_actors_and_PG_only_not_Session_GPU_deallocation"
        s["cleanup_confirmed"] = not s["cleanup_errors"]
        s["cleanup_unconfirmed"] = not s["cleanup_confirmed"]
        if passed and not s["cleanup_confirmed"]:
            s["status"] = "cleanup_unconfirmed"
        s["completed_at"] = diagnostics.utc_now()
        recorder.finish(dict(confirmed=s["cleanup_confirmed"], errors=s["cleanup_errors"]))
        save()
        for sig, old in previous.items():
            signal.signal(sig, old)
        print("RESULT_FILE:", path, flush=True)
        print("CHECKPOINT_TENSOR_STATUS:", s["status"], flush=True)
    return 0 if s["status"] == PASS else 2


if __name__ == "__main__":
    raise SystemExit(main())
