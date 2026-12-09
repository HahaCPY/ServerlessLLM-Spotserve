#!/usr/bin/env python3
"""Cross-host control on existing GPU workers only; no GPU demand or CUDA work."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import uuid


def topology():
    if "topology_evidence" not in sys.modules:
        spec = importlib.util.spec_from_file_location("topology_evidence",
            Path(__file__).with_name("topology_evidence.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["topology_evidence"]


def load_protocol(dry_run=False):
    path = Path(__file__).resolve().with_name("lease_protocol.py")
    if not path.is_file() and dry_run:
        path = Path(__file__).resolve().parents[2] / "sllm/spot/resident_lease.py"
    if not path.is_file():
        raise RuntimeError("packaged_lease_protocol_missing_no_cluster_operation")
    spec = importlib.util.spec_from_file_location("lease_protocol", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["lease_protocol"] = module
    spec.loader.exec_module(module)
    return module


class ClockLeaseProbe:
    """Tiny CPU records only, not real KV or source weight ownership."""

    def __init__(self):
        self.records = {}

    def identity(self, epoch, rank):
        return topology().runtime_identity(epoch, rank, gpu=False, stage="lease_actor")

    def begin(self, transaction, seconds, *, reply_delay_s=0, clock_offset_s=0):
        import lease_protocol as protocol
        protocol.finite_seconds(reply_delay_s)
        if not 0 <= reply_delay_s <= 1:
            raise ValueError("bounded_test_reply_delay_required")
        descriptor = {"transaction_id": transaction, "lease_protocol": protocol.LEASE_PROTOCOL,
                      "lease_duration_s": protocol.lease_duration(seconds)}
        self.receive(descriptor, clock_offset_s=clock_offset_s)
        if reply_delay_s:
            time.sleep(reply_delay_s)
        return descriptor

    def receive(self, descriptor, *, clock_offset_s=0):
        import lease_protocol as protocol
        transaction = descriptor.get("transaction_id")
        if not isinstance(transaction, str) or not transaction:
            raise ValueError("transaction_required")
        if transaction in self.records:
            raise ValueError("duplicate_lease_no_renewal")
        offset = protocol.finite_seconds(clock_offset_s)
        self.records[transaction] = {
            "deadline": protocol.local_deadline(time.monotonic() + offset, protocol.descriptor_duration(descriptor)),
            "offset": offset,
        }
        return {"status": "local_timer_started", "transaction_id": transaction}

    def status(self, transaction):
        import lease_protocol as protocol
        row = self.records[transaction]
        now = time.monotonic() + row["offset"]
        return {"valid": not protocol.expired(row["deadline"], now),
                "remaining_s": max(0, row["deadline"] - now),
                "tiny_state_retained": True, "automatic_release": False}


def audit_identities(rows):
    if (len({row.get("ray_node_id") for row in rows}) != len(rows)
            or any(not row.get("ray_node_id") for row in rows)):
        raise RuntimeError("node_affinity_identity_mismatch")
    return topology().cross_host_pair(rows)


def run_cases(ray, source, target, seconds, timeout):
    import lease_protocol as protocol
    def get(ref):
        return ray.get(ref, timeout=timeout)
    checks = {}
    transaction = "live-" + uuid.uuid4().hex
    started = time.monotonic()
    descriptor = get(source.begin.remote(transaction, seconds))
    deadline = protocol.local_deadline(started, protocol.descriptor_duration(descriptor))
    get(target.receive.remote(descriptor))
    source_status, target_status = get(source.status.remote(transaction)), get(target.status.remote(transaction))
    checks["cross_host_live_duration_exchange"] = (
        not protocol.expired(deadline, time.monotonic()) and source_status["valid"] and target_status["valid"])
    first = get(target.status.remote(transaction))
    second = get(target.status.remote(transaction))
    checks["status_poll_does_not_renew"] = second["remaining_s"] <= first["remaining_s"]
    try:
        get(target.receive.remote(descriptor))
    except ray.exceptions.RayTaskError as exc:
        checks["duplicate_transaction_cannot_renew"] = "duplicate_lease_no_renewal" in str(exc)
    else:
        checks["duplicate_transaction_cannot_renew"] = False

    delayed = "delayed-" + uuid.uuid4().hex
    started = time.monotonic()
    descriptor = get(source.begin.remote(delayed, .1, reply_delay_s=.2))
    deadline = protocol.local_deadline(started, protocol.descriptor_duration(descriptor))
    # A fresh target timer cannot authorize an already-expired source lease.
    get(target.receive.remote(descriptor))
    stale = get(source.status.remote(delayed))
    checks["delayed_reply_consumes_controller_and_source_budget"] = (
        protocol.expired(deadline, time.monotonic()) and not stale["valid"])
    checks["expired_source_tiny_state_not_automatically_released"] = (
        stale["tiny_state_retained"] and not stale["automatic_release"])

    shifted = "shifted-" + uuid.uuid4().hex
    descriptor = get(source.begin.remote(shifted, seconds, clock_offset_s=1e6))
    get(target.receive.remote(descriptor, clock_offset_s=-1e6))
    checks["injected_opposite_origins_do_not_change_validity"] = (
        get(source.status.remote(shifted))["valid"] and get(target.status.remote(shifted))["valid"])
    checks["no_absolute_monotonic_in_descriptor"] = "deadline_monotonic_s" not in descriptor
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-nodes", type=int, default=8)
    parser.add_argument("--rpc-timeout-s", type=float, default=30)
    parser.add_argument("--lease-seconds", type=float, default=10)
    parser.add_argument("--host-attestations", type=Path)
    parser.add_argument("--request-one-worker", action="store_true", help="Removed: fails before cluster contact")
    parser.add_argument("--worker-wait-timeout-s", type=int, default=180)
    args = parser.parse_args(argv)
    if args.request_one_worker:
        parser.error("worker_provisioning_removed_existing_GPU_workers_only_no_GPU_demand")
    protocol = load_protocol(args.dry_run)
    protocol.lease_duration(args.lease_seconds)
    if not 2 <= args.max_nodes <= 8 or not 0 < args.rpc_timeout_s <= 120:
        parser.error("bounded_nodes_and_RPC_timeout_required")
    if not 1 <= args.worker_wait_timeout_s <= 300:
        parser.error("worker_wait_timeout_must_be_1_to_300_seconds")
    report = {"scope": "verified_cross_host_lease_control_only_no_native_KV_weights_or_inference",
              "lease_protocol": protocol.LEASE_PROTOCOL, "actor_num_cpus": 0, "actor_num_gpus": 0,
              "GPU_resource_requests_added": False, "native_handoff_verified": False,
              "one_worker_request_opt_in": args.request_one_worker,
              "maximum_additional_logical_GPU_reservation": 0,
              "wait_for_additional_hosts": False, "rpc_timeout_s": args.rpc_timeout_s,
              "CUDA_work_executed": False,
              "formal_ready": False, "k8s_node_name_verified": False,
              "physical_host_evidence": "runtime_Pod_UID_node_name_plus_explicit_host_attestation",
              "requested_topology": "cross_host", "observed_host_count": None,
              "observed_ray_node_count": None, "observed_gpu_count": None,
              "topology_verified": False, "host_identity_verified": False,
              "gpu_isolation_verified": False,
              "cleanup_errors": [], "checks": {}}
    if args.dry_run:
        print(json.dumps({**report, "status": "dry_run_no_Ray_import_or_submission"}, indent=2))
        return 0
    if args.output_dir is None:
        parser.error("--output-dir required")
    # Reserve a unique persistent directory before contacting the cluster.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    result_path = args.output_dir / "lease-canary-state.json"
    report.update(status="starting", phase="payload_verification")
    result_path.write_text(json.dumps(report, indent=2))
    actors = []
    initialized = False
    try:
        manifest = json.loads(Path(__file__).with_name("payload-manifest.json").read_text())
        if set(manifest["sha256"]) != {"run_cross_host_lease_canary.py", "lease_protocol.py", "topology_evidence.py"}:
            raise RuntimeError("packaged_source_list_mismatch_no_cluster_operation")
        for name, expected in manifest["sha256"].items():
            if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
                raise RuntimeError("packaged_source_hash_mismatch_no_cluster_operation:" + name)
        report["payload_sha256"] = manifest["sha256"]
        evidence = topology()
        attestations = evidence.host_attestations(args.host_attestations)
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        report.update(phase="existing_node_identity", ray_version=ray.__version__)
        epoch = "duration-canary-" + uuid.uuid4().hex
        report["topology_epoch"] = epoch
        ray.init(address="auto", namespace=epoch)
        initialized = True
        nodes = sorted((row for row in ray.nodes() if row.get("Alive")), key=lambda row: row["NodeID"])
        report["initial_live_nodes"] = [{"node_id": row["NodeID"], "ip": row.get("NodeManagerAddress"),
                                        "GPU": (row.get("Resources") or {}).get("GPU", 0)} for row in nodes]
        report["initial_live_node_count"] = len(nodes)
        nodes = [row for row in nodes if (row.get("Resources") or {}).get("GPU", 0) >= 1
                 and not (row.get("Resources") or {}).get("node:__internal_head__")]
        report["eligible_GPU_worker_count"] = len(nodes)
        report["live_node_count_at_probe"] = len(nodes)
        if len(nodes) < 2 or len(nodes) > args.max_nodes:
            raise RuntimeError(f"live_Ray_node_count_outside_probe_bounds:count={len(nodes)},"
                               f"minimum=2,maximum={args.max_nodes};no_automatic_extra_worker_retry")
        report["resources_before"] = evidence.resource_snapshot(ray, epoch)
        probe = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, max_task_retries=0)(ClockLeaseProbe)
        probes = []
        for row in nodes:
            actor = probe.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=row["NodeID"], soft=False)).remote()
            actors.append(actor)
            probes.append(actor)
        identities = ray.get([actor.identity.remote(epoch, i) for i, actor in enumerate(probes)], timeout=args.rpc_timeout_s)
        identities = [evidence.attach_host(dict(row,
            GPU_capacity=node["Resources"]["GPU"], is_head=False), attestations)
            for row, node in zip(identities, nodes)]
        report["workers"] = identities
        if any(identity["ray_node_id"] != node["NodeID"] for identity, node in zip(identities, nodes)):
            raise evidence.TopologyError({"status": "failed", "reason": "node_affinity_identity_mismatch"})
        source, target = audit_identities(identities)
        report["source_worker"], report["target_worker"] = identities[source], identities[target]
        report["phase"] = "duration_control_cases"
        pair = [dict(identities[i], rank=rank) for rank, i in enumerate((source, target))]
        report["topology_before"] = evidence.validate(pair, epoch=epoch, count=2, requested="cross_host",
            require_gpu=False, stage="lease_actor", require_bundle=False)
        evidence.require(report["topology_before"])
        report["checks"] = run_cases(ray, probes[source], probes[target], args.lease_seconds, args.rpc_timeout_s)
        after = ray.get([probes[i].identity.remote(epoch, rank) for rank, i in enumerate((source, target))],
                        timeout=args.rpc_timeout_s)
        after = [evidence.attach_host(row, attestations) for row in after]
        live_after = {row["NodeID"] for row in ray.nodes() if row.get("Alive")
                      and row.get("Resources", {}).get("GPU", 0) >= 1}
        if any(row["ray_node_id"] not in live_after for row in after):
            raise evidence.TopologyError({"status": "failed", "reason": "GPU_worker_removed_during_lease_cases"})
        report["resources_after"] = evidence.resource_snapshot(ray, epoch)
        evidence.verify_capacity(report["resources_before"], report["resources_after"],
                                 [row["ray_node_id"] for row in after])
        report["topology_after"] = evidence.validate(after, epoch=epoch, count=2, requested="cross_host",
            require_gpu=False, stage="lease_actor", require_bundle=False, expected=pair)
        evidence.require(report["topology_after"])
        for key in ("observed_host_count", "observed_ray_node_count", "topology_verified", "host_identity_verified"):
            report[key] = report["topology_after"][key]
        report["k8s_node_name_verified"] = report["host_identity_verified"]
        report["status"] = "passed_cross_host_lease_control_only" if all(report["checks"].values()) else "failed"
        if report["status"] == "passed_cross_host_lease_control_only":
            report["phase"] = "completed"
    except Exception as exc:
        report.update(status="blocked", error=repr(exc))
        if hasattr(exc, "result"):
            report.update(status=exc.result["status"], topology_failure=exc.result)
    finally:
        for actor in actors:
            try:
                ray.kill(actor, no_restart=True)  # Only this canary's actors, including its optional reservation.
            except Exception as exc:
                report["cleanup_errors"].append(type(exc).__name__)
        if initialized:
            try:
                ray.shutdown()  # Disconnect this driver; never stop the cluster/session.
            except Exception as exc:
                report["cleanup_errors"].append("driver_disconnect:" + type(exc).__name__)
        if report["cleanup_errors"]:
            report["status"] = "blocked"
        result_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print("LEASE_CANARY_RESULT:", result_path, flush=True)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0 if report["status"] == "passed_cross_host_lease_control_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
