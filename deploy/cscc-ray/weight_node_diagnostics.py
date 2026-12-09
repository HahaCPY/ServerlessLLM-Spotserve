"""Best-effort, read-only diagnostics for the eight-worker weight canary.

Only the Ray job driver writes these files. No diagnostic query creates a Ray
actor, requests resources, changes a Kubernetes object, or retries a job.
"""

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import socket
import ssl
from urllib.parse import quote
from urllib.request import Request, urlopen


INTERVAL_S = 10
SERVICE_ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")
PERSONAL_STORAGE = Path("/home/ps2026004")
MAX_K8S_BYTES = 2 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def wire(value):
    """Convert Ray's dataclasses and enum fields into bounded JSON primitives."""
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Enum):
        return wire(value.value)
    if isinstance(value, dict):
        return {str(key): wire(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _read(callback, errors, name):
    try:
        return callback()
    except Exception as exc:
        errors[name] = type(exc).__name__
        return None


def snapshot(ray, pg, elapsed_s, *, timestamp=None):
    """Logical Ray state. Free GPU count is not a worker-registration count."""
    errors = {}
    nodes = _read(ray.nodes, errors, "nodes")
    cluster = _read(ray.cluster_resources, errors, "cluster_resources")
    available = _read(ray.available_resources, errors, "available_resources")
    table = _read(lambda: ray.util.placement_group_table(pg), errors, "placement_group")
    rows = None if nodes is None else [dict(node_id=node.get("NodeID"),
        ip=node.get("NodeManagerAddress"), hostname=node.get("NodeManagerHostname"),
        alive=node.get("Alive"), CPU_total=node.get("Resources", {}).get("CPU", 0),
        GPU_total=node.get("Resources", {}).get("GPU", 0)) for node in nodes]
    bundle_rows = None
    if isinstance(table, dict):
        assigned = table.get("bundles_to_node_id") or {}
        bundle_rows = [dict(bundle_index=int(key), resources=value,
            ray_node_id=assigned.get(str(key)) or assigned.get(int(key)) or None,
            assigned=bool(assigned.get(str(key)) or assigned.get(int(key))))
            for key, value in sorted((table.get("bundles") or {}).items(), key=lambda row: int(row[0]))]
    assigned_gpu = (sum(row["resources"].get("GPU", 0) for row in bundle_rows if row["assigned"])
                    if bundle_rows is not None else None)
    pg_state = table.get("state") if isinstance(table, dict) else None
    return dict(timestamp_utc=timestamp or utc_now(), elapsed_s=round(elapsed_s, 3),
        nodes=rows, registered_GPU_nodes=(sum(bool(row["alive"]) and row["GPU_total"] >= 1
                                        for row in rows) if rows is not None else None),
        eligible_GPU_worker_nodes=(len({row["node_id"] for row in rows
            if row.get("node_id") and row.get("alive") and row.get("CPU_total", 0) >= 1
            and row.get("GPU_total", 0) == 1}) if rows is not None else None),
        cluster_resources=cluster, available_resources=available,
        total_GPU_resources=cluster.get("GPU") if isinstance(cluster, dict) else None,
        available_GPU_resources=available.get("GPU") if isinstance(available, dict) else None,
        PG=table, placement_group_state=pg_state,
        bundle_allocations=bundle_rows, placement_group_assigned_bundle_GPU=assigned_gpu,
        # An assigned bundle is only known to be committed when the PG is CREATED.
        placement_group_reserved_GPU=(assigned_gpu if pg_state == "CREATED" else None),
        placement_group_reservation_note="only_confirmed_for_CREATED_PG_not_inferred_from_available_GPU",
        placement_group_scheduling_state=(table.get("stats") or {}).get("scheduling_state")
            if isinstance(table, dict) else None,
        observation_errors=errors)


def qualified_gpu_workers(sample):
    """Current one-GPU Ray workers; never infer a worker from a Pod name."""
    rows = sample.get("nodes")
    if rows is None:
        return None
    return {row["node_id"]: row for row in rows
        if row.get("node_id") and row.get("alive")
        and row.get("CPU_total", 0) >= 1 and row.get("GPU_total", 0) == 1}


def verified_ready_bundles(sample, count):
    """Require a CREATED PG with one GPU bundle on each live eligible node."""
    if sample.get("placement_group_state") != "CREATED":
        return None
    workers = qualified_gpu_workers(sample)
    bundles = sample.get("bundle_allocations")
    if workers is None or bundles is None or len(bundles) != count:
        return None
    mapping = {}
    for row in bundles:
        index, node_id = row.get("bundle_index"), row.get("ray_node_id")
        resources = row.get("resources") or {}
        if (index in mapping or node_id not in workers or not row.get("assigned")
                or resources.get("CPU", 0) != 1 or resources.get("GPU", 0) != 1):
            return None
        mapping[index] = node_id
    return mapping if len(set(mapping.values())) == count else None


def safe_snapshot(ray, pg, elapsed_s):
    """Even malformed or incompatible diagnostic API responses cannot stop PG wait."""
    try:
        return snapshot(ray, pg, elapsed_s)
    except Exception as exc:
        return dict(timestamp_utc=utc_now(), elapsed_s=round(elapsed_s, 3),
            nodes=None, registered_GPU_nodes=None, cluster_resources=None,
            available_resources=None, total_GPU_resources=None,
            available_GPU_resources=None, PG=None, placement_group_state=None,
            bundle_allocations=None, placement_group_reserved_GPU=None,
            placement_group_scheduling_state=None,
            observation_errors={"snapshot_normalization": type(exc).__name__})


def read_autoscaler(ray):
    """Read Ray v2 GCS status, falling back to the v1 cached status if present."""
    errors = {}
    try:
        from ray.autoscaler.v2.sdk import get_cluster_status
        address = ray._private.worker.global_worker.node.gcs_address
        status = get_cluster_status(address, timeout=2)
        data = wire(status)
        return dict(status="available", source="ray_autoscaler_v2_GCS",
            pending_resource_demands=data.get("resource_demands"),
            pending_worker_launches=data.get("pending_launches"),
            failed_worker_launches=data.get("failed_launches"),
            pending_nodes=data.get("pending_nodes"), failed_nodes=data.get("failed_nodes"),
            autoscaler_errors=data.get("errors"),
            observation_errors=errors)
    except Exception as exc:
        errors["v2_GCS"] = type(exc).__name__
    try:
        from ray._private.ray_constants import DEBUG_AUTOSCALING_STATUS
        from ray.experimental.internal_kv import _internal_kv_get
        raw = _internal_kv_get(DEBUG_AUTOSCALING_STATUS)
        if raw:
            data = json.loads(raw)
            load = data.get("load_metrics_report") or {}
            return dict(status="available", source="ray_autoscaler_v1_cached_not_atomic",
                pending_resource_demands=dict(resource_demand=load.get("resource_demand"),
                                              pg_demand=load.get("pg_demand")),
                pending_worker_launches=data.get("pending_nodes"),
                failed_worker_launches=data.get("recent_failures"),
                pending_nodes=data.get("pending_nodes"), failed_nodes=data.get("recent_failures"),
                autoscaler_errors=data.get("errors"),
                observation_errors=errors)
    except Exception as exc:
        errors["v1_cached"] = type(exc).__name__
    return dict(status="unavailable", reason="Ray_autoscaler_status_not_exposed_or_empty",
                observation_errors=errors, pending_resource_demands=None,
                pending_worker_launches=None, failed_worker_launches=None,
                autoscaler_errors=None)


def _k8s_get(host, port, namespace, kind, token, context, *, opener=urlopen):
    url = f"https://{host}:{port}/api/v1/namespaces/{quote(namespace, safe='')}/{kind}"
    request = Request(url, headers={"Authorization": "Bearer " + token,
                                    "Accept": "application/json"}, method="GET")
    with opener(request, context=context, timeout=1.5) as response:
        raw = response.read(MAX_K8S_BYTES + 1)
    if len(raw) > MAX_K8S_BYTES:
        raise ValueError("Kubernetes_list_response_too_large")
    return json.loads(raw)


def read_kubernetes(ray_nodes, *, service_account=SERVICE_ACCOUNT, environ=None,
                    opener=urlopen):
    """Namespaced GETs only; absence of permission is not absence of Pods."""
    env = os.environ if environ is None else environ
    host, port = env.get("KUBERNETES_SERVICE_HOST"), env.get("KUBERNETES_SERVICE_PORT_HTTPS", "443")
    if not host:
        return dict(status="unavailable", reason="Kubernetes_service_not_exposed")
    needed = [service_account / name for name in ("namespace", "token", "ca.crt")]
    if not all(path.is_file() for path in needed):
        return dict(status="unavailable", reason="service_account_not_mounted_or_incomplete")
    try:
        namespace, token = needed[0].read_text().strip(), needed[1].read_text().strip()
        if not namespace or not token:
            return dict(status="unavailable", reason="service_account_empty")
        context = ssl.create_default_context(cafile=str(needed[2]))
        pods = _k8s_get(host, port, namespace, "pods", token, context, opener=opener)
    except Exception as exc:
        return dict(status="unavailable", reason="Kubernetes_namespaced_GET_failed",
                    error_type=type(exc).__name__)
    try:
        events = _k8s_get(host, port, namespace, "events", token, context, opener=opener)
        events_status = "available"
    except Exception as exc:
        events = {"items": []}
        events_status = "unavailable:" + type(exc).__name__
    if pods.get("metadata", {}).get("continue"):
        return dict(status="unavailable", reason="Kubernetes_list_paginated_incomplete_not_absence_evidence")
    if events.get("metadata", {}).get("continue"):
        events, events_status = {"items": []}, "unavailable:paginated_incomplete"
    head_names = {row.get("hostname") for row in (ray_nodes or [])
                  if row.get("alive") and not row.get("GPU_total")}
    heads = [pod for pod in pods.get("items", [])
             if pod.get("metadata", {}).get("name") in head_names]
    if len(heads) != 1:
        return dict(status="unavailable", reason="current_Ray_head_Pod_not_identified",
                    pods_listed=len(pods.get("items", [])))
    head = heads[0]
    labels = head.get("metadata", {}).get("labels", {})
    cluster = labels.get("ray.io/cluster") or labels.get("ray.io/cluster-name")
    owner_uids = {row.get("uid") for row in head.get("metadata", {}).get("ownerReferences", [])}
    matched = []
    for pod in pods.get("items", []):
        meta, spec, status = pod.get("metadata", {}), pod.get("spec", {}), pod.get("status", {})
        if not str(meta.get("name", "")).startswith("ray-session-gpu-workers-worker-"):
            continue
        pod_cluster = meta.get("labels", {}).get("ray.io/cluster") or meta.get("labels", {}).get("ray.io/cluster-name")
        pod_owners = {row.get("uid") for row in meta.get("ownerReferences", [])}
        if not ((cluster and pod_cluster == cluster) or (owner_uids and owner_uids & pod_owners)):
            continue
        matches = [row for row in (ray_nodes or []) if row.get("hostname") == meta.get("name")
                   and row.get("ip") == status.get("podIP")]
        containers = [dict(name=cs.get("name"), ready=cs.get("ready"),
            restart_count=cs.get("restartCount"),
            waiting_reason=(cs.get("state", {}).get("waiting") or {}).get("reason"),
            terminated_reason=(cs.get("state", {}).get("terminated") or {}).get("reason"))
            for cs in status.get("containerStatuses", [])]
        resources = [dict(name=container.get("name"),
            requests=(container.get("resources") or {}).get("requests"),
            limits=(container.get("resources") or {}).get("limits"))
            for container in spec.get("containers", [])]
        matched.append(dict(pod_name=meta.get("name"), pod_uid=meta.get("uid"),
            pod_ip=status.get("podIP"), kubernetes_node=spec.get("nodeName"),
            phase=status.get("phase"), containers=containers, declared_resources=resources,
            ray_node_id=matches[0]["node_id"] if len(matches) == 1 else None,
            ray_node_match_verified=len(matches) == 1,
            conditions=[dict(type=c.get("type"), status=c.get("status"), reason=c.get("reason"))
                        for c in status.get("conditions", [])]))
    names = {pod["pod_name"] for pod in matched}
    uids = {pod["pod_uid"] for pod in matched}
    event_rows = [dict(pod_name=obj.get("name"), reason=event.get("reason"),
        message=str(event.get("message") or "")[:2048], count=event.get("count"),
        first_timestamp=event.get("firstTimestamp") or event.get("eventTime"),
        last_timestamp=event.get("lastTimestamp"))
        for event in events.get("items", [])
        if (obj := event.get("involvedObject", {})).get("uid") in uids
        and obj.get("name") in names]
    return dict(status="available", namespace=namespace, head_pod=head["metadata"]["name"],
                worker_pods=matched, worker_pods_matched=len(matched),
                events=event_rows, events_status=events_status,
                note="unmatched_pods_are_not_interpreted_as_absent")


def storage_evidence(output, *, personal_storage=PERSONAL_STORAGE, mountinfo=None):
    output, root = Path(output).resolve(), Path(personal_storage).resolve()
    documented = output.is_relative_to(root)
    try:
        lines = (Path("/proc/self/mountinfo").read_text() if mountinfo is None else mountinfo).splitlines()
        mounts = []
        for line in lines:
            fields = line.split()
            if "-" not in fields:
                continue
            point = Path(fields[4])
            if output.is_relative_to(point):
                mounts.append((len(point.parts), str(point), fields[fields.index("-") + 1]))
        _, mountpoint, filesystem = max(mounts) if mounts else (0, None, None)
    except Exception:
        mountpoint, filesystem = None, None
    return dict(output_dir=str(output), documented_personal_storage_path=documented,
        driver_mountpoint=mountpoint, driver_mount_filesystem=filesystem,
        dedicated_personal_storage_mount=bool(mountpoint and mountpoint != "/"
            and (root.is_relative_to(Path(mountpoint)) or Path(mountpoint).is_relative_to(root))
            and filesystem != "overlay"),
        workspace_visibility="requires_separate_Workspace_read_after_job",
        driver_write_read_verified=False)


def _json_atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(wire(value), stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _jsonl_append(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(wire(value), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def changes(before, after):
    """Events report observed transitions, never infer a Pod or physical GPU."""
    stamp, elapsed = after["timestamp_utc"], after["elapsed_s"]
    old = {row["node_id"]: row for row in (before or {}).get("nodes") or []}
    new = {row["node_id"]: row for row in after.get("nodes") or []}
    events = []
    def emit(kind, node_id=None, old_value=None, new_value=None):
        events.append(dict(timestamp_utc=stamp, elapsed_s=elapsed,
                           event=kind, node_id=node_id, before=old_value, after=new_value))
    if after.get("nodes") is not None:
        for node_id, row in new.items():
            prior = old.get(node_id)
            if row["alive"] and row["GPU_total"] >= 1 and (prior is None or not prior["alive"] or prior["GPU_total"] < 1):
                emit("GPU_WORKER_REGISTERED", node_id, prior, row)
            if prior is not None and prior["alive"] and not row["alive"]:
                emit("RAY_NODE_BECAME_DEAD", node_id, prior, row)
            if prior is not None and prior["GPU_total"] != row["GPU_total"]:
                emit("GPU_RESOURCE_COUNT_CHANGED", node_id, prior["GPU_total"], row["GPU_total"])
        for node_id, prior in old.items():
            row = new.get(node_id)
            if prior["alive"] and prior["GPU_total"] >= 1 and (row is None or not row["alive"] or row["GPU_total"] < 1):
                emit("GPU_WORKER_DISAPPEARED", node_id, prior, row)
    if (before is not None and before.get("total_GPU_resources") is not None
            and after.get("total_GPU_resources") is not None
            and before["total_GPU_resources"] != after["total_GPU_resources"]):
        emit("GPU_RESOURCE_COUNT_CHANGED", None, before.get("total_GPU_resources"), after.get("total_GPU_resources"))
    if before is not None and before.get("placement_group_state") != after.get("placement_group_state"):
        emit("PLACEMENT_GROUP_STATE_CHANGED", None, before.get("placement_group_state"), after.get("placement_group_state"))
    return events


def failure_summary(sample, *, events=(), kubernetes=None, autoscaler=None, timeout_s=600):
    """Observed blockers and independently proven root cause; no Pod guesswork."""
    categories = []
    def add(code, evidence):
        categories.append(dict(code=code, evidence=evidence))
    registered = sample.get("registered_GPU_nodes")
    eligible = sample.get("eligible_GPU_worker_nodes")
    total = sample.get("total_GPU_resources")
    available = sample.get("available_GPU_resources")
    pg = sample.get("PG") or {}
    bundles = sample.get("bundle_allocations") or []
    expected = len(bundles) or 8
    assigned = sum(bool(row["assigned"]) for row in bundles)
    if registered is not None and registered < expected:
        add("INSUFFICIENT_REGISTERED_GPU_NODES", dict(registered=registered, required=expected))
    if (registered is not None and registered >= expected and eligible is not None
            and eligible < expected):
        add("INSUFFICIENT_ELIGIBLE_GPU_WORKER_NODES",
            dict(registered=registered, eligible=eligible, required=expected,
                 requirement="distinct_alive_Ray_nodes_each_CPU_at_least_1_GPU_exactly_1"))
    if total is not None and total < expected:
        add("INSUFFICIENT_TOTAL_GPU_RESOURCES", dict(Ray_total_GPU=total, required=expected,
                                                      platform_allocated_GPU_not_observed=True))
    if (total is not None and total >= expected and available is not None and available < expected
            and sample.get("placement_group_state") == "PENDING" and assigned == 0):
        add("INSUFFICIENT_AVAILABLE_GPU_RESOURCES", dict(Ray_available_GPU=available,
                                                           PG_assigned_bundles=assigned, required=expected))
    if (pg.get("strategy") == "STRICT_SPREAD" and sample.get("placement_group_state") != "CREATED"
            and assigned < expected):
        add("STRICT_SPREAD_UNSATISFIED", dict(assigned_bundles=assigned, required=expected,
            scheduling_state=sample.get("placement_group_scheduling_state")))
    if any(row.get("event") in ("RAY_NODE_BECAME_DEAD", "GPU_WORKER_DISAPPEARED") for row in events):
        add("RAY_NODE_LOST", dict(events=[row for row in events
            if row.get("event") in ("RAY_NODE_BECAME_DEAD", "GPU_WORKER_DISAPPEARED")]))
    pods = (kubernetes or {}).get("worker_pods") or []
    not_ready = [dict(pod_name=row.get("pod_name"), phase=row.get("phase"),
        waiting_reasons=[c["waiting_reason"] for c in row.get("containers", []) if c.get("waiting_reason")])
        for row in pods if row.get("phase") != "Running" or
            any(c.get("ready") is False or c.get("waiting_reason") for c in row.get("containers", []))]
    if (kubernetes or {}).get("status") == "available" and not_ready:
        add("KUBERNETES_POD_NOT_READY", dict(pods=not_ready))
    failed_launches = (autoscaler or {}).get("failed_worker_launches")
    if (autoscaler or {}).get("status") == "available" and failed_launches:
        add("AUTOSCALER_LAUNCH_FAILURE", dict(failed_launches=failed_launches))
    if not categories:
        add("UNKNOWN", dict(reason="required_evidence_unavailable_or_no_supported_blocker"))
    # A not-ready Pod proves its state, not why the Pod could not become ready.
    stage = ("worker_registration" if registered is not None and registered < expected
             else "placement_group_ready" if registered is not None and sample.get("placement_group_state") != "CREATED"
             else "unknown")
    return dict(status="timeout", timestamp_utc=sample.get("timestamp_utc"),
        elapsed_s=sample.get("elapsed_s"), timeout_budget_s=timeout_s,
        timeout_stage=stage, primary_observed_blocker=categories[0]["code"], categories=categories,
        kubernetes_root_cause="UNKNOWN", kubernetes_evidence_status=(kubernetes or {}).get("status", "unavailable"),
        autoscaler_evidence_status=(autoscaler or {}).get("status", "unavailable"),
        note="Ray_registered_GPU_and_Ray_total_GPU_do_not_measure_CSCC_platform_allocation")


class Recorder:
    """Append durable observations; API or file failures are recorded, not raised."""

    def __init__(self, output, *, autoscaler_reader=read_autoscaler,
                 kubernetes_reader=read_kubernetes):
        self.output = Path(output)
        self.autoscaler_reader = autoscaler_reader
        self.kubernetes_reader = kubernetes_reader
        self.previous = None
        self.events = []
        self.errors = []
        self.autoscaler = dict(status="unavailable", reason="not_queried_yet")
        self.autoscaler_history = []
        self.kubernetes = dict(status="unavailable", reason="not_queried_yet")
        self.last_k8s_elapsed = None
        for name in ("ray-node-timeline.jsonl", "ray-events.jsonl"):
            try:
                (self.output / name).touch(exist_ok=True)
            except Exception as exc:
                self.errors.append(dict(file=name, error_type=type(exc).__name__))
        for name, value in (("autoscaler-diagnostics.json", self.autoscaler),
                            ("kubernetes-diagnostics.json", self.kubernetes),
                            ("failure-summary.json", dict(status="not_applicable_yet"))):
            self._save(name, value)

    def _save(self, name, value):
        try:
            _json_atomic(self.output / name, value)
        except Exception as exc:
            self.errors.append(dict(file=name, error_type=type(exc).__name__))

    def _append(self, name, value):
        try:
            _jsonl_append(self.output / name, value)
        except Exception as exc:
            self.errors.append(dict(file=name, error_type=type(exc).__name__))

    def observe(self, sample, ray, *, force_kubernetes=False):
        try:
            self.autoscaler = self.autoscaler_reader(ray)
        except Exception as exc:
            self.autoscaler = dict(status="unavailable", reason="autoscaler_reader_failed",
                                   error_type=type(exc).__name__)
        self.autoscaler = dict(self.autoscaler, timestamp_utc=sample["timestamp_utc"])
        self.autoscaler_history.append(dict(elapsed_s=sample["elapsed_s"], **self.autoscaler))
        sample["autoscaler_pending_resource_demands"] = self.autoscaler.get("pending_resource_demands")
        sample["autoscaler_pending_worker_launches"] = self.autoscaler.get("pending_worker_launches")
        sample["autoscaler_pending_nodes"] = self.autoscaler.get("pending_nodes")
        sample["autoscaler_failed_worker_launches"] = self.autoscaler.get("failed_worker_launches")
        sample["autoscaler_errors"] = self.autoscaler.get("autoscaler_errors")
        sample["autoscaler_status"] = self.autoscaler.get("status")
        self._save("autoscaler-diagnostics.json", dict(latest=self.autoscaler, history=self.autoscaler_history))
        if (force_kubernetes or self.last_k8s_elapsed is None
                or sample["elapsed_s"] - self.last_k8s_elapsed >= 30):
            try:
                self.kubernetes = self.kubernetes_reader(sample.get("nodes"))
            except Exception as exc:
                self.kubernetes = dict(status="unavailable", reason="Kubernetes_reader_failed",
                                       error_type=type(exc).__name__)
            self.kubernetes = dict(self.kubernetes, timestamp_utc=sample["timestamp_utc"])
            self._save("kubernetes-diagnostics.json", self.kubernetes)
            self.last_k8s_elapsed = sample["elapsed_s"]
        sample["kubernetes_status"] = self.kubernetes.get("status")
        self._append("ray-node-timeline.jsonl", sample)
        new_events = changes(self.previous, sample)
        for event in new_events:
            self._append("ray-events.jsonl", event)
        self.events.extend(new_events)
        self.previous = sample

    def event(self, kind, sample):
        row = dict(timestamp_utc=sample["timestamp_utc"], elapsed_s=sample["elapsed_s"],
                   event=kind, node_id=None, before=None, after=dict(
                       placement_group_state=sample.get("placement_group_state"),
                       registered_GPU_nodes=sample.get("registered_GPU_nodes")))
        self._append("ray-events.jsonl", row)
        self.events.append(row)

    def timeout(self, sample, timeout_s, *, stage="placement_group_ready"):
        self.event("WORKER_REGISTRATION_TIMEOUT" if stage == "worker_registration"
                   else "PLACEMENT_GROUP_TIMEOUT", sample)
        report = failure_summary(sample, events=self.events, kubernetes=self.kubernetes,
                                 autoscaler=self.autoscaler, timeout_s=timeout_s)
        report["timeout_stage"] = stage
        self._save("failure-summary.json", report)
        return report

    def success(self, sample):
        self.event("PLACEMENT_GROUP_BECAME_READY", sample)
        self._save("failure-summary.json", dict(status="not_applicable_PG_ready",
            timestamp_utc=sample["timestamp_utc"], elapsed_s=sample["elapsed_s"]))

    def finish(self, cleanup):
        """Append the existing owned-PG cleanup acknowledgement to the summary."""
        try:
            path = self.output / "failure-summary.json"
            report = json.loads(path.read_text())
            report["owned_resource_cleanup"] = cleanup or dict(status="Ray_not_initialized")
            self._save("failure-summary.json", report)
        except Exception as exc:
            self.errors.append(dict(file="failure-summary.json", error_type=type(exc).__name__))
