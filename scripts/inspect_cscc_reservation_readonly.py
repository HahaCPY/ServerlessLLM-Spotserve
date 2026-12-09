#!/usr/bin/env python3
"""Read existing Ray/Kubernetes evidence, never submit a job or request GPUs.

Run Ray queries only after checking the session still exists in the UI: CSCC's
gateway can create a head on access. Stop if the saved session/head mismatches.
No POST, ray.init, actors, placement groups, kubectl writes, retry or TLS bypass.
"""

import argparse
from datetime import datetime, timezone
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
from urllib.parse import quote, urlencode, urlsplit

BASE = "https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
NAMESPACE = "proj-p26000110-ps2026004"
LIMIT = 2 * 1024**2


def state_rows(payload):
    if not isinstance(payload, dict) or payload.get("result") is not True:
        raise ValueError("state_API_failure_or_unknown_envelope")
    result = payload.get("data", {}).get("result", {})
    if not isinstance(result, dict) or not isinstance(result.get("result"), list):
        raise ValueError("state_API_rows_missing")
    return result


def redact(text, secret):
    if secret:
        text = text.replace(secret, "[REDACTED]")
        bare = secret.removeprefix("Bearer ")
        if bare:
            text = text.replace(bare, "[REDACTED]")
    return re.sub(r"cscc_[A-Za-z0-9_-]+", "[REDACTED_CSCC_TOKEN]", text)


class Reader:
    def __init__(self, base, headers, ca):
        if base.rstrip("/") != BASE:
            raise ValueError("unexpected_Ray_endpoint_stop")
        self.base = urlsplit(BASE)
        self.authorization = headers.get("Authorization")
        if not isinstance(self.authorization, str) or not self.authorization:
            raise ValueError("Authorization_missing_stop")
        self.context = ssl.create_default_context(cafile=ca)

    def get(self, path, *, text=False):
        if not path.startswith("/") or path.startswith("//"):
            raise ValueError("relative_API_path_required")
        connection = http.client.HTTPSConnection(self.base.hostname, timeout=20,
                                                 context=self.context)
        try:
            connection.request("GET", self.base.path + path,
                               headers={"Authorization": self.authorization})
            response = connection.getresponse()
            body = response.read(LIMIT + 1)
            if response.status != 200:
                raise RuntimeError(f"HTTP_{response.status}_stop_no_retry:{path}")
            if len(body) > LIMIT:
                raise ValueError("response_size_limit_stop")
            body = redact(body.decode("utf-8", errors="replace"), self.authorization)
            return body if text else json.loads(body)
        finally:
            connection.close()


def collect_ray(get, report, *, job_id, expected_session, pg_name):
    version = get("/api/version")
    report["version"] = version
    if version.get("session_name") != expected_session:
        raise RuntimeError("different_session_stop_no_historical_inference")
    job = get("/api/jobs/" + quote(job_id, safe=""))
    report["job"] = {key: job.get(key) for key in (
        "submission_id", "job_id", "status", "start_time", "end_time",
        "driver_node_id", "driver_exit_code", "error_type")}
    report["job_timeline_UTC"] = {key: datetime.fromtimestamp(job[key] / 1000, timezone.utc).isoformat()
        for key in ("start_time", "end_time") if isinstance(job.get(key), (int, float))}
    report["log_timezone_note"] = "correlate_by_job_epoch_and_node_ID_not_unverified_Ray_log_wall_clock_timezone"
    if job.get("submission_id") != job_id or not job.get("driver_node_id"):
        raise RuntimeError("original_job_or_driver_identity_unavailable_stop")
    nodes = state_rows(get("/api/v0/nodes?detail=true&limit=100&timeout=10"))
    report["nodes"] = nodes
    heads = [row for row in nodes["result"]
             if row.get("is_head_node") and row.get("state") == "ALIVE"]
    if len(heads) != 1 or heads[0].get("node_id") != job["driver_node_id"]:
        raise RuntimeError("original_head_not_current_head_stop")
    end_ms = job.get("end_time")
    report["raylet_timeline_note"] = "raylet_start_before_job_end_does_not_prove_registration_or_schedulability_before_job_end"
    report["raylet_timeline"] = [{
        "node_id": row.get("node_id"), "state": row.get("state"),
        "resources_total": row.get("resources_total"),
        "start_time_ms": row.get("start_time_ms"), "end_time_ms": row.get("end_time_ms"),
        "start_minus_job_end_s": ((row["start_time_ms"] - end_ms) / 1000
            if isinstance(row.get("start_time_ms"), (int, float)) and isinstance(end_ms, (int, float)) else None),
    } for row in nodes["result"] if not row.get("is_head_node")]
    pg_query = urlencode(dict(detail="true", limit=100, timeout=10,
        filter_keys="name", filter_predicates="=", filter_values=pg_name))
    report["placement_groups_after_failure"] = state_rows(get("/api/v0/placement_groups?" + pg_query))
    if job.get("job_id"):
        query = urlencode(dict(detail="true", limit=100, timeout=10,
            filter_keys="job_id", filter_predicates="=", filter_values=job["job_id"]))
        actors = state_rows(get("/api/v0/actors?" + query))
        # Do not expose runtime_env/entrypoint/serialized creation arguments.
        actors["result"] = [{key: row.get(key) for key in (
            "actor_id", "name", "class_name", "state", "node_id", "pid", "required_resources")}
            for row in actors["result"]]
        report["actors_after_failure"] = actors
    report["autoscaler_after_failure"] = get("/api/cluster_status?format=1")
    for filename in ("monitor.log", "gcs_server.out"):
        query = urlencode(dict(node_id=job["driver_node_id"], filename=filename, lines=1500, timeout=10))
        report[filename] = get("/api/v0/logs/file?" + query, text=True)
    report["end_session_name"] = get("/api/version").get("session_name")
    if report["end_session_name"] != expected_session:
        raise RuntimeError("session_changed_during_snapshot_do_not_combine_evidence")


def kubernetes_evidence(run=subprocess.run):
    """Only namespaced GETs with the user's existing kubectl configuration."""
    report = {}
    for resource in ("pods", "events"):
        process = run(["kubectl", "get", resource, "--namespace", NAMESPACE,
                       "--request-timeout=10s", "-o", "json"],
                      capture_output=True, text=True, timeout=15)
        if process.returncode:
            report["status"] = "kubectl_GET_failed_no_permission_or_context_not_proven"
            report["failed_resource"] = resource
            report["exit_code"] = process.returncode
            break
        if len(process.stdout.encode()) > LIMIT:
            raise ValueError("Kubernetes_response_size_limit_stop")
        data = json.loads(process.stdout)
        report[resource + "_continue"] = bool(data.get("metadata", {}).get("continue"))
        items = data.get("items", [])
        if resource == "pods":
            report["pods"] = []
            for pod in items:
                meta, spec, status = pod.get("metadata", {}), pod.get("spec", {}), pod.get("status", {})
                if not meta.get("name", "").startswith("ray-session-"):
                    continue
                report["pods"].append({"name": meta.get("name"), "uid": meta.get("uid"),
                    "created_at": meta.get("creationTimestamp"), "owners": meta.get("ownerReferences"),
                    "node": spec.get("nodeName"), "phase": status.get("phase"),
                    "conditions": status.get("conditions"),
                    "container_statuses": status.get("containerStatuses"),
                    "init_container_statuses": status.get("initContainerStatuses"),
                    "container_resources": [{"name": c.get("name"), "resources": c.get("resources")}
                        for c in spec.get("containers", [])]})
        else:
            report["events"] = [{key: event.get(key) for key in (
                "involvedObject", "reason", "message", "count", "firstTimestamp",
                "lastTimestamp", "eventTime", "series")}
                for event in items if event.get("involvedObject", {}).get("name", "").startswith("ray-session-")]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-id", default="qwen-fixed-logits-4gpu-20261115-153539-16276")
    parser.add_argument("--expected-session", default="session_2026-11-14_23-19-08_964188_1")
    parser.add_argument("--pg-name", default="qwen-logits-34b9bdd1bd434d709811cfa83c53fc4d-reservation")
    parser.add_argument("--existing-session-confirmed", action="store_true")
    parser.add_argument("--skip-ray", action="store_true")
    parser.add_argument("--k8s", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_ray and not args.existing_session_confirmed:
        parser.error("check_existing_session_in_UI_first_or_use_--skip-ray; no_HTTP_sent")
    report = {"scope": "existing_evidence_only_not_a_reproduction_or_root_cause_proof",
        "observed_at_UTC": datetime.now(timezone.utc).isoformat(), "job_id": args.job_id,
        "GPU_requests_added": False, "jobs_submitted": False, "historical_snapshot": False,
        "note": "post_failure_absence_of_workers_actors_or_PG_does_not_prove_original_absence",
        "ray": {}, "status": "read_only_evidence_collected"}
    secret = ""
    try:
        if not args.skip_ray:
            headers = json.loads(os.environ["RAY_JOB_HEADERS"])
            if not isinstance(headers, dict) or not isinstance(headers.get("Authorization"), str):
                raise ValueError("Authorization_missing_stop")
            secret = headers["Authorization"]
            ca = os.environ["REQUESTS_CA_BUNDLE"]
            if not Path(ca).is_file() or os.environ.get("SSL_CERT_FILE") != ca:
                raise ValueError("original_CA_missing_or_inconsistent_stop")
            reader = Reader(os.environ["RAY_ADDRESS"], headers, ca)
            collect_ray(reader.get, report["ray"], job_id=args.job_id,
                        expected_session=args.expected_session, pg_name=args.pg_name)
        if args.k8s:
            report["kubernetes"] = (kubernetes_evidence() if shutil.which("kubectl") else
                {"status": "kubectl_unavailable_no_install_or_ServiceAccount_attempt"})
    except Exception as exc:
        report.update(status="stopped_partial_evidence_no_retry",
                      error_type=type(exc).__name__)
        # Messages from our own guards are safe; never print arbitrary HTTP/TLS
        # exception text, request headers, environment or response error bodies.
        if isinstance(exc, (RuntimeError, ValueError)) and exc.__class__.__module__ == "builtins":
            report["error"] = str(exc)
    print(redact(json.dumps(report, indent=2, ensure_ascii=False), secret))
    return 0 if report["status"] == "read_only_evidence_collected" else 2


if __name__ == "__main__":
    raise SystemExit(main())
