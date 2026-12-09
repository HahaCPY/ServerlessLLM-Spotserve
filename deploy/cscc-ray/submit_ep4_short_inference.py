#!/usr/bin/env python3
"""Submit one opt-in EP4 functional smoke via CSCC, or read its local report."""

import argparse
from datetime import datetime
import getpass
import hashlib
import http.client
import json
import os
from pathlib import Path
import shlex
import ssl
import uuid
import warnings
from zoneinfo import ZoneInfo

import run_ep4_startup_probe as startup

REPO = Path(__file__).resolve().parents[2]
IMAGE = ("192.168.110.1:30003/p26000110/"
         "spotserve-moe-ray:2.58.0-vllm0.11.2-roce-r8-dp-names")


def validate_evidence(evidence):
    state = startup.read(evidence / "probe-state.json")
    if (state.get("status") != "engine_initialized"
            or not state.get("completed_at") or state.get("cleanup_errors") != []
            or state.get("result", {}).get("engine_initialized") is not True
            or state.get("result", {}).get("requests_sent") != 0):
        raise ValueError("startup evidence is not a completed, clean zero-request success")
    source = Path(state["source_output"]).resolve()
    backend, timeout = startup.source_plan(source)
    if backend != state.get("source_backend_config") or timeout != state.get("startup_timeout_s"):
        raise ValueError("original model configuration changed since successful startup")
    if not hasattr(startup.EngineProbe, "short_inference"):
        raise ValueError("short-inference patch has not been applied")
    if not (REPO / "sllm/backends/ep4_short_inference.py").is_file():
        raise ValueError("short-inference module is missing")
    return source, backend, timeout


def show_report(output):
    receipt = output.with_name(output.name + ".submission.json")
    if receipt.is_file():
        print("SUBMISSION:")
        print(json.dumps(startup.read(receipt), indent=2, ensure_ascii=False))
    state_path = output / "probe-state.json"
    if not state_path.is_file():
        print("STATE_NOT_CREATED_YET: no resubmit; inspect the saved submission ID")
        return
    state = startup.read(state_path)
    fields = ("status", "phase", "scope", "started_at", "completed_at",
              "remaining_startup_s", "requests_sent", "short_inference_status",
              "error", "result", "cleanup_errors", "latest_steps")
    print("PROBE_STATE:")
    print(json.dumps({key: state[key] for key in fields if key in state},
                     indent=2, ensure_ascii=False))
    path = output / "short-inference-results.json"
    if path.is_file():
        report = startup.read(path)
        print("INFERENCE_REPORT:")
        fields = ("status", "protocol", "requests_sent", "warmup_passed",
                  "validation_passed", "repeatability_observation", "error")
        summary = {key: report[key] for key in fields if key in report}
        summary["requests"] = [{key: row[key] for key in (
            "index", "kind", "variant", "status", "elapsed_s", "usage", "text", "error"
        ) if key in row} for row in report.get("requests", [])]
        print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--submit", action="store_true")
    modes.add_argument("--report", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--startup-evidence-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir.expanduser().resolve()
    if args.report:
        show_report(output)
        return 0
    if args.startup_evidence_dir is None:
        parser.error("--submit requires --startup-evidence-dir")
    evidence = args.startup_evidence_dir.expanduser().resolve()
    source, backend, timeout = validate_evidence(evidence)
    if not output.is_relative_to(REPO / "results"):
        raise ValueError("output must be inside this repository's results directory")
    if output.is_relative_to(source) or output.is_relative_to(evidence):
        raise ValueError("output must not overwrite previous experiment evidence")
    receipt_path = output.with_name(output.name + ".submission.json")
    if output.exists() or receipt_path.exists():
        raise SystemExit("OUTPUT_OR_RECEIPT_EXISTS: do not resubmit; use --report")
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if not ca:
        raise SystemExit("CA_NOT_CONFIGURED")
    context = ssl.create_default_context(cafile=str(Path(ca).expanduser()))
    warnings.simplefilter("error", getpass.GetPassWarning)
    try:
        token = getpass.getpass("Same CSCC API Token: ").strip()
    except (getpass.GetPassWarning, EOFError, KeyboardInterrupt):
        raise SystemExit("Cannot safely read token")
    if token.startswith("Bearer "):
        token = token[7:].strip()
    if not token.startswith("cscc_") or any(c.isspace() for c in token):
        raise SystemExit("Invalid token format")
    stamp = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y%m%d-%H%M%S")
    submission_id = "ep4-short-inference-" + stamp + "-" + uuid.uuid4().hex[:6]
    headers = {
        "Authorization": "Bearer " + token, "X-CSCC-GPUs": "4",
        "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Gang": "true",
        "X-CSCC-Image": IMAGE, "Content-Type": "application/json",
    }
    receipt = {
        "submission_id": submission_id, "output_dir": str(output),
        "startup_evidence": str(evidence), "source_output": str(source),
        "requested_gpus": 4, "requested_image": IMAGE,
        "gpu_wait_timeout_s": 1200, "startup_timeout_s": timeout,
        "source_backend_sha256": hashlib.sha256(
            json.dumps(backend, sort_keys=True).encode()
        ).hexdigest(), "submission_state": "not_submitted",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    startup.write(receipt_path, receipt)
    print("SUBMISSION_ID:", submission_id, flush=True)
    print("OUTPUT_DIR:", output, flush=True)
    print("RECEIPT:", receipt_path, flush=True)

    def request(method, path, payload=None, timeout=30):
        connection = http.client.HTTPSConnection(
            "api.cscc.nthu.edu.tw", timeout=timeout, context=context
        )
        try:
            connection.request(
                method, "/api/v1/projects/P26000110/ray" + path,
                body=None if payload is None else json.dumps(payload), headers=headers,
            )
            response = connection.getresponse()
            print("HTTP:", method, path, response.status, flush=True)
            text = response.read(32768).decode("utf-8", errors="replace")
            if response.status != 200:
                print(text.replace(token, "[REDACTED]")[:1000])
                raise RuntimeError("HTTP_NOT_OK")
            return json.loads(text)
        finally:
            connection.close()

    phase = "bootstrap_4gpu_session"
    try:
        version = request("GET", "/api/version", timeout=150)
        if version.get("ray_version") != "2.58.0":
            raise RuntimeError("UNEXPECTED_RAY_VERSION")
        receipt["session_name"] = version.get("session_name")
        phase = "check_existing_jobs"
        jobs = request("GET", "/api/jobs/")
        if any(job.get("status") in ("PENDING", "RUNNING") for job in jobs):
            raise RuntimeError("Other active Ray jobs exist; do not run concurrently")
        command = shlex.join([
            "python3", "-u", str(REPO / "deploy/cscc-ray/run_ep4_startup_probe.py"),
            "--source-output-dir", str(source), "--output-dir", str(output),
            "--gpu-wait-timeout-s", "1200", "--stack-interval-s", "120",
            "--short-inference",
        ])
        phase = "submit_short_inference"
        receipt["submission_state"] = "post_in_progress_or_unknown"
        startup.write(receipt_path, receipt)
        request("POST", "/api/jobs/", {
            "submission_id": submission_id, "entrypoint": command,
            "entrypoint_num_cpus": 0, "entrypoint_num_gpus": 0,
            "runtime_env": {"env_vars": {
                "N_GPUS": "4", "WAIT_SECONDS": "1200",
                "SLLM_ALLOW_RAY_NODE_ID_WORKERS": "1",
                "SLLM_DIRECT_VLLM_NO_STORE": "1", "PYTHONPATH": str(REPO),
            }},
        })
        receipt["submission_state"] = "accepted"
        startup.write(receipt_path, receipt)
        print("SUBMIT_ACCEPTED:", submission_id, flush=True)
        phase = "initial_status"
        info = request("GET", "/api/jobs/" + submission_id)
        print("JOB_STATUS:", info.get("status"))
        receipt["initial_job_status"] = info.get("status")
        return 0
    except Exception as exc:
        receipt.update(client_error=type(exc).__name__, failed_phase=phase)
        print("FAILED_PHASE:", phase)
        print("ERROR_TYPE:", type(exc).__name__)
        print("STOP: keep this receipt and ID; do not resubmit")
        return 2
    finally:
        startup.write(receipt_path, receipt)


if __name__ == "__main__":
    raise SystemExit(main())
