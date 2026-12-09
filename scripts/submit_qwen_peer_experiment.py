#!/usr/bin/env python3
"""WSL local-only by default. Explicit flag prepares/submits ONE six-GPU experiment.

GET /api/version at CSCC can create a Session; it is NOT a read-only probe.
An exclusive durable guard precedes all HTTP and is never removed/retried.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import secrets
import ssl
import subprocess
import tarfile
import tempfile
import urllib.error
import urllib.request

API = "https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
IMAGE = "192.168.110.1:30003/p26000110/spotserve-moe-ray:2.58.0-vllm0.11.2-roce-r12-joint-probe"
REVISION = "qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract"
CONTRACT_SHA = "2ed60aeee9af1b7370b7cbb266fffde9ed0a1d6f5183eefbe6fe16aa35889ba0"
RESULTS = "/home/ps2026004/ServerlessLLM-Spotserve/results"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def validate_local(archive, expected_sha, ray_cli, env, session_gpus):
    require(session_gpus in (6, 8), "explicit_six_or_eight_GPU_Session_required")
    require(env.get("RAY_ADDRESS") == API, "HTTPS_Jobs_API_required_not_GCS")
    headers = json.loads(env.get("RAY_JOB_HEADERS", "{}"))
    require(isinstance(headers, dict), "Headers_JSON_object_required")
    expected = {"X-CSCC-GPUs": str(session_gpus), "X-CSCC-Gang": "true",
                "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": IMAGE}
    require(all(headers.get(k) == v for k, v in expected.items()), "GPU_Gang_Queue_Image_mismatch")
    require(any(k.lower() == "authorization" and isinstance(v, str) and v.strip() for k, v in headers.items()),
            "existing_authorization_missing_do_not_reset_key")
    ca = env.get("REQUESTS_CA_BUNDLE", "")
    require(ca and Path(ca).is_file() and env.get("SSL_CERT_FILE") == ca, "CA_missing_or_inconsistent")
    ssl.create_default_context(cafile=ca)
    result = subprocess.run([str(ray_cli), "--version"], env=env, capture_output=True, text=True, timeout=30)
    require(result.returncode == 0 and result.stdout.strip() == "ray, version 2.58.0", "Ray_2_58_0_required")
    require(len(expected_sha) == 64 and all(c in "0123456789abcdef" for c in expected_sha)
            and hashlib.sha256(Path(archive).read_bytes()).hexdigest() == expected_sha, "archive_SHA256_mismatch")
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        require(1 <= len(members) <= 100 and len({m.name for m in members}) == len(members)
                and all(m.isfile() and not PurePosixPath(m.name).is_absolute()
                        and ".." not in PurePosixPath(m.name).parts and "\\" not in m.name
                        and m.size <= 16 * 1024**2 for m in members)
                and sum(m.size for m in members) <= 32 * 1024**2, "unsafe_or_unbounded_payload")
        files = {m.name: tf.extractfile(m).read() for m in members}
    manifest = json.loads(files["payload-manifest.json"])
    require(manifest.get("package_revision") == REVISION
            and manifest.get("entrypoint") == "run_qwen_ep2_ep4_peer_experiment.py"
            and manifest.get("maximum_GPU_demand") == 6
            and manifest.get("maximum_engine_loads") == 2
            and manifest.get("pg_ready_timeout_s") == 600
            and manifest.get("worker_registration_default_max_wait_s") is None
            and manifest.get("automatic_retry") is False
            and manifest.get("target_checkpoint_fallback_allowed") is False
            and manifest.get("formal_ready") is False
            and manifest.get("startup_dependency_contract_sha256") == CONTRACT_SHA,
            "wrong_full_peer_inference_payload_policy")
    require(set(files) == set(manifest["sha256"]) | {"payload-manifest.json"}, "manifest_member_set_mismatch")
    require(all(hashlib.sha256(files[n]).hexdigest() == h for n, h in manifest["sha256"].items()),
            "payload_member_SHA_mismatch")
    print("LOCAL_FULL_PEER_EXPERIMENT_CHECKS: OK")
    print("Session_GPU_quota:", session_gpus, "Experiment_peak_GPU_demand: 6")
    return files, headers


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def make_get(headers, env):
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ssl.create_default_context(
        cafile=env["REQUESTS_CA_BUNDLE"])), NoRedirect())
    def get(path):
        try:
            with opener.open(urllib.request.Request(API + path, headers=headers), timeout=120) as response:
                print(path, "HTTP", response.status, flush=True)
                require(response.status == 200, "unexpected_HTTP_status")
                return json.load(response)
        except urllib.error.HTTPError as exc:
            body = exc.read(8192).decode("utf-8", errors="replace")
            for k, value in headers.items():
                if k.lower() == "authorization":
                    body = body.replace(value, "[REDACTED]")
                    body = body.replace(value.removeprefix("Bearer "), "[REDACTED]")
            print("HTTP_STATUS:", exc.code, "RESPONSE:", body, flush=True)
            raise
    return get


def state_rows(reply):
    require(reply.get("result") is True, "State_API_failed")
    data = reply["data"]["result"]
    rows = data["result"]
    require(isinstance(rows, list) and not data.get("partial_failure_warning") and not data.get("warnings")
            and data.get("total") == len(rows), "State_API_partial_result")
    return rows


def preflight(get, quota):
    first = get("/api/version")
    session = first.get("session_name")
    require(isinstance(session, str) and session and first.get("ray_version") == "2.58.0", "invalid_Session_or_Ray_version")
    jobs = get("/api/jobs/")
    require(isinstance(jobs, list) and not any(j.get("status") not in ("SUCCEEDED", "FAILED", "STOPPED") for j in jobs),
            "active_or_unknown_Job_do_not_interfere")
    nodes = state_rows(get("/api/v0/nodes?detail=true&limit=100&timeout=10"))
    pgs = state_rows(get("/api/v0/placement_groups?detail=true&limit=100&timeout=10"))
    require(all(p.get("state") == "REMOVED" for p in pgs), "active_or_unknown_PG_do_not_interfere")
    heads = [n for n in nodes if n.get("state") == "ALIVE" and n.get("is_head_node") is True]
    require(len(heads) == 1 and heads[0].get("node_id")
            and heads[0].get("resources_total", {}).get("GPU", 0) == 0, "unique_CPU_Head_required")
    workers = [n for n in nodes if n.get("state") == "ALIVE" and n.get("resources_total", {}).get("GPU", 0) > 0]
    require(len(workers) <= quota and all(n.get("is_head_node") is False and n.get("node_id")
            and n["resources_total"]["GPU"] == 1 and n["resources_total"].get("CPU", 0) >= 1 for n in workers),
            "one_GPU_per_Ray_worker_required")
    last = get("/api/version")
    require(last.get("session_name") == session and last.get("ray_version") == "2.58.0",
            "Session_changed_STOP_without_submission")
    print("SESSION:", session, "\nHEAD_NODE_ID:", heads[0]["node_id"], "\nGPU_WORKERS_NOW:", len(workers), flush=True)
    return dict(session=session, head_node_id=heads[0]["node_id"])


def submit_once(args, env, *, get=None, state_root=None):
    files, headers = validate_local(args.archive, args.archive_sha256, args.ray_cli, env, args.session_gpus)
    root = Path(state_root or Path.home() / ".local/state/cscc-qwen-peer-inference")
    guard = root / args.archive_sha256
    require(not guard.exists(), "submission_guard_exists_DO_NOT_DELETE_OR_RETRY:" + str(guard))
    guard.parent.mkdir(parents=True, exist_ok=True)
    guard.mkdir(mode=0o700)  # Exclusive before ANY potentially Session-creating GET.
    workdir = Path(tempfile.mkdtemp(prefix="qwen-peer-inference-"))
    job = "qwen-peer-EP2-EP4-r2-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + str(secrets.randbelow(32768))
    output = RESULTS + "/" + job
    record = dict(job_id=job, result_dir=output, archive_sha256=args.archive_sha256, package_revision=REVISION,
        workdir=str(workdir), session_GPU_quota=args.session_gpus, experiment_maximum_GPU_demand=6,
        status="preparation_attempt_recorded", CLI_submit_started=False)
    def save():
        path = guard / "submission.json"
        temporary = guard / "submission.json.tmp"
        temporary.write_text(json.dumps(record, indent=2))
        temporary.replace(path)
    save()
    print("RECORD:", guard / "submission.json", "\nRESERVED_ID_NOT_YET_A_JOB:", job, flush=True)
    try:
        for name, data in files.items():
            path = workdir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        identity = preflight(get or make_get(headers, env), args.session_gpus)
        record.update(identity)
        command = [str(args.ray_cli), "job", "submit", "--address", API, "--submission-id", job,
            "--working-dir", str(workdir), "--no-wait", "--", "python", "-u",
            "run_qwen_ep2_ep4_peer_experiment.py", "--model", "/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat",
            "--metadata-report", RESULTS + "/qwen-preflight.CFUsyx/metadata/report.json",
            "--output-dir", output, "--expected-head-node-id", identity["head_node_id"], "--gpu-wait-timeout-s", "600"]
        if args.worker_registration_max_wait_s is not None:
            command += ["--worker-registration-max-wait-s", str(args.worker_registration_max_wait_s)]
        record.update(CLI_submit_started=True, status="submission_outcome_not_yet_known", command=command)
        save()
        print("JOB_ID:", job, "\nRESULT_DIR:", output, flush=True)
        for action in ("status", "logs", "stop"):
            print("ray job", action, "--address", API, job, flush=True)
        result = subprocess.run(command, env=env, check=False)  # Exactly once.
        record.update(submit_command_exit=result.returncode,
            status="CLI_acknowledged_submission" if result.returncode == 0 else "submission_outcome_needs_review")
        save()
        return result.returncode
    except BaseException as exc:
        record.update(status="submission_outcome_unknown" if record["CLI_submit_started"] else "preflight_failed_no_CLI_submit_attempt",
                      failure_type=type(exc).__name__)
        save()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--ray-cli", type=Path, default=Path.home() / ".venvs/cscc-ray-client/bin/ray")
    parser.add_argument("--session-gpus", type=int, choices=(6, 8), default=6)
    parser.add_argument("--worker-registration-max-wait-s", type=float)
    parser.add_argument("--create-or-connect-and-submit", action="store_true",
                        help="Explicit approval for one Session preparation and one six-GPU experiment Job")
    args = parser.parse_args(argv)
    if args.worker_registration_max_wait_s is not None and (
            not math.isfinite(args.worker_registration_max_wait_s) or args.worker_registration_max_wait_s <= 0):
        parser.error("explicit_worker_wait_cap_must_be_positive_finite")
    try:
        if args.create_or_connect_and_submit:
            return submit_once(args, dict(os.environ))
        validate_local(args.archive, args.archive_sha256, args.ray_cli, dict(os.environ), args.session_gpus)
        print("NO_HTTP_REQUEST; NO_SESSION_CREATED; NO_JOB_SUBMITTED")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        print("STOP:", type(exc).__name__, str(exc), flush=True)
        print("NO_AUTOMATIC_RETRY; RETAIN_SUBMISSION_GUARD; WSL_NEED_NOT_EXIT", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
