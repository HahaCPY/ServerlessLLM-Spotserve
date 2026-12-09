#!/usr/bin/env python3
"""WSL model-source r3 preparation + guarded submit; default LOCAL only.

--create-or-connect-and-submit explicitly authorizes one two-GPU/Gang Session
preparation attempt and one model-source Candidate r3 submission. All HTTP errors, identity changes,
conflicts and ambiguous CLI results STOP without retry. A durable exclusive
guard is created BEFORE the first HTTP request, never automatically removed.
The CSCC proxy can change/create Sessions on GET; the client cannot eliminate
platform-side races. The driver still checks the freshly observed Head ID.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request

API = "https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
EXPECTED_SHA = "2af354d9a52867bc88b862832f0ff8fb98551cb16258aee94ef4958eb885c1bb"
CONTRACT = "qwen_loaded_startup_contract_r3.json"
CONTRACT_SHA = "2ed60aeee9af1b7370b7cbb266fffde9ed0a1d6f5183eefbe6fe16aa35889ba0"
PACKAGE_REVISION = "qwen_model_source_candidate_r3_reviewed_startup_closure"
DEPENDENCY_SHA = "1d91da53d1df5ccb18169404f4bc14ec8d843b53adae123bbe22483b30e8aaa0"
DEPENDENCY = "sllm/vllm_expert_remap.py"
REQUIRED_APIS = {"record_all_to_all_collective", "get_all_to_all_counters",
                 "aggregate_dp_engine_hook_results", "aggregate_dp_engine_moe_metadata",
                 "prepare_expert_remap", "remap_expert_weights", "last_remap_status"}
REVISION = "qwen_EP2_model_owned_expert_NIXL_candidate_r1"
IMAGE = "192.168.110.1:30003/p26000110/spotserve-moe-ray:2.58.0-vllm0.11.2-roce-r12-joint-probe"
RESULTS = "/home/ps2026004/ServerlessLLM-Spotserve/results"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def validate_local(archive, ray_cli, env):
    require(env.get("RAY_ADDRESS") == API, "Jobs API address mismatch")
    headers = json.loads(env.get("RAY_JOB_HEADERS", "{}"))
    require(isinstance(headers, dict), "Headers must be a JSON object")
    for key, expected in {
        "X-CSCC-GPUs": "2", "X-CSCC-Gang": "true",
        "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": IMAGE,
    }.items():
        require(headers.get(key) == expected, key + " mismatch")
    require(any(k.lower() == "authorization" and v for k, v in headers.items()),
            "Existing authorization missing; do not reset the key")
    ca = env.get("REQUESTS_CA_BUNDLE", "")
    require(ca and Path(ca).is_file() and env.get("SSL_CERT_FILE") == ca,
            "CA paths missing or inconsistent")
    ssl.create_default_context(cafile=ca)
    require(Path(ray_cli).is_file(), "Existing Ray CLI venv missing")
    version = subprocess.run([str(ray_cli), "--version"], env=env,
                             capture_output=True, text=True, timeout=30)
    require(version.returncode == 0 and version.stdout.strip() == "ray, version 2.58.0",
            "Ray CLI must be 2.58.0")
    require(hashlib.sha256(Path(archive).read_bytes()).hexdigest() == EXPECTED_SHA,
            "model-source Candidate r3 archive SHA mismatch")
    with tarfile.open(archive) as tf:
        members = tf.getmembers()
        require(len(members) == 47 and len({m.name for m in members}) == 47
                and all(m.isfile() and not Path(m.name).is_absolute()
                        and bool(m.name) and ".." not in Path(m.name).parts
                        and "\\" not in m.name and Path(m.name).as_posix() == m.name
                        for m in members),
                "Unsafe or unexpected archive members")
        files = {m.name: tf.extractfile(m).read() for m in members}
    manifest = json.loads(files["payload-manifest.json"])
    require(manifest.get("revision") == REVISION
            and manifest.get("package_revision") == PACKAGE_REVISION
            and manifest.get("entrypoint") == "run_qwen_loaded_tensor_candidate.py"
            and manifest.get("maximum_GPU_demand") == 2
            and manifest.get("maximum_engine_loads") == 1
            and manifest.get("pg_ready_timeout_s") == 600
            and manifest.get("worker_registration_default_max_wait_s") is None
            and manifest.get("automatic_retry") is False
            and manifest.get("formal_ready") is False
            and manifest.get("additional_GPU_Actors_for_transfer") == 0
            and manifest.get("source_rank") == 0
            and manifest.get("source_expert") == 0
            and manifest.get("target_candidate_rank") == 1
            and manifest.get("candidate_model_binding") is False
            and manifest.get("source_checkpoint_reconstruction") is False
            and manifest.get("user_inference_requests") == 0,
            "model-source Candidate r3 manifest policy mismatch")
    dependency = manifest.get("runtime_dependency", {})
    require(len(manifest.get("sha256", {})) == 46
            and manifest["sha256"].get(DEPENDENCY) == DEPENDENCY_SHA
            and dependency.get("module") == "sllm.vllm_expert_remap"
            and dependency.get("sha256") == DEPENDENCY_SHA
            and set(dependency.get("required_APIs", ())) == REQUIRED_APIS,
            "r3 runtime dependency identity/API policy mismatch")
    require(set(files) == set(manifest["sha256"]) | {"payload-manifest.json"},
            "Manifest file list mismatch")
    for name, expected in manifest["sha256"].items():
        require(hashlib.sha256(files[name]).hexdigest() == expected, "Payload mismatch: " + name)
    require(manifest.get("startup_dependency_contract_sha256") == CONTRACT_SHA
            and manifest.get("startup_dependency_module_count") == 21
            and manifest.get("engine_startup_timeout_s") == 1800
            and manifest["sha256"].get(CONTRACT) == CONTRACT_SHA,
            "r3 startup closure policy mismatch")
    contract = json.loads(files[CONTRACT])
    require(contract.get("schema") == 1 and len(contract.get("modules", {})) == 21,
            "r3 dependency contract schema mismatch")
    for module, row in contract["modules"].items():
        require(module.startswith("sllm.") and row["path"] == module.replace(".", "/") + ".py"
                and manifest["sha256"].get(row["path"]) == row["sha256"],
                "r3 module pin mismatch")
    print("LOCAL_MODEL_SOURCE_R3_CHECKS: OK", flush=True)
    return files, headers


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def make_get(headers, env):
    opener = urllib.request.build_opener(
        urllib.request.HTTPSHandler(context=ssl.create_default_context(
            cafile=env["REQUESTS_CA_BUNDLE"])), NoRedirect())

    def get(path):
        with opener.open(urllib.request.Request(API + path, headers=headers),
                         timeout=120 if path == "/api/version" else 30) as response:
            print(path, "HTTP", response.status, flush=True)
            require(response.status == 200, "Unexpected HTTP status")
            return json.load(response)
    return get


def state_rows(payload):
    require(payload.get("result") is True, "State API failed")
    data = payload["data"]["result"]
    rows = data["result"]
    require(isinstance(rows, list) and not data.get("partial_failure_warning")
            and not data.get("warnings") and data.get("total") == len(rows),
            "Partial or truncated State API result")
    return rows


def preflight(get):
    first = get("/api/version")
    session = first.get("session_name")
    print("CURRENT_SESSION:", session, flush=True)
    require(isinstance(session, str) and session and first.get("ray_version") == "2.58.0",
            "Missing Session identity or wrong Ray version")
    jobs = get("/api/jobs/")
    require(isinstance(jobs, list), "Invalid Jobs response")
    active_jobs = [dict(submission_id=j.get("submission_id"), status=j.get("status"))
                   for j in jobs if j.get("status") not in ("SUCCEEDED", "FAILED", "STOPPED")]
    print("ACTIVE_JOBS:", active_jobs, flush=True)
    require(not active_jobs, "Active/unknown Job present")
    nodes = state_rows(get("/api/v0/nodes?detail=true&limit=100&timeout=10"))
    pgs = state_rows(get("/api/v0/placement_groups?detail=true&limit=100&timeout=10"))
    active_pgs = [dict(id=p.get("placement_group_id"), state=p.get("state"))
                  for p in pgs if p.get("state") != "REMOVED"]
    print("ACTIVE_PGS:", active_pgs, flush=True)
    require(not active_pgs, "Active/unknown PG present")
    alive = [n for n in nodes if n.get("state") == "ALIVE"]
    heads = [n for n in alive if n.get("is_head_node") is True]
    require(len(heads) == 1 and heads[0].get("node_id"), "Unique ALIVE Head required")
    require(float(heads[0].get("resources_total", {}).get("GPU", 0)) == 0, "Unexpected Head GPU")
    gpu_nodes = [n for n in alive if float(n.get("resources_total", {}).get("GPU", 0)) > 0]
    require(len(gpu_nodes) <= 2 and all(n.get("is_head_node") is False
            and n.get("node_id") and float(n["resources_total"].get("GPU", 0)) == 1
            and float(n["resources_total"].get("CPU", 0)) >= 1 for n in gpu_nodes)
            and len({n["node_id"] for n in gpu_nodes}) == len(gpu_nodes),
            "Worker resources must be distinct CPU1/GPU1 nodes, maximum two")
    print("HEAD_NODE_ID:", heads[0]["node_id"], flush=True)
    print("ELIGIBLE_GPU_WORKERS:", len(gpu_nodes), flush=True)
    print("WORKER_CPU_TOTALS:", [n["resources_total"]["CPU"] for n in gpu_nodes], flush=True)
    last = get("/api/version")
    print("FINAL_SESSION:", last.get("session_name"), flush=True)
    require(last.get("session_name") == session and last.get("ray_version") == "2.58.0",
            "Session changed during preflight; STOP, no submission")
    return dict(session=session, head_node_id=heads[0]["node_id"],
                worker_node_ids=[n["node_id"] for n in gpu_nodes])


def submit_once(archive, ray_cli, env, state_root, *, get=None):
    guard = Path(state_root) / ("model-source-r3-integrated-" + EXPECTED_SHA[:16])
    require(not guard.exists(), "Preparation/submission guard exists; DO NOT retry: " + str(guard))
    files, headers = validate_local(archive, ray_cli, env)
    workdir = Path(tempfile.mkdtemp(prefix="qwen-model-source-r3-"))
    for name, data in files.items():
        (workdir / name).parent.mkdir(parents=True, exist_ok=True)
        (workdir / name).write_bytes(data)
    guard.parent.mkdir(parents=True, exist_ok=True)
    guard.mkdir(mode=0o700)  # Exclusive BEFORE any potentially Session-creating HTTP.
    job = "qwen-model-source-r3-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    job += "-" + str(secrets.randbelow(32768))
    output = RESULTS + "/" + job
    record_path = guard / "submission.json"
    record = dict(job_id=job, result_dir=output, archive_sha256=EXPECTED_SHA,
        package_revision=PACKAGE_REVISION,
        workdir=str(workdir), approved_scope="one_GPU2_Gang_preparation_and_one_model_source_r3_Job",
        status="preparation_attempt_recorded", cli_submit_started=False)
    def save():
        record_path.write_text(json.dumps(record, indent=2) + "\n")
    save()
    print("RESERVED_JOB_ID:", job, "\nRECORD:", record_path, flush=True)
    print("The reserved ID is NOT proof that a Job exists.", flush=True)
    print("CSCC proxy GET may create a Session; this is one approved preparation, no retry.", flush=True)
    print("Worker registration has no default deadline; manual cancellation may be needed.", flush=True)
    try:
        identity = preflight(get if get is not None else make_get(headers, env))
        record.update(identity)
        command = [str(ray_cli), "job", "submit", "--address", API, "--submission-id", job,
            "--working-dir", str(workdir), "--no-wait", "--", "python", "-u",
            "run_qwen_loaded_tensor_candidate.py", "--model", "/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat",
            "--metadata-report", RESULTS + "/qwen-preflight.CFUsyx/metadata/report.json",
            "--output-dir", output, "--expected-head-node-id", identity["head_node_id"],
            "--layer", "0", "--gpu-wait-timeout-s", "600"]
        record.update(command=command, status="submission_attempt_recorded_outcome_not_yet_known",
                      cli_submit_started=True)
        save()
        print("JOB_ID:", job, "\nRESULT_DIR:", output, flush=True)
        for action in ("status", "logs", "stop"):
            print("ray job", action, "--address", API, job, flush=True)
        result = subprocess.run(command, env=env, check=False)  # ONE invocation, no retry.
    except BaseException as exc:
        record.update(status=("submission_outcome_unknown" if record["cli_submit_started"]
                              else "preflight_failed_no_CLI_submit_attempt"),
                      failure_type=type(exc).__name__)
        save()
        print("STOP: retain record; no automatic retry or Session rebuild", flush=True)
        if record["cli_submit_started"]:
            print("Submission may have reached server; inspect this JOB_ID.", flush=True)
        else:
            print("NO_CLI_JOB_SUBMIT_ATTEMPT; Session preparation may already have occurred.", flush=True)
        raise
    record.update(submit_command_exit=result.returncode,
        status="CLI_acknowledged_submission" if result.returncode == 0 else "submission_outcome_needs_review")
    save()
    print("SUBMIT_COMMAND_EXIT:", result.returncode, flush=True)
    if result.returncode:
        print("STOP: retain guard; check this JOB_ID, never automatically resubmit", flush=True)
    return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(
        "/mnt/c/Users/USER/Downloads/qwen-real-model-source-nixl-candidate-startup-closure-20261129-r3.tar.gz"))
    parser.add_argument("--ray-cli", type=Path,
                        default=Path.home() / ".venvs/cscc-ray-client/bin/ray")
    parser.add_argument("--state-root", type=Path,
                        default=Path.home() / ".local/state/cscc-qwen-model-source-candidate")
    parser.add_argument("--create-or-connect-and-submit", action="store_true",
                        help="Explicitly approve one two-GPU/Gang preparation + one model-source Candidate r3 Job")
    args = parser.parse_args(argv)
    os.umask(0o077)
    env = dict(os.environ)
    ray_cli = args.ray_cli.resolve()
    try:
        if not args.create_or_connect_and_submit:
            validate_local(args.archive, ray_cli, env)
            print("NO_HTTP_REQUEST; NO_SESSION_CREATED; NO_JOB_SUBMITTED")
            return 0
        return submit_once(args.archive, ray_cli, env, args.state_root.resolve())
    except urllib.error.HTTPError as exc:
        print("HTTP_ERROR:", exc.code)
        body = exc.read(16000).decode("utf-8", errors="replace")
        try:
            for name, value in json.loads(env.get("RAY_JOB_HEADERS", "{}")).items():
                if name.lower() == "authorization" and isinstance(value, str):
                    body = body.replace(value, "[REDACTED]")
                    if value.lower().startswith("bearer "):
                        body = body.replace(value[7:], "[REDACTED]")
        except Exception:
            body = "[response withheld: malformed auth configuration]"
        print("RESPONSE:", body)
    except Exception as exc:
        print("STOP:", type(exc).__name__, str(exc))
    except KeyboardInterrupt:
        print("STOP: user interrupted; if JOB_ID was printed, inspect it before any further action")
    print("NO_AUTOMATIC_RETRY; DO_NOT_REBUILD_SESSION_OR_DELETE_SUBMISSION_GUARD")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

