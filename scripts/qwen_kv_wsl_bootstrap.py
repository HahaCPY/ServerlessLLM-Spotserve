#!/usr/bin/env python3
"""Packaged WSL entry: local checks by default, explicit submit/status/logs.

Session preparation can allocate resources. No automatic retry, no guard
deletion, and no recovery after the Ray submission CLI has started.
"""
import argparse
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import runpy
import ssl
import subprocess
import sys
from types import SimpleNamespace

ARCHIVE_SHA = "__QWEN_ARCHIVE_SHA__"
HELPER_SHA = "__QWEN_HELPER_SHA__"
ARCHIVE_NAME = "__QWEN_ARCHIVE_NAME__"
HELPER_NAME = "__QWEN_HELPER_NAME__"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def check_record(guard, module):
    require(guard.is_dir() and not guard.is_symlink(), "unsafe_guard_directory")
    path = guard / "submission.json"
    require(path.is_file() and not path.is_symlink()
            and not (guard / "submission.json.tmp").exists(),
            "incomplete_submission_record_STOP:" + str(guard))
    row = json.loads(path.read_text())
    print("EXISTING_RECORD:", json.dumps({k: row.get(k) for k in (
        "job_id", "status", "CLI_submit_started", "submit_command_exit",
        "session", "failure_type")}), flush=True)
    require(row.get("archive_sha256") == ARCHIVE_SHA
            and row.get("package_revision") == module["REVISION"],
            "record_identity_mismatch_STOP")
    require(row.get("CLI_submit_started") is False
            and row.get("status") == "preflight_failed_no_CLI_submit_attempt"
            and row.get("submit_command_exit") is None,
            "prior_submission_started_or_uncertain_STOP_inspect_existing_Job")
    return row


def select_root(home, module, recover):
    base = home / ".local/state/cscc-qwen-kv-handoff-smoke"
    guard = base / ARCHIVE_SHA
    if not guard.exists():
        return base
    check_record(guard, module)
    require(recover, "explicit_--recover-unsubmitted_required")
    recovery = guard / "manual-recovery"
    if recovery.exists():
        require(recovery.is_dir() and not recovery.is_symlink(), "unsafe_recovery_root")
        attempts = sorted(recovery.iterdir(), key=lambda p: p.name)
        for index, root in enumerate(attempts, 1):
            require(root.name == f"{index:04d}" and root.is_dir()
                    and not root.is_symlink(), "unknown_recovery_entry_STOP")
            check_record(root / ARCHIVE_SHA, module)
    else:
        attempts = []
    require(len(attempts) < 2,
            "three_unsubmitted_preflight_failures_STOP_no_more_API_retries")
    root = recovery / f"{len(attempts) + 1:04d}"
    print("PREVIOUS_RECORDS_RETAINED; RECOVERY_ROOT_FOR_THIS_ATTEMPT:", root, flush=True)
    return root


def prepare_env(module, ca):
    env = dict(os.environ)
    headers = json.loads(env.get("RAY_JOB_HEADERS", "{}"))
    require(isinstance(headers, dict), "Headers_JSON_object_required")
    auth = next((v for k, v in headers.items()
                 if k.lower() == "authorization" and isinstance(v, str) and v.strip()), None)
    if auth is None:
        key = getpass.getpass("請輸入現有 CSCC API Key（不顯示）: ").strip()
        require(bool(key), "empty_API_Key_no_HTTP")
        auth = key if key.startswith("Bearer ") else "Bearer " + key
    require(auth.startswith("Bearer ") and bool(auth[7:].strip()) and auth.isascii()
            and not any(ord(c) < 32 or ord(c) == 127 for c in auth), "invalid_auth_format")
    require(ca.is_file(), "CA_file_missing_no_HTTP:" + str(ca))
    ssl.create_default_context(cafile=str(ca))
    headers = {"Authorization": auth, "X-CSCC-GPUs": "6", "X-CSCC-Gang": "true",
               "X-CSCC-Queue": "rtx-5090-preemptible-queue", "X-CSCC-Image": module["IMAGE"]}
    env.update(RAY_ADDRESS=module["API"], RAY_JOB_HEADERS=json.dumps(headers),
               REQUESTS_CA_BUNDLE=str(ca), SSL_CERT_FILE=str(ca))
    return env


def load_payload(folder):
    helper, archive = folder / HELPER_NAME, folder / ARCHIVE_NAME
    require(hashlib.sha256(helper.read_bytes()).hexdigest() == HELPER_SHA,
            "submission_helper_SHA_mismatch_no_HTTP")
    require(hashlib.sha256(archive.read_bytes()).hexdigest() == ARCHIVE_SHA,
            "archive_SHA_mismatch_no_HTTP")
    return runpy.run_path(str(helper)), archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--status", metavar="JOB_ID")
    action.add_argument("--logs", metavar="JOB_ID")
    parser.add_argument("--recover-unsubmitted", action="store_true")
    parser.add_argument("--ca", type=Path,
                        default=Path.home() / ".config/cscc/cscc-root-ca.pem")
    args = parser.parse_args(argv)
    require(not args.recover_unsubmitted or args.submit,
            "recovery_requires_explicit_--submit")
    module, archive = load_payload(Path(__file__).resolve().parent)
    env = prepare_env(module, args.ca)
    ray_cli = Path(sys.executable).parent / "ray"
    if args.status or args.logs:
        job = args.status or args.logs
        require(job.startswith("qwen-KV-handoff-") and len(job) < 160
                and all(c.isascii() and (c.isalnum() or c in "-_") for c in job),
                "unexpected_KV_Job_ID")
        command = [str(ray_cli), "job", "status" if args.status else "logs",
                   "--address", module["API"], job]
        print("QUERY_ONLY; NO_JOB_SUBMITTED", flush=True)
        return subprocess.run(command, env=env, check=False).returncode
    options = SimpleNamespace(archive=archive, archive_sha256=ARCHIVE_SHA,
                              ray_cli=ray_cli, session_gpus=6,
                              worker_registration_max_wait_s=None)
    if not args.submit:
        module["validate_local"](archive, ARCHIVE_SHA, ray_cli, env, 6)
        print("NO_HTTP_REQUEST; NO_SESSION_CREATED; NO_JOB_SUBMITTED")
        return 0
    base = Path.home() / ".local/state/cscc-qwen-kv-handoff-smoke"
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (base / ("." + ARCHIVE_SHA + ".recovery.lock")).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another_submission_process_is_running_STOP") from None
        root = select_root(Path.home(), module, args.recover_unsubmitted)
        return module["submit_once"](options, env, state_root=root)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as exc:
        print("STOP:", type(exc).__name__)
        if isinstance(exc, (RuntimeError, FileNotFoundError)):
            print("REASON:", str(exc))
        print("NO_AUTOMATIC_RETRY; RETAIN_ALL_RECORDS")
        print("API 斷線或逾時時 Session 仍可能已建立；請先查看網頁排隊狀態。")
        raise SystemExit(2)
