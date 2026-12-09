"""Opt-in bounded shared-directory rendezvous after EP4 weight loading."""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import socket
import time
from zoneinfo import ZoneInfo

ENV_KEY = "SLLM_EP4_LOAD_GATE_TIMEOUT_S"


def write(path, row):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def ready_ranks(directory, namespace):
    ready = []
    for rank in range(4):
        path = directory / f"rank-{rank}.ready.json"
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if (row.get("namespace") != namespace or row.get("rank") != rank
                or row.get("size") != 4 or row.get("weights_loaded") is not True):
            raise ValueError("load_gate_invalid_or_foreign_ready_marker")
        ready.append(rank)
    return ready


def wait_after_load(output, namespace, rank, size, timeout_s, trace, poll_s=1.0):
    """No GPU collective, model modification, retry, or cross-run marker reuse."""
    if (type(rank) is not int or rank not in range(4) or size != 4
            or not namespace.startswith("ep4-probe-") or not math.isfinite(timeout_s)
            or timeout_s <= 0 or not math.isfinite(poll_s) or poll_s <= 0):
        raise ValueError("invalid_load_gate_protocol")
    directory = Path(output) / "load-gate"
    directory.mkdir(exist_ok=True)
    marker = directory / f"rank-{rank}.ready.json"
    result_path = directory / f"rank-{rank}.result.json"
    if marker.exists() or result_path.exists():
        raise ValueError("load_gate_marker_already_exists_no_retry")
    result = {"namespace": namespace, "rank": rank, "size": 4,
              "weights_loaded": True, "status": "waiting", "timeout_s": timeout_s,
              "hostname": socket.gethostname(), "pid": os.getpid(),
              "ready_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat()}
    write(marker, result)
    started = time.monotonic()
    last_ready, last_log = None, started
    try:
        with trace.step("worker.load_completion_gate", timeout_s=timeout_s):
            while True:
                ready = ready_ranks(directory, namespace)
                elapsed = time.monotonic() - started
                result.update(ready_ranks=ready,
                              missing_ranks=[r for r in range(4) if r not in ready],
                              wait_s=round(elapsed, 6))
                if ready == list(range(4)):
                    result["status"] = "passed"
                    trace.emit("all_loaded", "worker.load_completion_gate", ready_ranks=ready)
                    return result
                if elapsed >= timeout_s:
                    raise TimeoutError("load_gate_missing_ranks=" + str(result["missing_ranks"]))
                if ready != last_ready or time.monotonic() - last_log >= 30:
                    write(result_path, result)
                    trace.emit("waiting", "worker.load_completion_gate",
                               ready_ranks=ready, missing_ranks=result["missing_ranks"],
                               wait_s=result["wait_s"])
                    last_ready, last_log = ready, time.monotonic()
                time.sleep(min(poll_s, timeout_s - elapsed))
    except BaseException as exc:
        result.update(status="blocked", error=repr(exc))
        raise
    finally:
        result["wait_s"] = round(time.monotonic() - started, 6)
        write(result_path, result)


def collect_reports(output, namespace):
    """Small read-only summary, including missing evidence rather than assuming success."""
    directory = Path(output) / "load-gate"
    rows, errors = [], []
    for rank in range(4):
        path = directory / f"rank-{rank}.result.json"
        if path.is_file():
            try:
                row = json.loads(path.read_text())
                if row.get("namespace") != namespace or row.get("rank") != rank:
                    raise ValueError("foreign result")
                rows.append(row)
            except (ValueError, OSError) as exc:
                errors.append({"rank": rank, "error": str(exc)})
    try:
        ready = ready_ranks(directory, namespace)
    except (ValueError, OSError) as exc:
        ready = []
        errors.append({"error": str(exc)})
    return {"ready_ranks": ready, "missing_ranks": [r for r in range(4) if r not in ready],
            "all_released": len(rows) == 4 and all(r.get("status") == "passed" for r in rows),
            "ranks": rows, "evidence_errors": errors}


def require_release(output, namespace):
    report = collect_reports(output, namespace)
    if not report["all_released"] or report["ready_ranks"] != [0, 1, 2, 3] or report["evidence_errors"]:
        raise RuntimeError("load_gate_release_not_verified; do not start short inference")
    return report
