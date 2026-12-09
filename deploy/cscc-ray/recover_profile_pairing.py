#!/usr/bin/env python3
"""Revalidate saved run_name profiles without Ray, GPUs, or new measurements.

Default: read-only. --apply backs up the original failed artifacts before
replacing only failures caused by the confirmed summary-name pairing bug.
It never edits the config, EP4 execution failures, or wrapper/formal state.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile


REPO = Path(__file__).resolve().parents[2]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_driver():
    sys.path.insert(0, str(REPO))
    spec = importlib.util.spec_from_file_location(
        "saved_profile_recovery_driver", REPO / "scripts/run_k8s_moe_f1_f2.py"
    )
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    source = inspect.getsource(driver.ensure_candidate_profiles)
    require(source.count('row.get("run_name", "")') == 2,
            "apply the two-line run_name fix before using recovery")
    return driver


def under(path, parent):
    path = Path(path).resolve()
    require(path.is_relative_to(parent.resolve()), f"unexpected evidence path: {path}")
    return path


def stopped_output(driver, output):
    wrapper = driver.read_json(output / "cscc-wrapper-state.json")
    require(wrapper.get("status") in {"blocked", "failed"},
            "output must belong to a stopped, blocked/failed wrapper")
    return wrapper


def rebuild(driver, output, config, hardware, audit, shape):
    """Build a proposed artifact using existing evidence and original gates."""
    label = driver.shape_label(shape)
    path = output / "profiles" / f"{label}.json"
    original = driver.read_json(path)
    require(original.get("status") == "failed", f"{label}: not a failed artifact")
    require(original.get("error") == f"{label}: profile length pairing is incomplete",
            f"{label}: not the confirmed pairing failure; refusing recovery")
    require(original.get("shape") == shape, f"{label}: shape mismatch")
    require(Path(original["artifact"]).resolve() == path,
            f"{label}: artifact path mismatch")
    require(original.get("artifact_sha256") == driver.digest_value({
        key: value for key, value in original.items() if key != "artifact_sha256"
    }), f"{label}: original artifact digest mismatch")

    expected_hash = driver.digest_value({
        "shape": shape,
        "hardware": hardware["hardware_fingerprint"],
        "worker_placement": hardware.get("nodes", []),
        "network_probe_protocol_bytes": int(config["cluster"].get("network_probe_bytes", 33554432)),
        "model": config["model"],
        "workload": config["workload"],
        "prompt_hashes": audit["prompt_sha256"],
    })
    require(original.get("profile_input_hash") == expected_hash,
            f"{label}: config/hardware/workload hash mismatch")

    matrix_path = output / "generated" / "profiles" / f"{label}-matrix.json"
    require(Path(original["matrix"]).resolve() == matrix_path,
            f"{label}: matrix path mismatch")
    matrix = driver.read_json(matrix_path)
    root = output / "profile-runs" / label
    require(Path(matrix["output_dir"]).resolve() == root,
            f"{label}: matrix output path mismatch")
    summary_path = root / "latest_summary.json"
    summaries = driver.read_json(summary_path)
    repeats = int(config["experiment"]["profile_repeats"])
    count = int(config["workload"]["profile_request_count"])
    warmups = int(config["workload"]["warmup_requests"])
    short_tokens = int(config["workload"]["calibration_output_tokens"])
    full_tokens = int(config["workload"]["output_tokens"])
    expected = {
        f"profile-{label}-{length}-r{repeat}"
        for length in ("short", "full") for repeat in range(1, repeats + 1)
    }
    names = [row.get("run_name") for row in summaries]
    require(len(names) == len(expected) and len(set(names)) == len(names)
            and set(names) == expected, f"{label}: incomplete/duplicate run identities")
    runs = matrix["runs"]
    require(len(runs) == len(expected) and {row["name"] for row in runs} == expected,
            f"{label}: matrix run identities mismatch")
    by_name = {row["name"]: row for row in runs}
    evidence = {path, matrix_path, summary_path}
    expected_ep = int(shape["tensor_parallel_size"]) * int(shape["data_parallel_size"])

    for summary in summaries:
        name = summary["run_name"]
        run = by_name[name]
        run_dir = under(summary["run_dir"], root)
        metadata_path = run_dir / "run_metadata.json"
        metadata = driver.read_json(metadata_path)
        require(metadata.get("name") == name, f"{name}: metadata name mismatch")
        require(metadata.get("model") == run["model"] == f"profile-{label}",
                f"{name}: model mismatch")
        for record in (metadata, summary):
            require(record.get("runtime_ep_audit_verified") is True,
                    f"{name}: runtime EP audit failed")
            require(record.get("runtime_ep_audit_expected_size") == expected_ep,
                    f"{name}: expected EP size mismatch")
        require(float(summary.get("success_rate", 0)) == 1.0
                and summary.get("requests") == count and summary.get("successes") == count,
                f"{name}: success/request count mismatch")
        short = "-short-r" in name
        driver.validate_generated_tokens(
            summary, short_tokens if short else full_tokens,
            phase_name="calibration_short" if short else "measured",
            expected_requests=count,
        )
        workload_path = under(run["workload"], output / "generated" / "profiles")
        workload = driver.read_jsonl(workload_path)
        require(len(workload) == warmups + count, f"{name}: workload size mismatch")
        prompt_hashes = [hashlib.sha256(
            row["messages"][0]["content"].encode("utf-8")
        ).hexdigest() for row in workload]
        require(prompt_hashes == audit["prompt_sha256"][:warmups + count],
                f"{name}: saved workload prompt hashes mismatch")
        evidence.update({metadata_path, run_dir / "raw_requests.jsonl", workload_path})

    short_rows = [row for row in summaries if "-short-r" in row["run_name"]]
    full_rows = [row for row in summaries if "-full-r" in row["run_name"]]
    full_latency = statistics.mean(float(row["latency_avg_ms"]) for row in full_rows)
    short_latency = statistics.mean(float(row["latency_avg_ms"]) for row in short_rows)
    slope = (full_latency - short_latency) / (full_tokens - short_tokens)
    require(math.isfinite(slope) and slope > 0, f"{label}: invalid decode slope")
    artifact = copy.deepcopy(original)
    artifact.pop("error", None)
    artifact.update({
        "status": "passed", "samples": full_rows, "calibration_samples": short_rows,
        "calibration_output_tokens": short_tokens, "decode_ms_per_token": slope,
        "estimated_time_to_preemption_target_ms": short_latency + slope * (
            int(config["workload"]["preempt_after_output_tokens"]) - short_tokens
        ),
        "latency_avg_ms": full_latency,
        "latency_p95_ms": statistics.mean(float(row["latency_p95_ms"]) for row in full_rows),
        "throughput_req_s": statistics.mean(float(row["throughput_req_s"]) for row in full_rows),
        "deployment_ready_latency_ms": statistics.mean(
            float(row["deployment_ready_latency_ms"]) for row in full_rows
        ),
        "runtime_ep_audit_verified": True,
        "revalidation": {
            "reason": "summary_run_name_pairing_fix",
            "scope": "existing_evidence_only_no_gpu_runs",
            "revalidated_at": driver.taipei_now(),
            "original_artifact_file_sha256": driver.sha256_file(path),
            "original_artifact_payload_sha256": original["artifact_sha256"],
            "summary_file_sha256": driver.sha256_file(summary_path),
        },
    })
    artifact["artifact_sha256"] = driver.digest_value({
        key: value for key, value in artifact.items() if key != "artifact_sha256"
    })
    return path, artifact, evidence


def recover(driver, output, apply=False):
    output = output.resolve()
    stopped_output(driver, output)
    config_path = output / "cscc-formal-config.json"
    hardware_path = output / "preflight" / "hardware.json"
    audit_path = output / "preflight" / "workload.json"
    config, hardware, audit = map(driver.read_json, (config_path, hardware_path, audit_path))
    require(len(audit["prompt_sha256"]) == int(audit["prompt_count"]),
            "prompt audit count mismatch")
    proposals, skipped = [], []
    evidence = {
        config_path, hardware_path, audit_path, output / "cscc-wrapper-state.json",
        REPO / "scripts/run_k8s_moe_f1_f2.py", Path(__file__).resolve(),
    }
    for shape in config["candidate_shapes"]:
        label = driver.shape_label(shape)
        path = output / "profiles" / f"{label}.json"
        prior = driver.read_json(path) if path.is_file() else {}
        if prior.get("status") != "failed" or prior.get("error") != (
            f"{label}: profile length pairing is incomplete"
        ):
            skipped.append({"shape": label, "status": prior.get("status", "missing"),
                            "reason": "not_a_pairing_failure_left_unchanged"})
            continue
        path, artifact, files = rebuild(driver, output, config, hardware, audit, shape)
        proposals.append((path, artifact))
        evidence.update(files)
    require(proposals, "no eligible pairing failures; nothing changed")
    report = {
        "status": "validated_not_applied", "gpu_runs": 0,
        "scope": "saved_profile_pairing_recovery_only_not_formal_success",
        "eligible_profiles": [path.stem for path, _ in proposals], "skipped": skipped,
        "input_sha256": {str(path): driver.sha256_file(path) for path in sorted(evidence)},
    }
    if not apply:
        return report

    stopped_output(driver, output)
    require(all(driver.sha256_file(Path(path)) == digest
                for path, digest in report["input_sha256"].items()),
            "evidence changed during validation; refusing writes")
    parent = output / "profile-pairing-recovery"
    parent.mkdir(exist_ok=True)
    backup = Path(tempfile.mkdtemp(prefix="attempt-", dir=parent))
    for path, artifact in proposals:
        shutil.copy2(path, backup / (path.stem + ".original.json"))
        driver.write_json(backup / (path.stem + ".revalidated.json"), artifact)
    report.update(status="prepared", backup_dir=str(backup), applied_profiles=[])
    manifest = backup / "recovery-manifest.json"
    driver.write_json(manifest, report)
    try:
        for path, artifact in proposals:
            require(driver.sha256_file(path) == report["input_sha256"][str(path)],
                    f"artifact changed before replacement: {path}")
            driver.write_json(path, artifact)
            report["applied_profiles"].append(path.stem)
            driver.write_json(manifest, report)
        report["status"] = "applied"
    except BaseException as exc:
        report.update(status="apply_interrupted", error=str(exc))
        raise
    finally:
        driver.write_json(manifest, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--apply", action="store_true",
                        help="back up originals and replace validated pairing failures")
    args = parser.parse_args()
    try:
        report = recover(load_driver(), args.output_dir, args.apply)
    except Exception as exc:
        print(json.dumps({"status": "blocked", "error": str(exc), "gpu_runs": 0}, indent=2))
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
