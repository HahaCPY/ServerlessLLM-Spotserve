#!/usr/bin/env python3
"""Apply a backed-up diagnostic-only gate patch, test, then run one EP4 smoke."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path("/home/ps2026004/ServerlessLLM-Spotserve")
BUNDLE = Path(__file__).resolve().parents[2]
PATCHED_FILES = (
    "deploy/cscc-ray/run_ep4_startup_probe.py",
    "sllm/backends/startup_probe_trace.py",
    "sllm/backends/vllm_startup_probe.py",
)
NEW_FILES = (
    "sllm/backends/ep4_load_gate.py",
    "deploy/cscc-ray/run_uploaded_ep4_load_gate.py",
    "tests/spotserve_test/test_ep4_load_gate.py",
    "deploy/cscc-ray/EP4_LOAD_GATE.md",
)


def read(path):
    return json.loads(path.read_text())


def validate_control(evidence, original):
    state = read(evidence / "probe-state.json")
    error = state.get("error", "")
    if (state.get("status") != "blocked" or state.get("phase") != "engine_startup"
            or state.get("requests_sent") != 0 or state.get("cleanup_errors") != []
            or not state.get("completed_at") or state.get("gpu_bundles") != 4
            or state.get("diagnostic_intervention")
            or "600000ms" not in error or "ncclUniqueId" not in error
            or state.get("source_backend_config") != original):
        raise ValueError("control is not the completed four-GPU startup synchronization failure")
    return state


def installation_plan(repo, bundle):
    for name in PATCHED_FILES:
        path = repo / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("missing or symlinked diagnostic source: " + name)
    for name in NEW_FILES:
        source, target = bundle / name, repo / name
        if not source.is_file() or target.is_symlink() or (target.exists() and (
            not target.is_file() or target.read_bytes() != source.read_bytes()
        )):
            raise ValueError("missing handoff or conflicting destination: " + name)
    patch = bundle / "deploy/cscc-ray/ep4_load_gate.patch"
    forward = subprocess.run(["git", "apply", "--check", str(patch)],
                             cwd=repo, capture_output=True, text=True)
    if forward.returncode == 0:
        return True
    reverse = subprocess.run(["git", "apply", "--reverse", "--check", str(patch)],
                             cwd=repo, capture_output=True, text=True)
    if reverse.returncode == 0:
        return False
    raise ValueError("diagnostic patch does not match installed sources; stop, do not force")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--startup-evidence-dir", required=True, type=Path)
    parser.add_argument("--control-evidence-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    evidence, control = args.startup_evidence_dir.resolve(), args.control_evidence_dir.resolve()
    if not output.is_relative_to(REPO / "results") or output.exists():
        raise ValueError("output must be new and inside repository results")
    if any(output.is_relative_to(path) for path in (evidence, control)):
        raise ValueError("output must not overwrite previous evidence")
    # Validate the existing r1 evidence before modifying any installed source.
    sys.path.insert(0, str(REPO / "deploy/cscc-ray"))
    import submit_ep4_short_inference as client
    source, original, timeout = client.validate_evidence(evidence)
    if timeout != 1800 or output.is_relative_to(source):
        raise ValueError("original 1800-second startup protocol must remain unchanged")
    validate_control(control, original)
    needs_patch = installation_plan(REPO, BUNDLE)
    backup = Path(tempfile.mkdtemp(prefix="ep4-load-gate-backup-", dir=REPO.parent))
    manifest = {"output_dir": str(output), "startup_evidence": str(evidence),
                "control_evidence": str(control), "source_output": str(source),
                "control_state_sha256": hashlib.sha256((control / "probe-state.json").read_bytes()).hexdigest(),
                "gate_timeout_s": 1500, "startup_timeout_s": timeout,
                "files_before_sha256": {}, "patch_needed": needs_patch}
    for name in PATCHED_FILES:
        target = backup / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / name, target)
        manifest["files_before_sha256"][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    patch_path = BUNDLE / "deploy/cscc-ray/ep4_load_gate.patch"
    shutil.copy2(patch_path, backup / "ep4_load_gate.patch")
    (backup / "installation-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("DIAGNOSTIC_BACKUP:", backup, flush=True)
    for name in NEW_FILES:
        target = REPO / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write((BUNDLE / name).read_bytes())
    if needs_patch:
        subprocess.run(["git", "apply", str(patch_path)], cwd=REPO, check=True)
    for pattern in ("test_ep4_short_inference.py", "test_ep4_load_gate.py"):
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests/spotserve_test",
                        "-p", pattern, "-v"], cwd=REPO, check=True)
    print("LOAD_GATE_PREFLIGHT_PASSED", flush=True)
    print("CONTROL_EVIDENCE:", control, flush=True)
    print("EP4_LOAD_GATE_OUTPUT:", output, flush=True)
    # Fresh interpreter avoids importing the pre-patch runner cached by evidence validation.
    command = [sys.executable, "-u", str(REPO / PATCHED_FILES[0]),
               "--source-output-dir", str(source), "--output-dir", str(output),
               "--gpu-wait-timeout-s", "1200", "--stack-interval-s", "120",
               "--short-inference", "--load-gate-timeout-s", "1500"]
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
