#!/usr/bin/env python3
"""Install this small uploaded handoff safely, test it, then run one EP4 smoke."""

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

REPO = Path("/home/ps2026004/ServerlessLLM-Spotserve")
BUNDLE = Path(__file__).resolve().parents[2]
FILES = (
    "sllm/backends/ep4_short_inference.py",
    "deploy/cscc-ray/submit_ep4_short_inference.py",
    "deploy/cscc-ray/EP4_SHORT_INFERENCE.md",
    "tests/spotserve_test/test_ep4_short_inference.py",
)


def installation_plan(repo, bundle):
    """Fail on conflicting files before making any changes."""
    runner = repo / "deploy/cscc-ray/run_ep4_startup_probe.py"
    if not runner.is_file() or runner.is_symlink():
        raise ValueError("original startup runner missing or a symlink")
    spec = importlib.util.spec_from_file_location("ep4_installed_preflight", runner)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    needs_patch = not hasattr(module.EngineProbe, "short_inference")
    for name in FILES:
        source, destination = bundle / name, repo / name
        if not source.is_file():
            raise ValueError("handoff file missing: " + name)
        if destination.is_symlink() or (destination.exists() and (
            not destination.is_file() or destination.read_bytes() != source.read_bytes()
        )):
            raise ValueError("existing file differs; refusing overwrite: " + name)
    if needs_patch:
        subprocess.run([
            "git", "apply", "--check", str(bundle / "deploy/cscc-ray/ep4_short_inference.patch"),
        ], cwd=repo, check=True)
    return runner, needs_patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--startup-evidence-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    evidence = args.startup_evidence_dir.resolve()
    if not output.is_relative_to(REPO / "results") or output.exists():
        raise ValueError("output must be a new directory inside repository results")
    if output == evidence or output.is_relative_to(evidence):
        raise ValueError("output must not overwrite startup evidence")
    runner, needs_patch = installation_plan(REPO, BUNDLE)
    if needs_patch:
        backup = Path(tempfile.mkdtemp(prefix="ep4-short-backup-", dir=REPO.parent))
        shutil.copy2(runner, backup / runner.name)
        print("RUNNER_BACKUP:", backup / runner.name, flush=True)
    for name in FILES:
        destination = REPO / name
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as target:
                target.write((BUNDLE / name).read_bytes())
    if needs_patch:
        subprocess.run([
            "git", "apply", str(BUNDLE / "deploy/cscc-ray/ep4_short_inference.patch"),
        ], cwd=REPO, check=True)
    subprocess.run([
        sys.executable, "-m", "unittest", "discover", "-s", "tests/spotserve_test",
        "-p", "test_ep4_short_inference.py", "-v",
    ], cwd=REPO, check=True)
    sys.path.insert(0, str(REPO / "deploy/cscc-ray"))
    import submit_ep4_short_inference as client
    source, _, _ = client.validate_evidence(evidence)
    if output.is_relative_to(source):
        raise ValueError("output must be separate from original experiment")
    print("HANDOFF_TESTS_AND_EVIDENCE_PASSED", flush=True)
    command = [sys.executable, "-u", str(runner),
               "--source-output-dir", str(source), "--output-dir", str(output),
               "--gpu-wait-timeout-s", "1200", "--stack-interval-s", "120",
               "--short-inference"]
    print("EP4_SHORT_OUTPUT:", output, flush=True)
    # This replaces the entrypoint process; no nested Ray job or automatic retry.
    os.execv(sys.executable, command)


if __name__ == "__main__":
    main()
