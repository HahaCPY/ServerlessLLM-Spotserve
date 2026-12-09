#!/usr/bin/env python3
"""Add a four-GPU cold control to the immutable r2 payload; no network/runtime."""

import argparse
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
PEER_ARCHIVE_SHA = "31474f2797a656b4b9372aa67ae88c0357aa405833a37db0eb0edf988028d5ff"
PEER_HELPER_SHA = "a1449b45aa2255ce4b906d45eddcc0227270db45d52859e18a233bbc3fb3c1c2"
REVISION = "qwen_EP4_checkpoint_cold_control_r1"
REFERENCE_JOB = "qwen-peer-EP2-EP4-r2-20261203T032705Z-32222"


def helper_bytes(path=None):
    path = Path(path or WORKSPACE / "submit-qwen-full-peer-inference-20261202-r2.py")
    original = path.read_bytes()
    if hashlib.sha256(original).hexdigest() != PEER_HELPER_SHA:
        raise RuntimeError("immutable_r2_submit_helper_changed")
    text = original.decode()
    # Mechanical specialization of the already tested exclusive-before-HTTP
    # guard, preflight and one-shot CLI workflow. No changes to auth or API.
    replacements = [
        ('Explicit flag prepares/submits ONE six-GPU experiment.',
         'Explicit flag prepares/submits ONE four-GPU EP4 cold control.'),
        ('REVISION = "qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract"',
         'REVISION = "' + REVISION + '"'),
        ('session_gpus in (6, 8)', 'session_gpus == 4'),
        ('explicit_six_or_eight_GPU_Session_required', 'explicit_four_GPU_Session_required'),
        ('manifest = json.loads(files["payload-manifest.json"])',
         'manifest = json.loads(files["cold-control-manifest.json"])'),
        ('manifest.get("entrypoint") == "run_qwen_ep2_ep4_peer_experiment.py"',
         'manifest.get("entrypoint") == "run_qwen_ep4_cold_control.py"'),
        ('manifest.get("maximum_GPU_demand") == 6', 'manifest.get("maximum_GPU_demand") == 4'),
        ('manifest.get("maximum_engine_loads") == 2', 'manifest.get("maximum_engine_loads") == 1'),
        ('manifest.get("target_checkpoint_fallback_allowed") is False',
         'manifest.get("checkpoint_cold_loads") == 1\n            and manifest.get("reference_job_id") == "' + REFERENCE_JOB + '"'),
        ('wrong_full_peer_inference_payload_policy', 'wrong_EP4_cold_control_payload_policy'),
        ('set(manifest["sha256"]) | {"payload-manifest.json"}',
         'set(manifest["sha256"]) | {"cold-control-manifest.json"}'),
        ('LOCAL_FULL_PEER_EXPERIMENT_CHECKS: OK', 'LOCAL_EP4_COLD_CONTROL_CHECKS: OK'),
        ('"Experiment_peak_GPU_demand: 6"', '"Experiment_peak_GPU_demand: 4"'),
        ('".local/state/cscc-qwen-peer-inference"', '".local/state/cscc-qwen-ep4-cold-control"'),
        ('"qwen-peer-EP2-EP4-r2-"', '"qwen-EP4-cold-control-r1-"'),
        ('experiment_maximum_GPU_demand=6', 'experiment_maximum_GPU_demand=4'),
        ('"run_qwen_ep2_ep4_peer_experiment.py", "--model"',
         '"run_qwen_ep4_cold_control.py", "--model"'),
        ('choices=(6, 8), default=6', 'choices=(4,), default=4'),
        ('Explicit approval for one Session preparation and one six-GPU experiment Job',
         'Explicit approval for one four-GPU Session preparation and one EP4 cold control Job'),
    ]
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError("r2_submit_specialization_anchor_changed:" + old)
        text = text.replace(old, new)
    ast.parse(text)
    return text.encode()


def package(output, helper_output):
    peer = WORKSPACE / "qwen-full-peer-ep2-ep4-inference-20261202-r2.tar.gz"
    data = peer.read_bytes()
    if hashlib.sha256(data).hexdigest() != PEER_ARCHIVE_SHA:
        raise RuntimeError("immutable_r2_payload_changed")
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        if not all(m.isfile() for m in members):
            raise RuntimeError("immutable_r2_regular_members_required")
        files = {m.name: archive.extractfile(m).read() for m in members}
    for name, source in {
        "qwen_ep4_cold_control.py": "deploy/cscc-ray/qwen_ep4_cold_control.py",
        "run_qwen_ep4_cold_control.py": "deploy/cscc-ray/run_qwen_ep4_cold_control.py",
        "COLD_CONTROL.md": "deploy/cscc-ray/QWEN_EP4_COLD_CONTROL.md",
    }.items():
        if name in files:
            raise RuntimeError("control_must_not_replace_r2_member")
        files[name] = (ROOT / source).read_bytes()
    for name, content in files.items():
        if name.endswith(".py"):
            ast.parse(content, filename=name, feature_version=(3, 11))
    peer_manifest = json.loads(files["payload-manifest.json"])
    manifest = dict(package_revision=REVISION, reference_job_id=REFERENCE_JOB,
        immutable_r2_archive_sha256=PEER_ARCHIVE_SHA,
        entrypoint="run_qwen_ep4_cold_control.py", maximum_GPU_demand=4,
        maximum_engine_loads=1, checkpoint_cold_loads=1,
        worker_registration_default_max_wait_s=None, pg_ready_timeout_s=600,
        automatic_retry=False, formal_ready=False,
        startup_dependency_contract_sha256=peer_manifest["startup_dependency_contract_sha256"],
        sha256={n: hashlib.sha256(b).hexdigest() for n, b in files.items()})
    files["cold-control-manifest.json"] = json.dumps(manifest, indent=2).encode()
    helper = helper_bytes()
    # Validate every input before exclusive artifact creation. Never overwrite
    # r2 or an existing control artifact / submission record.
    with Path(output).open("xb") as stream, gzip.GzipFile(
            fileobj=stream, mode="wb", mtime=0, filename="") as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for name, content in sorted(files.items()):
                item = tarfile.TarInfo(name)
                item.size, item.mode, item.mtime = len(content), 0o644, 0
                archive.addfile(item, io.BytesIO(content))
    with Path(helper_output).open("xb") as stream:
        stream.write(helper)
    return dict(archive=str(Path(output).resolve()), member_count=len(files),
        archive_sha256=hashlib.sha256(Path(output).read_bytes()).hexdigest(),
        submission_helper=str(Path(helper_output).resolve()),
        submission_helper_sha256=hashlib.sha256(helper).hexdigest(),
        maximum_GPU_demand=4, maximum_engine_loads=1, job_submitted=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--submission-helper-output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(package(args.output, args.submission_helper_output), indent=2))
