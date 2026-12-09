"""Read-only historical comparisons for one EP4 checkpoint-load control.

No revised tolerance, no new EP2 engine, no peer transport, no causal claim
from agreement alone. Runtime imports remain lazy.
"""

import hashlib
import json
from pathlib import Path, PurePosixPath

from fixed_history_logits import compare
from qwen_peer_experiment import ATOL, RTOL, REVISION as PEER_REVISION, evaluate

REVISION = "qwen_EP4_checkpoint_cold_control_r1"
REFERENCE_JOB = "qwen-peer-EP2-EP4-r2-20261203T032705Z-32222"
RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")
COMPLETE = "completed_EP4_cold_control_measurements_only"


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def protocol():
    return dict(package_revision=REVISION, reference_job_id=REFERENCE_JOB,
        status="dry_run_not_executed", phase="not_started", maximum_GPU_demand=4,
        maximum_engine_loads=1, checkpoint_cold_loads=1, expert_parallel_size=4,
        source_EP2_loads_added=0, NIXL_transfers_added=0, captures=4,
        worker_registration_max_wait_s=None, pg_ready_timeout_s=600,
        automatic_retry=False, numeric_policy=dict(rtol=RTOL, atol=ATOL,
            chosen_tokens_must_match=True, changed_after_measurements=False),
        hypothesis="same_EP4_checkpoint_load_vs_saved_peer_EP4",
        runtime_configuration_source="unchanged_r2_engine_arguments",
        cross_run_hardware_identity_controlled=False, root_cause_proven=False,
        KV_handoff_verified=False, historical_KV_verified=False, formal_ready=False,
        cleanup_confirmed=False, cleanup_unconfirmed=True, cleanup_errors=[])


def payload(root=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    m = json.loads((root / "cold-control-manifest.json").read_text())
    require(m.get("package_revision") == REVISION
        and m.get("reference_job_id") == REFERENCE_JOB
        and m.get("entrypoint") == "run_qwen_ep4_cold_control.py"
        and m.get("maximum_GPU_demand") == 4 and m.get("maximum_engine_loads") == 1
        and m.get("checkpoint_cold_loads") == 1 and m.get("automatic_retry") is False
        and m.get("formal_ready") is False, "wrong_cold_control_payload")
    for name, sha in m["sha256"].items():
        p = root / name
        require(not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
            and not p.is_symlink() and p.resolve().is_relative_to(root)
            and hashlib.sha256(p.read_bytes()).hexdigest() == sha,
            "cold_control_payload_integrity_failed:" + name)
    from qwen_peer_experiment_gate import payload as peer_payload
    peer_payload(root)  # The r2 files and startup closure are included unchanged.
    return m


def load_reference(directory, *, signature, vocab):
    directory = Path(directory).resolve()
    require(directory.is_relative_to(RESULTS) and directory.name == REFERENCE_JOB,
            "exact_saved_r2_results_required")
    paths = [directory / "qwen-peer-experiment-state.json",
             directory / "source/inference.json", directory / "target/inference.json"]
    raw = [p.read_bytes() for p in paths]
    state, source, peer = [json.loads(data) for data in raw]
    require(state.get("package_revision") == PEER_REVISION
        and state.get("failure_phase") == "peer_loaded_EP4_fixed_prefix_inference"
        and state.get("native_model_owned_transfer_verified") is True
        and state.get("cleanup_confirmed") is True
        and state.get("cleanup_unconfirmed") is False
        and state.get("cleanup_errors") == [], "saved_r2_evidence_or_cleanup_not_confirmed")
    old = evaluate(source, peer, signature=signature, vocab=vocab)
    require(old["passed"] is False
        and all(r["numeric_gate_passed"] for r in old["comparisons"]
                if r["comparison"] in ("EP2_repeat", "EP4_repeat")),
        "control_requires_repeatable_r2_with_cross_EP_failure")
    identity = {str(p.relative_to(directory)): hashlib.sha256(data).hexdigest()
                for p, data in zip(paths, raw)}
    return dict(source=source, peer=peer, artifact_sha256=identity,
                saved_comparisons=old)


def gated_compare(a, b, label):
    r = dict(compare(a, b), comparison=label, rtol=RTOL, atol=ATOL)
    failed = sum(abs(x - y) > ATOL + RTOL * abs(x)
                 for x, y in zip(a["logits"], b["logits"]))
    r.update(failed_logit_count=failed,
             numeric_gate_passed=r["chosen_tokens_equal"] and failed == 0)
    return r


def evaluate_control(reference, cold, *, signature, vocab):
    # This checks all four cold rows, timing/metadata/prefix identity, finite
    # full vocab, argmax, repeats, and unchanged preregistered tolerance.
    source_cold = evaluate(reference["source"], cold, signature=signature, vocab=vocab)
    rows = source_cold["comparisons"]
    for row in rows:
        row["comparison"] = {"EP2_repeat": "saved_EP2_repeat",
            "EP4_repeat": "cold_EP4_repeat",
            "EP2_vs_peer_EP4": "saved_EP2_vs_cold_EP4"}[row["comparison"]]
    peer = {(r["case_id"], r["repeat"]): r for r in reference["peer"]["measurements"]}
    new = {(r["case_id"], r["repeat"]): r for r in cold["measurements"]}
    cross = [gated_compare(peer[(case, repeat)], new[(case, repeat)],
                          "saved_peer_EP4_vs_cold_EP4_r" + str(repeat))
             for case in cold["cases"] for repeat in (0, 1)]
    repeated = all(r["numeric_gate_passed"] for r in rows
                   if r["comparison"] == "cold_EP4_repeat")
    matched = all(r["numeric_gate_passed"] for r in cross)
    ep_matched = all(r["numeric_gate_passed"] for r in rows
                     if r["comparison"] == "saved_EP2_vs_cold_EP4")
    classification = ("cold_EP4_repeat_failed_unresolved" if not repeated else
        "cold_EP4_differs_from_saved_peer_EP4_unresolved" if not matched else
        "peer_matches_cold_EP4_and_EP2_EP4_difference_reproduced" if not ep_matched else
        "cold_EP4_matches_both_under_original_policy")
    return dict(classification=classification, comparisons=rows + cross,
        cold_EP4_repeat_passed=repeated, peer_vs_cold_EP4_passed=matched,
        saved_EP2_vs_cold_EP4_passed=ep_matched,
        numeric_policy=dict(rtol=RTOL, atol=ATOL, changed=False),
        cross_run_hardware_identity_controlled=False, root_cause_proven=False,
        reference_model_correctness_verified=False, formal_ready=False)
