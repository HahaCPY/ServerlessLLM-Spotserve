"""One full-model peer-load/inference experiment; no formal-serving claims."""

import csv
import io
import math
from pathlib import Path
import time

from fixed_history_logits import compare, token_digest
from run_qwen_fixed_history_logits import write_json

REVISION = "qwen_EP2_to_fresh_EP4_peer_inference_r2_inference_parameter_contract"
PASS = "passed_full_peer_EP4_model_and_fixed_prefix_inference_only"
RTOL, ATOL = .02, .002


def protocol():
    return dict(package_revision=REVISION, status="dry_run_not_executed", phase="not_started",
        scope="full_real_Qwen_EP2_to_fresh_EP4_peer_load_and_recomputed_prefix_inference",
        maximum_GPU_demand=6, source_EP=2, target_EP=4, maximum_engine_loads=2,
        source_cold_checkpoint_loads=1, target_checkpoint_fallback_bytes=0,
        worker_registration_max_wait_s=None, pg_ready_timeout_s=600,
        automatic_retry=False, native_model_owned_transfer_verified=False,
        target_native_inference_verified=False, source_preservation_verified=False,
        numeric_policy=dict(rtol=RTOL, atol=ATOL, chosen_tokens_must_match=True,
                            scope="fixed_prefix_regression_not_reference_model_correctness"),
        active_model_rebound=False, gpu_transition_verified=False, KV_handoff_verified=False,
        historical_KV_verified=False, serving_route_committed=False, formal_ready=False,
        cross_host_validation=dict(status="blocked", reason="trusted_physical_host_mapping_not_provided"),
        cleanup_confirmed=False, cleanup_unconfirmed=True, cleanup_errors=[])


class Journal:
    """Atomic compact state/CSV plus separate large raw artifacts, including failures."""

    def __init__(self, output, state, *, clock=time.monotonic):
        self.output, self.state, self.clock = Path(output), state, clock
        self.rows = []

    def save(self):
        write_json(self.output / "qwen-peer-experiment-state.json", self.state)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=("stage", "elapsed_s", "outcome"))
        writer.writeheader()
        writer.writerows(self.rows)
        temporary = self.output / "stages.csv.tmp"
        temporary.write_text(stream.getvalue())
        temporary.replace(self.output / "stages.csv")

    def run(self, stage, action):
        self.state["phase"] = stage
        self.save()
        print("QWEN_PEER_PHASE:", stage, flush=True)
        started, outcome = self.clock(), "failed_or_interrupted"
        try:
            result = action()
            outcome = "returned"
            return result
        finally:
            self.rows.append(dict(stage=stage, elapsed_s=self.clock() - started, outcome=outcome))
            self.state["stage_timings"] = list(self.rows)
            self.save()


def evaluate(source, target, *, signature, vocab):
    """Preregistered regression gate; no retuning/retrying after GPU measurements."""
    cases = source.get("cases")
    if (not isinstance(cases, dict) or set(cases) != {"prompt", "continuation16"}
            or target.get("cases") != cases
            or cases["continuation16"][:len(cases["prompt"])] != cases["prompt"]
            or len(cases["continuation16"]) != len(cases["prompt"]) + 16):
        raise RuntimeError("same_two_explicit_recomputed_prefixes_required")
    measurements = {}
    for size, result in ((2, source), (4, target)):
        rows = result.get("measurements", [])
        if len(rows) != 4:
            raise RuntimeError("four_complete_full_vocab_measurements_per_engine_required")
        for row in rows:
            key = row.get("case_id"), row.get("repeat"), size
            if (key in measurements or key[0] not in cases or type(key[1]) is not int
                    or key[1] not in (0, 1) or row.get("ep_size") != size
                    or row.get("vocab_size") != vocab
                    or row.get("model_metadata_signature") != signature
                    or row.get("prefix_digest") != token_digest(cases[key[0]])
                    or row.get("prefix_tokens") != len(cases[key[0]])
                    or type(row.get("request_elapsed_s")) not in (float, int)
                    or not math.isfinite(row["request_elapsed_s"]) or row["request_elapsed_s"] <= 0):
                raise RuntimeError("inference_identity_or_prefix_changed")
            # compare also checks every finite logit, argmax, length and scope.
            compare(row, row)
            measurements[key] = row
    comparisons, passed = [], True
    for case in cases:
        for left, right, label in (((case, 0, 2), (case, 1, 2), "EP2_repeat"),
                                  ((case, 0, 4), (case, 1, 4), "EP4_repeat"),
                                  ((case, 0, 2), (case, 0, 4), "EP2_vs_peer_EP4")):
            a, b = measurements[left], measurements[right]
            report = dict(compare(a, b), comparison=label, rtol=RTOL, atol=ATOL)
            ok = report["chosen_tokens_equal"] and all(
                abs(x - y) <= ATOL + RTOL * abs(x) for x, y in zip(a["logits"], b["logits"]))
            report.update(status="passed_fixed_prefix_regression" if ok else "failed_fixed_prefix_regression",
                          numeric_gate_passed=ok)
            passed = passed and ok
            comparisons.append(report)
    return dict(passed=passed, comparisons=comparisons, formal_ready=False,
                historical_KV_verified=False, reference_model_correctness_verified=False)


def execute(runtime, journal, *, signature, vocab):
    """Runtime seam makes ordering/failure paths testable without Ray/GPU mocks pretending to run CUDA."""
    s = journal.state
    journal.run("six_worker_registration_and_reservation", runtime.prepare)
    journal.run("source_EP2_native_cold_load", runtime.start_source)
    baseline = journal.run("source_fixed_prefix_inference", runtime.source_measure)
    journal.run("publish_full_model_source_weights", runtime.publish)
    journal.run("target_EP4_native_peer_model_load", runtime.start_target)
    evidence = journal.run("verify_all_four_full_model_peer_receipts", runtime.receipts)
    if evidence.get("weight_coverage_verified") is not True:
        raise RuntimeError("complete_full_model_weight_receipts_required")
    s.update(native_model_owned_transfer_verified=True,
             logical_peer_bytes=evidence["logical_peer_bytes"])
    target = journal.run("peer_loaded_EP4_fixed_prefix_inference",
                         lambda: runtime.target_measure(baseline["cases"]))
    result = evaluate(baseline, target, signature=signature, vocab=vocab)
    write_json(journal.output / "inference-comparisons.json", result)
    stream = io.StringIO()
    fields = ("ep_size", "case_id", "repeat", "prefix_tokens", "chosen_token", "request_elapsed_s")
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in baseline["measurements"] + target["measurements"]:
        writer.writerow({key: row[key] for key in fields})
    temporary = journal.output / "requests.csv.tmp"
    temporary.write_text(stream.getvalue())
    temporary.replace(journal.output / "requests.csv")
    s["numeric_comparisons"] = result
    if not result["passed"]:
        raise RuntimeError("EP2_vs_peer_EP4_fixed_prefix_regression_failed_no_retry")
    s["target_native_inference_verified"] = True
    audit = journal.run("source_weights_and_pins_after_target_inference", runtime.audit)
    if len(audit) != 2 or any(r.get("source_contents_and_allocations_preserved") is not True
                             or r.get("source_pins_held") is not True for r in audit):
        raise RuntimeError("both_source_weights_and_pins_must_be_preserved")
    s.update(source_preservation_verified=True, status=PASS, phase="completed")
    journal.save()


def validate_waits(worker_cap, pg_timeout):
    if pg_timeout != 600 or (worker_cap is not None and
            (type(worker_cap) not in (float, int) or not math.isfinite(worker_cap) or worker_cap <= 0)):
        raise ValueError("independent_optional_worker_wait_and_600s_PG_deadline_required")
