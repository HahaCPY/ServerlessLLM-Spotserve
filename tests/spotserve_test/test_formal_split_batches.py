"""CPU-only batch routing tests; no Ray/GPU correctness claims."""

import argparse
from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json"


def load(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SplitBatchTests(unittest.TestCase):
    def setUp(self):
        self.driver = load("scripts/run_k8s_moe_f1_f2.py", "split_driver")
        self.wrapper = load("deploy/cscc-ray/run_formal_f1_f2.py", "split_wrapper")
        self.temp = tempfile.TemporaryDirectory(prefix="formal-split-tests-")
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)

    def argv(self, selection, output=None):
        return ["driver", "--config", str(CONFIG), "--output-dir", str(output or self.output),
                "--experiment", selection, "--repeats", "3", "--single-pass", "--phase", "formal"]

    def wrapper_args(self, selection):
        return argparse.Namespace(config=CONFIG, model="/test/model", port=8343,
                                  repeats=3, experiment_selection=selection)

    def test_each_selected_repeat_has_four_distinct_cells_and_own_controls(self):
        for selection, treatments in (("f1", self.driver.F1_TREATMENTS),
                                      ("f2", self.driver.F2_TREATMENTS)):
            for repeat in (1, 2, 3):
                order = self.driver.formal_run_order(20261002, repeat, True, selection)
                self.assertEqual(set(order), {(selection, t) for t in treatments})
                self.assertEqual(len(order), 4)
                self.assertEqual(order, self.driver.formal_run_order(20261002, repeat, True, selection))

    def test_combined_default_still_has_six_gpu_runs_per_repeat(self):
        order = self.driver.formal_run_order(20261002, 1, True)
        self.assertEqual(len(order), 6)
        self.assertEqual({t for e, t in order if e == "f2"},
                         {"reparallelization_only", "migration_only"})

    def test_unknown_selection_is_rejected(self):
        with self.assertRaises(self.driver.ExperimentError):
            self.driver.formal_run_order(1, 1, True, "invalid")

    def test_wrapper_cli_parses_selection_and_keeps_three_repeat_gate(self):
        for selection in ("f1", "f2"):
            args = ["wrapper", "--model", "/test/model", "--output-dir", str(self.output),
                    "--experiment", selection, "--repeats", "3"]
            with patch.object(sys, "argv", args):
                self.assertEqual(self.wrapper.parse_args().experiment_selection, selection)
            with patch.object(sys, "argv", args[:-1] + ["1"]), patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    self.wrapper.parse_args()

    def test_runtime_config_records_scope_without_mutating_source(self):
        before = CONFIG.read_bytes()
        path = self.wrapper.runtime_config(self.wrapper_args("f2"), self.output)
        config = json.loads(path.read_text())
        self.assertEqual(config["experiment"]["selection"], "f2")
        self.assertEqual(config["experiment"]["formal_repeats"], 3)
        self.assertEqual(config["cluster"]["required_gpus"], 8)
        self.assertEqual(CONFIG.read_bytes(), before)

    def test_wrapper_rejects_mixed_scope_before_overwriting_config(self):
        path = self.wrapper.runtime_config(self.wrapper_args("f1"), self.output)
        before = path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "separate output"):
            self.wrapper.runtime_config(self.wrapper_args("f2"), self.output)
        self.assertEqual(path.read_bytes(), before)

    def test_legacy_combined_output_cannot_be_reinterpreted_as_independent(self):
        self.driver.write_json(self.output / "state.json", {"requested_formal_repeats": 3})
        with self.assertRaisesRegex(self.driver.ExperimentError, "belongs to all"):
            self.driver.validate_batch_scope(self.output, "f1")

    def test_driver_rejects_foreign_or_aliased_rows(self):
        for row in ({"experiment": "f1"},
                    {"experiment": "f2", "reused_without_gpu_rerun": True}):
            self.driver.write_json(self.output / "run-ledger.json", [row])
            with self.assertRaisesRegex(self.driver.ExperimentError, "foreign/reused"):
                self.driver.validate_batch_scope(self.output, "f2")

    def test_driver_scope_rejection_happens_before_gpu_probe(self):
        self.driver.write_json(self.output / "state.json", {"experiment_selection": "f1"})
        before = (self.output / "state.json").read_bytes()
        with patch.object(sys, "argv", self.argv("f2")), patch.object(
            self.driver, "probe_cluster", side_effect=AssertionError("must not use GPU")
        ), patch("sys.stderr"):
            self.assertEqual(self.driver.main(), 2)
        self.assertEqual((self.output / "state.json").read_bytes(), before)

    def pipeline(self, selection, output, fail=False):
        driver = self.driver
        spec = json.loads(CONFIG.read_text())
        profiles = [{"shape": shape} for shape in spec["candidate_shapes"]]
        calls = []

        def run(*args):
            experiment, treatment, repeat = args[-3:]
            if fail and calls:
                raise driver.ExperimentError("synthetic evidence gate failed")
            calls.append((experiment, treatment, repeat))
            return {"status": "valid", "experiment": experiment, "treatment": treatment,
                    "repeat": repeat, "summary": {}}

        mocks = {
            "probe_cluster": {"nodes": []}, "probe_network": {},
            "validate_cluster_profile": None,
            "exact_chat_prompts": [f"test-{i}" for i in range(28)],
            "ensure_candidate_profiles": profiles, "derive_preemption_schedule": {},
            "apply_trace_schedule": None, "build_capability": {}, "render_report": None,
            "contribution_result": {"status": "cpu_test_only"},
            "f2_latency_ablation_result": {"status": "cpu_test_only"},
        }
        with ExitStack() as stack:
            # This test exercises batch bookkeeping with fake benchmark rows,
            # not the separate real-runtime readiness gate.
            stack.enter_context(patch(
                "sllm.spot.model_context.formal_model_context_readiness",
                return_value={"formal_ready": True, "scope": "CPU fixture only"},
            ))
            stack.enter_context(patch.object(sys, "argv", self.argv(selection, output)))
            for name, value in mocks.items():
                stack.enter_context(patch.object(driver, name, return_value=value))
            stack.enter_context(patch.object(driver, "run_one_formal", side_effect=run))
            if selection != "all":
                stack.enter_context(patch.object(driver, "reuse_f1_rows_for_f2",
                                                side_effect=AssertionError("no cross-batch aliases")))
            code = driver.main()
        return code, calls

    def test_each_pipeline_executes_only_its_twelve_runs_and_resumes_completed_rows(self):
        for selection in ("f1", "f2"):
            output = self.output / selection
            code, calls = self.pipeline(selection, output)
            self.assertEqual(code, 0)
            self.assertEqual(len(calls), 12)
            self.assertEqual({e for e, _, _ in calls}, {selection})
            self.assertEqual({r for _, _, r in calls}, {1, 2, 3})
            ledger = self.driver.read_json(output / "run-ledger.json")
            self.assertEqual(len(ledger), 12)
            self.assertTrue(all(row["stage"] == "formal" for row in ledger))
            self.assertTrue(all(not row.get("reused_without_gpu_rerun") for row in ledger))
            state = self.driver.read_json(output / "state.json")
            self.assertEqual(state["status"], "passed")
            self.assertEqual(state["unique_formal_gpu_runs_expected"], 12)
            self.assertFalse(state["cross_experiment_reuse"])
            omitted = "f2_latency_ablation" if selection == "f1" else "contribution"
            self.assertEqual(state[omitted]["status"], "not_requested")
            code, calls = self.pipeline(selection, output)
            self.assertEqual(code, 0)
            self.assertEqual(calls, [])

    def test_combined_pipeline_retains_eighteen_runs_and_six_aliases(self):
        code, calls = self.pipeline("all", self.output)
        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 18)
        ledger = self.driver.read_json(self.output / "run-ledger.json")
        self.assertEqual(len(ledger), 24)
        self.assertEqual(sum(bool(row.get("reused_without_gpu_rerun")) for row in ledger), 6)

    def test_evidence_failure_stops_batch_and_preserves_completed_row(self):
        with patch("sys.stderr"):
            code, calls = self.pipeline("f2", self.output, fail=True)
        self.assertEqual(code, 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(self.driver.read_json(self.output / "state.json")["status"], "blocked")
        self.assertEqual(len(self.driver.read_json(self.output / "run-ledger.json")), 1)

    def test_reports_only_include_selected_aggregate_and_mark_other_analysis_not_requested(self):
        for selection, excluded in (("f1", "F2"), ("f2", "F1")):
            spec = json.loads(CONFIG.read_text())
            spec["experiment"]["selection"] = selection
            output = self.output / selection
            output.mkdir()
            self.driver.render_report(spec, output, None, [], None, [], "dry_run_passed")
            report = (output / "results.md").read_text()
            self.assertIn(f"## {selection.upper()} aggregate", report)
            self.assertNotIn(f"## {excluded} aggregate", report)
            self.assertIn("not_requested", report)

    def test_wrapper_dry_run_forwards_selection_without_importing_ray(self):
        for selection in ("f1", "f2"):
            argv = ["wrapper", "--model", "/test/model", "--output-dir", str(self.output / selection),
                    "--experiment", selection, "--repeats", "3", "--dry-run"]
            with patch.object(sys, "argv", argv), patch.object(self.wrapper, "run_and_tee", return_value=0) as run:
                self.assertEqual(self.wrapper.main(), 0)
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("--experiment") + 1], selection)
            self.assertIn("--dry-run", command)


if __name__ == "__main__":
    unittest.main()
