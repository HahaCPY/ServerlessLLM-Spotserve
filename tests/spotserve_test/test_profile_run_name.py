"""CPU-only regression for the benchmark summary run_name contract."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_driver():
    spec = importlib.util.spec_from_file_location(
        "profile_run_name_driver", REPO_ROOT / "scripts/run_k8s_moe_f1_f2.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ProfileRunNameTests(unittest.TestCase):
    def setUp(self):
        self.driver = load_driver()
        self.temp = tempfile.TemporaryDirectory(prefix="profile-run-name-")
        self.addCleanup(self.temp.cleanup)
        self.output = Path(self.temp.name)
        self.spec = json.loads((
            REPO_ROOT / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json"
        ).read_text())
        self.spec["candidate_shapes"] = self.spec["candidate_shapes"][:2]
        self.hardware = {"hardware_fingerprint": "synthetic-test-hardware"}
        self.prompts = [f"synthetic-prompt-{i}" for i in range(28)]
        self.mutation = None
        self.calls = 0

    def benchmark(self, matrix_path, *args):
        """Generate synthetic evidence files; never start Ray or inference."""
        self.calls += 1
        matrix = self.driver.read_json(matrix_path)
        summaries = []
        for run in matrix["runs"]:
            run_dir = Path(matrix["output_dir"]) / run["name"]
            workload = self.driver.read_jsonl(Path(run["workload"]))
            raw = [
                {
                    "request_id": request["request_id"],
                    "benchmark_phase": request["benchmark_phase"],
                    "success": True,
                    "response": {"usage": {
                        "completion_tokens": request["max_tokens"]
                    }},
                }
                for request in workload
            ]
            summary = {
                # This is the real analyzer contract: no `name` key.
                "run_name": run["name"],
                "run_dir": str(run_dir),
                "success_rate": 1.0,
                "latency_avg_ms": 1000 if "-short-r" in run["name"] else 3000,
                "latency_p95_ms": 4000,
                "throughput_req_s": 1.0,
                "deployment_ready_latency_ms": 500,
                "runtime_ep_audit_verified": True,
            }
            if self.mutation:
                self.mutation(summary, raw)
            self.driver.write_jsonl(run_dir / "raw_requests.jsonl", raw)
            summaries.append(summary)
        return summaries

    def profile(self):
        with patch.object(self.driver, "base_deploy_config", return_value={}), \
                patch.object(self.driver, "execute_benchmark", side_effect=self.benchmark):
            return self.driver.ensure_candidate_profiles(
                self.spec, self.hardware, {}, self.prompts, self.output,
                "unused-endpoint", "unused-ray", "unused-namespace", False,
            )

    def failed_artifacts(self):
        return [self.driver.read_json(path) for path in sorted(
            (self.output / "profiles").glob("tp*.json")
        )]

    def assert_gate_fails(self, error):
        with self.assertRaisesRegex(self.driver.ExperimentError, "fewer than two"):
            self.profile()
        artifacts = self.failed_artifacts()
        self.assertEqual(len(artifacts), 2)
        for artifact in artifacts:
            self.assertEqual(artifact["status"], "failed")
            self.assertIn(error, artifact["error"])

    def test_actual_run_name_schema_passes_short_full_pairing(self):
        profiles = self.profile()
        self.assertEqual(len(profiles), 2)
        for profile in profiles:
            self.assertEqual(profile["status"], "passed")
            self.assertEqual(len(profile["samples"]), 2)
            self.assertEqual(len(profile["calibration_samples"]), 2)
            self.assertGreater(profile["decode_ms_per_token"], 0)
            self.assertTrue(profile["runtime_ep_audit_verified"])
            self.assertTrue(all("name" not in row for row in profile["samples"]))

    def test_new_job_collection_measures_again_but_same_job_later_phases_reuse(self):
        self.spec["experiment"]["profile_collection"] = {
            "policy": "measure_this_job", "collection_id": "profile-job-A"}
        first = self.profile()
        self.assertEqual(self.calls, 2)
        self.assertTrue(all(row["profile_collection_id"] == "profile-job-A" for row in first))
        self.assertEqual(self.profile(), first)
        self.assertEqual(self.calls, 2)
        self.spec["experiment"]["profile_collection"]["collection_id"] = "profile-job-B"
        second = self.profile()
        self.assertEqual(self.calls, 4)
        self.assertTrue(all(row["profile_collection_id"] == "profile-job-B" for row in second))
        self.assertNotEqual(first[0]["profile_input_hash"], second[0]["profile_input_hash"])

    def test_collection_ID_must_match_even_if_old_hash_is_copied(self):
        self.spec["experiment"]["profile_collection"] = {
            "policy": "measure_this_job", "collection_id": "profile-job-A"}
        first = self.profile()
        for row in first:
            row["profile_collection_id"] = "foreign-job"
            self.driver.write_json(Path(row["artifact"]), row)
        self.profile()
        self.assertEqual(self.calls, 4)

    def test_fresh_profile_collection_requires_explicit_identity_before_files_or_benchmarks(self):
        for collection in ({"policy": "measure_this_job"}, {"policy": "invented"}, "invalid"):
            self.spec["experiment"]["profile_collection"] = collection
            with self.assertRaises(self.driver.ExperimentError):
                self.profile()
        self.assertEqual(self.calls, 0)
        self.assertFalse((self.output / "profiles").exists())

    def test_wrong_pair_labels_still_fail(self):
        def mutate(summary, raw):
            summary["run_name"] = summary["run_name"].replace("-full-r", "-short-r")
        self.mutation = mutate
        self.assert_gate_fails("profile length pairing is incomplete")

    def test_wrong_output_tokens_still_fail(self):
        def mutate(summary, raw):
            raw[-1]["response"]["usage"]["completion_tokens"] -= 1
        self.mutation = mutate
        self.assert_gate_fails("requests generating")

    def test_missing_requests_still_fail(self):
        self.mutation = lambda summary, raw: raw.pop()
        self.assert_gate_fails("requests generating")

    def test_failed_requests_still_fail(self):
        def mutate(summary, raw):
            summary["success_rate"] = 0.875
        self.mutation = mutate
        self.assert_gate_fails("profile request failed")

    def test_missing_ep_audit_still_fails(self):
        def mutate(summary, raw):
            summary["runtime_ep_audit_verified"] = False
        self.mutation = mutate
        self.assert_gate_fails("runtime EP readback failed")

    def test_nonpositive_decode_slope_still_fails(self):
        def mutate(summary, raw):
            summary["latency_avg_ms"] = 1000
        self.mutation = mutate
        self.assert_gate_fails("decode slope is not positive")

    def test_failed_cache_does_not_implicitly_rerun(self):
        def mutate(summary, raw):
            summary["run_name"] = "wrong-label"
        self.mutation = mutate
        self.assert_gate_fails("profile length pairing is incomplete")
        self.assertEqual(self.calls, 2)
        self.mutation = None
        with self.assertRaisesRegex(self.driver.ExperimentError, "fewer than two"):
            self.profile()
        self.assertEqual(self.calls, 2)


if __name__ == "__main__":
    unittest.main()
