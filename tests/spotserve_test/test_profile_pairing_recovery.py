"""Synthetic CPU-only tests: no measured results or Ray processes are created."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest


REPO = Path(__file__).resolve().parents[2]


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PairingRecoveryTests(unittest.TestCase):
    def setUp(self):
        fixture = load_file("profile_fixture", Path(__file__).with_name("test_profile_run_name.py"))
        self.case = fixture.ProfileRunNameTests("test_actual_run_name_schema_passes_short_full_pairing")
        self.case.setUp()
        self.addCleanup(self.case.doCleanups)
        self.driver = self.case.driver
        self.output = self.case.output
        self.recovery = load_file("profile_pairing_recovery", REPO / "deploy/cscc-ray/recover_profile_pairing.py")
        original_benchmark = self.case.benchmark

        def benchmark(matrix_path, *args):
            summaries = original_benchmark(matrix_path, *args)
            matrix = self.driver.read_json(matrix_path)
            by_name = {row["name"]: row for row in matrix["runs"]}
            for row in summaries:
                run = by_name[row["run_name"]]
                row.update(requests=8, successes=8,
                           runtime_ep_audit_expected_size=run["runtime_ep_audit_expected_size"])
                self.driver.write_json(Path(row["run_dir"]) / "run_metadata.json", {
                    **run, "runtime_ep_audit_verified": True,
                })
            self.driver.write_json(Path(matrix["output_dir"]) / "latest_summary.json", summaries)
            return summaries

        self.case.benchmark = benchmark
        profiles = self.case.profile()
        self.expected_profiles = copy.deepcopy(profiles)
        for profile in profiles:
            failed = {key: profile[key] for key in (
                "schema_version", "created_at", "profile_input_hash", "shape", "matrix", "artifact"
            )}
            label = self.driver.shape_label(profile["shape"])
            failed.update(status="failed", error=f"{label}: profile length pairing is incomplete")
            failed["artifact_sha256"] = self.driver.digest_value(failed)
            self.driver.write_json(Path(failed["artifact"]), failed)
        self.driver.write_json(self.output / "cscc-formal-config.json", self.case.spec)
        self.driver.write_json(self.output / "preflight/hardware.json", self.case.hardware)
        self.driver.write_json(self.output / "preflight/workload.json", {
            "prompt_count": len(self.case.prompts),
            "prompt_sha256": [hashlib.sha256(value.encode()).hexdigest() for value in self.case.prompts],
        })
        self.driver.write_json(self.output / "cscc-wrapper-state.json", {
            "status": "blocked", "phase": "profile", "driver_exit_code": 2,
        })

    def snapshots(self):
        return {str(path.relative_to(self.output)): path.read_bytes()
                for path in self.output.rglob("*") if path.is_file()}

    def summary_path(self):
        return next((self.output / "profile-runs").glob("*/latest_summary.json"))

    def change_summary(self, mutate):
        path = self.summary_path()
        rows = self.driver.read_json(path)
        mutate(rows)
        self.driver.write_json(path, rows)

    def test_default_is_read_only_and_uses_all_existing_runs(self):
        before = self.snapshots()
        report = self.recovery.recover(self.driver, self.output)
        self.assertEqual(report["status"], "validated_not_applied")
        self.assertEqual(report["gpu_runs"], 0)
        self.assertEqual(len(report["eligible_profiles"]), 2)
        self.assertEqual(before, self.snapshots())

    def test_apply_backs_up_originals_and_rebuilds_original_metrics(self):
        before = self.snapshots()
        report = self.recovery.recover(self.driver, self.output, apply=True)
        self.assertEqual(report["status"], "applied")
        backup = Path(report["backup_dir"])
        for expected in self.expected_profiles:
            path = Path(expected["artifact"])
            original_name = str(path.relative_to(self.output))
            self.assertEqual((backup / (path.stem + ".original.json")).read_bytes(), before[original_name])
            actual = self.driver.read_json(path)
            for key in ("samples", "calibration_samples", "decode_ms_per_token",
                        "estimated_time_to_preemption_target_ms", "latency_avg_ms",
                        "latency_p95_ms", "throughput_req_s", "deployment_ready_latency_ms",
                        "profile_input_hash", "runtime_ep_audit_verified"):
                self.assertEqual(actual[key], expected[key], key)
            self.assertNotIn("error", actual)
            self.assertEqual(actual["artifact_sha256"], self.driver.digest_value({
                key: value for key, value in actual.items() if key != "artifact_sha256"
            }))
        self.assertEqual((self.output / "cscc-wrapper-state.json").read_bytes(), before["cscc-wrapper-state.json"])
        self.assertFalse((self.output / "state.json").exists())

    def test_ep4_execution_failure_is_preserved(self):
        config_path = self.output / "cscc-formal-config.json"
        config = self.driver.read_json(config_path)
        shape = json.loads((REPO / "benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json").read_text())["candidate_shapes"][2]
        config["candidate_shapes"].append(shape)
        self.driver.write_json(config_path, config)
        path = self.output / "profiles" / f"{self.driver.shape_label(shape)}.json"
        self.driver.write_json(path, {"status": "failed", "error": "benchmark failed with exit 2"})
        before = path.read_bytes()
        report = self.recovery.recover(self.driver, self.output, apply=True)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(len(report["skipped"]), 1)

    def test_running_wrapper_is_rejected(self):
        self.driver.write_json(self.output / "cscc-wrapper-state.json", {"status": "running"})
        before = self.snapshots()
        with self.assertRaisesRegex(ValueError, "stopped"):
            self.recovery.recover(self.driver, self.output, apply=True)
        self.assertEqual(before, self.snapshots())

    def test_changed_protocol_hash_is_rejected(self):
        path = self.output / "cscc-formal-config.json"
        config = self.driver.read_json(path)
        config["workload"]["output_tokens"] += 1
        self.driver.write_json(path, config)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.recovery.recover(self.driver, self.output, apply=True)
        self.assertFalse((self.output / "profile-pairing-recovery").exists())

    def test_duplicate_repeat_identity_is_rejected(self):
        self.change_summary(lambda rows: rows[1].update(run_name=rows[0]["run_name"]))
        with self.assertRaisesRegex(ValueError, "run identities"):
            self.recovery.recover(self.driver, self.output, apply=True)
        self.assertFalse((self.output / "profile-pairing-recovery").exists())

    def test_original_digest_mismatch_is_rejected(self):
        path = next((self.output / "profiles").glob("tp*.json"))
        data = self.driver.read_json(path)
        data["created_at"] = "modified"
        self.driver.write_json(path, data)
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
            self.recovery.recover(self.driver, self.output)

    def test_short_output_is_rejected_without_modifying_artifacts(self):
        summary = self.driver.read_json(self.summary_path())[0]
        path = Path(summary["run_dir"]) / "raw_requests.jsonl"
        rows = self.driver.read_jsonl(path)
        rows[-1]["response"]["usage"]["completion_tokens"] -= 1
        self.driver.write_jsonl(path, rows)
        before = self.snapshots()
        with self.assertRaisesRegex(self.driver.ExperimentError, "requests generating"):
            self.recovery.recover(self.driver, self.output, apply=True)
        self.assertEqual(before, self.snapshots())

    def test_missing_metadata_audit_is_rejected(self):
        summary = self.driver.read_json(self.summary_path())[0]
        path = Path(summary["run_dir"]) / "run_metadata.json"
        metadata = self.driver.read_json(path)
        metadata["runtime_ep_audit_verified"] = False
        self.driver.write_json(path, metadata)
        with self.assertRaisesRegex(ValueError, "EP audit failed"):
            self.recovery.recover(self.driver, self.output, apply=True)

    def test_changed_saved_prompts_are_rejected(self):
        matrix_path = next((self.output / "generated/profiles").glob("*-matrix.json"))
        workload_path = Path(self.driver.read_json(matrix_path)["runs"][0]["workload"])
        rows = self.driver.read_jsonl(workload_path)
        rows[0]["messages"][0]["content"] = "changed prompt"
        self.driver.write_jsonl(workload_path, rows)
        with self.assertRaisesRegex(ValueError, "prompt hashes mismatch"):
            self.recovery.recover(self.driver, self.output, apply=True)

    def test_wrong_ep_size_is_rejected(self):
        self.change_summary(lambda rows: rows[0].update(runtime_ep_audit_expected_size=99))
        with self.assertRaisesRegex(ValueError, "EP size mismatch"):
            self.recovery.recover(self.driver, self.output, apply=True)


if __name__ == "__main__":
    unittest.main()
