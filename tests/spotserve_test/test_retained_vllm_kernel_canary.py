"""Canary admission/report/oracle checks; no CPU result is a CUDA kernel pass."""

import ast
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import tarfile
import unittest
from unittest.mock import patch
from pathlib import Path

from sllm.spot import retained_vllm_kernel_canary as canary
from sllm.spot.retained_vllm_kernel_canary import (
    EXPERTS, HIDDEN, comparison_summary, inputs, reference, reference_bf16_intermediates,
)

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_retained_vllm_kernel_canary.py"
spec = importlib.util.spec_from_file_location("vllm_kernel_canary_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class KernelCanaryTests(unittest.TestCase):
    def rows(self):
        sources = driver.digest_sources()
        identities = [{"node_id": str(rank), "gpu_uuid": str(rank), "vllm": "0.11.2",
                       "source_sha256": sources, "installed_vllm_sha256": {"source": "same"}}
                      for rank in range(4)]
        rows = [{"rank": rank, "status": driver.PASS, "worker_identity": identities[rank],
                 "oracle_id": driver.ORACLE_ID,
                 "vllm": "0.11.2", "dtype": "torch.bfloat16", "vllm_kernels_tested": True,
                 "engine_core_tested": False, "kv_recovery_verified": False, "formal_ready": False,
                 "native_ep4_reference_matches": True, "target_member": rank < 3,
                 "native_ep3_reference_matches": True if rank < 3 else None,
                 "old_storage_and_output_restored": True, "injected_failure_reverted": True,
                 "peer_sent_bytes": 589824 if rank == 3 else 0,
                 "peer_received_bytes": 589824 if rank == 0 else 0}
                for rank in range(4)]
        return rows, identities, sources

    def test_mock_reports_cannot_upgrade_to_engine_kv_or_formal_validation(self):
        for key in ("engine_core_tested", "kv_recovery_verified", "formal_ready"):
            rows, identities, _ = self.rows()
            driver.validate_rows(rows, identities)
            rows[0][key] = True
            with self.assertRaises(RuntimeError):
                driver.validate_rows(rows, identities)

    def test_departing_rank_does_not_claim_three_rank_execution(self):
        rows, identities, _ = self.rows()
        rows[3]["native_ep3_reference_matches"] = True
        with self.assertRaises(RuntimeError):
            driver.validate_rows(rows, identities)

    def test_all_target_members_must_match_oracle_and_original_storage(self):
        for key in ("native_ep4_reference_matches", "native_ep3_reference_matches",
                    "old_storage_and_output_restored", "injected_failure_reverted"):
            rows, identities, _ = self.rows()
            rows[1][key] = False
            with self.assertRaises(RuntimeError):
                driver.validate_rows(rows, identities)

    def test_transfer_totals_cannot_be_zero_or_only_balanced(self):
        rows, identities, _ = self.rows()
        for row in rows:
            row["peer_sent_bytes"] = row["peer_received_bytes"] = 0
        with self.assertRaisesRegex(RuntimeError, "accounting_mismatch"):
            driver.validate_rows(rows, identities)

    def test_rank_coverage_and_worker_source_identity_are_mandatory(self):
        rows, identities, sources = self.rows()
        driver.validate_identities(identities, sources)
        with self.assertRaises(RuntimeError):
            driver.validate_rows(rows[:3], identities)
        identities[1]["installed_vllm_sha256"] = {"source": "different"}
        with self.assertRaises(RuntimeError):
            driver.validate_identities(identities, sources)

    def test_dry_run_does_not_import_ray_vllm_or_create_output(self):
        with tempfile.TemporaryDirectory(prefix="vllm-kernel-dry-") as tmp:
            output = Path(tmp) / "not-created"
            result = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output), "--dry-run"],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = json.loads(result.stdout)
            self.assertEqual(state["status"], "dry_run_not_executed")
            self.assertIsNone(state["checkpoint_model"])
            self.assertFalse(state["formal_ready"])
            self.assertFalse(output.exists())

    def test_numerics_dry_run_cannot_claim_resize_or_canary_pass(self):
        with tempfile.TemporaryDirectory(prefix="vllm-numerics-dry-") as tmp:
            output = Path(tmp) / "not-created"
            result = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output),
                                     "--numerics-only", "--dry-run"],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = json.loads(result.stdout)
            self.assertEqual(state["mode"], "ep4_numerics_only")
            self.assertIsNone(state["new_ep_size"])
            self.assertIsNone(state["rollback_ep_size"])
            self.assertEqual((state["atol"], state["rtol"]), (.002, .02))
            self.assertFalse(state["resize_tested"])
            self.assertFalse(state["formal_ready"])
            self.assertFalse(output.exists())

    def test_original_full_canary_protocol_is_not_replaced_by_measurement_mode(self):
        self.assertEqual(driver.protocol()["new_ep_size"], 3)
        self.assertNotIn("mode", driver.protocol())
        self.assertNotEqual(driver.NUMERICS, driver.PASS)

    def test_existing_output_is_never_replaced(self):
        with tempfile.TemporaryDirectory(prefix="vllm-kernel-existing-") as tmp:
            with self.assertRaises(FileExistsError):
                driver.main(["--output-dir", tmp])
            self.assertFalse((Path(tmp) / "kernel-canary-state.json").exists())

    def test_invalid_timeouts_stop_before_output_or_ray(self):
        with tempfile.TemporaryDirectory(prefix="vllm-kernel-timeout-") as tmp:
            output = Path(tmp) / "not-created"
            with self.assertRaises(SystemExit):
                driver.main(["--output-dir", str(output), "--collective-timeout-s", "nan"])
            self.assertFalse(output.exists())

    def test_syntax_and_scope_do_not_select_checkpoint_loader_or_formal_entrypoint(self):
        source = ROOT / "sllm/spot/retained_vllm_kernel_canary.py"
        ast.parse(source.read_text())
        self.assertNotIn("from_pretrained(", source.read_text())
        self.assertNotIn("AsyncLLMEngine", source.read_text())
        self.assertNotIn("run_formal_f1_f2", SCRIPT.read_text())

    @unittest.skipIf(torch is None, "requires optional CPU PyTorch")
    def test_cpu_reference_is_nontrivial_rank_specific_and_sensitive_to_bad_routing(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            outputs = []
            for rank in range(4):
                x, logits = inputs(rank, "cpu", torch.bfloat16)
                self.assertEqual(x.shape[-1], HIDDEN)
                top2 = logits.topk(2).indices
                self.assertEqual(set(top2.flatten().tolist()), set(range(EXPERTS)))
                expected = reference(x, logits)
                self.assertTrue(torch.isfinite(expected).all())
                self.assertGreater(expected.abs().max().item(), .02)
                wrong = reference(x, logits.roll(1, dims=-1))
                self.assertGreater((wrong - expected).abs().max().item(), .01)
                outputs.append(expected)
            self.assertFalse(torch.equal(outputs[0], outputs[1]))
        finally:
            torch.set_num_threads(old_threads)

    @unittest.skipIf(torch is None, "requires optional CPU PyTorch")
    def test_bf16_rounding_alone_can_fail_the_old_fp32_oracle_without_any_resize(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for rank in range(4):
                x, logits = inputs(rank, "cpu", torch.bfloat16)
                fp32 = reference(x, logits)
                rounded = reference_bf16_intermediates(x, logits)
                report = comparison_summary(rounded, fp32)
                self.assertFalse(report["matches"])
                self.assertGreater(report["mismatched_elements"], 0)
                self.assertGreater(report["max_threshold_ratio"], 1)
                self.assertEqual((report["atol"], report["rtol"]), (.002, .02))
                wrong = reference_bf16_intermediates(x, logits.roll(1, dims=-1))
                self.assertFalse(comparison_summary(wrong, rounded)["matches"])
            # The new oracle corrects the CUDA activation return-dtype contract,
            # without widening thresholds or accepting arbitrary differences.
            with patch.object(canary, "_native_forward", return_value=(rounded, x, logits)):
                self.assertTrue(torch.equal(canary._forward(None, None, 3), rounded))
            corrupt = rounded.clone()
            corrupt[0, 0] += 1
            with patch.object(canary, "_native_forward", return_value=(corrupt, x, logits)):
                with self.assertRaises(AssertionError):
                    canary._forward(None, None, 3)
        finally:
            torch.set_num_threads(old_threads)

    def test_full_canary_identifies_the_corrected_oracle_and_preserves_thresholds(self):
        self.assertEqual(driver.protocol()["oracle_id"], canary.ORACLE_ID)
        self.assertEqual((driver.protocol()["rtol"], driver.protocol()["atol"]), (.02, .002))
        self.assertTrue(driver.protocol()["thresholds_unchanged"])
        rows, identities, _ = self.rows()
        rows[0]["oracle_id"] = "old_fp32_oracle"
        with self.assertRaisesRegex(RuntimeError, "invalid_worker_result"):
            driver.validate_rows(rows, identities)

    @unittest.skipIf(torch is None or not os.getenv("SPOTSERVE_EP4_NUMERICS_ARCHIVE"),
                     "requires explicitly supplied immutable user-returned CUDA tensors")
    def test_user_returned_cuda_outputs_match_corrected_oracle_without_gpu_or_tolerance_change(self):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            path = Path(os.environ["SPOTSERVE_EP4_NUMERICS_ARCHIVE"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             "f8f5e545ec9d01fc8da615ad9efeb01ee572ba066782b1676d64c2b8d60c134f")
            with tarfile.open(path) as archive:
                members = archive.getmembers()
                self.assertEqual(len(members), 5)
                self.assertEqual({m.name for m in members}, {"kernel-canary-state.json"} |
                                 {f"rank-{rank}-numerics.pt" for rank in range(4)})
                self.assertTrue(all(m.isfile() and m.size < 1024**2 for m in members))
                state = json.load(archive.extractfile("kernel-canary-state.json"))
                self.assertFalse(state["resize_tested"])
                exact = []
                for row in state["results"]:
                    payload = archive.extractfile(f"rank-{row['rank']}-numerics.pt").read()
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), row["artifact_sha256"])
                    tensors = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                    # These old measured failures are retained, not relabeled.
                    self.assertFalse(comparison_summary(tensors["actual"], tensors["original_fp32"])["matches"])
                    self.assertFalse(comparison_summary(tensors["actual"], tensors["bf16_intermediates"])["matches"])
                    corrected = reference_bf16_intermediates(tensors["x"], tensors["logits"])
                    result = comparison_summary(tensors["actual"], corrected)
                    self.assertEqual((result["rtol"], result["atol"]), (.02, .002))
                    self.assertTrue(result["matches"], (row["rank"], result))
                    exact.append(int((tensors["actual"].float() == corrected).sum()))
                self.assertEqual(exact, [3072, 3070, 3072, 3072])
        finally:
            torch.set_num_threads(old_threads)

    @unittest.skipIf(torch is None, "requires optional CPU PyTorch")
    def test_comparison_keeps_nonfinite_and_large_errors_as_failures(self):
        expected = torch.zeros((24, 128))
        actual = expected.clone()
        self.assertTrue(comparison_summary(actual, expected)["matches"])
        actual[0, 0] = .003
        self.assertFalse(comparison_summary(actual, expected)["matches"])
        actual[0, 0] = float("nan")
        report = comparison_summary(actual, expected)
        self.assertFalse(report["matches"])
        self.assertFalse(report["all_finite"])
        self.assertIsNone(report["max_abs_difference"])
        json.dumps(report, allow_nan=False)
        with self.assertRaisesRegex(Exception, "shape_mismatch"):
            comparison_summary(actual[:1], expected)

    @unittest.skipIf(torch is None, "requires optional CPU PyTorch")
    def test_numerics_artifacts_preserve_failures_and_do_not_grant_a_canary_pass(self):
        import copy

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            with tempfile.TemporaryDirectory(prefix="vllm-numerics-evidence-") as tmp:
                _, identities, _ = self.rows()
                rows = []
                for rank in range(4):
                    model = torch.nn.Module()
                    model.experts = torch.nn.Module()
                    layer = model.experts
                    local = [canary.expert_weights(e, "cpu", torch.bfloat16)
                             for e in range(rank * 3, rank * 3 + 3)]
                    layer.w13_weight = torch.nn.Parameter(torch.stack([pair[0] for pair in local]))
                    layer.w2_weight = torch.nn.Parameter(torch.stack([pair[1] for pair in local]))
                    layer.expert_map = torch.full((EXPERTS,), -1, dtype=torch.int32)
                    layer.expert_map[rank * 3:rank * 3 + 3] = torch.arange(3, dtype=torch.int32)
                    x, logits = inputs(rank, "cpu", torch.bfloat16)
                    actual = reference_bf16_intermediates(x, logits).to(torch.bfloat16)
                    phases = []
                    with patch.object(canary, "_native_forward", return_value=(actual, x, logits)):
                        row = canary._numerics_diagnostic(model, None, rank, tmp, phases.append)
                    self.assertIn("initial_ep4_native_forward", phases)
                    self.assertFalse(row["comparisons"]["original_fp32"]["matches"])
                    self.assertTrue(row["comparisons"]["bf16_intermediates"]["matches"])
                    saved = torch.load(row["artifact"], weights_only=True)
                    self.assertTrue(torch.equal(saved["actual"], actual))
                    row["worker_identity"] = identities[rank]
                    rows.append(row)
                    with torch.no_grad():
                        layer.w13_weight[0].zero_()
                    with patch.object(canary, "_native_forward") as native:
                        with self.assertRaisesRegex(Exception, "resident_weights_mismatch"):
                            canary._numerics_diagnostic(model, None, rank, tmp, phases.append)
                        native.assert_not_called()
                driver.validate_numerics_rows(rows, identities)
                with self.assertRaises(RuntimeError):
                    driver.validate_rows(rows, identities)
                for key in ("resize_tested", "engine_core_tested", "kv_recovery_verified", "formal_ready"):
                    bad = copy.deepcopy(rows)
                    bad[0][key] = True
                    with self.assertRaises(RuntimeError):
                        driver.validate_numerics_rows(bad, identities)
                for mutate in ("threshold", "nonfinite", "weights", "artifact"):
                    bad = copy.deepcopy(rows)
                    if mutate == "threshold":
                        bad[0]["comparisons"]["bf16_intermediates"]["atol"] = .02
                    elif mutate == "nonfinite":
                        bad[0]["comparisons"]["bf16_intermediates"]["all_finite"] = False
                    elif mutate == "weights":
                        bad[0]["weight_checks"] = []
                    else:
                        bad[0]["artifact_sha256"] = "wrong"
                    with self.assertRaises(RuntimeError):
                        driver.validate_numerics_rows(bad, identities)
        finally:
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
