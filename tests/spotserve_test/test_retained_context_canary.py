import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

from test_retained_ep_staging import torch, dist, mp
from sllm.spot.retained_context_canary import run_tiny_rank

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_retained_context_canary.py"
spec = importlib.util.spec_from_file_location("retained_canary_driver", SCRIPT)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


def cpu_worker(rank, rendezvous, queue):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + rendezvous,
                            rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        queue.put(run_tiny_rank(rank, torch.device("cpu"), "CPU-fixture-" + str(rank)))
    finally:
        dist.destroy_process_group()


class CanaryDriverTests(unittest.TestCase):
    def mock_rows(self):
        identities = [{"gpu_uuid": "mock-" + str(rank)} for rank in range(4)]
        rows = [{"rank": rank, "status": "passed_tiny_tensor_diagnostic",
                 "torch_backend": "nccl", "device": "cuda:0", "formal_ready": False,
                 "kv_recovery_verified": False, "worker_identity": identities[rank],
                 "cases": [{"dtype": dtype, "new_group_size": 3, "old_group_size": 4,
                            "routed_output_matches": True, "rollback_output_matches": True,
                            "injected_failure_reverted": True,
                            "peer_sent_bytes": amount if rank == 3 else 0,
                            "peer_received_bytes": amount if rank == 0 else 0}
                           for dtype, amount in (("torch.float32", 1152), ("torch.bfloat16", 576))]}
                for rank in range(4)]
        return rows, identities

    def test_mock_report_validation_rejects_zero_transfer_even_if_balanced(self):
        rows, identities = self.mock_rows()
        driver.validate_rows(rows, identities)
        for row in rows:
            for case in row["cases"]:
                case["peer_sent_bytes"] = case["peer_received_bytes"] = 0
        with self.assertRaisesRegex(RuntimeError, "accounting_failed"):
            driver.validate_rows(rows, identities)

    def test_mock_report_cannot_upgrade_tiny_success_to_formal_ready(self):
        rows, identities = self.mock_rows()
        rows[0]["formal_ready"] = True
        with self.assertRaisesRegex(RuntimeError, "invalid_canary_worker_report"):
            driver.validate_rows(rows, identities)

    def test_dry_run_never_reserves_gpu_or_creates_output(self):
        with tempfile.TemporaryDirectory(prefix="canary-dry-") as tmp:
            output = Path(tmp) / "never-created"
            process = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output), "--dry-run"],
                                     capture_output=True, text=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertEqual(report["gpu_workers"], 4)
            self.assertIsNone(report["checkpoint_model"])
            self.assertFalse(report["formal_ready"])
            self.assertFalse(output.exists())

    def test_bad_timeout_rejected_before_output_mutation(self):
        with tempfile.TemporaryDirectory(prefix="canary-timeout-") as tmp:
            output = Path(tmp) / "never-created"
            process = subprocess.run([sys.executable, str(SCRIPT), "--output-dir", str(output),
                                      "--collective-timeout-s", "nan"], capture_output=True, text=True, timeout=10)
            self.assertEqual(process.returncode, 2)
            self.assertFalse(output.exists())

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix="canary-existing-") as tmp:
            marker = Path(tmp) / "user-data.txt"
            marker.write_text("unchanged")
            with self.assertRaises(FileExistsError):
                driver.main(["--output-dir", tmp])
            self.assertEqual(marker.read_text(), "unchanged")
            self.assertFalse((Path(tmp) / "canary-state.json").exists())

    @unittest.skipIf(torch is None, "requires isolated CPU PyTorch")
    def test_actual_canary_arithmetic_transfer_and_injected_failure_on_cpu(self):
        with tempfile.TemporaryDirectory(prefix="canary-cpu-gloo-") as tmp:
            queue = mp.get_context("spawn").SimpleQueue()
            mp.spawn(cpu_worker, args=(str(Path(tmp) / "rendezvous"), queue), nprocs=4, join=True)
            rows = [queue.get() for _ in range(4)]
            self.assertEqual({row["rank"] for row in rows}, {0, 1, 2, 3})
            self.assertTrue(all(row["status"] == "passed_tiny_tensor_diagnostic" for row in rows))
            # CPU success MUST NOT be accepted as the required GPU/NCCL result.
            with self.assertRaisesRegex(RuntimeError, "invalid_canary_worker_report"):
                driver.validate_rows(rows, [{}] * 4)


if __name__ == "__main__":
    unittest.main()
