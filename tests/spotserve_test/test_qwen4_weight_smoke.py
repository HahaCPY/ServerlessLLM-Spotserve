"""CPU-only Fake Ray tests. No cluster/session/GPU is created."""

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import qwen4_weight_smoke_core as core
import qwen4_weight_smoke_runtime as runtime
import run_qwen4_weight_smoke as driver
import weight_node_diagnostics as diagnostics


def fake_ray(clock, workers, ready_at=None, lost_at=None):
    def nodes():
        return [dict(NodeID=f"node-{i}", Alive=True,
            Resources={"CPU": 4, "GPU": 1}) for i in range(workers(clock[0]))]

    def table(pg):
        ready = ready_at is not None and clock[0] >= ready_at
        return dict(state="CREATED" if ready else "PENDING", strategy="STRICT_SPREAD",
            bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(4)},
            bundles_to_node_id={str(i): f"node-{i}" if ready else "" for i in range(4)})

    def wait(refs, timeout):
        clock[0] += timeout
        return (refs, []) if ready_at is not None and clock[0] >= ready_at else ([], refs)

    ray = NS(nodes=nodes, is_initialized=lambda: lost_at is None or clock[0] < lost_at,
        cluster_resources=lambda: {"CPU": workers(clock[0]) * 4, "GPU": workers(clock[0])},
        available_resources=lambda: {"CPU": workers(clock[0]) * 4, "GPU": workers(clock[0])},
        util=NS(placement_group_table=table), wait=wait, get=lambda ref, timeout: True)
    return ray, NS(ready=lambda: "single-PG-ref")


def rows(epoch="epoch"):
    return [dict(rank=i, actor_id=f"actor-{i}", ray_node_id=f"node-{i}",
        gpu_uuid=f"GPU-{i}") for i in range(4)]


def receipts_and_manifests(transaction="tx", epoch="epoch"):
    participants = rows(epoch)
    manifests = {i: dict(actor_id=f"actor-{i}", ray_node_id=f"node-{i}",
        gpu_uuid=f"GPU-{i}", dtype=core.DTYPE, shape=list(core.SHAPE),
        nbytes=core.BYTES_PER_WEIGHT, digest=f"digest-{i}") for i in core.SOURCES}
    receipts = [dict(transaction_id=transaction, topology_epoch=epoch,
        source_rank=s, target_rank=t, source_actor_id=f"actor-{s}",
        target_actor_id=f"actor-{t}", source_ray_node_id=f"node-{s}",
        target_ray_node_id=f"node-{t}", source_gpu_uuid=f"GPU-{s}",
        target_gpu_uuid=f"GPU-{t}", dtype=core.DTYPE, shape=list(core.SHAPE),
        nbytes=core.BYTES_PER_WEIGHT, source_digest=f"digest-{s}",
        received_digest=f"digest-{s}", transfer_state="DONE",
        transport_scope=core.TRANSPORT) for s in core.SOURCES for t in core.TARGETS]
    return participants, manifests, receipts


class FourGpuSmokeTests(unittest.TestCase):
    def run_wait(self, workers, ready_at=None, lost_at=None, stop_at=None):
        clock, samples = [0.0], []
        ray, pg = fake_ray(clock, workers, ready_at=ready_at, lost_at=lost_at)
        if stop_at is not None:
            original = ray.wait
            def cancel(refs, timeout):
                result = original(refs, timeout)
                if clock[0] >= stop_at:
                    raise KeyboardInterrupt("fake_operator_stop")
                return result
            ray.wait = cancel
        state = driver.protocol()
        tmp = tempfile.TemporaryDirectory()
        recorder = diagnostics.Recorder(tmp.name,
            autoscaler_reader=lambda ray: dict(status="unavailable", reason="mock"),
            kubernetes_reader=lambda nodes: dict(status="unavailable", reason="mock"))
        return clock, ray, pg, state, samples, tmp, recorder

    def test_four_workers_and_single_pg_ready(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(lambda t: 4, ready_at=0)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                mapping = runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            self.assertEqual(len(mapping), 4)
            self.assertEqual(state["worker_first_four_elapsed_s"], 0)
            self.assertEqual(state["pg_ready_wait_elapsed_s"], 0)
            self.assertEqual(len((Path(tmp.name) / "ray-node-timeline.jsonl").read_text().splitlines()), 1)
        finally:
            tmp.cleanup()

    def test_worker_registration_delayed_beyond_1200_and_diagnostics_continue(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(
            lambda t: 3 if t < 1210 else 4, ready_at=1220)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            lines = (Path(tmp.name) / "ray-node-timeline.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(lines), 123)
            self.assertEqual(state["worker_first_four_elapsed_s"], 1210)
            self.assertFalse(state["worker_registration_timeout"])
            self.assertEqual(state["pg_ready_wait_elapsed_s"], 10)
        finally:
            tmp.cleanup()

    def test_insufficient_worker_never_creates_actor_and_records_until_cancel(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(
            lambda t: 3, stop_at=40)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaises(KeyboardInterrupt):
                    runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            self.assertIsNone(state.get("worker_first_four_at"))
            self.assertGreaterEqual(len((Path(tmp.name) / "ray-node-timeline.jsonl").read_text().splitlines()), 4)
            self.assertEqual((Path(tmp.name) / "failure-summary.json").exists(), True)
        finally:
            tmp.cleanup()

    def test_pg_timeout_after_all_workers_and_durable_summary(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(lambda t: 4)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(TimeoutError, "placement_group_ready_timeout"):
                    runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            report = json.loads((Path(tmp.name) / "failure-summary.json").read_text())
            self.assertEqual(report["timeout_stage"], "placement_group_ready")
            self.assertEqual(state["pg_ready_wait_elapsed_s"], 600)
            self.assertTrue(state["placement_group_ready_timeout"])
        finally:
            tmp.cleanup()

    def test_worker_disappears_after_transition(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(
            lambda t: 4 if t < 10 else 3, ready_at=10)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(RuntimeError, "PG_ready_but_worker_lost"):
                    runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            self.assertEqual(state["phase"], "PG_ready_worker_lost")
            events = (Path(tmp.name) / "ray-events.jsonl").read_text()
            self.assertIn("GPU_WORKER_DISAPPEARED", events)
        finally:
            tmp.cleanup()

    def test_unassigned_extra_worker_loss_does_not_fail_four_bundle_pg(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(
            lambda t: 5 if t < 10 else 4, ready_at=10)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                mapping = runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            self.assertEqual(set(mapping.values()), {f"node-{i}" for i in range(4)})
            self.assertEqual(state["registered_GPU_nodes_initial"], 5)
        finally:
            tmp.cleanup()

    def test_session_loss_stops(self):
        clock, ray, pg, state, samples, tmp, recorder = self.run_wait(lambda t: 3, lost_at=20)
        try:
            with patch.object(runtime.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(RuntimeError, "ray_driver_disconnected"):
                    runtime.wait_one_pg(ray, pg, 600, state, samples.append, recorder)
            self.assertEqual(state["phase"], "ray_session_unavailable")
        finally:
            tmp.cleanup()

    def test_pre_actor_worker_loss_is_rejected(self):
        ray, pg = fake_ray([0], lambda t: 3, ready_at=0)
        with self.assertRaisesRegex(RuntimeError, "changed_before_actors"):
            runtime.verify_ready_before_actors(ray, pg, {i: f"node-{i}" for i in range(4)})

    def test_actor_creation_failure_is_reported_in_main(self):
        # A real actor failure is observable through ray.get/_observe_actors and must not be counted as a pass.
        fake_actor = NS(identity=NS(remote=lambda epoch, rank: (_ for _ in ()).throw(
            RuntimeError("actor_creation_failed"))))
        fake = NS(get=lambda refs, timeout: refs)
        with self.assertRaisesRegex(RuntimeError, "actor_creation_failed"):
            driver._observe_actors(fake, None, [fake_actor] * 4, "epoch", {})

    def test_receipt_validates_exact_bytes_and_detects_corruption(self):
        participants, manifests, receipts = receipts_and_manifests()
        checks = core.validate_receipts(manifests, receipts, "tx", "epoch", participants)
        self.assertEqual(checks["transferred_bytes"], 4 * core.BYTES_PER_WEIGHT)
        damaged = copy.deepcopy(receipts)
        damaged[0]["received_digest"] = "wrong"
        with self.assertRaisesRegex(RuntimeError, "content_mismatch"):
            core.validate_receipts(manifests, damaged, "tx", "epoch", participants)
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            core.validate_receipts(manifests, receipts[:3], "tx", "epoch", participants)

    def test_cleanup_confirmed_and_unconfirmed(self):
        class DeadActor:
            ping = NS(remote=lambda: "dead")
        class ActorError(Exception):
            pass
        pg = object()
        state = {"pg": "CREATED"}
        def remove(_):
            state["pg"] = "REMOVED"
        ray = NS(kill=lambda actor, no_restart: None,
            get=lambda ref, timeout: (_ for _ in ()).throw(ActorError()),
            exceptions=NS(RayActorError=ActorError),
            util=NS(remove_placement_group=remove,
                    placement_group_table=lambda _: {"state": state["pg"]}))
        report = runtime.cleanup(ray, [DeadActor()], pg)
        self.assertTrue(report["PG_removal_acknowledged"])
        self.assertEqual(report["actor_death_observed"], 1)
        ray.util.remove_placement_group = lambda _: (_ for _ in ()).throw(ConnectionError("lost"))
        report = runtime.cleanup(ray, [], pg)
        self.assertFalse(report["PG_removal_acknowledged"])
        self.assertTrue(report["errors"])

    def test_signal_and_dry_run_no_gpu_contact(self):
        state = driver.protocol()
        self.assertFalse(state["formal_ready"])
        self.assertFalse(state["expert_shard_repartition_verified"])
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.assertRaises(KeyboardInterrupt):
                runtime.raise_on_interrupt(signum, state)
            self.assertEqual(state["phase"], "cancelled")
            self.assertIn(signal.Signals(signum).name, state["stop_reason"])
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "must-not-exist"
            result = subprocess.run([sys.executable,
                str(ROOT / "deploy/cscc-ray/run_qwen4_weight_smoke.py"),
                "--output-dir", str(target), "--dry-run"],
                capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "dry_run_no_cluster_or_GPU_contact")
            self.assertFalse(target.exists())

    def test_package_is_independent_of_r5(self):
        script = ROOT / "scripts/package_qwen4_weight_smoke.py"
        spec = importlib.util.spec_from_file_location("package_qwen4", script)
        package_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(package_module)
        r5 = ROOT / "deploy/cscc-ray/run_qwen8_weight_node_canary.py"
        before = hashlib.sha256(r5.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            report = package_module.package(Path(tmp) / "smoke.tar.gz")
            with tarfile.open(report["archive"], "r:gz") as archive:
                names = set(archive.getnames())
                self.assertIn("run_qwen4_weight_smoke.py", names)
                self.assertNotIn("run_qwen8_weight_node_canary.py", names)
                manifest = json.load(archive.extractfile("payload-manifest.json"))
                self.assertEqual(manifest["canary_revision"], "qwen4_weight_smoke_r1")
                self.assertEqual(len(manifest["sha256"]), 5)
        self.assertEqual(hashlib.sha256(r5.read_bytes()).hexdigest(), before)

    def test_single_pg_four_bundles_no_extra_gpu_demand(self):
        source = (ROOT / "deploy/cscc-ray/run_qwen4_weight_smoke.py").read_text()
        self.assertEqual(source.count("ray.util.placement_group("), 1)
        self.assertIn('strategy="STRICT_SPREAD"', source)
        self.assertIn('[{"CPU": 1, "GPU": 1}] * 4', source)
        self.assertEqual(source.count("ray.remote(num_cpus=1, num_gpus=1"), 1)
        self.assertNotIn("plan_qwen8_transition", source)


if __name__ == "__main__":
    unittest.main()
