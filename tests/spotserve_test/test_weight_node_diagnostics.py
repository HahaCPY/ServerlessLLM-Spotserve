"""CPU-only regression for durable eight-GPU reservation diagnostics."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import run_qwen8_weight_node_canary as driver
import weight_node_diagnostics as diag


def make_nodes(count, *, dead=()):
    return [dict(NodeID=f"node-{i}", NodeManagerAddress=f"10.0.0.{i + 1}",
        NodeManagerHostname=f"worker-{i}", Alive=i not in dead,
        Resources={"CPU": 4, "GPU": 1}) for i in range(count)]


def make_table(created=False):
    return dict(state="CREATED" if created else "PENDING", strategy="STRICT_SPREAD",
        stats={"scheduling_state": "FINISHED" if created else "INFEASIBLE"},
        bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(8)},
        bundles_to_node_id={str(i): f"node-{i}" if created else "" for i in range(8)})


class FakeRay:
    def __init__(self, clock, count_at, *, ready_at=None, dead_at=None):
        self.clock, self.count_at, self.ready_at, self.dead_at = clock, count_at, ready_at, dead_at
        self.util = NS(placement_group_table=lambda _: make_table(self.ready()))
        self.wait_calls = []

    def is_initialized(self):
        return True

    def ready(self):
        return self.ready_at is not None and self.clock[0] >= self.ready_at

    def nodes(self):
        count = self.count_at(self.clock[0])
        return make_nodes(count, dead=(7,) if self.dead_at is not None and self.clock[0] >= self.dead_at else ())

    def cluster_resources(self):
        return {"GPU": sum(n["Resources"]["GPU"] for n in self.nodes() if n["Alive"]),
                "CPU": 4 * sum(n["Alive"] for n in self.nodes())}

    def available_resources(self):
        return {"GPU": 0 if self.ready() else self.cluster_resources()["GPU"]}

    def wait(self, refs, timeout):
        self.wait_calls.append(timeout)
        self.clock[0] += timeout
        return (refs, []) if self.ready() else ([], refs)

    def get(self, ref, timeout):
        return True


class DiagnosticTests(unittest.TestCase):
    def run_wait(self, count_at, *, ready_at=None, timeout=40, pg_timeout=40, dead_at=None,
                 autoscaler=None, kubernetes=None, expect_timeout=None):
        clock = [0.0]
        ray = FakeRay(clock, count_at, ready_at=ready_at, dead_at=dead_at)
        pg = NS(ready=lambda: "ready-reference")
        with tempfile.TemporaryDirectory() as tmp:
            recorder = diag.Recorder(tmp,
                autoscaler_reader=autoscaler or (lambda _: dict(status="unavailable", reason="mock_no_GCS")),
                kubernetes_reader=kubernetes or (lambda _: dict(status="unavailable", reason="mock_no_SA")))
            saved = []
            self.last_wait_state = {}
            should_timeout = (ready_at is None) if expect_timeout is None else expect_timeout
            with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(driver.time, "sleep", side_effect=lambda delay: clock.__setitem__(0, clock[0] + delay)):
                if should_timeout:
                    with self.assertRaisesRegex(TimeoutError, "registered_GPU_nodes"):
                        driver.wait_pg(ray, pg, timeout, pg_timeout, saved.append, recorder,
                                       state=self.last_wait_state)
                else:
                    driver.wait_pg(ray, pg, timeout, pg_timeout, saved.append, recorder,
                                   state=self.last_wait_state)
            files = {name: (Path(tmp) / name).read_text() for name in (
                "ray-node-timeline.jsonl", "ray-events.jsonl", "autoscaler-diagnostics.json",
                "kubernetes-diagnostics.json", "failure-summary.json")}
            self.assertFalse(recorder.errors, recorder.errors)
        return ray, [json.loads(line) for line in files["ray-node-timeline.jsonl"].splitlines()], \
            [json.loads(line) for line in files["ray-events.jsonl"].splitlines()], \
            json.loads(files["failure-summary.json"]), saved, files

    def test_three_to_five_times_out_with_separate_registered_total_and_available(self):
        ray, timeline, events, failure, saved, files = self.run_wait(
            lambda t: 3 if t < 20 else 5)
        self.assertEqual(sorted({r["elapsed_s"] for r in timeline}), [0, 10, 20, 30, 40])
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 5)
        self.assertEqual(timeline[-1]["total_GPU_resources"], 5)
        self.assertEqual(timeline[-1]["available_GPU_resources"], 5)
        self.assertIsNone(timeline[-1]["placement_group_reserved_GPU"])
        self.assertEqual(timeline[-1]["placement_group_scheduling_state"], "INFEASIBLE")
        self.assertEqual(len(timeline[-1]["bundle_allocations"]), 8)
        self.assertTrue(all(not b["assigned"] for b in timeline[-1]["bundle_allocations"]))
        self.assertEqual(failure["status"], "timeout")
        self.assertEqual(failure["primary_observed_blocker"], "INSUFFICIENT_REGISTERED_GPU_NODES")
        self.assertEqual(failure["kubernetes_root_cause"], "UNKNOWN")
        self.assertIn("WORKER_REGISTRATION_TIMEOUT", [e["event"] for e in events])
        self.assertEqual(len([e for e in events if e["event"] == "GPU_WORKER_REGISTERED"]), 5)
        self.assertEqual([t for t in ray.wait_calls if t > 0], [10, 10, 10, 10])
        self.assertEqual(failure["timeout_stage"], "worker_registration")
        self.assertTrue(self.last_wait_state["worker_registration_timeout"])

    def test_three_to_eight_pg_ready(self):
        _, timeline, events, summary, _, _ = self.run_wait(
            lambda t: 3 if t < 20 else 8, ready_at=20)
        self.assertEqual(summary["status"], "not_applicable_PG_ready")
        self.assertIn("PLACEMENT_GROUP_BECAME_READY", [e["event"] for e in events])
        self.assertEqual(timeline[-1]["placement_group_state"], "CREATED")
        self.assertEqual(timeline[-1]["placement_group_reserved_GPU"], 8)
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 8)
        self.assertEqual(timeline[-1]["available_GPU_resources"], 0)
        self.assertEqual(self.last_wait_state["registered_GPU_nodes_at_transition"], 8)
        self.assertEqual(len(self.last_wait_state["worker_node_ids_at_transition"]), 8)
        self.assertEqual(len(self.last_wait_state["pg_bundle_node_mapping_at_ready"]), 8)
        self.assertEqual(self.last_wait_state["worker_registration_elapsed_s"], 20)
        self.assertEqual(self.last_wait_state["pg_ready_wait_elapsed_s"], 0)

    def test_six_to_eight_registration_has_own_deadline_before_pg_ready(self):
        _, _, _, summary, _, _ = self.run_wait(
            lambda t: 6 if t < 30 else 8, ready_at=50, timeout=40, pg_timeout=30)
        self.assertEqual(summary["status"], "not_applicable_PG_ready")
        self.assertEqual(self.last_wait_state["worker_registration_elapsed_s"], 30)
        self.assertEqual(self.last_wait_state["pg_ready_wait_elapsed_s"], 20)
        self.assertFalse(self.last_wait_state.get("worker_registration_timeout"))

    def test_pg_ready_before_eight_nodes_waits_for_live_mapping(self):
        _, timeline, _, summary, _, _ = self.run_wait(
            lambda t: 6 if t < 20 else 8, ready_at=0, timeout=40)
        self.assertEqual(summary["status"], "not_applicable_PG_ready")
        self.assertEqual(self.last_wait_state["worker_registration_elapsed_s"], 20)
        self.assertEqual(self.last_wait_state["pg_ready_wait_elapsed_s"], 0)
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 8)

    def test_explicit_1200_worker_limit_is_independent_of_pg_deadline(self):
        _, timeline, events, summary, _, files = self.run_wait(
            lambda _: 6, timeout=1200, pg_timeout=600)
        self.assertEqual(summary["timeout_stage"], "worker_registration")
        self.assertEqual(summary["timeout_budget_s"], 1200)
        self.assertEqual(self.last_wait_state["worker_registration_elapsed_s"], 1200)
        self.assertIsNone(self.last_wait_state.get("pg_ready_wait_started_at"))
        self.assertIsNone(self.last_wait_state.get("pg_bundle_node_mapping_at_ready"))
        self.assertEqual(timeline[-1]["elapsed_s"], 1200)
        self.assertIn("WORKER_REGISTRATION_TIMEOUT", [e["event"] for e in events])
        self.assertTrue(files["ray-node-timeline.jsonl"])

    def test_node_dies_while_eight_registered_beforehand(self):
        _, timeline, events, summary, _, _ = self.run_wait(lambda _: 8, dead_at=20)
        kinds = [e["event"] for e in events]
        self.assertIn("GPU_WORKER_DISAPPEARED", kinds)
        self.assertIn("RAY_NODE_BECAME_DEAD", kinds)
        self.assertIn("RAY_NODE_LOST", [c["code"] for c in summary["categories"]])
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 7)
        self.assertEqual(self.last_wait_state["registered_GPU_nodes_at_transition"], 8)
        self.assertEqual(self.last_wait_state["pg_ready_wait_elapsed_s"], 40)

    def test_lost_worker_can_rejoin_without_resetting_pg_deadline(self):
        _, timeline, events, summary, _, _ = self.run_wait(
            lambda t: 8 if t < 20 else (7 if t < 30 else 8),
            ready_at=30, timeout=40, pg_timeout=40)
        self.assertEqual(summary["status"], "not_applicable_PG_ready")
        self.assertIn("GPU_WORKER_DISAPPEARED", [e["event"] for e in events])
        self.assertEqual(self.last_wait_state["worker_registration_elapsed_s"], 0)
        self.assertEqual(self.last_wait_state["pg_ready_wait_elapsed_s"], 30)
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 8)

    def test_pg_ready_with_lost_worker_never_validates_stale_mapping(self):
        clock = [0.0]
        ray = FakeRay(clock, lambda _: 8, ready_at=20, dead_at=20)
        state = {}
        with tempfile.TemporaryDirectory() as tmp:
            recorder = diag.Recorder(tmp, autoscaler_reader=lambda _: dict(status="unavailable"),
                kubernetes_reader=lambda _: dict(status="unavailable"))
            with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(RuntimeError, "PG_ready_but_worker_lost"):
                    driver.wait_pg(ray, NS(ready=lambda: "ref"), None, 40, lambda _: None, recorder, state=state)
            events = [json.loads(line) for line in (Path(tmp) / "ray-events.jsonl").read_text().splitlines()]
        self.assertEqual(state["phase"], "PG_ready_worker_lost")
        self.assertTrue(state["pg_ready_observed_but_topology_not_verified"])
        self.assertIsNone(state.get("pg_bundle_node_mapping_at_ready"))
        self.assertIn("GPU_WORKER_DISAPPEARED", [e["event"] for e in events])

    def test_eight_nodes_pending_pg_is_not_registration_timeout(self):
        _, timeline, _, summary, _, _ = self.run_wait(lambda _: 8)
        self.assertEqual(timeline[-1]["registered_GPU_nodes"], 8)
        self.assertEqual(summary["primary_observed_blocker"], "STRICT_SPREAD_UNSATISFIED")
        self.assertNotIn("INSUFFICIENT_REGISTERED_GPU_NODES", [c["code"] for c in summary["categories"]])
        self.assertEqual(summary["timeout_stage"], "placement_group_ready")
        self.assertTrue(self.last_wait_state["placement_group_ready_timeout"])

    def test_autoscaler_unavailable_does_not_abort(self):
        def fail(_):
            raise ConnectionError("not exposed")
        _, timeline, _, summary, _, files = self.run_wait(lambda _: 5, autoscaler=fail)
        self.assertEqual(timeline[-1]["autoscaler_status"], "unavailable")
        self.assertEqual(summary["autoscaler_evidence_status"], "unavailable")
        self.assertEqual(json.loads(files["autoscaler-diagnostics.json"])["latest"]["error_type"], "ConnectionError")

    def test_pending_nodes_are_retained_in_periodic_timeline(self):
        pending = [dict(instance_id="pending-1", ray_node_type_name="gpu-workers", node_id=None)]
        _, timeline, _, _, _, files = self.run_wait(lambda _: 6,
            autoscaler=lambda _: dict(status="available", pending_nodes=pending))
        self.assertEqual(timeline[-1]["autoscaler_pending_nodes"], pending)
        self.assertEqual(json.loads(files["autoscaler-diagnostics.json"])["latest"]["pending_nodes"], pending)

    def test_eight_gpu_nodes_without_cpu_do_not_pass_registration(self):
        clock = [0.0]
        ray = FakeRay(clock, lambda _: 8)
        original_nodes = ray.nodes
        def missing_cpu():
            rows = original_nodes()
            rows[7]["Resources"]["CPU"] = 0
            return rows
        ray.nodes = missing_cpu
        ray.cluster_resources = lambda: {"CPU": 28, "GPU": 8}
        ray.available_resources = ray.cluster_resources
        state = {}
        with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(TimeoutError, "eligible_GPU_worker_nodes=7"):
                driver.wait_pg(ray, NS(ready=lambda: "ref"), 20, 600,
                               lambda _: None, state=state)
        self.assertTrue(state["worker_registration_timeout"])
        self.assertIsNone(state.get("pg_ready_wait_started_at"))

    def test_ray_nodes_diagnostic_api_unavailable_stops_after_three_observations(self):
        clock = [0.0]
        ray = FakeRay(clock, lambda _: 6)
        ray.nodes = lambda: (_ for _ in ()).throw(ConnectionError("nodes unavailable"))
        ray.cluster_resources = lambda: {"GPU": 6, "CPU": 24}
        ray.available_resources = lambda: {"GPU": 6, "CPU": 24}
        state = {}
        with tempfile.TemporaryDirectory() as tmp:
            recorder = diag.Recorder(tmp, autoscaler_reader=lambda _: dict(status="unavailable"),
                                     kubernetes_reader=lambda _: dict(status="unavailable"))
            with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
                with self.assertRaisesRegex(RuntimeError, "ray_node_api_unavailable_three_consecutive"):
                    driver.wait_pg(ray, NS(ready=lambda: "ref"), None, 600,
                                   lambda _: None, recorder, state=state)
            timeline = [json.loads(line) for line in (Path(tmp) / "ray-node-timeline.jsonl").read_text().splitlines()]
        self.assertEqual(state["phase"], "ray_session_unavailable")
        self.assertEqual(len(timeline), 3)
        self.assertEqual(timeline[-1]["observation_errors"]["nodes"], "ConnectionError")

    def test_bundle_validation_rejects_dead_node_before_actor_creation(self):
        clock = [0.0]
        ray = FakeRay(clock, lambda _: 8, ready_at=0, dead_at=0)
        with self.assertRaisesRegex(RuntimeError, "changed_before_actors"):
            driver.verify_ready_before_actors(ray, "owned-PG",
                {i: f"node-{i}" for i in range(8)})

    def test_kubernetes_unavailable_or_forbidden_is_not_pod_absence(self):
        def fail(_):
            raise PermissionError("forbidden")
        _, timeline, _, summary, _, files = self.run_wait(lambda _: 5, kubernetes=fail)
        self.assertEqual(timeline[-1]["kubernetes_status"], "unavailable")
        self.assertEqual(summary["kubernetes_root_cause"], "UNKNOWN")
        self.assertEqual(json.loads(files["kubernetes-diagnostics.json"])["error_type"], "PermissionError")

    def test_pod_evidence_survives_events_endpoint_forbidden(self):
        class Response:
            def __init__(self, payload):
                self.payload = payload
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self, limit):
                return json.dumps(self.payload).encode()
        head = dict(metadata=dict(name="head", uid="head-uid", labels={"ray.io/cluster": "owned"}))
        worker = dict(metadata=dict(name="ray-session-gpu-workers-worker-x", uid="worker-uid",
            labels={"ray.io/cluster": "owned"}),
            spec=dict(nodeName="gpu2", containers=[dict(name="ray-worker",
                resources=dict(requests={"nvidia.com/gpu": "1"}))]),
            status=dict(phase="Pending", podIP="10.0.0.2", containerStatuses=[dict(name="ray-worker",
                ready=False, restartCount=0, state=dict(waiting=dict(reason="ContainerCreating")))]))
        def opener(request, **kwargs):
            if request.full_url.endswith("/events"):
                raise PermissionError("events forbidden")
            return Response(dict(items=[head, worker]))
        with tempfile.TemporaryDirectory() as tmp:
            sa = Path(tmp)
            for name, value in (("namespace", "owned-namespace"), ("token", "placeholder"), ("ca.crt", "placeholder")):
                (sa / name).write_text(value)
            with patch.object(diag.ssl, "create_default_context", return_value=object()):
                result = diag.read_kubernetes([dict(hostname="head", ip="10.0.0.1", alive=True, GPU_total=0),
                    dict(hostname="ray-session-gpu-workers-worker-x", ip="10.0.0.2", alive=True,
                         GPU_total=1, node_id="ray-node-x")], service_account=sa,
                    environ={"KUBERNETES_SERVICE_HOST": "kubernetes.local"}, opener=opener)
        self.assertEqual(result["status"], "available")
        self.assertEqual(result["events_status"], "unavailable:PermissionError")
        self.assertEqual(result["worker_pods"][0]["ray_node_id"], "ray-node-x")
        self.assertEqual(result["worker_pods"][0]["declared_resources"][0]["requests"]["nvidia.com/gpu"], "1")

    def test_unshared_driver_output_is_not_claimed_workspace_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = diag.storage_evidence(Path(tmp) / "result", personal_storage=Path(tmp) / "home",
                mountinfo="1 0 0:1 / / rw - overlay overlay rw")
            self.assertFalse(result["documented_personal_storage_path"])
            self.assertFalse(result["dedicated_personal_storage_mount"])
            self.assertNotEqual(result["workspace_visibility"], "verified")
            home = Path(tmp) / "home"
            mounted = diag.storage_evidence(home / "results" / "run", personal_storage=home,
                mountinfo=f"1 0 0:1 / / rw - overlay overlay rw\n2 1 0:2 / {home} rw - nfs server rw")
            self.assertTrue(mounted["documented_personal_storage_path"])
            self.assertTrue(mounted["dedicated_personal_storage_mount"])
            self.assertNotEqual(mounted["workspace_visibility"], "verified")

    def test_diagnostic_write_failure_and_abnormal_exit_preserve_previous_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = diag.Recorder(tmp, autoscaler_reader=lambda _: dict(status="unavailable"),
                kubernetes_reader=lambda _: dict(status="unavailable"))
            sample = dict(timestamp_utc="2026-11-16T00:00:00+00:00", elapsed_s=0, nodes=[],
                registered_GPU_nodes=0, total_GPU_resources=0, available_GPU_resources=0,
                PG=make_table(), placement_group_state="PENDING", bundle_allocations=[],
                placement_group_scheduling_state="INFEASIBLE")
            recorder.observe(sample, None)
            path = Path(tmp) / "ray-node-timeline.jsonl"
            before = path.read_text()
            with patch.object(diag, "_jsonl_append", side_effect=OSError("disk full")):
                recorder.observe(dict(sample, elapsed_s=10), None)
            self.assertTrue(recorder.errors)
            self.assertEqual(path.read_text(), before)
            self.assertEqual(json.loads(before.splitlines()[0])["elapsed_s"], 0)

    def test_kubernetes_evidence_classifies_not_ready_without_guessing_root_cause(self):
        kube = lambda _: dict(status="available", worker_pods=[dict(pod_name="worker-x", phase="Pending",
            containers=[dict(waiting_reason="ContainerCreating", ready=False)])])
        _, _, _, summary, _, _ = self.run_wait(lambda _: 5, kubernetes=kube)
        self.assertIn("KUBERNETES_POD_NOT_READY", [c["code"] for c in summary["categories"]])
        self.assertEqual(summary["kubernetes_root_cause"], "UNKNOWN")


if __name__ == "__main__":
    unittest.main()
