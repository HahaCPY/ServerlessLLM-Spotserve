"""CPU driver/package/topology checks; no Ray/GPU job submission."""

import ast
from contextlib import redirect_stdout
import copy
import hashlib
import importlib.util
import json
import io
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import run_qwen8_weight_node_canary as driver
import topology_evidence as topology
import weight_node_diagnostics as diagnostics
from test_qwen8_transition_plan import fixture, build


def waiting_ray(clock, worker_count, *, pg_ready_at=None, disconnected_at=None):
    """CPU-only scheduling clock: one GPU per Ray node, no actual actor."""
    def nodes():
        return [dict(NodeID=f"node-{i}", Alive=True, Resources={"CPU": 4, "GPU": 1})
                for i in range(worker_count(clock[0]))]
    def table(_):
        ready = pg_ready_at is not None and clock[0] >= pg_ready_at
        return dict(state="CREATED" if ready else "PENDING", strategy="STRICT_SPREAD",
            bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(8)},
            bundles_to_node_id={str(i): f"node-{i}" if ready else "" for i in range(8)})
    def wait(refs, timeout):
        if pg_ready_at is not None and clock[0] >= pg_ready_at:
            return refs, []
        clock[0] += timeout
        return (refs, []) if pg_ready_at is not None and clock[0] >= pg_ready_at else ([], refs)
    ray = NS(nodes=nodes, is_initialized=lambda: disconnected_at is None or clock[0] < disconnected_at,
        cluster_resources=lambda: {"CPU": 4 * worker_count(clock[0]), "GPU": worker_count(clock[0])},
        available_resources=lambda: {"CPU": 4 * worker_count(clock[0]), "GPU": worker_count(clock[0])},
        util=NS(placement_group_table=table), wait=wait, get=lambda ref, timeout: True)
    return ray, NS(ready=lambda: "one-PG-ready-reference")


class CanaryTests(unittest.TestCase):
    def test_waits_past_1200_then_eight_workers_and_same_pg_ready(self):
        clock, samples = [0.0], []
        ray, pg = waiting_ray(clock, lambda t: 5 if t < 1210 else 8, pg_ready_at=1220)
        state = driver.protocol()
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
            recorder = diagnostics.Recorder(tmp, autoscaler_reader=lambda _: dict(status="unavailable"),
                kubernetes_reader=lambda _: dict(status="unavailable"))
            driver.wait_pg(ray, pg, None, 600, samples.append, recorder, state=state)
            lines = [json.loads(line) for line in (Path(tmp) / "ray-node-timeline.jsonl").read_text().splitlines()]
            self.assertGreaterEqual(len(lines), 123)
            self.assertGreater(lines[-1]["elapsed_s"], 1200)
            self.assertTrue((Path(tmp) / "ray-events.jsonl").stat().st_size)
        self.assertFalse(state["worker_registration_timeout"])
        self.assertEqual(state["registered_GPU_nodes_initial"], 5)
        self.assertEqual(state["registered_GPU_nodes_last_observed"], 8)
        self.assertEqual(state["worker_first_eight_elapsed_s"], 1210)
        self.assertEqual(state["pg_ready_wait_elapsed_s"], 10)
        self.assertEqual(len(set(state["pg_bundle_node_mapping_at_ready"].values())), 8)

    def test_unbounded_registration_continues_diagnostics_until_cancelled(self):
        clock, samples = [0.0], []
        ray, pg = waiting_ray(clock, lambda t: 5)
        original_wait = ray.wait
        def cancel_after_1230(refs, timeout):
            result = original_wait(refs, timeout)
            if clock[0] >= 1230:
                raise KeyboardInterrupt("test_user_cancel")
            return result
        ray.wait = cancel_after_1230
        state = driver.protocol()
        with tempfile.TemporaryDirectory() as tmp, patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
            recorder = diagnostics.Recorder(tmp, autoscaler_reader=lambda _: dict(status="unavailable"),
                kubernetes_reader=lambda _: dict(status="unavailable"))
            with self.assertRaises(KeyboardInterrupt):
                driver.wait_pg(ray, pg, None, 600, samples.append, recorder, state=state)
            lines = (Path(tmp) / "ray-node-timeline.jsonl").read_text().splitlines()
            self.assertGreaterEqual(len(lines), 123)
        self.assertFalse(state["worker_registration_timeout"])
        self.assertGreaterEqual(state["worker_registration_elapsed_s"], 1220)
        self.assertIsNone(state["worker_first_eight_at"])

    def test_session_loss_and_node_api_failure_stop_without_registration_timeout(self):
        for lost_by in ("driver", "node_api"):
            with self.subTest(lost_by=lost_by):
                clock, samples = [0.0], []
                ray, pg = waiting_ray(clock, lambda t: 5,
                    disconnected_at=20 if lost_by == "driver" else None)
                if lost_by == "node_api":
                    ray.nodes = lambda: (_ for _ in ()).throw(ConnectionError("head unavailable"))
                state = driver.protocol()
                with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
                    with self.assertRaises(RuntimeError):
                        driver.wait_pg(ray, pg, None, 600, samples.append, state=state)
                self.assertEqual(state["phase"], "ray_session_unavailable")
                self.assertFalse(state["worker_registration_timeout"])
                self.assertGreaterEqual(len(samples), 1)
                self.assertIsNotNone(state["stop_reason"])

    def test_sigterm_and_sigint_are_explicit_cancellations(self):
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signum=signum):
                state = driver.protocol()
                with self.assertRaises(KeyboardInterrupt):
                    driver.raise_on_interrupt(signum, state)
                self.assertEqual(state["phase"], "cancelled")
                self.assertIn(signal.Signals(signum).name, state["stop_reason"])

    def test_pg_ready_early_and_pg_600_second_deadline(self):
        for ready_at in (0, None):
            with self.subTest(ready_at=ready_at):
                clock, samples = [0.0], []
                ray, pg = waiting_ray(clock, lambda t: 8, pg_ready_at=ready_at)
                state = driver.protocol()
                with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
                    if ready_at is None:
                        with self.assertRaisesRegex(TimeoutError, "placement_group_ready_timeout"):
                            driver.wait_pg(ray, pg, None, 600, samples.append, state=state)
                        self.assertEqual(state["pg_ready_wait_elapsed_s"], 600)
                        self.assertTrue(state["placement_group_ready_timeout"])
                    else:
                        driver.wait_pg(ray, pg, None, 600, samples.append, state=state)
                        self.assertEqual(state["pg_ready_wait_elapsed_s"], 0)
                        self.assertEqual(len(state["pg_bundle_node_mapping_at_ready"]), 8)
                self.assertEqual(state["worker_first_eight_elapsed_s"], 0)

    def test_worker_lost_after_transition_and_pg_ready_stops(self):
        clock, samples = [0.0], []
        ray, pg = waiting_ray(clock, lambda t: 8 if t < 10 else 7, pg_ready_at=10)
        state = driver.protocol()
        with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(RuntimeError, "PG_ready_but_worker_lost"):
                driver.wait_pg(ray, pg, None, 600, samples.append, state=state)
        self.assertEqual(state["phase"], "PG_ready_worker_lost")
        self.assertEqual(state["registered_GPU_nodes_last_observed"], 7)
        self.assertIsNone(state["pg_bundle_node_mapping_at_ready"])

    def test_dry_run_has_no_GPU_import_or_output_side_effect(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "not-created"
            result = subprocess.run([sys.executable, str(ROOT / "deploy/cscc-ray/run_qwen8_weight_node_canary.py"),
                "--output-dir", str(out), "--dry-run"], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            row = json.loads(result.stdout)
            self.assertEqual(row["status"], "dry_run_no_cluster_or_GPU_contact")
            self.assertFalse(row["formal_ready"])
            self.assertIsNone(row["model_checkpoint"])
            self.assertFalse(out.exists())

    def test_source_pair_is_selected_from_current_verified_hosts_not_fixed_node_ids(self):
        rows = [dict(host_identity_verified=True, physical_host_id="host-" + str(i % 3),
            pod_uid="uid-" + str(i), kubernetes_node_name="node-" + str(i % 3), GPU_capacity=1)
            for i in range(8)]
        source, protected = driver.choose_roles(rows, "cross_host")
        self.assertNotEqual(rows[source[0]]["physical_host_id"], rows[source[1]]["physical_host_id"])
        self.assertFalse(set(source) & set(protected))
        for row in rows: row["physical_host_id"] = "same-host"
        with self.assertRaisesRegex(RuntimeError, "only_one_verified_host"): driver.choose_roles(rows, "cross_host")
        rows[0]["host_identity_verified"] = False
        with self.assertRaises(RuntimeError): driver.choose_roles(rows, "cross_host")
        self.assertEqual(driver.choose_roles(rows, "topology_agnostic"), ((0, 1), (2, 3)))

    def test_peer_edges_never_upgrade_unknown_hosts_to_cross_host_success(self):
        specs, report, evidence = fixture()
        plan = build(specs, report, evidence)
        rows = [dict(owner=w["owner"], ray_node_id=w["ray_node_id"]) for w in evidence["workers"]]
        edges = driver.peer_edges(plan, rows)
        self.assertTrue(edges)
        self.assertTrue(all(e["source_Ray_node"] != e["target_Ray_node"] for e in edges))
        self.assertFalse(any(e["verified_cross_host"] for e in edges))
        for i, row in enumerate(rows): row.update(physical_host_id="host-" + str(i % 2), host_identity_verified=True)
        self.assertTrue(any(e["verified_cross_host"] for e in driver.peer_edges(plan, rows)))

    def test_fresh_pool_evidence_cannot_use_dead_node_or_an_old_epoch(self):
        rows = [dict(owner=str(i), ray_node_id=str(i), gpu_uuid="GPU-" + str(i), stage_budget_bytes=100) for i in range(8)]
        resources = {"nodes": [dict(NodeID=str(i), Alive=True, Resources={"CPU": 4, "GPU": 1}) for i in range(8)]}
        evidence = driver.pool_evidence(rows, resources, (0, 1), (2, 3), "new")
        self.assertEqual(evidence["topology_epoch"], "new")
        self.assertEqual(evidence["workers"][2]["instance_id"], "protected-sentinel-only")
        self.assertIsNone(evidence["workers"][7]["physical_host_identity"])
        resources["nodes"][3]["Alive"] = False
        with self.assertRaisesRegex(RuntimeError, "no_longer_alive"):
            driver.pool_evidence(rows, resources, (0, 1), (2, 3), "new")

    def test_one_registration_PG_budget_and_no_hidden_actor_or_retry(self):
        snapshots, waits = [], []
        clock = [0.0]
        ray = NS(nodes=lambda: [], cluster_resources=lambda: {}, available_resources=lambda: {},
            is_initialized=lambda: True,
            util=NS(placement_group_table=lambda _: {"state": "PENDING"}),
            wait=lambda refs, timeout: (waits.append(timeout), clock.__setitem__(0, clock[0] + timeout), ([], refs))[-1])
        pg = NS(ready=lambda: "one-reference")
        state = {}
        with patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]):
            with self.assertRaisesRegex(TimeoutError, "worker_registration_wait_limit_reached:registered_GPU_nodes=0"):
                driver.wait_pg(ray, pg, 5, 5, snapshots.append, state=state)
        self.assertEqual([t for t in waits if t > 0], [5])
        self.assertEqual(snapshots[0]["PG"]["state"], "PENDING")
        self.assertTrue(state["worker_registration_timeout"])

    def test_cleanup_observes_actor_death_and_removes_only_owned_PG(self):
        class Died(Exception): pass
        events = []
        actor = NS(ping=NS(remote=lambda: "ref"))
        def get(*args, **kwargs): raise Died()
        ray = NS(kill=lambda a, **kw: events.append(("kill", a)), get=get,
            exceptions=NS(RayActorError=Died), util=NS(remove_placement_group=lambda p: events.append(("remove", p)),
            placement_group_table=lambda p: {"state": "REMOVED"}))
        result = driver.cleanup(ray, [actor], "owned-PG")
        self.assertEqual(result["actor_death_observed"], 1)
        self.assertTrue(result["PG_removal_acknowledged"])
        self.assertFalse(result["errors"])
        self.assertEqual(result["actor_cleanup"][0]["last_observation"], "RayActorError")
        self.assertEqual(events, [("kill", actor), ("remove", "owned-PG")])

    def test_cleanup_rechecks_an_actor_that_responds_once_after_kill(self):
        class Died(Exception): pass
        probes, events = [0], []
        actor = NS(ping=NS(remote=lambda: "ref"))
        def get(*args, **kwargs):
            probes[0] += 1
            if probes[0] == 1:
                return True
            raise Died()
        ray = NS(kill=lambda a, **kw: events.append("kill"), get=get,
            exceptions=NS(RayActorError=Died), util=NS(remove_placement_group=lambda p: events.append("remove"),
            placement_group_table=lambda p: {"state": "REMOVED"}))
        result = driver.cleanup(ray, [actor], "owned-PG", [dict(actor_id="actor-7", ray_node_id="node-7", role="target")],
            actor_wait_s=2)
        self.assertEqual(result["actor_death_observed"], 1)
        self.assertEqual(result["actor_cleanup"][0]["probes"], 2)
        self.assertEqual(result["actor_cleanup"][0]["actor_id"], "actor-7")
        self.assertEqual(result["actor_cleanup"][0]["ray_node_id"], "node-7")
        self.assertEqual(result["actor_cleanup"][0]["role"], "target")
        self.assertEqual(result["errors"], [])
        self.assertEqual(events, ["kill", "remove"])

    def test_cleanup_does_not_hide_unconfirmed_actor_death(self):
        class Died(Exception): pass
        actor = NS(ping=NS(remote=lambda: "ref"))
        ray = NS(kill=lambda a, **kw: None, get=lambda *a, **kw: True,
            exceptions=NS(RayActorError=Died), util=NS(remove_placement_group=lambda p: None,
            placement_group_table=lambda p: {"state": "REMOVED"}))
        result = driver.cleanup(ray, [actor], "owned-PG", [dict(actor_id="actor-7", role="target")],
            actor_wait_s=0.01, post_pg_actor_wait_s=0)
        self.assertEqual(result["actor_death_observed"], 0)
        self.assertTrue(any("owned_actor_still_alive:rank=0:actor_id=actor-7" in e for e in result["errors"]))
        self.assertTrue(result["PG_removal_acknowledged"])

    def test_cleanup_rechecks_actor_after_pg_removal(self):
        class Died(Exception): pass
        removed = [False]
        actor = NS(ping=NS(remote=lambda: "ref"))
        def get(*args, **kwargs):
            if removed[0]:
                raise Died()
            return True
        ray = NS(kill=lambda a, **kw: None, get=get,
            exceptions=NS(RayActorError=Died), util=NS(remove_placement_group=lambda p: removed.__setitem__(0, True),
            placement_group_table=lambda p: {"state": "REMOVED"}))
        result = driver.cleanup(ray, [actor], "owned-PG", actor_wait_s=0.01, post_pg_actor_wait_s=1)
        self.assertEqual(result["actor_death_observed"], 1)
        self.assertEqual(result["actor_cleanup"][0]["last_observation"], "RayActorError_after_PG_removal")
        self.assertEqual(result["errors"], [])

    def test_cleanup_roles_allow_source_target_overlap_and_idle_reserves(self):
        rows = [dict(owner=f"owner-{i}") for i in range(8)]
        roles = [driver.actor_role(i, row, (0, 1), (2, 3),
            {"owner-0", "owner-1", "owner-4", "owner-5"}) for i, row in enumerate(rows)]
        self.assertEqual(roles, ["source_and_target", "source_and_target", "sentinel", "sentinel",
            "target", "target", "reserved_idle", "reserved_idle"])

    def test_cross_host_claim_requires_completed_peer_receipt(self):
        rows = [dict(owner="source", ray_node_id="node-a", physical_host_id="host-a", host_identity_verified=True),
                dict(owner="target", ray_node_id="node-b", physical_host_id="host-b", host_identity_verified=True)]
        planned = [dict(source_owner="source", target_owner="target", verified_cross_host=True)]
        self.assertEqual(driver.received_peer_edges(planned, rows, []), [])
        result = [dict(owner="target", local_receipts=[dict(mode="peer", source_owner="source",
            target=dict(owner="target", shard=dict(nbytes=64)))])]
        observed = driver.received_peer_edges(planned, rows, result)
        self.assertEqual(observed[0]["receipt_bytes"], 64)
        self.assertTrue(observed[0]["verified_cross_host"])
        rows[0]["host_identity_verified"] = False
        self.assertFalse(driver.received_peer_edges(planned, rows, result)[0]["verified_cross_host"])
        result[0]["local_receipts"][0]["source_owner"] = "unplanned"
        with self.assertRaisesRegex(RuntimeError, "peer_receipt_not_in_transition_plan"):
            driver.received_peer_edges(planned, rows, result)

    def test_payload_is_isolated_hash_verified_and_stdlib_dry_runnable(self):
        path = ROOT / "scripts/package_qwen8_weight_canary.py"
        spec = importlib.util.spec_from_file_location("weight_canary_package_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "payload.tar.gz"
            report = module.package(output)
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), report["sha256"])
            extracted = Path(tmp) / "unpacked"
            extracted.mkdir()
            with tarfile.open(output) as archive:
                self.assertFalse(any(m.issym() or m.islnk() or m.name.startswith("/") or ".." in Path(m.name).parts for m in archive))
                archive.extractall(extracted, filter="data")
            manifest = json.loads((extracted / "payload-manifest.json").read_text())
            self.assertEqual(manifest["canary_revision"], "r6_cleanup_and_cross_host_evidence")
            self.assertIsNone(manifest["worker_registration_default_max_wait_s"])
            self.assertEqual(manifest["pg_ready_timeout_s"], 600)
            for name, expected in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((extracted / name).read_bytes()).hexdigest(), expected)
                ast.parse((extracted / name).read_text(), filename=name)
            for name in ("sllm/__init__.py", "sllm/spot/__init__.py"):
                self.assertNotIn("import", (extracted / name).read_text())
            result = subprocess.run([sys.executable, "-S", "run_qwen8_weight_node_canary.py", "--output-dir", "unused", "--dry-run"],
                cwd=extracted, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertFalse((extracted / "unused").exists())
            self.assertFalse(manifest["formal_ready"])

    def test_non_shared_output_stops_before_ray_init_or_GPU_demand(self):
        spec = importlib.util.spec_from_file_location("mock_storage_package", ROOT / "scripts/package_qwen8_weight_canary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "packet.tar.gz"
            module.package(archive)
            root = Path(tmp) / "packet"
            root.mkdir()
            with tarfile.open(archive) as source:
                source.extractall(root, filter="data")
            output = Path(tmp) / "result"
            with patch.object(driver, "__file__", str(root / "run_qwen8_weight_node_canary.py")), \
                    patch.object(driver.diagnostics, "storage_evidence", return_value=dict(
                        documented_personal_storage_path=False, dedicated_personal_storage_mount=False)), \
                    redirect_stdout(io.StringIO()):
                code = driver.main(["--output-dir", str(output)])
            state = json.loads((output / "weight-node-state.json").read_text())
            self.assertEqual(code, 2)
            self.assertIn("no_GPU_request", state["error"])
            self.assertNotIn("resources_before_reservation", state)
            self.assertEqual(json.loads((output / "failure-summary.json").read_text())
                ["owned_resource_cleanup"]["status"], "Ray_not_initialized")

    def test_entire_driver_orchestration_with_mock_Ray_and_CPU_transport(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("CPU torch is not installed in this local environment")
        # This deliberately mocks runtime identities and transport labels to test
        # controller sequencing. It is NOT included as native GPU evidence.
        from test_qwen8_weight_stage import fixture as buffers
        from test_qwen8_weight_endpoint import endpoint
        parts = buffers()
        class ActorDied(Exception): pass
        class Ref:
            def __init__(self, call): self.call = call
        class CPUActor:
            def __init__(self, index): self.index, self.endpoints = index, {}
            def identity(self, epoch, rank):
                owner = "owner-" + str(self.index)
                return dict(topology_epoch=epoch, rank=rank, evidence_stage="weight_actor",
                    ray_node_id="ray-node-" + str(self.index), actor_id="actor-" + owner,
                    placement_group_id="owned-PG", owner=owner, gpu_uuid="GPU-" + str(self.index),
                    full_physical_gpu_verified=True, gpu_resource_request=1, stage_budget_bytes=256 * 1024 * 1024,
                    sentinel_digest="sentinel-" + str(self.index),
                    nixl_import_available=True, packages={"ray": "2.58.0", "torch": "2.9.0+cpu"},
                    endpoint_phases={k: v.phase for k, v in self.endpoints.items()})
            def seed_source(self, tx, rank): return self.source_inventory()
            def source_inventory(self): return copy.deepcopy(parts[1]["workers"][self.index])
            def bind(self, role, transition, evidence, report):
                value, _ = endpoint(parts, "owner-" + str(self.index), role)
                self.endpoints[role] = value
                return value.bind(transition, evidence, report)
            def control(self, role, action, binding, *args):
                value = getattr(self.endpoints[role], action)(binding, *args)
                if action == "stage": value["transport_scope"] = "CUDA_NIXL_UCX"  # mock label only
                return value
            def ping(self): return True
        class Wire:
            def __init__(self, index): self.value, self.dead = CPUActor(index), False
            def __getattr__(self, name):
                def call(*args):
                    def resolve():
                        if self.dead: raise ActorDied()
                        return getattr(self.value, name)(*args)
                    return Ref(resolve)
                return NS(remote=call)
        class Factory:
            def options(self, **kwargs):
                self.index = kwargs["scheduling_strategy"]["placement_group_bundle_index"]
                return self
            def remote(self): return Wire(self.index)
        table = dict(state="CREATED", placement_group_id="owned-PG",
            bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(8)},
            bundles_to_node_id={str(i): "ray-node-" + str(i) for i in range(8)})
        pg = NS(ready=lambda: Ref(lambda: True))
        ray = ModuleType("ray")
        ray.__version__ = "2.58.0"
        ray.init = lambda **kw: None
        ray.is_initialized = lambda: True
        ray.nodes = lambda: [dict(NodeID="ray-node-" + str(i), Alive=True, Resources={"CPU": 4, "GPU": 1}) for i in range(8)]
        ray.cluster_resources = ray.available_resources = lambda: {"CPU": 32, "GPU": 8}
        ray.remote = lambda **kw: lambda cls: Factory()
        ray.get = lambda refs, **kw: [r.call() for r in refs] if isinstance(refs, list) else refs.call()
        ray.wait = lambda refs, **kw: (refs, [])
        ray.kill = lambda actor, **kw: setattr(actor, "dead", True)
        ray.shutdown = lambda: None
        ray.exceptions = NS(RayActorError=ActorDied)
        util = ModuleType("ray.util")
        pg_creations = []
        util.placement_group = lambda *args, **kw: (pg_creations.append((args, kw)), pg)[-1]
        util.placement_group_table = lambda group: table
        util.remove_placement_group = lambda group: table.update(state="REMOVED")
        ray.util = util
        scheduling = ModuleType("ray.util.scheduling_strategies")
        scheduling.PlacementGroupSchedulingStrategy = lambda **kw: kw
        spec = importlib.util.spec_from_file_location("mock_driver_package", ROOT / "scripts/package_qwen8_weight_canary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        original_protocol = driver.protocol
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "payload.tar.gz"
            module.package(archive)
            root = Path(tmp) / "packet"
            root.mkdir()
            with tarfile.open(archive) as source: source.extractall(root, filter="data")
            output = Path(tmp) / "result"
            with patch.dict(sys.modules, {"ray": ray, "ray.util": util, "ray.util.scheduling_strategies": scheduling}), \
                    patch.object(driver, "__file__", str(root / "run_qwen8_weight_node_canary.py")), \
                    patch.object(driver, "toy_specs", return_value=parts[0].required_shards), \
                    patch.object(driver.diagnostics, "storage_evidence", return_value=dict(
                        documented_personal_storage_path=True, dedicated_personal_storage_mount=True,
                        driver_write_read_verified=False)), \
                    patch.object(driver, "protocol", side_effect=lambda: dict(original_protocol(), scope="CPU_orchestration_double_not_GPU")), \
                    redirect_stdout(io.StringIO()):
                code = driver.main(["--output-dir", str(output)])
                saved = json.loads((output / "weight-node-state.json").read_text())
                self.assertEqual(code, 0, (saved.get("phase"), saved.get("error"), saved.get("traceback")))
            state = json.loads((output / "weight-node-state.json").read_text())
            self.assertEqual(state["scope"], "CPU_orchestration_double_not_GPU")
            self.assertTrue(state["storage_evidence"]["documented_personal_storage_path"])
            self.assertTrue(state["storage_evidence"]["driver_write_read_verified"])
            self.assertEqual(state["cleanup"]["actor_death_observed"], 8)
            self.assertTrue(state["cleanup"]["PG_removal_acknowledged"])
            self.assertTrue((output / "ray-node-timeline.jsonl").is_file())
            self.assertTrue((output / "ray-events.jsonl").is_file())
            self.assertEqual(json.loads((output / "failure-summary.json").read_text())
                ["owned_resource_cleanup"]["PG_removal_acknowledged"], True)
            self.assertTrue(all(state["checks"].values()))
            self.assertEqual(state["cross_host_validation"]["status"], "blocked")
            self.assertFalse(state["formal_ready"])
            self.assertEqual(len(pg_creations), 1)
            self.assertEqual(len(pg_creations[0][0][0]), 8)
            self.assertEqual(pg_creations[0][1]["strategy"], "STRICT_SPREAD")

    def test_failure_paths_create_one_pg_no_actors_and_confirm_or_disclose_cleanup(self):
        spec = importlib.util.spec_from_file_location("mock_failure_package",
            ROOT / "scripts/package_qwen8_weight_canary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for worker_count, connection_lost, expected_phase in (
            (6, False, "worker_registration_wait_limit_reached"),
            (8, False, "placement_group_ready_timeout"),
            (6, True, "ray_session_unavailable"),
        ):
            with self.subTest(workers=worker_count, connection_lost=connection_lost), tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "packet.tar.gz"
                module.package(archive)
                root = Path(tmp) / "packet"
                root.mkdir()
                with tarfile.open(archive) as source:
                    source.extractall(root, filter="data")
                clock = [0.0]
                table = dict(state="PENDING", strategy="STRICT_SPREAD",
                    bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(8)},
                    bundles_to_node_id={str(i): "" for i in range(8)})
                calls = dict(pg=0, actors=0, remove=0)
                ray = ModuleType("ray")
                ray.__version__ = "2.58.0"
                ray.init = lambda **kw: None
                ray.is_initialized = lambda: not (connection_lost and clock[0] >= 20)
                ray.shutdown = lambda: None
                ray.nodes = lambda: [dict(NodeID=f"node-{i}", Alive=True,
                    Resources={"CPU": 4, "GPU": 1}) for i in range(worker_count)]
                ray.cluster_resources = ray.available_resources = lambda: {
                    "CPU": 4 * worker_count, "GPU": worker_count}
                ray.wait = lambda refs, timeout: (clock.__setitem__(0, clock[0] + timeout), ([], refs))[-1]
                ray.remote = lambda **kw: (calls.__setitem__("actors", calls["actors"] + 1), None)[-1]
                util = ModuleType("ray.util")
                pg = NS(ready=lambda: "ready-reference")
                def make_pg(*args, **kwargs):
                    calls["pg"] += 1
                    self.assertEqual(len(args[0]), 8)
                    self.assertEqual(kwargs["strategy"], "STRICT_SPREAD")
                    return pg
                def remove_pg(_):
                    calls["remove"] += 1
                    table["state"] = "REMOVED"
                util.placement_group = make_pg
                util.placement_group_table = lambda _: table
                util.remove_placement_group = remove_pg
                ray.util = util
                scheduling = ModuleType("ray.util.scheduling_strategies")
                scheduling.PlacementGroupSchedulingStrategy = lambda **kw: kw
                output = Path(tmp) / "result"
                with patch.dict(sys.modules, {"ray": ray, "ray.util": util,
                        "ray.util.scheduling_strategies": scheduling}), \
                        patch.object(driver, "__file__", str(root / "run_qwen8_weight_node_canary.py")), \
                        patch.object(driver.diagnostics, "storage_evidence", return_value=dict(
                            documented_personal_storage_path=True,
                            dedicated_personal_storage_mount=True)), \
                        patch.object(driver.time, "monotonic", side_effect=lambda: clock[0]), \
                        redirect_stdout(io.StringIO()):
                    code = driver.main(["--output-dir", str(output),
                        "--worker-registration-max-wait-s", "20", "--gpu-wait-timeout-s", "20"])
                state = json.loads((output / "weight-node-state.json").read_text())
                summary = json.loads((output / "failure-summary.json").read_text())
                self.assertEqual(code, 2)
                self.assertEqual(calls["pg"], 1)
                self.assertEqual(calls["actors"], 0)
                self.assertEqual(state["phase"], expected_phase)
                if connection_lost:
                    self.assertEqual(summary["stop_reason"], "ray_driver_disconnected")
                else:
                    self.assertEqual(summary["timeout_stage"], "worker_registration" if worker_count == 6
                                     else "placement_group_ready")
                self.assertTrue((output / "ray-node-timeline.jsonl").stat().st_size)
                if connection_lost:
                    self.assertEqual(state["status"], "cleanup_unconfirmed")
                    self.assertFalse(state["cleanup"]["PG_removal_acknowledged"])
                    self.assertFalse(state["cleanup_confirmed"])
                    self.assertEqual(calls["remove"], 0)
                else:
                    self.assertTrue(state["cleanup"]["PG_removal_acknowledged"])
                    self.assertTrue(state["cleanup_confirmed"])
                    self.assertEqual(calls["remove"], 1)

    def test_main_signal_cancellation_persists_reason_and_owned_pg_cleanup(self):
        spec = importlib.util.spec_from_file_location("mock_cancel_package",
            ROOT / "scripts/package_qwen8_weight_canary.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for signum in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(signum=signum), tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "packet.tar.gz"
                module.package(archive)
                root = Path(tmp) / "packet"
                root.mkdir()
                with tarfile.open(archive) as source:
                    source.extractall(root, filter="data")
                table = dict(state="PENDING", strategy="STRICT_SPREAD",
                    bundles={str(i): {"CPU": 1, "GPU": 1} for i in range(8)},
                    bundles_to_node_id={str(i): "" for i in range(8)})
                calls = dict(pg=0, remove=0, actors=0)
                ray = ModuleType("ray")
                ray.__version__ = "2.58.0"
                ray.init = lambda **kw: None
                ray.is_initialized = lambda: True
                ray.shutdown = lambda: None
                ray.nodes = lambda: [dict(NodeID=f"node-{i}", Alive=True,
                    Resources={"CPU": 4, "GPU": 1}) for i in range(5)]
                ray.cluster_resources = ray.available_resources = lambda: {"CPU": 20, "GPU": 5}
                def interrupt_wait(refs, timeout):
                    signal.getsignal(signum)(signum, None)
                ray.wait = interrupt_wait
                ray.remote = lambda **kw: (calls.__setitem__("actors", calls["actors"] + 1), None)[-1]
                util = ModuleType("ray.util")
                pg = NS(ready=lambda: "one-reference")
                util.placement_group = lambda *a, **k: (calls.__setitem__("pg", calls["pg"] + 1), pg)[-1]
                util.placement_group_table = lambda _: table
                def remove_pg(_):
                    calls["remove"] += 1
                    table["state"] = "REMOVED"
                util.remove_placement_group = remove_pg
                ray.util = util
                scheduling = ModuleType("ray.util.scheduling_strategies")
                scheduling.PlacementGroupSchedulingStrategy = lambda **kw: kw
                output = Path(tmp) / "result"
                with patch.dict(sys.modules, {"ray": ray, "ray.util": util,
                        "ray.util.scheduling_strategies": scheduling}), \
                        patch.object(driver, "__file__", str(root / "run_qwen8_weight_node_canary.py")), \
                        patch.object(driver.diagnostics, "storage_evidence", return_value=dict(
                            documented_personal_storage_path=True, dedicated_personal_storage_mount=True)), \
                        redirect_stdout(io.StringIO()):
                    code = driver.main(["--output-dir", str(output)])
                state = json.loads((output / "weight-node-state.json").read_text())
                summary = json.loads((output / "failure-summary.json").read_text())
                self.assertEqual(code, 2)
                self.assertEqual(state["status"], "cancelled")
                self.assertEqual(state["phase"], "cancelled")
                self.assertIn(signal.Signals(signum).name, state["stop_reason"])
                self.assertEqual(summary["stop_reason"], state["stop_reason"])
                self.assertTrue(state["cleanup_confirmed"])
                self.assertEqual(calls, dict(pg=1, remove=1, actors=0))
                self.assertTrue((output / "ray-node-timeline.jsonl").stat().st_size)


if __name__ == "__main__":
    unittest.main()
