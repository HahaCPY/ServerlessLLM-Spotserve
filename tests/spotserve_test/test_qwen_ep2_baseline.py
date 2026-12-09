"""CPU-only EP2 baseline orchestration tests, never model/GPU evidence."""

import contextlib
import hashlib
import importlib.util
import io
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
DEPLOY = ROOT / "deploy/cscc-ray"
# Payload imports are intentionally local and have no torch/ray top-level load.
sys.path.insert(0, str(DEPLOY))
sys.path.insert(0, str(ROOT / "scripts"))
import run_qwen_ep2_baseline as runner
import qwen_ep2_baseline_runtime as runtime
from fixed_history_logits import token_digest
from scripts.package_qwen_ep2_baseline import package


def measurements(vocab=4, signature="b" * 64):
    cases = dict(prompt=[1, 2], continuation16=[1, 2] + [0] * 16)
    rows = []
    for case, prefix in cases.items():
        for repeat in (0, 1):
            rows.append(dict(case_id=case, prefix_digest=token_digest(prefix),
                prefix_tokens=len(prefix), vocab_size=vocab, ep_size=2, repeat=repeat,
                model_metadata_signature=signature, history_kind="recomputed_token_prefix",
                logprobs_mode="raw_logits", historical_KV_verified=False,
                formal_ready=False, logits=[0., 1., 2., 3.], chosen_token=3))
    return dict(cases=cases, measurements=rows)


class WaitTests(unittest.TestCase):
    def simulate(self, registration=1300, ready_at=1310, cap=None, lost=False, disconnected=False):
        clock = NS(now=0.)
        calls, saves, samples = [], [], []
        state = {}

        def sample(ray, pg, elapsed):
            count = 2 if clock.now >= registration else 1
            if lost and clock.now >= registration + 10:
                count = 1
            return dict(timestamp_utc="now", elapsed_s=elapsed,
                nodes=None if disconnected else [dict(node_id=f"n{i}", alive=True,
                    CPU_total=4, GPU_total=1) for i in range(count)],
                placement_group_state="CREATED" if ready_at is not None and clock.now >= ready_at else "PENDING",
                bundle_allocations=[dict(bundle_index=i, assigned=True, ray_node_id=f"n{i}",
                    resources={"CPU": 1, "GPU": 1}) for i in range(2)],
                registered_GPU_nodes=count, available_GPU_resources=0,
                observation_errors={})

        def wait(refs, timeout):
            clock.now += timeout
            return (refs, []) if ready_at is not None and clock.now >= ready_at else ([], refs)

        ray = NS(is_initialized=lambda: True, wait=wait, get=lambda *args, **kwargs: None)
        recorder = NS(observe=lambda s, ray: samples.append(dict(s)),
            success=lambda s: calls.append("success"), event=lambda *args: calls.append(args),
            _save=lambda *args: calls.append(args))
        pg = NS(ready=lambda: calls.append("ready_ref") or "ref")
        error = None
        with patch.object(runtime.diagnostics, "safe_snapshot", side_effect=sample):
            try:
                runtime.wait_ready(ray, pg, state, lambda: saves.append(dict(state)), recorder,
                    worker_max_wait_s=cap, clock=lambda: clock.now)
            except (RuntimeError, TimeoutError) as exc:
                error = str(exc)
        return state, calls, saves, samples, clock.now, error

    def test_workers_after_1200s_continue_and_reserved_GPUs_are_not_missing_workers(self):
        state, calls, saves, samples, elapsed, error = self.simulate()
        self.assertIsNone(error)
        self.assertEqual(elapsed, 1310)
        self.assertEqual(calls.count("ready_ref"), 1)
        self.assertEqual(state["worker_registration_elapsed_s"], 1300)
        self.assertEqual(state["pg_ready_wait_elapsed_s"], 10)
        self.assertGreater(len(samples), 120)
        self.assertEqual(len(state["pg_bundle_node_mapping_at_ready"]), 2)

    def test_worker_cap_is_explicit_and_no_PG_or_actor_is_created_by_wait(self):
        state, calls, saves, samples, elapsed, error = self.simulate(registration=9999, cap=40)
        self.assertEqual(elapsed, 40)
        self.assertEqual(error, "worker_registration_wait_limit_reached")
        self.assertEqual(state["last_snapshot"]["registered_GPU_nodes"], 1)

    def test_PG_deadline_starts_at_registration_and_is_600s(self):
        state, calls, saves, samples, elapsed, error = self.simulate(registration=30, ready_at=None)
        self.assertEqual(elapsed, 630)
        self.assertEqual(error, "placement_group_ready_timeout")
        self.assertEqual(state["pg_ready_wait_elapsed_s"], 600)

    def test_early_PG_ready_requires_both_workers_and_valid_mapping(self):
        state, calls, saves, samples, elapsed, error = self.simulate(registration=20, ready_at=20)
        self.assertIsNone(error)
        self.assertEqual(elapsed, 20)

    def test_worker_loss_does_not_reset_PG_deadline(self):
        state, calls, saves, samples, elapsed, error = self.simulate(registration=20, ready_at=None, lost=True)
        self.assertEqual(elapsed, 620)
        self.assertEqual(error, "placement_group_ready_timeout")

    def test_three_failed_node_observations_stop_and_save(self):
        state, calls, saves, samples, elapsed, error = self.simulate(disconnected=True)
        self.assertEqual(error, "ray_session_or_node_observation_unavailable")
        self.assertEqual(len(samples), 3)
        self.assertTrue(saves)

    def test_fresh_worker_validation_rejects_lost_node(self):
        with patch.object(runtime.diagnostics, "safe_snapshot", return_value={
                "placement_group_state": "CREATED", "nodes": [], "bundle_allocations": []}):
            with self.assertRaisesRegex(RuntimeError, "worker_changed"):
                runtime.verify_ready(None, None, {0: "n0", 1: "n1"})


class ActorError(RuntimeError):
    pass


class Ref:
    def __init__(self, callback):
        self.callback = callback


class FakeRay:
    def __init__(self, fault=None):
        self.fault, self.events, self.groups, self.named = fault, [], {}, {}
        self.initialized = False
        self.exceptions = NS(RayActorError=ActorError)
        self.util = NS(placement_group=self.create_pg, placement_group_table=self.table,
            remove_placement_group=self.remove_pg,
            get_placement_group=lambda name: self.groups[name])

    def init(self, **kwargs):
        assert kwargs["address"] == "auto"
        self.initialized = True
        self.events.append("init_auto")

    def is_initialized(self):
        return self.initialized

    def nodes(self):
        rows = [dict(NodeID="head", Alive=True, Resources={"node:__internal_head__": 1})]
        for i in range(2):
            if self.fault == "worker_lost" and "measure" in self.events and i == 1:
                continue
            rows.append(dict(NodeID=f"node{i}", Alive=True, Resources={"CPU": 4, "GPU": 1}))
        return rows

    def cluster_resources(self):
        return {"GPU": 2, "CPU": 8}

    def available_resources(self):
        return {"GPU": 1 if self.fault == "conflict" else 2}

    def create_pg(self, bundles, **kwargs):
        self.events.append("create_initial_PG")
        assert len(bundles) == 2 and kwargs["strategy"] == "STRICT_SPREAD"
        group = NS(name=kwargs["name"], state="CREATED", ready=lambda: Ref(lambda: True))
        self.groups[group.name] = group
        return group

    def table(self, pg=None):
        if pg is None:
            return {name: self.table(group) for name, group in self.groups.items()}
        return dict(state=pg.state, placement_group_id=pg.name,
            bundles={i: {"CPU": 1, "GPU": 1} for i in range(2)},
            bundles_to_node_id={i: f"node{i}" for i in range(2)})

    def remove_pg(self, pg):
        self.events.append("remove_PG")
        pg.state = "REMOVED"

    def get(self, ref, **kwargs):
        if isinstance(ref, list):
            return [self.get(r, **kwargs) for r in ref]
        return ref.callback() if isinstance(ref, Ref) else ref

    def wait(self, refs, **kwargs):
        return refs, []

    def kill(self, actor, **kwargs):
        actor.dead = True
        self.events.append("kill_" + actor.label)

    def get_actor(self, name, namespace):
        if name not in self.named:
            raise ValueError("absent")
        return self.named[name]

    def remote(self, *args, **options):
        def wrap(cls):
            return Remote(self, cls.__name__, options)
        return wrap(args[0]) if args else wrap

    def shutdown(self):
        self.events.append("ray_shutdown")
        self.initialized = False


class Remote:
    def __init__(self, ray, label, options):
        self.ray, self.label, self.settings = ray, label, options

    def options(self, **kwargs):
        return Remote(self.ray, self.label, {**self.settings, **kwargs})

    def remote(self, *args):
        if self.label == "Frontend":
            assert all(g.state == "REMOVED" for g in self.ray.groups.values())
            assert self.settings["runtime_env"]["env_vars"]["VLLM_ALLOW_INSECURE_SERIALIZATION"] == "0"
        self.ray.events.append("create_" + self.label)
        return Actor(self.ray, self.label, args)


class Actor:
    def __init__(self, ray, label, args=()):
        self.ray, self.label, self.args, self.dead = ray, label, args, False
        self._actor_id = label + str(len(ray.events))
        self.__ray_ready__ = NS(remote=lambda: Ref(self.ready))
        self.inspect = NS(remote=lambda *a: Ref(lambda: self.inspect_worker(*a)))
        self.ping = NS(remote=lambda: Ref(lambda: True))
        self.start = NS(remote=lambda *a: Ref(lambda: self.start_engine(*a)))
        self.topology = NS(remote=lambda *a: Ref(lambda: self.engine_topology(*a)))
        self.output_compat = NS(remote=lambda mode: Ref(lambda: self.export_compat(mode)))
        self.measure = NS(remote=lambda *a: Ref(self.measure_engine))
        self.shutdown = NS(remote=lambda: Ref(lambda: ray.events.append("frontend_shutdown")))

    def ready(self):
        if self.dead:
            raise ActorError("dead")
        return True

    def identity(self, epoch, rank, stage, pgid):
        return dict(node_id=f"node{rank}", ray_node_id=f"node{rank}", gpu_uuid=f"gpu{rank}",
            ip=f"ip{rank}", topology_epoch=epoch, rank=rank, evidence_stage=stage,
            actor_id=f"{stage}{rank}", placement_group_id=pgid, bundle_index=rank,
            gpu_resource_request=1, full_physical_gpu_verified=True, pod_uid=None,
            kubernetes_node_name=None)

    def inspect_worker(self, model, signature, epoch, rank, output, nonce):
        if self.ray.fault == "probe_failure":
            raise RuntimeError("injected_probe_failure")
        if self.ray.fault != "storage_mismatch":
            (Path(output) / f"worker-storage-{rank}.json").write_text(json.dumps(dict(nonce=nonce, rank=rank)))
        pgid = next(iter(self.ray.groups))
        return self.identity(epoch, rank, "pg_probe", pgid)

    def start_engine(self, model, ips, vocab):
        self.ray.events.append("start_EP2")
        assert len(ips) == 2
        output, namespace = self.args
        names, groups = [], []
        for i in range(2):
            name = f"{namespace}-core-{i}"
            names.append(name)
            self.ray.named[name] = Actor(self.ray, "core")
            pg_name = f"{namespace}-dp_rank_{i}"
            groups.append(pg_name)
            self.ray.groups[pg_name] = NS(name=pg_name, state="CREATED")
        (Path(output) / "owned-resources.json").write_text(json.dumps(dict(
            namespace=namespace, actors=names, placement_groups=groups)))
        if self.ray.fault == "startup_failure":
            raise TimeoutError("injected_startup_timeout")
        if self.ray.fault in ("SIGTERM", "SIGINT"):
            signum = getattr(signal, self.ray.fault)
            signal.getsignal(signum)(signum, None)
        return {"engine_ready": True, "ep_size": 2}

    def engine_topology(self, epoch):
        if self.ray.fault == "topology_rpc_failure":
            raise TypeError("injected_topology_RPC_failure")
        return dict(ranks=[self.identity(epoch, i, "engine", f"native{i}") for i in range(2)],
                    placement_groups=[])

    def measure_engine(self):
        self.ray.events.append("measure")
        if self.ray.fault == "inference_failure":
            raise RuntimeError("injected_inference_failure")
        row = measurements()
        if self.ray.fault == "repeat_failure":
            row["measurements"][1].update(logits=[0., 5., 2., 3.], chosen_token=1)
        return row

    def export_compat(self, mode):
        self.ray.events.append("export_" + mode)
        if self.ray.fault == "export_install_failure":
            raise RuntimeError("injected_export_install_failure")
        count = 4 if mode == "status" and self.ray.fault != "export_not_observed" else 0
        return [dict(rank=i, installed=True, successful_exports=count if i == 0 else 0)
                for i in range(2)]


class LifecycleTests(unittest.TestCase):
    def run_job(self, fault=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            ray = FakeRay(fault)
            signature = "b" * 64
            metadata = dict(metadata_signature=signature, geometry={"vocab_size": 4}, tensor_bytes=1234)
            scheduling = NS(NodeAffinitySchedulingStrategy=lambda **kw: kw,
                            PlacementGroupSchedulingStrategy=lambda **kw: kw)
            with patch.dict(sys.modules, {"ray": ray, "ray.util.scheduling_strategies": scheduling}), \
                    patch.object(runner, "PERSONAL_RESULTS", Path(tmp)), \
                    patch.object(runner, "load_metadata", return_value=metadata), \
                    patch.object(runner, "fixed_prompt", return_value=[1, 2]), \
                    patch("inspect_qwen_numerics_model.inspect_model", return_value=metadata), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--metadata-report", "/saved", "--output-dir", tmp + "/run", *extra])
            state = json.loads((Path(tmp) / "run/qwen-ep2-baseline-state.json").read_text())
            timeline = (Path(tmp) / "run/ray-node-timeline.jsonl").read_text()
            return code, state, ray.events, timeline

    def test_one_EP2_load_two_probe_actors_no_overlapping_GPU_demand_and_verified_cleanup(self):
        code, state, events, timeline = self.run_job()
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], runner.PASS)
        self.assertEqual(events.count("create_initial_PG"), 1)
        self.assertEqual(events.count("create_Probe"), 2)
        self.assertEqual(events.count("start_EP2"), 1)
        self.assertLess(events.index("remove_PG"), events.index("start_EP2"))
        self.assertEqual(state["native_cleanup"]["actors"]["actor_death_observed"], 2)
        self.assertEqual(state["frontend_cleanup"]["actor_death_observed"], 1)
        self.assertTrue(state["cleanup_confirmed"])
        self.assertFalse(state["weight_migration_verified"])
        self.assertFalse(state["formal_ready"])
        self.assertIn("registered_GPU_nodes", timeline)

    def test_head_mismatch_stops_before_PG_and_engine(self):
        code, state, events, _ = self.run_job(extra=["--expected-head-node-id", "other"])
        self.assertEqual(code, 2)
        self.assertNotIn("create_initial_PG", events)

    def test_other_GPU_use_stops_without_interfering(self):
        code, state, events, _ = self.run_job("conflict")
        self.assertEqual(code, 2)
        self.assertNotIn("create_initial_PG", events)

    def test_probe_failure_cleans_PG_without_model_load(self):
        code, state, events, _ = self.run_job("probe_failure")
        self.assertEqual(code, 2)
        self.assertNotIn("start_EP2", events)
        self.assertEqual(state["probes_cleanup"]["actor_death_observed"], 2)
        self.assertTrue(state["initial_PG_cleanup"]["acknowledged_removed"])

    def test_nonshared_storage_fails_before_model_load(self):
        code, state, events, _ = self.run_job("storage_mismatch")
        self.assertEqual(code, 2)
        self.assertNotIn("start_EP2", events)
        self.assertTrue(state["cleanup_confirmed"])

    def test_startup_failure_cleans_partially_created_native_resources(self):
        code, state, events, _ = self.run_job("startup_failure")
        self.assertEqual(code, 2)
        self.assertIn("injected_startup_timeout", state["error"])
        self.assertEqual(state["native_cleanup"]["actors"]["actor_death_observed"], 2)
        self.assertTrue(state["cleanup_confirmed"])

    def test_inference_failure_does_not_reload_engine(self):
        code, state, events, _ = self.run_job("inference_failure")
        self.assertEqual(code, 2)
        self.assertEqual(events.count("start_EP2"), 1)
        self.assertFalse(state["fixed_prefix_inference_verified"])
        self.assertTrue(state["cleanup_confirmed"])

    def test_repeated_chosen_token_mismatch_is_not_success(self):
        code, state, events, _ = self.run_job("repeat_failure")
        self.assertEqual(code, 2)
        self.assertIn("repeatability_failed", state["error"])

    def test_worker_disappearing_after_inference_blocks_result(self):
        code, state, events, _ = self.run_job("worker_lost")
        self.assertEqual(code, 2)
        self.assertIn("resource_topology_changed", state["error"])

    def test_topology_RPC_failure_preserves_successful_load_and_correct_failure_phase(self):
        code, state, events, _ = self.run_job("topology_rpc_failure")
        self.assertEqual(code, 2)
        self.assertTrue(state["native_model_load_verified"])
        self.assertEqual(state["failure_phase"], "EP2_engine_topology_before")
        self.assertFalse(state["fixed_prefix_inference_verified"])
        self.assertTrue(state["cleanup_confirmed"])
        self.assertNotIn("measure", events)

    def test_export_guard_installed_before_requests_and_audited_after_without_extra_load(self):
        code, state, events, _ = self.run_job()
        self.assertEqual(code, 0)
        self.assertLess(events.index("export_install"), events.index("measure"))
        self.assertGreater(events.index("export_status"), events.index("measure"))
        self.assertEqual(events.count("export_install"), 1)
        self.assertEqual(events.count("start_EP2"), 1)
        self.assertEqual(sum(r["successful_exports"] for r in state["output_export_after"]), 4)

    def test_export_install_failure_cleans_without_inference(self):
        code, state, events, _ = self.run_job("export_install_failure")
        self.assertEqual(code, 2)
        self.assertEqual(state["failure_phase"], "EP2_output_export_compatibility")
        self.assertNotIn("measure", events)
        self.assertTrue(state["cleanup_confirmed"])

    def test_missing_export_counters_cannot_be_reported_as_success(self):
        code, state, events, _ = self.run_job("export_not_observed")
        self.assertEqual(code, 2)
        self.assertIn("exports_not_observed", state["error"])
        self.assertFalse(state["fixed_prefix_inference_verified"])
        self.assertTrue(state["cleanup_confirmed"])

    def test_SIGTERM_and_SIGINT_save_reason_and_cleanup(self):
        for name in ("SIGTERM", "SIGINT"):
            with self.subTest(name=name):
                previous = signal.getsignal(getattr(signal, name))
                code, state, events, _ = self.run_job(name)
                self.assertEqual(code, 2)
                self.assertIn(name, state["stop_reason"])
                self.assertTrue(state["cleanup_confirmed"])
                self.assertEqual(signal.getsignal(getattr(signal, name)), previous)


class CleanupAndProtocolTests(unittest.TestCase):
    def test_pending_load_RPC_keeps_diagnostics_without_resubmitting(self):
        clock, observed = NS(now=0.), []
        def wait(refs, timeout):
            clock.now += timeout
            return (refs, []) if clock.now >= 35 else ([], refs)
        ray = NS(wait=wait, get=lambda *args, **kwargs: "completed")
        recorder = NS(observe=lambda sample, ray: observed.append(sample), errors=[])
        state = dict(phase="model_load")
        with patch.object(runtime.diagnostics, "safe_snapshot", return_value={}):
            result = runtime.wait_rpc(ray, "same_reference", 60, state, lambda: None,
                                     recorder, clock=lambda: clock.now)
        self.assertEqual(result, "completed")
        self.assertEqual(len(observed), 4)

    def test_RPC_deadline_and_diagnostic_failure_do_not_resubmit(self):
        clock = NS(now=0.)
        def wait(refs, timeout):
            clock.now += timeout
            return [], refs
        def broken(*args):
            raise OSError("diagnostics unavailable")
        recorder = NS(observe=broken, errors=[])
        with patch.object(runtime.diagnostics, "safe_snapshot", return_value={}), \
                self.assertRaisesRegex(TimeoutError, "RPC_timeout_no_retry"):
            runtime.wait_rpc(NS(wait=wait), "same_ref", 20, dict(phase="load"), lambda: None,
                             recorder, clock=lambda: clock.now)
        self.assertEqual(clock.now, 20)
        self.assertEqual(len(recorder.errors), 2)

    def test_cleanup_failure_prevents_pass_status(self):
        with patch.object(runner, "cleanup_native", return_value=dict(
                confirmed=False, errors=["native_actor_death_unconfirmed"], groups=[])):
            code, state, events, _ = LifecycleTests().run_job()
        self.assertEqual(code, 2)
        self.assertEqual(state["status"], "cleanup_needs_review")
        self.assertTrue(state["cleanup_unconfirmed"])

    def test_dry_run_no_Ray_model_or_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"ray": None, "torch": None}):
            path = Path(tmp) / "absent"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(["--metadata-report", "/absent", "--output-dir", str(path), "--dry-run"]), 0)
            self.assertFalse(path.exists())

    def test_nonfinite_logits_and_prefix_identity_are_rejected(self):
        row = measurements()
        row["measurements"][0]["logits"][0] = float("nan")
        with self.assertRaises(ValueError):
            runner.evaluate(row, 4, "b" * 64)
        row = measurements()
        row["measurements"][0]["prefix_digest"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "prefix_digest"):
            runner.evaluate(row, 4, "b" * 64)

    def test_kill_ack_without_observed_death_does_not_confirm_cleanup(self):
        clock = NS(now=0.)
        ray = FakeRay()
        actor = Actor(ray, "probe")
        ray.kill = lambda *args, **kwargs: None
        result = runtime.terminate_actors(ray, [actor], timeout_s=1,
            clock=lambda: clock.now, pause=lambda seconds: setattr(clock, "now", clock.now + seconds))
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["actor_death_observed"], 0)

    def test_connection_failure_is_not_actor_death(self):
        clock = NS(now=0.)
        ray = FakeRay()
        actor = Actor(ray, "probe")
        def disconnected(*args, **kwargs):
            raise ConnectionError("disconnected")
        ray.kill = disconnected
        ray.get = disconnected
        result = runtime.terminate_actors(ray, [actor], timeout_s=1,
            clock=lambda: clock.now, pause=lambda seconds: setattr(clock, "now", clock.now + seconds))
        self.assertFalse(result["confirmed"])
        self.assertEqual(result["actor_cleanup"][0]["last_observation"], "ConnectionError")

    def test_native_missing_ownership_is_unconfirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = runtime.cleanup_native(FakeRay(), tmp, "namespace")
        self.assertFalse(result["confirmed"])

    def test_foreign_ownership_never_kills_resources(self):
        ray = FakeRay()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "owned-resources.json").write_text(json.dumps(dict(namespace="foreign",
                actors=["foreign-core-0"], placement_groups=[])))
            with self.assertRaisesRegex(RuntimeError, "ownership_mismatch"):
                runtime.cleanup_native(ray, tmp, "mine")
        self.assertEqual(ray.events, [])

    def test_archive_complete_regular_files_hashes_and_compilable_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.tar.gz"
            result = package(path)
            with tarfile.open(path) as archive:
                manifest = json.load(archive.extractfile("payload-manifest.json"))
                self.assertEqual(manifest["maximum_GPU_demand"], 2)
                self.assertFalse(manifest["formal_ready"])
                for member in archive.getmembers():
                    self.assertTrue(member.isfile())
                    self.assertEqual(Path(member.name).name, member.name)
                    if member.name == "payload-manifest.json":
                        continue
                    data = archive.extractfile(member).read()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), manifest["sha256"][member.name])
                    if member.name.endswith(".py"):
                        compile(data, member.name, "exec")
                self.assertEqual(manifest["revision"], "real_qwen_EP2_baseline_r3_bf16_numpy_export")
                self.assertIn("qwen_ep2_bf16_export.py", manifest["sha256"])
                self.assertEqual(len(archive.getmembers()), 12)
            self.assertFalse(result["job_submitted"])
            with self.assertRaises(FileExistsError):
                package(path)

    def test_extracted_payload_dry_run_has_all_dependencies_without_site_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "payload.tar.gz"
            package(archive)
            target = Path(tmp) / "extracted"
            target.mkdir()
            with tarfile.open(archive) as stream:
                stream.extractall(target, filter="data")
            process = subprocess.run([sys.executable, "-S", str(target / "run_qwen_ep2_baseline.py"),
                "--metadata-report", "/absent", "--output-dir", "/absent", "--dry-run"],
                cwd=target, capture_output=True, text=True, timeout=10)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertEqual(json.loads(process.stdout)["maximum_engine_loads"], 1)


if __name__ == "__main__":
    unittest.main()
