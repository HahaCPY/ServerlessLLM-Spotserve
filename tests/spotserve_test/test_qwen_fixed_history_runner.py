"""CPU orchestration/contract tests, not native Qwen/GPU correctness evidence."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.package_qwen_numerics_preflight import package
from scripts import fixed_history_logits

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "deploy/cscc-ray/run_qwen_fixed_history_logits.py"
spec = importlib.util.spec_from_file_location("qwen_fixed_history_runner", SCRIPT)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class RunnerTests(unittest.TestCase):
    def test_dry_run_does_not_read_model_create_output_or_import_ray(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"ray": None}):
            output = Path(tmp) / "absent"
            with contextlib.redirect_stdout(io.StringIO()) as log:
                result = driver.main(["--metadata-report", "/absent", "--output-dir", str(output), "--dry-run"])
            self.assertEqual(result, 0)
            self.assertFalse(output.exists())
            row = json.loads(log.getvalue())
            self.assertEqual(row["maximum_engine_loads"], 2)
            self.assertEqual(row["ep_order"], [2, 4])
            self.assertFalse(row["formal_ready"])
            self.assertFalse(row["kv_handoff_verified"])

    def test_bounded_timeouts_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "absent"
            for value in ("0", "nan", "inf", "2401"):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    driver.main(["--metadata-report", "/absent", "--output-dir", str(output),
                                 "--startup-timeout-s", value])
                self.assertFalse(output.exists())

    def test_native_config_disables_history_reuse_and_retains_raw_vocab(self):
        a = driver.engine_arguments("/model", ["a", "b"], 151936)
        b = driver.engine_arguments("/model", ["a", "b", "c", "d"], 151936)
        self.assertEqual(a["data_parallel_size"], 2)
        self.assertEqual(b["data_parallel_size"], 4)
        self.assertEqual(a["tensor_parallel_size"], 1)
        self.assertEqual(a["pipeline_parallel_size"], 1)
        self.assertTrue(a["enable_expert_parallel"])
        self.assertFalse(a["enable_prefix_caching"])
        self.assertEqual(a["max_logprobs"], 151936)
        self.assertEqual(a["logprobs_mode"], "raw_logits")
        self.assertNotIn("kv_transfer_config", a)
        self.assertNotIn("speculative_config", a)
        self.assertEqual({k: v for k, v in a.items() if k != "data_parallel_size"},
                         {k: v for k, v in b.items() if k != "data_parallel_size"})

    def test_other_geometry_or_duplicate_nodes_rejected(self):
        for ips in (["a"], ["a", "b", "c"], ["a", "a"]):
            with self.assertRaises(ValueError):
                driver.engine_arguments("model", ips, 512)

    def test_saved_metadata_identity_is_verified_not_just_accepted_by_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            identity = {"config_sha256": "a" * 64, "files": []}
            signature = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            row = dict(status="metadata_preflight_only", model_dir=tmp, configured_torch_dtype="bfloat16",
                supported_even_EP_candidates_from_expert_count_only=[2, 4], geometry={"vocab_size": 512},
                checkpoint_metadata_identity=identity, metadata_signature=signature)
            path.write_text(json.dumps(row))
            self.assertEqual(driver.load_metadata(path, tmp)["metadata_signature"], signature)
            row["metadata_signature"] = "b" * 64
            path.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "signature_invalid"):
                driver.load_metadata(path, tmp)

    def test_no_expensive_request_on_missing_metadata_and_failure_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"ray": None}):
            output = Path(tmp) / "result"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(driver.main(["--metadata-report", "/absent", "--output-dir", str(output)]), 2)
            row = json.loads((output / "qwen-logits-state.json").read_text())
            self.assertEqual(row["status"], "blocked")
            self.assertEqual(row["phase"], "local_metadata_and_tokenizer")
            self.assertEqual(row["cleanup_errors"], [])
            with self.assertRaises(FileExistsError):
                driver.main(["--metadata-report", "/absent", "--output-dir", str(output)])

    def test_exclusive_six_file_payload_preserves_sources_and_contains_no_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "payload.tar.gz"
            row = package(output, gpu_runner=True)
            with tarfile.open(output) as archive:
                self.assertEqual(len(archive.getmembers()), 6)
                for member in archive.getmembers():
                    self.assertTrue(member.isfile())
                    if member.name.endswith(".py"):
                        self.assertEqual(hashlib.sha256(archive.extractfile(member).read()).hexdigest(),
                                         row["source_sha256"][member.name])
            with self.assertRaises(FileExistsError):
                package(output, gpu_runner=True)


class MeasureTests(unittest.IsolatedAsyncioTestCase):
    async def test_EP4_reuses_exact_EP2_history_not_its_own_greedy_continuation(self):
        calls, captures = [], []
        async def generate(prompt, params, request_id, **kwargs):
            calls.append((prompt, params, request_id, kwargs))
            yield NS(finished=True, prompt_token_ids=[10, 11], outputs=[NS(token_ids=list(range(16)))])

        async def capture(engine, prefix, **kwargs):
            captures.append((list(prefix), kwargs))
            return dict(logits=[0, 1], **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "vllm": NS(SamplingParams=lambda **kwargs: NS(**kwargs)),
                "fixed_history_logits": NS(capture_next_token=capture)}):
            frontend = driver.Frontend(tmp, "test")
            frontend.engine = NS(generate=generate)
            result = await frontend.measure([10, 11], "a" * 64)
            first_captures = list(captures)
            await frontend.measure([10, 11], "a" * 64, result["cases"])
            self.assertEqual(len(calls), 1)
            self.assertEqual(len(captures), 8)
            self.assertEqual(first_captures, captures[4:])
            self.assertEqual(result["cases"]["continuation16"], [10, 11] + list(range(16)))

    async def test_partial_reference_stops_before_capture(self):
        async def generate(*args, **kwargs):
            yield NS(finished=False, prompt_token_ids=[10, 11], outputs=[NS(token_ids=[0])])
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "vllm": NS(SamplingParams=lambda **kwargs: NS(**kwargs)),
                "fixed_history_logits": NS(capture_next_token=None)}):
            frontend = driver.Frontend(tmp, "test")
            frontend.engine = NS(generate=generate)
            with self.assertRaisesRegex(RuntimeError, "reference_history_not_complete"):
                await frontend.measure([10, 11], "a" * 64)

    async def test_numeric_difference_is_reported_not_tolerance_passed(self):
        rows = []
        for case in ("prompt", "continuation16"):
            for ep in (2, 4):
                for repeat in (0, 1):
                    rows.append(dict(case_id=case, prefix_digest="a" * 64,
                        prefix_tokens=2, vocab_size=2, model_metadata_signature="b" * 64,
                        history_kind="recomputed_token_prefix", logprobs_mode="raw_logits",
                        historical_KV_verified=False, formal_ready=False,
                        ep_size=ep, repeat=repeat, logits=[0, 1] if ep == 2 else [1, 0],
                        chosen_token=1 if ep == 2 else 0))
        with patch.dict(sys.modules, {"fixed_history_logits": fixed_history_logits}):
            result = driver.comparisons(rows)
            self.assertEqual(len(result), 6)
            cross = [row for row in result if row["comparison"] == "EP2_vs_EP4"]
            self.assertTrue(all(row["chosen_tokens_equal"] is False for row in cross))
            self.assertTrue(all(row["formal_ready"] is False for row in result))
            with self.assertRaisesRegex(ValueError, "complete_EP2_EP4"):
                driver.comparisons(rows[:-1])


class DriverLifecycleTests(unittest.TestCase):
    def run_fake_job(self, tmp, *, fail_measure=False, fail_cleanup=False, topology_only=False,
                     missing_engine=False, wrong_engine_node=False):
        events, measured = [], []
        row = dict(metadata_signature="b" * 64, geometry={"vocab_size": 4})

        def records(ep, cases):
            return [dict(case_id=case, prefix_digest=fixed_history_logits.token_digest(prefix),
                prefix_tokens=len(prefix), vocab_size=4, model_metadata_signature="b" * 64,
                history_kind="recomputed_token_prefix", logprobs_mode="raw_logits",
                historical_KV_verified=False, formal_ready=False, ep_size=ep, repeat=repeat,
                logits=[0, 1, 2, 3], chosen_token=3)
                for case, prefix in cases.items() for repeat in (0, 1)]

        class Actor:
            def __init__(self, label, index=None):
                self.label, self.ep, self.index = label, None, index
                self.ping = NS(remote=lambda: True)
                self.identify = NS(remote=self.identify_worker)
                self.start = NS(remote=self.start_engine)
                self.topology = NS(remote=self.engine_topology)
                self.measure = NS(remote=self.measure_engine)
                self.shutdown = NS(remote=lambda: events.append("frontend_shutdown"))

            def identify_worker(self, model, signature, epoch, rank, topology_only):
                return self.identity(epoch, rank, "pg_probe")

            def identity(self, epoch, rank, stage):
                return dict(node_id=f"node{rank}", ray_node_id=f"node{rank}", gpu_uuid=f"gpu{rank}",
                    ip=f"ip{rank}", topology_epoch=epoch, rank=rank, evidence_stage=stage,
                    actor_id=f"{stage}-{rank}", placement_group_id="reservation" if stage == "pg_probe" else "native",
                    bundle_index=rank if stage == "pg_probe" else 1, gpu_resource_request=1,
                    full_physical_gpu_verified=True, pod_uid=None, kubernetes_node_name=None)

            def engine_topology(self, epoch):
                rows = [] if missing_engine else [self.identity(epoch, rank, "engine") for rank in range(self.ep)]
                if wrong_engine_node:
                    rows[0]["ray_node_id"] = "wrong-node"
                return dict(ranks=rows, placement_groups=[])

            def start_engine(self, model, ips, vocab):
                self.ep = len(ips)
                events.append(f"start{self.ep}")

            def measure_engine(self, prompt, signature, cases):
                measured.append(self.ep)
                if fail_measure:
                    raise RuntimeError("injected_measurement_failure")
                cases = cases or {"prompt": prompt, "continuation16": prompt + [0] * 16}
                return dict(cases=cases, measurements=records(self.ep, cases))

        class Remote:
            def __init__(self, cls, settings=None):
                self.cls, self.settings = cls, settings or {}

            def options(self, **kwargs):
                return Remote(self.cls, kwargs)

            def remote(self, *args):
                if self.cls is driver.ReservationProbe:
                    events.append("create_probe")
                    i = self.settings["scheduling_strategy"]["placement_group_bundle_index"]
                    return Actor("probe", i)
                return Actor("frontend" if self.cls is driver.Frontend else "keeper")

        def cleanup(*args):
            events.append("cleanup_owned")
            return ["injected_cleanup_failure"] if fail_cleanup else []

        group = NS(ready=lambda: None, state="CREATED")
        def remove(pg):
            events.append("remove_reservation")
            group.state = "REMOVED"

        def pg_table(pg):
            return dict(state=group.state, placement_group_id="reservation",
                bundles={i: {"CPU": 1, "GPU": 1} for i in range(4)},
                bundles_to_node_id={i: f"node{i}" for i in range(4)})
        ray = NS(init=lambda **kwargs: events.append("init"), is_initialized=lambda: True,
            nodes=lambda: [{"NodeID": f"node{i}", "Alive": True,
                            "Resources": {"CPU": 4, "GPU": 1}} for i in range(4)],
            wait=lambda refs, **kwargs: (refs, []),
            cluster_resources=lambda: {"GPU": 4}, available_resources=lambda: {"GPU": 4},
            remote=lambda *args, **kwargs: Remote(args[0]) if args else lambda cls: Remote(cls),
            get=lambda value, **kwargs: value, kill=lambda actor, **kwargs: events.append("kill_" + actor.label),
            shutdown=lambda: events.append("ray_shutdown"),
            util=NS(placement_group=lambda *args, **kwargs: group,
                remove_placement_group=remove, placement_group_table=pg_table))
        scheduling = NS(NodeAffinitySchedulingStrategy=lambda **kwargs: kwargs,
                        PlacementGroupSchedulingStrategy=lambda **kwargs: kwargs)
        modules = {"ray": ray, "ray.util.scheduling_strategies": scheduling,
                   "run_native_context_fence_canary": NS(Keeper=type("Keeper", (), {}), cleanup_owned=cleanup),
                   "fixed_history_logits": fixed_history_logits}
        with patch.dict(sys.modules, modules), patch.object(driver, "load_metadata", return_value=row,
                side_effect=AssertionError("no metadata in topology-only") if topology_only else None), \
                patch.object(driver, "fixed_prompt", return_value=[1, 2],
                    side_effect=AssertionError("no tokenizer in topology-only") if topology_only else None), \
                contextlib.redirect_stdout(io.StringIO()):
            arguments = ["--output-dir", str(Path(tmp) / "result")]
            arguments += ["--topology-only"] if topology_only else ["--metadata-report", "/mock"]
            code = driver.main(arguments)
        state = json.loads((Path(tmp) / "result/qwen-logits-state.json").read_text())
        return code, state, events, measured

    def test_success_uses_exactly_two_engine_loads_and_cleans_first_before_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, state, events, measured = self.run_fake_job(tmp)
        self.assertEqual(code, 0)
        self.assertEqual(measured, [2, 4])
        self.assertEqual(state["status"], "measured_only_no_correctness_gate")
        self.assertEqual(state["cleanup_errors"], [])
        self.assertEqual(events.count("cleanup_owned"), 2)
        self.assertEqual(events.count("kill_keeper"), 4)
        self.assertLess(events.index("cleanup_owned"), events.index("start4"))

    def test_failed_first_measurement_cleans_owned_actors_without_second_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, state, events, measured = self.run_fake_job(tmp, fail_measure=True)
        self.assertEqual(code, 2)
        self.assertEqual(state["status"], "blocked")
        self.assertIn("injected_measurement_failure", state["error"])
        self.assertEqual(measured, [2])
        self.assertNotIn("start4", events)
        self.assertIn("cleanup_owned", events)
        self.assertEqual(events.count("kill_keeper"), 4)
        self.assertEqual(events[-1], "ray_shutdown")

    def test_uncertain_cleanup_is_not_treated_as_released_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, state, events, measured = self.run_fake_job(tmp, fail_cleanup=True)
        self.assertEqual(code, 2)
        self.assertEqual(state["status"], "blocked")
        self.assertTrue(state["cleanup_errors"])
        self.assertNotIn("start4", events)

    def test_topology_only_never_loads_tokenizer_metadata_or_engine(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(driver, "load_metadata", side_effect=AssertionError("no model metadata")), \
                patch.object(driver, "fixed_prompt", side_effect=AssertionError("no tokenizer")):
            code, state, events, measured = self.run_fake_job(tmp, topology_only=True)
        self.assertEqual(code, 0)
        self.assertEqual(state["status"], "passed_topology_only_not_engine")
        self.assertEqual(state["observed_gpu_count"], 4)
        self.assertTrue(state["topology_verified"])
        self.assertFalse(state["engine_rank_topology_verified"])
        self.assertEqual(measured, [])
        self.assertEqual(events.count("create_probe"), 4)
        self.assertEqual(events.count("kill_probe"), 4)
        self.assertTrue(state["reservation_cleanup"]["acknowledged_removed"])
        self.assertNotIn("start2", events)

    def test_initial_reservation_released_is_not_engine_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, state, events, measured = self.run_fake_job(tmp, missing_engine=True)
        self.assertEqual(code, 2)
        self.assertEqual(state["status"], "blocked")
        self.assertIn("remove_reservation", events)
        self.assertFalse(state["topology_verified"])
        self.assertEqual(measured, [])
        self.assertNotIn("start4", events)

    def test_engine_placement_changed_from_PG_plan_never_measures_logits(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, state, events, measured = self.run_fake_job(tmp, wrong_engine_node=True)
        self.assertEqual(code, 2)
        self.assertIn(state["status"], ("failed",))
        self.assertEqual(measured, [])


class ReservationDiagnosticsTests(unittest.TestCase):
    def simulate(self, *, registration_at=30, ready_at=45, cpu_nodes=4,
                 pg_state="PENDING", observation_error=False, timeout=60):
        clock = NS(now=0.0)
        refs, waits, reports = [], [], []

        def ready():
            refs.append("native_pg_ready_ref")
            return refs[-1]

        def wait(objects, *, timeout):
            waits.append(timeout)
            if ready_at is not None and clock.now >= ready_at:
                return objects, []
            clock.now += timeout
            return (objects, []) if ready_at is not None and clock.now >= ready_at else ([], objects)

        def snapshot(ray, group, elapsed):
            return {"elapsed_s": elapsed, "registered_GPU_nodes": 4 if clock.now >= registration_at else 3,
                "nodes_with_total_bundle_capacity": cpu_nodes,
                "placement_group": {"state": pg_state},
                "observation_errors": {"nodes": "TimeoutError"} if observation_error else {}}

        ray = NS(wait=wait, get=lambda ref, **kwargs: None)
        group = NS(ready=ready)
        error = None
        try:
            driver.wait_for_reservation(ray, group, timeout, lambda *row: reports.append(row),
                clock=lambda: clock.now, snapshot=snapshot)
        except TimeoutError as exc:
            error = str(exc)
        return clock.now, refs, waits, reports, error

    def test_registration_and_PG_ready_are_distinct_with_one_deadline_and_one_ref(self):
        elapsed, refs, waits, reports, error = self.simulate()
        self.assertIsNone(error)
        self.assertEqual(elapsed, 45)
        self.assertEqual(len(refs), 1)
        self.assertIn("waiting_for_worker_registration", [row[0] for row in reports])
        self.assertIn("waiting_for_placement_group_ready", [row[0] for row in reports])
        self.assertEqual(reports[-1][0], "placement_group_ready")
        self.assertEqual(reports[-1][1]["registration_first_observed_s"], 30)
        self.assertEqual(reports[-1][1]["placement_group_wait_after_registration_s"], 15)

    def test_worker_registration_timeout_does_not_invent_Kubernetes_cause(self):
        elapsed, refs, waits, reports, error = self.simulate(registration_at=999, ready_at=None)
        self.assertEqual(elapsed, 60)
        self.assertIn("fewer_than_four_GPU_nodes_registered", error)
        self.assertEqual(reports[-1][0], "waiting_for_worker_registration")
        self.assertNotIn("Pod", error)

    def test_registration_does_not_reset_wait_timeout(self):
        elapsed, refs, waits, reports, error = self.simulate(registration_at=45, ready_at=None)
        self.assertEqual(elapsed, 60)
        self.assertEqual(reports[-1][0], "waiting_for_placement_group_ready")
        self.assertEqual(reports[-1][1]["placement_group_wait_after_registration_s"], 15)
        self.assertIn("contention_or_scheduler_unproven", error)

    def test_registered_GPU_but_insufficient_per_node_CPU_is_distinguished(self):
        _, _, _, reports, error = self.simulate(registration_at=0, ready_at=None, cpu_nodes=3)
        self.assertIn("fewer_than_four_nodes_have_total_CPU1_GPU1_capacity", error)

    def test_CREATED_with_unready_ref_is_not_called_GPU_shortage(self):
        _, _, _, reports, error = self.simulate(registration_at=0, ready_at=None, pg_state="CREATED")
        self.assertIn("PG_CREATED_but_ready_ref_not_observed_ready", error)

    def test_failed_GCS_observation_does_not_assert_missing_workers(self):
        _, _, _, reports, error = self.simulate(ready_at=None, observation_error=True)
        self.assertIn("registration_observation_failed_cause_unknown", error)

    def test_ready_ref_at_exact_deadline_can_succeed(self):
        elapsed, _, _, reports, error = self.simulate(ready_at=60)
        self.assertEqual(elapsed, 60)
        self.assertIsNone(error)
        self.assertTrue(reports[-1][1]["ready"])

    def test_snapshot_records_per_node_totals_and_PG_reserved_is_not_free_shortage(self):
        ray = NS(nodes=lambda: [{"NodeID": f"n{i}", "Alive": True,
            "Resources": {"CPU": 4, "GPU": 1}} for i in range(4)],
            cluster_resources=lambda: {"CPU": 16, "GPU": 4},
            available_resources=lambda: {"CPU": 12},
            util=NS(placement_group_table=lambda pg: {"state": "CREATED"}))
        with patch.object(driver, "pending_demands", return_value={"pg_demand": []}):
            row = driver.reservation_snapshot(ray, object(), 9)
        self.assertEqual(row["registered_GPU_nodes"], 4)
        self.assertEqual(row["nodes_with_total_bundle_capacity"], 4)
        self.assertEqual(row["nodes"][0]["CPU_total"], 4)
        self.assertEqual(row["actor_state"], "not_applicable_no_reservation_actor")
        self.assertNotIn("shortage", driver.reservation_timeout_reason(row))

    def test_snapshot_failure_is_explicit_not_a_false_empty_cluster(self):
        def fail():
            raise RuntimeError("GCS unavailable")
        ray = NS(nodes=fail, cluster_resources=fail, available_resources=fail,
                 util=NS(placement_group_table=lambda pg: {"state": "PENDING"}))
        with patch.object(driver, "pending_demands", side_effect=RuntimeError()):
            row = driver.reservation_snapshot(ray, object(), 10)
        self.assertEqual(row["observation_errors"]["nodes"], "RuntimeError")
        self.assertEqual(driver.reservation_timeout_reason(row),
                         "registration_observation_failed_cause_unknown")

    def test_multi_GPU_node_discovered_during_wait_stops_without_waiting_or_fallback(self):
        reports = []
        def snapshot(*args):
            return dict(registered_GPU_nodes=2, nodes_with_total_bundle_capacity=2,
                observation_errors={}, nodes=[dict(alive=True, GPU_total=2)])
        ray = NS(wait=lambda *args, **kwargs: self.fail("must not extend wait"))
        with self.assertRaisesRegex(RuntimeError, "unsupported_runtime_layout"):
            driver.wait_for_reservation(ray, NS(ready=lambda: "ref"), 600,
                lambda *args: reports.append(args), snapshot=snapshot)
        self.assertEqual(reports[-1][0], "unsupported_runtime_layout")

    def test_cleanup_requires_ack_and_targets_only_the_owned_PG(self):
        clock, removed = NS(now=0), []
        group = object()
        ray = NS(util=NS(remove_placement_group=lambda pg: removed.append(pg),
            placement_group_table=lambda pg: {"state": "REMOVED" if clock.now >= .4 else "PENDING"}))
        def pause(value):
            clock.now += value
        result = driver.remove_reservation(ray, group, clock=lambda: clock.now, pause=pause)
        self.assertEqual(removed, [group])
        self.assertTrue(result["acknowledged_removed"])

    def test_cleanup_without_ack_is_an_error_not_silent_success(self):
        clock = NS(now=0)
        ray = NS(util=NS(remove_placement_group=lambda pg: None,
                        placement_group_table=lambda pg: {"state": "PENDING"}))
        def pause(value):
            clock.now += value
        with self.assertRaisesRegex(TimeoutError, "release_not_acknowledged"):
            driver.remove_reservation(ray, object(), clock=lambda: clock.now, pause=pause)


if __name__ == "__main__":
    unittest.main()
