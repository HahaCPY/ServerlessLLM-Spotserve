"""Explicit CPU model fixtures, fake NIXL/Ray; NOT actual CUDA or Qwen proof."""

import asyncio
import contextlib
import copy
import hashlib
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
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
sys.path.insert(0, str(ROOT / "scripts"))
import qwen_loaded_tensor_core as core
import qwen_loaded_tensor_rpc as rpc
import qwen_loaded_tensor_protocol as protocol
import run_qwen_loaded_tensor_candidate as runner
import qwen_checkpoint_tensor_core as transport
import qwen_ep2_layout_rpc as layout
import qwen_ep2_baseline_runtime as runtime
import test_qwen_checkpoint_tensor_smoke as tensor_tests
import test_qwen_ep2_layout_probe as layout_tests
import test_qwen_ep2_baseline as baseline

try:
    import torch
except ImportError:
    torch = None


class Harness:
    """Constructor bypass and fake transport are test-only, never a fallback."""
    def __init__(self, root, world=None):
        _, _, self.payload = layout_tests.metadata_payload(root)
        self.world = world or NS(agents=[], actors=[], buffers={}, events=[], fault=None)
        helper = layout_tests.BufferTests()
        helper.payload = self.payload
        self.module = helper.module(0)
        self.model = type("Qwen2MoeForCausalLM", (), {
            "named_modules": lambda model: [("model.layers.0.mlp.experts", self.module)]})()
        self.source, self.target = [tensor_tests.actor_fixture(self.world, role)
                                   for role in ("source", "target")]
        for rank, endpoint in enumerate((self.source, self.target)):
            endpoint.__class__ = core.LoadedTensorEndpoint
            endpoint.rank, endpoint.epoch = rank, self.payload["epoch"]
            endpoint.worker = NS(get_model=lambda: self.model)
            endpoint.model_owner, endpoint.module_owner, endpoint.source_owners = None, None, ()
            endpoint.source_snapshot, endpoint.expected = None, None
        self.calls = []

    def action(self, request):
        action = request["action"]
        self.calls.append(action)
        p, expected = self.payload["plans"][0], self.payload["expected"][0]
        result = [dict(idle=True), dict(idle=True)]
        if action == "bind":
            result = [dict(bound=True, identity=request["source" if i == 0 else "target"],
                           projection_digests=self.payload["expected"][i]) for i in range(2)]
        elif action == "publish":
            # Model contents are synthetic CPU fixtures, NOT read by publish.
            result[0] = self.source.publish_loaded(p, expected, request["transaction"],
                self.payload["epoch"], request["target"])
        elif action == "receive":
            result[1] = self.target.receive_loaded(p, request["manifest"], expected, self.payload["epoch"])
        elif action == "close":
            result[0] = self.source.close_after_receipts(request["receipts"])
        elif action == "discard":
            result[1] = self.target.discard(request["receipts"])
        elif action == "audit":
            result[0] = dict(self.source.audit_source(), source_publication_closed=True)
        return [dict(rank=i, action=action, revision=core.REVISION, error=None, result=r)
                for i, r in enumerate(result)]


@unittest.skipIf(torch is None, "requires CPU torch with explicitly fake transport")
class LoadedSourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.h = Harness(Path(self.temp.name))
        self.p = self.h.payload["plans"][0]
        self.expected = self.h.payload["expected"][0]
        for guard in (
            patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("CUDA forbidden")),
            patch.object(layout, "_backend", return_value={"explicit_CPU_test_only": True}),
            patch.object(transport, "new_agent", side_effect=lambda: tensor_tests.Agent(self.h.world)),
            patch.object(transport, "synchronize", side_effect=lambda d: self.assertEqual(d.type, "cpu")),
            patch.object(transport, "read_selected_payloads", side_effect=AssertionError("no publisher checkpoint read")),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    def publish(self):
        return self.h.source.publish_loaded(self.p, self.expected, "tx", "epoch",
                                            self.h.target.identity("epoch", 1))

    def transfer(self):
        m = self.publish()
        return m, self.h.target.receive_loaded(self.p, m, self.expected, "epoch")

    def test_model_owned_views_no_clone_shared_storage_registered_once(self):
        manifest = self.publish()
        source, module = self.h.source, self.h.module
        self.assertIs(source.model_owner, self.h.model)
        self.assertIs(source.source_owners[0], module.w13_weight)
        entries = manifest["tensors"]
        self.assertEqual(entries[0]["address"], module.w13_weight[0, :2].data_ptr())
        self.assertEqual(entries[1]["address"], module.w13_weight[0, 2:].data_ptr())
        self.assertEqual(entries[2]["address"], module.w2_weight[0].data_ptr())
        self.assertEqual(len(source.regions()), 2)
        self.assertEqual(manifest["source_checkpoint_payload_bytes"], 0)
        self.assertEqual(manifest["source_origin"], core.ORIGIN)

    def test_real_BF16_bytes_fake_READ_receipts_ACK_discard_and_model_owner_lifetime(self):
        manifest, receipts = self.transfer()
        self.assertEqual(self.h.world.events.count("READ"), 3)
        self.assertTrue(self.h.source.audit_source()["selected_source_contents_and_owners_preserved"])
        self.assertFalse(self.h.source.agent.deregistered)
        result = self.h.source.close_after_receipts(receipts)
        self.assertEqual(result["source_checkpoint_bytes"], 0)
        self.assertTrue(self.h.source.agent.deregistered)
        self.assertTrue(self.h.target.discard(receipts)["candidate_buffers_discarded"])
        self.assertTrue(self.h.source.tensors and self.h.source.source_owners)
        self.assertTrue(self.h.source.audit_source()["source_model_and_buffer_owners_held"])
        report = transport.validate_receipts(self.p, manifest, receipts, manifest["source"], manifest["target"])
        self.assertEqual(report["peer_bytes"], 48)

    def test_same_content_Parameter_replacement_blocks_ACK_before_source_deregistration(self):
        _, receipts = self.transfer()
        self.h.module.w13_weight = torch.nn.Parameter(self.h.module.w13_weight.detach(), requires_grad=False)
        with self.assertRaisesRegex(RuntimeError, "Parameter_or_allocation_changed"):
            self.h.source.close_after_receipts(receipts)
        self.assertFalse(self.h.source.agent.deregistered)

    def test_model_module_or_source_map_replacement_is_not_hidden_by_old_views(self):
        self.publish()
        self.h.module.expert_map = self.h.module.expert_map.clone()
        with self.assertRaisesRegex(RuntimeError, "Parameter_or_allocation_changed"):
            self.h.source.audit_source()

    def test_bad_receipt_does_not_release_source_or_target(self):
        _, receipts = self.transfer()
        receipts[0]["weight_receipt"]["digest"] = "0" * 64
        with self.assertRaises(Exception):
            self.h.source.close_after_receipts(receipts)
        with self.assertRaises(Exception):
            self.h.target.discard(receipts)
        self.assertFalse(self.h.source.agent.deregistered)
        self.assertFalse(self.h.target.agent.deregistered)

    def test_DONE_with_bad_bytes_is_not_a_valid_receipt(self):
        manifest = self.publish()
        self.h.world.fault = "content"
        receipts = self.h.target.receive_loaded(self.p, manifest, self.expected, "epoch")
        with self.assertRaises(Exception):
            transport.validate_receipts(self.p, manifest, receipts, manifest["source"], manifest["target"])
        self.assertFalse(self.h.source.agent.deregistered)

    def test_uncertain_READ_retains_target_handle_and_source_owners(self):
        manifest = self.publish()
        self.h.world.fault = "NIXL_error"
        with self.assertRaisesRegex(RuntimeError, "READ_failed"):
            self.h.target.receive_loaded(self.p, manifest, self.expected, "epoch")
        self.assertTrue(self.h.target.handles and self.h.source.source_owners)
        self.assertFalse(self.h.source.agent.deregistered)
        self.assertFalse(self.h.target.agent.deregistered)

    def test_single_use_source_no_checkpoint_publish_fallback(self):
        self.publish()
        with self.assertRaisesRegex(RuntimeError, "single_use"):
            self.publish()
        with self.assertRaisesRegex(RuntimeError, "reconstruction.*forbidden"):
            self.h.source.publish()

    def test_model_source_manifest_origin_and_independent_expected_hash_cannot_be_forged(self):
        manifest = self.publish()
        for key, value in (("source_origin", "checkpoint"), ("source_checkpoint_payload_bytes", 48)):
            bad = copy.deepcopy(manifest)
            bad[key] = value
            bad["manifest_digest"] = transport.digest({k: v for k, v in bad.items() if k != "manifest_digest"})
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "origin"):
                self.h.target.receive_loaded(self.p, bad, self.expected, "epoch")
        with self.assertRaisesRegex(RuntimeError, "independent_digest"):
            core.validate_manifest(self.p, manifest, {}, manifest["source"], manifest["target"])
        self.assertNotIn("READ", self.h.world.events)

    def test_actual_constructor_has_no_CPU_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                core.LoadedTensorEndpoint(None, 0, "epoch")

    def test_driver_protocol_performs_exact_one_READ_round_and_preserves_scope(self):
        state, saves, phases, checks = {}, [], [], []
        workers = [dict(self.h.source.identity("epoch", 0)), dict(self.h.target.identity("epoch", 1))]
        protocol.execute(self.h.action, self.h.payload, workers, state,
                         lambda: saves.append(copy.deepcopy(state)), phases.append, lambda: checks.append(1))
        self.assertEqual(self.h.calls, list(rpc.ACTIONS))
        self.assertEqual(self.h.world.events.count("READ"), 3)
        self.assertFalse(state["READ_may_be_active"])
        self.assertTrue(any(s.get("READ_may_be_active") is True for s in saves))
        self.assertTrue(state["native_model_owned_transfer_verified"])
        self.assertTrue(state["selected_source_preservation_verified"])
        self.assertEqual(len(checks), 4)
        self.assertEqual(state["candidate_checkpoint_fallback_bytes"], 0)

    def test_driver_never_ACKs_corrupt_receipts_or_retries_uncertain_READ(self):
        self.h.world.fault = "content"
        state = {}
        workers = [self.h.source.identity("epoch", 0), self.h.target.identity("epoch", 1)]
        with self.assertRaises(Exception):
            protocol.execute(self.h.action, self.h.payload, workers, state, lambda: None,
                             lambda _: None, lambda: None)
        self.assertEqual(self.h.calls, ["bind", "publish", "receive"])
        self.assertTrue(state["READ_may_be_active"])
        self.assertFalse(self.h.source.agent.deregistered)


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_plain_named_JSON_method_two_core_routes_no_callable_serialization(self):
        calls = []
        async def utility(*args, **kwargs):
            calls.append((args, kwargs))
            return [dict(rank=kwargs["engine"], mock=True)]
        client = NS(core_engines=[0, 1], engine_ranks_managed=[0, 1], _call_utility_async=utility)
        rows = await rpc.engine_action(client, dict(action="bind"))
        self.assertEqual([r["rank"] for r in rows], [0, 1])
        self.assertEqual([c[0][1] for c in calls], [rpc.METHOD] * 2)


@unittest.skipIf(torch is None, "requires CPU torch with fake endpoints")
class WorkerPhaseTests(unittest.TestCase):
    setUp = LoadedSourceTests.setUp
    def make_workers(self):
        self.h.payload["output_dir"] = self.temp.name
        workers = []
        for rank in range(2):
            w = rpc.LoadedTensorWorkerExtension()
            w.vllm_config = NS(parallel_config=NS(data_parallel_rank=rank))
            w.spotserve_ep2_loaded_expert_layout = lambda p, rank=rank: dict(
                projection_digests=p["expected"][rank])
            workers.append(w)
        return workers

    def phase_call(self, workers, request):
        with patch.object(layout, "PERSONAL_RESULTS", Path(self.temp.name)), patch.object(
                rpc, "LoadedTensorEndpoint", side_effect=lambda w, rank, epoch:
                (self.h.source, self.h.target)[rank]):
            return [w.spotserve_EP2_model_owned_tensor_candidate(request) for w in workers]

    def test_worker_actions_single_use_named_JSON_and_persist_each_phase(self):
        workers = self.make_workers()
        state = {}
        identities = [self.h.source.identity("epoch", 0), self.h.target.identity("epoch", 1)]
        protocol.execute(lambda request: self.phase_call(workers, request), self.h.payload,
                         identities, state, lambda: None, lambda _: None, lambda: None)
        files = list(Path(self.temp.name).glob("loaded-candidate-*-worker-*.json"))
        self.assertEqual(len(files), 12)
        self.assertTrue(all(json.loads(p.read_text())["error"] is None for p in files))
        self.assertEqual(self.h.world.events.count("READ"), 3)

    def test_duplicate_bind_and_phase_skip_fail_without_publication_or_retry(self):
        workers = self.make_workers()
        request = dict(revision=core.REVISION, action="bind", layout_payload=self.h.payload,
            transaction="tx", source=self.h.source.identity("epoch", 0), target=self.h.target.identity("epoch", 1))
        self.phase_call(workers, request)
        for action in ("bind", "receive"):
            with self.assertRaisesRegex(RuntimeError, "single_use|phase_identity_or_order"):
                self.phase_call(workers, dict(request, action=action))
        self.assertFalse(self.h.world.agents)
        saved = json.loads((Path(self.temp.name) / "loaded-candidate-receive-worker-0.json").read_text())
        self.assertIsNotNone(saved["error"])

    def test_request_payload_or_transaction_change_blocks_before_READ(self):
        workers = self.make_workers()
        request = dict(revision=core.REVISION, action="bind", layout_payload=self.h.payload,
            transaction="tx", source=self.h.source.identity("epoch", 0), target=self.h.target.identity("epoch", 1))
        self.phase_call(workers, request)
        with self.assertRaisesRegex(RuntimeError, "phase_identity_or_order"):
            self.phase_call(workers, dict(request, action="publish", transaction="foreign"))
        self.assertFalse(self.h.world.agents)


class FakeRay(layout_tests.FakeRay):
    def __init__(self, harness, fault=None):
        super().__init__(fault)
        self.harness = harness

    def nodes(self):
        rows = super().nodes()
        rows[0]["NodeManagerAddress"] = "10.0.0.1"
        return rows

    def remote(self, *args, **options):
        def wrap(cls):
            return Remote(self, cls.__name__, options)
        return wrap(args[0]) if args else wrap

    def kill(self, actor, **kwargs):
        for name, candidate in self.named.items():
            if candidate is actor:
                self.events.append("kill_named:" + name)
        return super().kill(actor, **kwargs)


class Remote(layout_tests.Remote):
    def options(self, **kwargs):
        return Remote(self.ray, self.label, {**self.settings, **kwargs})

    def remote(self, *args):
        actor = super().remote(*args)
        if self.label == "Frontend":
            old_start = actor.start_engine
            def start(*a):
                result = old_start(*a)
                output, namespace = actor.args
                path = Path(output) / "owned-resources.json"
                owner = json.loads(path.read_text())
                new_groups = []
                for name in owner["placement_groups"]:
                    new = name + "_fakeid"
                    group = self.ray.groups.pop(name)
                    group.name = new
                    self.ray.groups[new] = group
                    new_groups.append(new)
                owner["placement_groups"] = new_groups
                path.write_text(json.dumps(owner))
                return result
            actor.start_engine = start
            actor.transfer_action = NS(remote=lambda req: baseline.Ref(lambda: self.action(actor, req)))
        return actor

    def action(self, actor, req):
        h = self.ray.harness
        h.payload = req["layout_payload"]
        for rank, endpoint in enumerate((h.source, h.target)):
            endpoint.epoch = h.payload["epoch"]
            endpoint.identity = lambda epoch, requested, rank=rank: {
                k: v for k, v in actor.identity(epoch, rank, "engine", f"native{rank}").items()
                if k in ("actor_id", "ray_node_id", "gpu_uuid")}
        self.ray.events.append("candidate:" + req["action"])
        if req["action"] == "receive" and self.ray.fault in ("signal_receive_TERM", "signal_receive_INT"):
            sig = signal.SIGTERM if self.ray.fault.endswith("TERM") else signal.SIGINT
            signal.getsignal(sig)(sig, None)
        if self.ray.fault in ("READ_error", "receiver_death_unknown"):
            h.world.fault = "NIXL_error"
        if self.ray.fault == "receipt_corruption":
            h.world.fault = "content"
        return h.action(req)


@unittest.skipIf(torch is None, "requires fake CPU runtime")
class LifecycleTests(unittest.TestCase):
    def run_job(self, fault=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            h = Harness(root)
            ray = FakeRay(h, fault)
            metadata = json.loads(Path(h.payload["plans"][0]["metadata_report"]).read_text())
            metadata["geometry"].update(hidden_size=2048, moe_intermediate_size=1408)
            scheduling = NS(NodeAffinitySchedulingStrategy=lambda **kw: kw,
                            PlacementGroupSchedulingStrategy=lambda **kw: kw)
            def payload_for(model, saved, layer, epoch):
                p = copy.deepcopy(h.payload)
                p["epoch"] = epoch
                return p
            def source_check(on_report=None):
                report = layout_tests.source_report()
                if on_report is not None:
                    on_report(report)
                return report
            old_terminate = runtime.terminate_actors
            def terminate_fast(ray, actors):
                return old_terminate(ray, actors, timeout_s=.005, pause=lambda _: None)
            def observation(actor_id, dashboard, timeout_s=3):
                if fault == "state_API_unavailable":
                    raise ConnectionError("state_API_unavailable")
                target_ended = any(g.state == "REMOVED" and "-dp_rank_1_" in g.name for g in ray.groups.values())
                all_ended = "frontend_shutdown" in ray.events
                state = "DEAD" if all_ended or (actor_id == "engine1" and target_ended) else "ALIVE"
                if fault == "receiver_death_unknown" and target_ended:
                    state = "UNKNOWN_NOT_FOUND"
                if fault == "GPU_death_unknown" and all_ended:
                    state = "UNKNOWN_NOT_FOUND"
                return dict(actor_id=actor_id, node_id="node" + actor_id[-1], state=state)
            confirm = protocol.confirm_GPU_deaths
            reconcile = protocol.reconcile_uncertain_receiver
            original_backend = layout._backend
            def backend(module, rank, **kwargs):
                if module is h.module:
                    return {"explicit_CPU_model_fixture_only": True}
                return original_backend(module, rank, **kwargs)
            with patch.dict(sys.modules, {"ray": ray, "ray.util.scheduling_strategies": scheduling}), \
                    patch.object(runner, "PERSONAL_RESULTS", root), \
                    patch.object(runner, "verify_payload", return_value={}), \
                    patch.object(runner, "source_check", side_effect=source_check), \
                    patch.object(runner, "load_metadata", return_value=metadata), \
                    patch.object(runner, "payload_for", side_effect=payload_for), \
                    patch.object(runner, "terminate_actors", side_effect=terminate_fast), \
                    patch.object(runtime, "terminate_actors", side_effect=terminate_fast), \
                    patch.object(protocol, "terminate_actors", side_effect=terminate_fast), \
                    patch.object(protocol, "actor_observation", side_effect=observation), \
                    patch.object(protocol, "confirm_GPU_deaths", side_effect=lambda *a, **kw:
                        confirm(*a, **kw, timeout_s=.005, pause=lambda _: None)), \
                    patch.object(protocol, "reconcile_uncertain_receiver", side_effect=lambda *a, **kw:
                        reconcile(*a, **kw, timeout_s=.005, pause=lambda _: None)), \
                    patch.object(layout, "_backend", side_effect=backend), \
                    patch.object(transport, "new_agent", side_effect=lambda: tensor_tests.Agent(h.world)), \
                    patch.object(transport, "synchronize", side_effect=lambda d: None), \
                    patch.object(transport, "read_selected_payloads", side_effect=AssertionError("no source/target payload read")), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--model", str(root / "model"), "--metadata-report", str(root / "metadata.json"),
                    "--output-dir", str(root / "result"), "--expected-head-node-id", "head", *extra])
            state = json.loads((root / "result/qwen-loaded-candidate-state.json").read_text())
            return code, state, ray, h

    def test_single_fresh_engine_peak_GPU2_no_extra_GPU_Actors_and_limited_pass(self):
        code, s, ray, h = self.run_job()
        self.assertEqual(code, 0, s.get("traceback"))
        self.assertEqual(s["status"], runner.PASS)
        self.assertEqual(ray.events.count("create_initial_PG"), 1)
        self.assertEqual(ray.events.count("create_Probe"), 2)
        self.assertEqual(ray.events.count("start_EP2"), 1)
        self.assertLess(ray.events.index("remove_PG"), ray.events.index("start_EP2"))
        self.assertEqual(h.calls, list(rpc.ACTIONS))
        self.assertEqual(h.world.events.count("READ"), 3)
        self.assertTrue(s["cleanup_confirmed"])
        self.assertEqual(s["GPU_worker_cleanup"]["actor_death_observed"], 2)
        self.assertEqual(ray.events.count("layout_capture"), 2)
        for key in ("formal_ready", "weight_migration_verified", "active_model_rebound",
                    "native_inference_verified", "gpu_transition_verified"):
            self.assertIs(s[key], False)
        self.assertNotIn("measure", ray.events)

    def test_source_or_State_API_or_worker_failure_never_publishes(self):
        for fault in ("worker_source", "state_API_unavailable", "worker_after_layout"):
            code, s, ray, h = self.run_job(fault)
            self.assertEqual(code, 2, fault)
            self.assertNotIn("publish", h.calls)
            self.assertFalse(s["native_model_owned_transfer_verified"])

    def test_bad_head_or_conflict_never_creates_PG(self):
        for fault, extra in ((None, ("--expected-head-node-id", "wrong")), ("conflict", ())):
            code, s, ray, _ = self.run_job(fault, extra)
            self.assertEqual(code, 2)
            self.assertNotIn("create_initial_PG", ray.events)

    def test_READ_failure_or_corrupt_receipts_require_receiver_death_before_source_shutdown(self):
        for fault in ("READ_error", "receipt_corruption"):
            code, s, ray, h = self.run_job(fault)
            self.assertEqual(code, 2, fault)
            self.assertTrue(s["READ_may_be_active"])
            self.assertTrue(s["uncertain_receiver_cleanup"]["confirmed"], s["uncertain_receiver_cleanup"])
            self.assertTrue(s["cleanup_confirmed"])
            target_kill = next(i for i, event in enumerate(ray.events) if "kill_named:" in event and event.endswith("core-1"))
            self.assertLess(target_kill, ray.events.index("frontend_shutdown"))
            self.assertNotIn("close", h.calls)

    def test_unknown_receiver_death_does_not_explicitly_teardown_source(self):
        code, s, ray, h = self.run_job("receiver_death_unknown")
        self.assertEqual(code, 2)
        self.assertTrue(s["cleanup_unconfirmed"])
        self.assertNotIn("frontend_shutdown", ray.events)
        self.assertFalse(any("kill_named:" in e and e.endswith("core-0") for e in ray.events))
        self.assertFalse(h.source.agent.deregistered)
        self.assertNotIn("close", h.calls)

    def test_successful_transfer_but_GPU_death_unconfirmed_cannot_pass(self):
        code, s, _, _ = self.run_job("GPU_death_unknown")
        self.assertEqual(code, 2)
        self.assertTrue(s["native_model_owned_transfer_verified"])
        self.assertEqual(s["status"], "cleanup_needs_review")
        self.assertTrue(s["cleanup_unconfirmed"])

    def test_SIGTERM_SIGINT_during_READ_record_reason_and_do_not_retry(self):
        for fault in ("signal_receive_TERM", "signal_receive_INT"):
            code, s, _, h = self.run_job(fault)
            self.assertEqual(code, 2)
            self.assertIn("SIG", s["stop_reason"])
            self.assertTrue(s["READ_may_be_active"])
            self.assertEqual(h.calls, ["bind", "publish"])
            self.assertTrue(s["cleanup_confirmed"])


class PackagingTests(unittest.TestCase):
    def test_separate_archive_all_hashes_scopes_and_no_site_dry_run(self):
        from package_qwen_loaded_tensor_candidate import package
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "candidate.tar.gz"
            report = package(archive)
            self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(), report["sha256"])
            extracted = root / "extracted"
            extracted.mkdir()
            with tarfile.open(archive) as tf:
                members = tf.getmembers()
                self.assertTrue(all(m.isfile() and not Path(m.name).is_absolute()
                                    and ".." not in Path(m.name).parts for m in members))
                tf.extractall(extracted, filter="data")
            manifest = json.loads((extracted / "payload-manifest.json").read_text())
            self.assertEqual(manifest["revision"], core.REVISION)
            self.assertEqual(manifest["maximum_GPU_demand"], 2)
            self.assertEqual(manifest["additional_GPU_Actors_for_transfer"], 0)
            self.assertFalse(manifest["source_checkpoint_reconstruction"])
            self.assertFalse(manifest["candidate_model_binding"])
            self.assertEqual(manifest["pg_ready_timeout_s"], 600)
            self.assertIsNone(manifest["worker_registration_default_max_wait_s"])
            for name, checksum in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((extracted / name).read_bytes()).hexdigest(), checksum)
            with patch.object(runner, "__file__", str(extracted / "run_qwen_loaded_tensor_candidate.py")):
                self.assertEqual(runner.verify_payload(), manifest["sha256"])
            result = subprocess.run([sys.executable, "-S", str(extracted / manifest["entrypoint"]),
                "--dry-run", "--metadata-report", "/not-read", "--output-dir", "/not-created"],
                capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            state = json.loads(result.stdout)
            self.assertFalse(state["formal_ready"] or state["native_model_owned_transfer_verified"])
            self.assertEqual(state["status"], "dry_run_not_executed")
            (extracted / "qwen_loaded_tensor_core.py").write_text("# tampered\n")
            with patch.object(runner, "__file__", str(extracted / manifest["entrypoint"])):
                with self.assertRaisesRegex(RuntimeError, "hash_mismatch"):
                    runner.verify_payload()

    def test_frozen_r3_payload_not_modified_or_accepted_as_candidate(self):
        frozen = ROOT.parents[1] / "qwen-real-ep2-layout-probe-20261128-r3.tar.gz"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                         "48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "payload-manifest.json").write_text(json.dumps(dict(revision=layout.REVISION)))
            with patch.object(runner, "__file__", str(root / "entry.py")):
                with self.assertRaisesRegex(RuntimeError, "revision"):
                    runner.verify_payload()


class CleanupTests(unittest.TestCase):
    def test_NOT_FOUND_is_not_actor_death(self):
        clock = NS(now=0.)
        def pause(t):
            clock.now += t
        record = protocol.confirm_GPU_deaths([dict(actor_id="actual")], "http://head:8265",
            observe=lambda *a, **kw: dict(actor_id="actual", state="UNKNOWN_NOT_FOUND"),
            clock=lambda: clock.now, pause=pause, timeout_s=1)
        self.assertFalse(record["confirmed"])
        self.assertEqual(record["actor_death_observed"], 0)

    def test_wrong_actor_id_or_API_loss_cannot_confirm_cleanup(self):
        for row in (dict(actor_id="foreign", state="DEAD"), None):
            def observe(*a, **kw):
                if row is None:
                    raise ConnectionError("Session lost")
                return row
            clock = NS(now=0.)
            def pause(t):
                clock.now += t
            record = protocol.confirm_GPU_deaths([dict(actor_id="owned")], "http://head:8265",
                observe=observe, clock=lambda: clock.now, pause=pause, timeout_s=1)
            self.assertFalse(record["confirmed"])

    def test_exact_two_GPU_actor_deaths_confirmed(self):
        record = protocol.confirm_GPU_deaths([dict(actor_id="a"), dict(actor_id="b")], "http://head:8265",
            observe=lambda actor_id, *a, **kw: dict(actor_id=actor_id, state="DEAD"))
        self.assertTrue(record["confirmed"])
        self.assertEqual(record["actor_death_observed"], 2)

    def test_liveness_requires_exact_actor_and_node_before_publication(self):
        for row in (dict(actor_id="a", node_id="n", state="ALIVE"),
                    dict(actor_id="a", node_id="n", state="UNKNOWN_NOT_FOUND"),
                    dict(actor_id="a", node_id="wrong", state="ALIVE")):
            call = lambda: protocol.require_live_workers([dict(actor_id="a", ray_node_id="n")], "http://head:8265",
                observe=lambda *a: row)
            if row["state"] == "ALIVE" and row["node_id"] == "n":
                self.assertEqual(call(), [row])
            else:
                with self.assertRaises(RuntimeError):
                    call()

    def test_receiver_core_and_PG_absence_still_requires_exact_GPU_death(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            owner = dict(namespace="test", actors=["test-core-0", "test-core-1"],
                         placement_groups=["test-dp_rank_0_id", "test-dp_rank_1_id"])
            (root / "owned-resources.json").write_text(json.dumps(owner))
            def absent(*a, **kw):
                raise ValueError("absent")
            ray = NS(get_actor=absent, util=NS(get_placement_group=absent))
            for status in ("DEAD", "UNKNOWN_NOT_FOUND"):
                clock = NS(now=0.)
                def pause(t):
                    clock.now += t
                record = protocol.reconcile_uncertain_receiver(ray, root, "test", dict(actor_id="target"),
                    "http://head:8265", observe=lambda *a, **kw: dict(actor_id="target", state=status),
                    clock=lambda: clock.now, pause=pause, timeout_s=1)
                self.assertEqual(record["confirmed"], status == "DEAD")


if __name__ == "__main__":
    unittest.main()
