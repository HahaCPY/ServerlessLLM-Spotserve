"""CPU fixtures/Fake Ray/Fake NIXL, not a real checkpoint or GPU validation."""

import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import signal
import struct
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
import qwen_checkpoint_tensor_plan as selection
import qwen_checkpoint_tensor_core as core
import run_qwen_checkpoint_tensor_smoke as runner
from inspect_qwen_numerics_model import inspect_model
from package_qwen_checkpoint_tensor_smoke import package
import qwen_ep2_baseline_runtime as runtime
from test_qwen_ep2_baseline import FakeRay, Ref, ActorError
import test_qwen_ep2_baseline as baseline_tests
from sllm.spot.model_context import ModelContextError

try:
    import torch
except ImportError:
    torch = None


def fixture(root):
    model = root / "model"
    model.mkdir()
    config = dict(model_type="qwen2_moe", architectures=["Qwen2MoeForCausalLM"],
        vocab_size=32, hidden_size=4, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=2, num_experts=60, num_experts_per_tok=4,
        moe_intermediate_size=2, shared_expert_intermediate_size=8, torch_dtype="bfloat16")
    names = [f"model.layers.0.mlp.experts.0.{p}.weight" for p in selection.PROJECTIONS]
    names += ["model.layers.0.mlp.shared_expert.up_proj.weight", "model.layers.0.self_attn.q_proj.weight",
              "model.embed_tokens.weight"]
    header, payload, cursor = {}, b"", 0
    for i, name in enumerate(names):
        shape = ([4, 2] if i == 2 else [2, 4]) if i < 3 else [1]
        count = 8 if i < 3 else 1
        raw = struct.pack("<" + "H" * count, *[0x3F80 + i * 7 + j for j in range(count)])
        header[name] = dict(dtype="BF16", shape=shape, data_offsets=[cursor, cursor + len(raw)])
        cursor += len(raw)
        payload += raw
    (model / "config.json").write_text(json.dumps(config))
    (model / "model.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(total_size=cursor),
        weight_map={name: "weights.safetensors" for name in names})))
    def rewrite():
        raw = json.dumps(header).encode()
        (model / "weights.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + payload)
    rewrite()
    saved = root / "metadata.json"
    saved.write_text(json.dumps(inspect_model(model)))
    return model, saved, header, rewrite


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model, self.saved, self.header, self.rewrite = fixture(self.root)

    def plan(self, **kwargs):
        return selection.make_plan(self.model, self.saved, **kwargs)

    def refresh(self):
        self.saved.write_text(json.dumps(inspect_model(self.model)))

    def test_exact_expert_names_shapes_dtype_and_bounded_partial_payload_read(self):
        plan = self.plan()
        self.assertEqual(plan["selected_bytes"], 48)
        self.assertEqual([r["shape"] for r in plan["tensors"]], [[2, 4], [2, 4], [4, 2]])
        self.assertTrue(all(r["dtype"] == "torch.bfloat16" for r in plan["tensors"]))
        raw = selection.read_selected_payloads(plan)
        self.assertEqual(sum(map(len, raw.values())), 48)
        self.assertEqual(len(raw), 3)
        self.assertFalse(plan["formal_ready"])
        self.assertFalse(plan["tensor_contents_verified"])
        self.assertIn("not_vllm_fused", plan["tensor_layout"])

    def test_out_of_range_negative_and_boolean_expert_or_layer_rejected(self):
        for args in (dict(expert=60), dict(layer=1), dict(expert=-1), dict(expert=True)):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "out_of_range"):
                self.plan(**args)

    def test_missing_expert_projection_does_not_guess_another_tensor(self):
        old = next(iter(self.header))
        self.header[old.replace("gate_proj", "unknown_proj")] = self.header.pop(old)
        index_path = self.model / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        index["weight_map"][old.replace("gate_proj", "unknown_proj")] = index["weight_map"].pop(old)
        index_path.write_text(json.dumps(index))
        self.rewrite()
        self.refresh()
        with self.assertRaisesRegex(ValueError, "projection_missing"):
            self.plan()

    def test_same_byte_count_transposed_shape_is_not_accepted(self):
        self.header[next(iter(self.header))]["shape"] = [4, 2]
        self.rewrite()
        self.refresh()
        with self.assertRaisesRegex(ValueError, "shape_dtype"):
            self.plan()

    def test_FP16_checkpoint_tensor_is_not_relabelled_as_BF16(self):
        self.header[next(iter(self.header))]["dtype"] = "F16"
        self.rewrite()
        self.refresh()
        with self.assertRaisesRegex(ValueError, "must_be_BF16"):
            self.plan()

    def test_stale_saved_metadata_and_plan_mutation_are_rejected(self):
        plan = self.plan()
        bad = copy.deepcopy(plan)
        bad["tensors"][0]["offset"] += 2
        with self.assertRaisesRegex(ValueError, "identity_mismatch"):
            selection.read_selected_payloads(bad)
        config = self.model / "config.json"
        config.write_text(config.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "metadata_differs"):
            self.plan()

    def test_payload_mutation_changes_selected_digest_not_metadata_authenticity(self):
        plan = self.plan()
        before = selection.read_selected_payloads(plan)
        first = plan["tensors"][0]
        with (self.model / first["file"]).open("r+b") as stream:
            stream.seek(first["offset"])
            stream.write(b"\x00\x00")
        after = selection.read_selected_payloads(plan)
        self.assertNotEqual(before[first["name"]], after[first["name"]])
        self.assertEqual(self.plan()["metadata_signature"], plan["metadata_signature"])
        self.assertFalse(plan["checkpoint_publisher_authenticity_verified"])

    def test_recomputed_hash_does_not_bypass_byte_budget(self):
        plan = self.plan()
        plan["selected_bytes"] = selection.MAX_BYTES + 1
        plan["plan_digest"] = selection.plan_digest(plan)
        with self.assertRaisesRegex(ValueError, "byte_budget"):
            selection.validate_plan(plan)


class Agent:
    def __init__(self, world):
        self.world, self.name = world, "agent-" + str(len(world.agents))
        world.agents.append(self)
        self.deregistered, self.released = False, []

    def register_memory(self, regions, kind, **kwargs):
        assert kind == "VRAM" and kwargs["backends"] == ["UCX"]
        for actor in self.world.actors:
            for tensor in actor.tensors.values():
                self.world.buffers[tensor.data_ptr()] = tensor
        return regions

    def get_agent_metadata(self):
        return self.name.encode()

    def add_remote_agent(self, raw):
        return b"wrong-agent" if self.world.fault == "remote_agent" else raw

    def get_xfer_descs(self, values, kind):
        assert kind == "VRAM"
        return values

    def initialize_xfer(self, kind, local, remote, agent, **kwargs):
        assert kind == "READ" and kwargs["backends"] == ["UCX"]
        return dict(local=local, remote=remote)

    def transfer(self, handle):
        self.world.events.append("READ")
        source = self.world.buffers[handle["remote"][0][0]]
        target = self.world.buffers[handle["local"][0][0]]
        target.copy_(source)
        if self.world.fault == "content":
            target.view(torch.uint8).reshape(-1)[0] ^= 1

    def check_xfer_state(self, handle):
        return "ERR" if self.world.fault == "NIXL_error" else "DONE"

    def release_xfer_handle(self, handle):
        self.released.append(handle)

    def remove_remote_agent(self, agent):
        self.world.events.append("disconnect_remote")

    def deregister_memory(self, regions, **kwargs):
        self.deregistered = True
        self.world.events.append("deregister_" + self.name)


def actor_fixture(world, role):
    # Explicit test-only constructor bypass. Production constructor rejects CPU.
    actor = object.__new__(core.CheckpointTensorActor)
    actor.role, actor.device, actor.phase = role, torch.device("cpu"), "new"
    actor.tensors, actor.agent, actor.registration = {}, None, None
    actor.handles, actor.manifest, actor.receipts, actor.plan, actor.epoch = [], None, None, None, None
    rank = 0 if role == "source" else 1
    def identity(epoch, requested):
        assert requested == rank
        actor.epoch = epoch
        return dict(actor_id=f"actor{rank}", ray_node_id=f"node{rank}", gpu_uuid=f"gpu{rank}")
    actor.identity = identity
    world.actors.append(actor)
    return actor


@unittest.skipUnless(torch is not None, "requires CPU torch; NIXL is explicitly fake")
class NativeCodeWithFakeTransportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        model, saved, _, _ = fixture(Path(self.tmp.name))
        self.plan = selection.make_plan(model, saved)
        self.world = NS(agents=[], actors=[], buffers={}, events=[], fault=None)
        self.source = actor_fixture(self.world, "source")
        self.target = actor_fixture(self.world, "target")
        for mock in (patch.object(core, "new_agent", side_effect=lambda: Agent(self.world)),
                     patch.object(core, "synchronize", side_effect=lambda d: self.assertEqual(d.type, "cpu"))):
            mock.start()
            self.addCleanup(mock.stop)

    def publish(self):
        return self.source.publish(self.plan, "tx", "epoch", self.target.identity("epoch", 1))

    def test_actual_BF16_bytes_with_fake_NIXL_receipt_preservation_and_ACK_lifetime(self):
        manifest = self.publish()
        pointers = {k: t.data_ptr() for k, t in self.source.tensors.items()}
        # The receiver must never read a checkpoint, even in this CPU test.
        with patch.object(core, "read_selected_payloads", side_effect=AssertionError("target_checkpoint_read")):
            receipts = self.target.receive(self.plan, manifest, "epoch")
        report = core.validate_receipts(self.plan, manifest, receipts, manifest["source"], manifest["target"])
        self.assertEqual(report["peer_bytes"], 48)
        self.assertEqual(report["target_checkpoint_bytes"], 0)
        self.assertEqual(self.world.events.count("READ"), 3)
        self.assertFalse(self.source.agent.deregistered)
        self.source.close_after_receipts(receipts)
        self.assertTrue(self.source.agent.deregistered)
        self.assertEqual(pointers, {k: t.data_ptr() for k, t in self.source.tensors.items()})
        self.assertTrue(self.source.tensors)  # Source pins held through target discard.
        self.assertTrue(self.target.discard(receipts)["candidate_buffers_discarded"])
        self.assertFalse(self.target.tensors)
        self.assertTrue(self.target.agent.deregistered)

    def test_transfer_DONE_but_bad_bytes_is_not_a_receipt_success_or_source_ACK(self):
        manifest = self.publish()
        self.world.fault = "content"
        receipts = self.target.receive(self.plan, manifest, "epoch")
        with self.assertRaisesRegex(ModelContextError, "receipt_mismatch"):
            self.source.close_after_receipts(receipts)
        self.assertFalse(self.source.agent.deregistered)
        self.assertTrue(self.source.tensors)
        with self.assertRaises(ModelContextError):
            self.target.discard(receipts)
        self.assertTrue(self.target.tensors)

    def test_NIXL_error_keeps_unknown_handle_and_both_registered_allocations(self):
        manifest = self.publish()
        self.world.fault = "NIXL_error"
        with self.assertRaisesRegex(RuntimeError, "READ_failed"):
            self.target.receive(self.plan, manifest, "epoch")
        self.assertTrue(self.target.handles)
        self.assertFalse(self.target.agent.released)
        self.assertFalse(self.source.agent.deregistered)
        self.assertFalse(self.target.agent.deregistered)

    def test_one_shared_NIXL_deadline_does_not_release_unknown_handle(self):
        manifest = self.publish()
        clock = NS(now=0.)
        def now():
            clock.now += .25
            return clock.now
        with patch.object(core, "time", NS(monotonic=now, sleep=lambda _: None)), \
                patch.object(Agent, "check_xfer_state", return_value="PROC"):
            with self.assertRaisesRegex(RuntimeError, "READ_failed_or_timeout"):
                self.target.receive(self.plan, manifest, "epoch", timeout_s=1)
        self.assertTrue(self.target.handles)
        self.assertFalse(self.target.agent.released)
        self.assertFalse(self.source.agent.deregistered)

    def test_wrong_agent_identity_and_foreign_epoch_fail_without_READ(self):
        manifest = self.publish()
        with self.assertRaisesRegex(RuntimeError, "epoch_mismatch"):
            self.target.receive(self.plan, manifest, "wrong-epoch")
        self.world.fault = "remote_agent"
        with self.assertRaisesRegex(ModelContextError, "agent_identity"):
            self.target.receive(self.plan, manifest, "epoch")
        self.assertNotIn("READ", self.world.events)

    def test_receipt_wrong_transaction_owner_duplicate_and_checkpoint_fallback_rejected(self):
        manifest = self.publish()
        receipts = self.target.receive(self.plan, manifest, "epoch")
        for key, value in (("transaction_id", "foreign"), ("checkpoint_bytes", 16),
                           ("receiver_owned", False), ("source_allocation", "foreign")):
            bad = copy.deepcopy(receipts)
            bad[0]["weight_receipt"][key] = value
            with self.subTest(key=key), self.assertRaises(ModelContextError):
                core.validate_receipts(self.plan, manifest, bad, manifest["source"], manifest["target"])
        bad = [receipts[0], receipts[0], receipts[2]]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            core.validate_receipts(self.plan, manifest, bad, manifest["source"], manifest["target"])

    def test_source_mutation_after_DONE_is_detected_before_deregistration(self):
        manifest = self.publish()
        receipts = self.target.receive(self.plan, manifest, "epoch")
        next(iter(self.source.tensors.values())).view(torch.uint8).reshape(-1)[0] ^= 1
        with self.assertRaisesRegex(RuntimeError, "source_changed"):
            self.source.close_after_receipts(receipts)
        self.assertFalse(self.source.agent.deregistered)

    def test_single_use_publication_and_READ_no_retry(self):
        manifest = self.publish()
        with self.assertRaisesRegex(RuntimeError, "single_use"):
            self.publish()
        self.target.receive(self.plan, manifest, "epoch")
        with self.assertRaisesRegex(RuntimeError, "single_use"):
            self.target.receive(self.plan, manifest, "epoch")
        self.assertEqual(self.world.events.count("READ"), 3)

    def test_production_constructor_has_no_CPU_fallback(self):
        with patch.object(torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            core.CheckpointTensorActor("source")


class TensorRay(FakeRay):
    __version__ = "2.58.0"

    def __init__(self, fault=None):
        super().__init__(fault)
        self.world = NS(agents=[], actors=[], buffers={}, events=[], fault=fault)
        self.lost = False

    def remote(self, *args, **settings):
        def wrap(cls):
            assert cls is core.CheckpointTensorActor
            assert settings["num_gpus"] == 1 and settings["max_restarts"] == settings["max_task_retries"] == 0
            return TensorRemote(self, settings)
        return wrap(args[0]) if args else wrap

    def kill(self, actor, **kwargs):
        if self.lost:
            raise ConnectionError("lost")
        super().kill(actor, **kwargs)

    def get(self, ref, **kwargs):
        if self.lost:
            raise ConnectionError("lost")
        return super().get(ref, **kwargs)


class TensorRemote:
    def __init__(self, ray, settings):
        self.ray, self.settings = ray, settings

    def options(self, **kwargs):
        return TensorRemote(self.ray, {**self.settings, **kwargs})

    def remote(self, role):
        if self.ray.fault == "actor_creation" and role == "target":
            raise RuntimeError("injected_actor_creation_failure")
        self.ray.events.append("create_" + role)
        return TensorActor(self.ray, role)


class TensorActor:
    def __init__(self, ray, role):
        self.ray, self.role, self.label, self.dead = ray, role, role, False
        self.rank = 0 if role == "source" else 1
        self._actor_id = "actor" + str(self.rank)
        self.native = actor_fixture(ray.world, role)
        self.__ray_ready__ = NS(remote=lambda: Ref(self.ready))
        self.inspect = NS(remote=lambda *a: Ref(lambda: self.inspect_worker(*a)))
        self.publish = NS(remote=lambda *a: Ref(lambda: self.publish_source(*a)))
        self.receive = NS(remote=lambda *a: Ref(lambda: self.native.receive(*a)))
        self.close_after_receipts = NS(remote=lambda *a: Ref(lambda: self.native.close_after_receipts(*a)))
        self.discard = NS(remote=lambda *a: Ref(lambda: self.native.discard(*a)))

    def ready(self):
        if self.dead:
            raise ActorError("dead")
        return True

    def inspect_worker(self, epoch, rank, output, nonce):
        if self.ray.fault != "storage_mismatch":
            (Path(output) / f"tensor-worker-storage-{rank}.json").write_text(json.dumps(dict(rank=rank, nonce=nonce)))
        pgid = next(iter(self.ray.groups))
        return dict(self.native.identity(epoch, rank), rank=rank, topology_epoch=epoch,
            evidence_stage="checkpoint_tensor_actor", placement_group_id=pgid, bundle_index=rank,
            gpu_resource_request=1, full_physical_gpu_verified=True)

    def publish_source(self, *args):
        if self.ray.fault in ("SIGTERM", "SIGINT"):
            signum = getattr(signal, self.ray.fault)
            signal.getsignal(signum)(signum, None)
        if self.ray.fault == "session_loss":
            self.ray.lost = True
            raise ConnectionError("injected_session_loss")
        manifest = self.native.publish(*args)
        if self.ray.fault == "source_mismatch":
            for row in manifest["tensors"]:
                row["digest"] = row["checkpoint_digest"] = "0" * 64
            manifest["manifest_digest"] = core.digest({k: v for k, v in manifest.items() if k != "manifest_digest"})
        return manifest


@unittest.skipUnless(torch is not None, "requires CPU torch; all cluster/transport APIs are fake")
class RunnerLifecycleTests(unittest.TestCase):
    def run_job(self, fault=None, extra=()):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, saved, _, _ = fixture(root)
            ray = TensorRay(fault)
            scheduling = NS(PlacementGroupSchedulingStrategy=lambda **kwargs: kwargs)
            def terminate_fast(ray, actors):
                return runtime.terminate_actors(ray, actors, timeout_s=.02, pause=lambda _: None)
            def ready(ray, pg, mapping):
                if fault == "worker_before_actors":
                    raise RuntimeError("PG_or_worker_changed_before_probe_creation")
                return runtime.verify_ready(ray, pg, mapping)
            with patch.dict(sys.modules, {"ray": ray, "ray.util.scheduling_strategies": scheduling}), \
                    patch.object(runner, "PERSONAL_RESULTS", root), \
                    patch.object(runner, "verify_payload", return_value={}), \
                    patch.object(runner, "verify_ready", side_effect=ready), \
                    patch.object(runner, "terminate_actors", side_effect=terminate_fast), \
                    patch.object(core, "synchronize", return_value=None), \
                    patch.object(core, "new_agent", side_effect=lambda: Agent(ray.world)), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--model", str(model), "--metadata-report", str(saved),
                    "--output-dir", str(root / "result"), "--expected-head-node-id", "head", *extra])
            state = json.loads((root / "result/checkpoint-tensor-state.json").read_text())
            timeline = (root / "result/ray-node-timeline.jsonl").read_text()
            return code, state, ray, timeline

    def test_complete_fake_lifecycle_one_PG_two_actors_no_engine_and_three_receipts(self):
        code, state, ray, timeline = self.run_job()
        self.assertEqual(code, 0, state.get("traceback"))
        self.assertEqual(state["status"], runner.PASS)
        self.assertEqual(ray.events.count("create_initial_PG"), 1)
        self.assertEqual(ray.events.count("create_source"), 1)
        self.assertEqual(ray.events.count("create_target"), 1)
        self.assertEqual(ray.world.events.count("READ"), 3)
        self.assertEqual(len(state["weight_receipts"]), 3)
        self.assertEqual(state["checks"]["target_checkpoint_bytes"], 0)
        self.assertEqual(state["cleanup"]["actor_death_observed"], 2)
        self.assertTrue(state["cleanup"]["PG_removal_acknowledged"])
        self.assertFalse(state["weight_migration_verified"])
        self.assertFalse(state["active_model_rebound"])
        self.assertFalse(state["formal_ready"])
        self.assertIn("registered_GPU_nodes", timeline)

    def test_changed_head_or_other_GPU_use_does_not_create_PG(self):
        code, state, ray, _ = self.run_job(extra=["--expected-head-node-id", "foreign"])
        self.assertEqual(code, 2)
        self.assertNotIn("create_initial_PG", ray.events)
        code, state, ray, _ = self.run_job("conflict")
        self.assertEqual(code, 2)
        self.assertNotIn("create_initial_PG", ray.events)

    def test_worker_loss_before_actors_creates_no_GPU_actor_and_removes_only_PG(self):
        code, state, ray, _ = self.run_job("worker_before_actors")
        self.assertEqual(code, 2)
        self.assertNotIn("create_source", ray.events)
        self.assertTrue(state["cleanup"]["PG_removal_acknowledged"])

    def test_actor_creation_failure_cleans_partially_created_actor_and_one_PG(self):
        code, state, ray, _ = self.run_job("actor_creation")
        self.assertEqual(code, 2)
        self.assertEqual(ray.events.count("create_initial_PG"), 1)
        self.assertEqual(state["cleanup"]["actor_death_observed"], 1)
        self.assertTrue(state["cleanup_confirmed"])

    def test_nonshared_storage_stops_before_any_checkpoint_publication_or_READ(self):
        code, state, ray, _ = self.run_job("storage_mismatch")
        self.assertEqual(code, 2)
        self.assertEqual(len(ray.world.agents), 0)
        self.assertNotIn("READ", ray.world.events)
        self.assertTrue(state["cleanup_confirmed"])

    def test_driver_source_payload_mismatch_stops_before_target_READ(self):
        code, state, ray, _ = self.run_job("source_mismatch")
        self.assertEqual(code, 2)
        self.assertIn("payload_changed", state["error"])
        self.assertNotIn("READ", ray.world.events)
        self.assertTrue(state["cleanup_confirmed"])

    def test_bad_receipt_or_NIXL_error_never_passes_and_kills_receiver_first(self):
        for fault in ("content", "NIXL_error"):
            with self.subTest(fault=fault):
                code, state, ray, _ = self.run_job(fault)
                self.assertEqual(code, 2)
                self.assertFalse(state["native_tensor_transfer_verified"])
                self.assertLess(ray.events.index("kill_target"), ray.events.index("kill_source"))
                self.assertEqual(ray.events.count("create_initial_PG"), 1)
                self.assertTrue(state["cleanup_confirmed"])

    def test_SIGTERM_SIGINT_saved_no_resubmit_and_owned_cleanup(self):
        for sig in ("SIGTERM", "SIGINT"):
            with self.subTest(sig=sig):
                original = signal.getsignal(getattr(signal, sig))
                code, state, ray, _ = self.run_job(sig)
                self.assertEqual(code, 2)
                self.assertIn(sig, state["stop_reason"])
                self.assertTrue(state["cleanup_confirmed"])
                self.assertEqual(ray.events.count("create_initial_PG"), 1)
                self.assertEqual(signal.getsignal(getattr(signal, sig)), original)

    def test_session_loss_is_not_death_or_confirmed_cleanup(self):
        code, state, ray, _ = self.run_job("session_loss")
        self.assertEqual(code, 2)
        self.assertFalse(state["cleanup_confirmed"])
        self.assertTrue(state["cleanup_unconfirmed"])
        self.assertFalse(state["cleanup"]["PG_removal_acknowledged"])
        self.assertEqual(state["cleanup"]["actor_death_observed"], 0)
        self.assertEqual(ray.events.count("create_initial_PG"), 1)


class PackagingAndCPUOnlyTests(unittest.TestCase):
    def test_reused_two_worker_wait_accepts_registration_after_1200_without_actor_work(self):
        self.assertIs(runner.wait_ready, runtime.wait_ready)
        state, calls, saves, samples, elapsed, error = baseline_tests.WaitTests().simulate(registration=1300, ready_at=1320)
        self.assertIsNone(error)
        self.assertEqual(elapsed, 1320)
        self.assertEqual(state["worker_registration_elapsed_s"], 1300)
        self.assertEqual(calls.count("ready_ref"), 1)
        self.assertGreater(len(samples), 120)

    def test_reused_PG_wait_keeps_600_seconds_separate_from_registration(self):
        state, calls, saves, samples, elapsed, error = baseline_tests.WaitTests().simulate(registration=20, ready_at=None)
        self.assertEqual(elapsed, 620)
        self.assertEqual(error, "placement_group_ready_timeout")
        self.assertEqual(state["pg_ready_wait_elapsed_s"], 600)

    def test_extract_manifest_hashes_syntax_and_no_site_packages_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "candidate.tar.gz"
            result = package(archive)
            self.assertFalse(result["job_submitted"])
            target = Path(tmp) / "extracted"
            with tarfile.open(archive) as stream:
                manifest = json.load(stream.extractfile("payload-manifest.json"))
                self.assertEqual(manifest["maximum_GPU_demand"], 2)
                self.assertEqual(len(stream.getmembers()), 15)
                for entry in stream.getmembers():
                    self.assertTrue(entry.isfile())
                    self.assertNotIn("..", Path(entry.name).parts)
                    data = stream.extractfile(entry).read()
                    if entry.name.endswith(".py"):
                        compile(data, entry.name, "exec")
                    if entry.name != "payload-manifest.json":
                        self.assertEqual(hashlib.sha256(data).hexdigest(), manifest["sha256"][entry.name])
                stream.extractall(target, filter="data")
            process = subprocess.run([sys.executable, "-S", str(target / "run_qwen_checkpoint_tensor_smoke.py"),
                "--metadata-report", "/not-read", "--output-dir", "/not-created", "--dry-run"],
                capture_output=True, text=True, timeout=10, cwd=target)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertFalse(report["formal_ready"])
            self.assertEqual(report["maximum_model_engine_loads"], 0)
            with self.assertRaises(FileExistsError):
                package(archive)

    def test_real_fixture_inspect_only_imports_no_Ray_torch_or_NIXL(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, saved, _, _ = fixture(root)
            with patch.object(runner, "PERSONAL_RESULTS", root), \
                    patch.object(runner, "verify_payload", return_value={}), \
                    patch.dict(sys.modules, {"ray": None, "torch": None, "nixl": None}), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = runner.main(["--model", str(model), "--metadata-report", str(saved),
                                    "--output-dir", str(root / "output"), "--inspect-only"])
            state = json.loads((root / "output/checkpoint-tensor-state.json").read_text())
            self.assertEqual(code, 0)
            self.assertEqual(state["status"], "passed_CPU_checkpoint_selection_only")
            self.assertFalse(state["GPU_requests_added"])
            self.assertFalse(state["native_tensor_transfer_verified"])
            self.assertEqual(len(state["checkpoint_payload_digests"]), 3)

    def test_cleanup_confirms_target_death_before_source_and_PG_removal(self):
        ray = FakeRay()
        actors = [NS(_actor_id=f"actor{i}", dead=False, label=str(i)) for i in range(2)]
        for a in actors:
            def probe(a=a):
                if a.dead:
                    raise ActorError("dead")
                return True
            a.__ray_ready__ = NS(remote=lambda probe=probe: Ref(probe))
        group = ray.create_pg([{}] * 2, strategy="STRICT_SPREAD", name="mine")
        result = runner.cleanup_owned(ray, actors, group, {0: "node0", 1: "node1"})
        self.assertTrue(result["confirmed"])
        self.assertLess(ray.events.index("kill_1"), ray.events.index("kill_0"))
        self.assertLess(ray.events.index("kill_0"), ray.events.index("remove_PG"))
        self.assertEqual(result["actor_death_observed"], 2)

    def test_unconfirmed_receiver_death_does_not_explicitly_release_source_or_PG(self):
        ray = FakeRay()
        actors = [NS(_actor_id="source"), NS(_actor_id="target")]
        result = dict(confirmed=False, actor_cleanup=[dict(death_observed=False)], actor_death_observed=0)
        with patch.object(runner, "terminate_actors", return_value=result) as terminate:
            cleanup = runner.cleanup_owned(ray, actors, NS(), {})
        terminate.assert_called_once_with(ray, [actors[1]])
        self.assertFalse(cleanup["confirmed"])
        self.assertFalse(cleanup["PG_removal_acknowledged"])
        self.assertNotIn("remove_PG", ray.events)

    def test_PG_removal_failure_is_not_confirmed_cleanup_and_is_not_retried(self):
        with patch.object(runner, "remove_reservation", side_effect=TimeoutError("not_removed")) as remove:
            result = runner.cleanup_owned(FakeRay(), [], NS(), {})
        remove.assert_called_once()
        self.assertFalse(result["confirmed"])
        self.assertFalse(result["PG_removal_acknowledged"])
        self.assertTrue(result["errors"])
