"""Actual CPU BF16 buffers with an injected READ double, not CUDA/NIXL proof."""

import ast
import ctypes
import hashlib
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import torch

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen8_transition_plan import plan_qwen8_transition
from sllm.vllm_model_context import WorkerModelContext, allocation_identity, tensor_digest
from sllm.vllm_nixl_handoff import digest
from sllm.vllm_qwen8_weight_stage import Qwen8WeightPublisher, Qwen8WeightReceiver
from test_qwen8_transition_plan import fixture as plan_fixture


class Transport:
    def __init__(self):
        self.agents, self.events = [], []
        self.pending = self.corrupt = self.wrong_remote = self.cleanup_failure = False

    def agent(self):
        agent = Agent(self, "agent-" + str(len(self.agents)))
        self.agents.append(agent)
        return agent


class Agent:
    def __init__(self, transport, name):
        self.transport, self.name = transport, name
        self.active_handles, self.registrations = [], []

    def register_memory(self, rows, kind, backends):
        self.registrations.append(rows)
        self.transport.events.append((self.name, "register"))
        return rows

    def get_agent_metadata(self):
        return self.name.encode()

    def add_remote_agent(self, metadata):
        return b"foreign" if self.transport.wrong_remote else metadata

    def get_xfer_descs(self, rows, kind):
        return rows

    def initialize_xfer(self, operation, local, remote, agent, backends):
        assert operation == "READ" and len(local) == len(remote)
        handle = (local, remote)
        self.active_handles.append(handle)
        self.transport.events.append((self.name, "initialize_READ"))
        return handle

    def transfer(self, handle):
        self.transport.events.append((self.name, "READ"))
        if self.transport.pending:
            return
        for destination, source in zip(*handle):
            assert destination[1] == source[1]
            # Pointers refer only to owned CPU fixture tensors. No networking.
            ctypes.memmove(destination[0], source[0], source[1])
        if self.transport.corrupt:
            ctypes.c_ubyte.from_address(handle[0][0][0]).value ^= 1

    def check_xfer_state(self, handle):
        return "PROC" if self.transport.pending else "DONE"

    def release_xfer_handle(self, handle):
        if self.transport.cleanup_failure:
            raise OSError("injected_handle_cleanup_failure")
        self.active_handles.remove(handle)
        self.transport.events.append((self.name, "release_handle"))

    def deregister_memory(self, rows, backends):
        self.registrations.remove(rows)
        self.transport.events.append((self.name, "deregister"))

    def remove_remote_agent(self, remote):
        self.transport.events.append((self.name, "remove_remote"))


def fixture(source_ep=2, target_ep=4, expert_count=12):
    specs, report, evidence = plan_fixture(source_ep, expert_count)
    owners = {}
    for worker in evidence["workers"]:
        owner = WorkerModelContext(worker["gpu_uuid"])
        owner.owner_id = worker["owner"]  # Deterministic test identity, not runtime evidence.
        owners[owner.owner_id] = owner
    for worker in report["workers"]:
        tensors = {}
        for row in worker["shards"]:
            name = row["shard"]["name"]
            value = 1 + hashlib.sha256(name.encode()).digest()[0]
            tensor = torch.full(tuple(row["shard"]["shape"]), value, dtype=torch.bfloat16)
            tensors[name] = tensor
            row.update(allocation=allocation_identity(worker["owner"], tensor), digest=tensor_digest(tensor))
        owners[worker["owner"]].pins[worker["snapshot_id"]] = tensors
    plan = plan_qwen8_transition("tx", "A", report, evidence, required_shards=specs,
        target_ep_size=target_ep, stage_overhead_bytes={str(rank): 128 + expert_count * 4 for rank in range(target_ep)})
    transport = Transport()
    return plan, report, evidence, owners, transport


def publisher(parts, owner_id):
    plan, report, evidence, owners, transport = parts
    node = next(w["ray_node_id"] for w in evidence["workers"] if w["owner"] == owner_id)
    return Qwen8WeightPublisher(plan, evidence, report, owners[owner_id], node, "cpu", agent_factory=transport.agent)


def receiver(parts, owner_id, **kwargs):
    plan, report, evidence, owners, transport = parts
    node = next(w["ray_node_id"] for w in evidence["workers"] if w["owner"] == owner_id)
    return Qwen8WeightReceiver(plan, evidence, report, owners[owner_id], node, "cpu",
                               agent_factory=transport.agent, **kwargs)


def publish_all(parts):
    publishers, manifests = {}, {}
    for _, owner, _, _ in parts[0].source_bindings:
        publishers[owner] = publisher(parts, owner)
        manifests[owner] = publishers[owner].publish()
    return publishers, manifests


def free_receiver(parts):
    source_owners = {b[1] for b in parts[0].source_bindings}
    return next(owner for _, owner in parts[0].target_assignment if owner not in source_owners)


class WeightStageTests(unittest.TestCase):
    def test_real_BF16_buffer_contents_local_repack_peer_dense_and_source_preservation(self):
        parts = fixture()
        plan, report, evidence, owners, transport = parts
        before = {owner: {name: (allocation_identity(owner, t), tensor_digest(t))
                         for pin in ctx.pins.values() for name, t in pin.items()}
                  for owner, ctx in owners.items()}
        publishers, manifests = publish_all(parts)
        receivers, all_receipts = [], []
        for _, owner in plan.target_assignment:
            stage = receiver(parts, owner)
            prepared = stage.prepare()
            self.assertLessEqual(prepared["allocated_weight_and_map_bytes"], stage.planned_stage_bytes)
            report = stage.stage(manifests, timeout_s=1)
            self.assertEqual(report["status"], "staged")
            self.assertEqual(report["transport_scope"], "injected_CPU_test_only")
            self.assertFalse(report["active_model_rebound"])
            self.assertFalse(report["checkpoint_fallback_used"])
            self.assertFalse(report["gpu_transition_verified"])
            self.assertFalse(report["formal_ready"])
            for receipt in stage.receipts:
                self.assertEqual(tensor_digest(stage.targets[receipt.target.shard.name]), receipt.digest)
            for name, buffers in stage.buffers.items():
                self.assertEqual(buffers["w13_weight"].shape[0], buffers["w2_weight"].shape[0])
                self.assertEqual(int((buffers["expert_map"] >= 0).sum()), 3)
            all_receipts.extend(stage.receipts)
            receivers.append(stage)
        self.assertEqual(sum(s.peer_bytes for s in receivers), plan.plan.peer_bytes)
        self.assertEqual(sum(s.local_repack_bytes for s in receivers), plan.plan.local_repack_bytes)
        self.assertTrue(any("shared_expert" in r.target.shard.name and r.mode == "peer" for r in all_receipts))
        for owner, pub in publishers.items():
            pub.close_after_peer_receipts([r for r in all_receipts if r.mode == "peer" and r.source_owner == owner])
            self.assertEqual(pub.status, "closed_source_still_pinned")
        for stage in receivers:
            stage.discard()
            self.assertFalse(stage.targets)
        after = {owner: {name: (allocation_identity(owner, t), tensor_digest(t))
                        for pin in ctx.pins.values() for name, t in pin.items()}
                 for owner, ctx in owners.items()}
        self.assertEqual(before, after)
        self.assertTrue(all(not a.active_handles and not a.registrations for a in transport.agents))

    def test_EP2_EP3_EP4_transfer_partitions_not_only_old_EP4_to_EP3(self):
        for old, new in ((2, 3), (3, 4), (4, 2), (2, 2)):
            with self.subTest(old=old, new=new):
                parts = fixture(old, new)
                _, manifests = publish_all(parts)
                for _, owner in parts[0].target_assignment:
                    stage = receiver(parts, owner)
                    stage.prepare()
                    self.assertEqual(stage.stage(manifests, timeout_s=1)["status"], "staged")
                    stage.discard()

    def test_native_CPU_fallback_and_unaffected_B_receiver_are_forbidden(self):
        parts = fixture()
        plan, report, evidence, owners, transport = parts
        with self.assertRaisesRegex(ModelContextError, "CPU_only_with_explicit"):
            Qwen8WeightReceiver(plan, evidence, report, owners[free_receiver(parts)],
                next(w["ray_node_id"] for w in evidence["workers"] if w["owner"] == free_receiver(parts)), "cpu")
        with self.assertRaisesRegex(ModelContextError, "not_unaffected"):
            receiver(parts, "owner-2")
        with self.assertRaisesRegex(ModelContextError, "only_affected"):
            publisher(parts, "owner-2")

    def test_native_path_requires_existing_Ray_context_never_autostarts_one(self):
        parts = fixture()
        plan, report, evidence, owners, transport = parts
        owner = free_receiver(parts)
        node = next(w["ray_node_id"] for w in evidence["workers"] if w["owner"] == owner)
        ray = ModuleType("ray")
        ray.is_initialized = lambda: False
        with patch.dict(sys.modules, {"ray": ray}), patch.object(torch.cuda, "get_device_properties",
                side_effect=AssertionError("must not initialize CUDA")):
            with self.assertRaisesRegex(ModelContextError, "no_auto_init"):
                Qwen8WeightReceiver(plan, evidence, report, owners[owner], node, "cuda:0")

    def test_free_worker_can_READ_from_two_source_ranks_without_an_EP_collective(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        target = next(owner for _, owner in parts[0].target_assignment if len({
            m.source.owner for m in parts[0].plan.moves if m.target.owner == owner and m.mode == "peer"}) == 2)
        stage = receiver(parts, target)
        stage.prepare()
        stage.stage(manifests, timeout_s=1)
        self.assertEqual(len([e for e in parts[4].events if e == (stage.agent.name, "READ")]), 2)

    def test_bad_manifest_epoch_owner_view_or_digest_rejected_before_any_READ(self):
        for fault in ("epoch", "owner", "digest", "size", "coverage"):
            parts = fixture()
            _, manifests = publish_all(parts)
            stage = receiver(parts, free_receiver(parts))
            stage.prepare()
            source = next(m.source.owner for m in stage.moves if m.mode == "peer")
            manifest = manifests[source]
            if fault == "epoch": manifest["topology_epoch"] = "old-epoch"
            elif fault == "owner": manifest["owner"] = "unrelated-B"
            elif fault == "digest": manifest["manifest_digest"] = "bad"
            elif fault == "coverage": manifest["views"].pop(next(iter(manifest["views"])))
            else: next(iter(manifest["views"].values()))["nbytes"] += 1
            if fault != "digest":
                manifest["manifest_digest"] = digest({k: v for k, v in manifest.items() if k != "manifest_digest"})
            with self.subTest(fault=fault), self.assertRaises(ModelContextError):
                stage.stage(manifests, timeout_s=1)
            self.assertEqual(stage.status, "prepared")
            self.assertFalse(any(e[1] == "READ" for e in parts[4].events))
            stage.discard()

    def test_native_agent_identity_mismatch_keeps_buffers_and_never_reads_foreign_owner(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        stage = receiver(parts, free_receiver(parts))
        stage.prepare()
        parts[4].wrong_remote = True
        with self.assertRaisesRegex(ModelContextError, "agent_identity_mismatch"):
            stage.stage(manifests, timeout_s=1)
        with self.assertRaisesRegex(ModelContextError, "transport_is_uncertain"):
            stage.discard()
        self.assertTrue(stage.targets)
        self.assertFalse(any(e[1] == "READ" for e in parts[4].events))

    def test_timed_out_READ_does_not_release_handle_registration_or_candidate_storage(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        tick = [0.0]
        def clock():
            tick[0] += .1
            return tick[0]
        stage = receiver(parts, free_receiver(parts), clock=clock, pause=lambda _: None)
        stage.prepare()
        parts[4].pending = True
        with self.assertRaisesRegex(ModelContextError, "not_completed"):
            stage.stage(manifests, timeout_s=.5)
        self.assertTrue(stage.handles and stage.registrations and stage.targets)
        self.assertFalse(stage.all_transfers_done)
        self.assertFalse(any(e[1] in ("release_handle", "deregister") for e in parts[4].events))
        with self.assertRaises(ModelContextError): stage.discard()
        with self.assertRaises(ModelContextError): stage.stage(manifests, timeout_s=.5)

    def test_completed_but_corrupt_READ_fails_digest_then_can_discard_not_release_source(self):
        parts = fixture()
        publishers, manifests = publish_all(parts)
        stage = receiver(parts, free_receiver(parts))
        stage.prepare()
        parts[4].corrupt = True
        with self.assertRaisesRegex(ModelContextError, "receipt_mismatch"):
            stage.stage(manifests, timeout_s=1)
        self.assertEqual(stage.status, "verification_failed_source_unchanged")
        self.assertTrue(stage.all_transfers_done)
        stage.discard()
        self.assertFalse(stage.targets)
        for pub in publishers.values():
            if pub.moves:
                with self.assertRaisesRegex(ModelContextError, "all_peer_weight_receipts"):
                    pub.close_after_peer_receipts([])
                self.assertIsNotNone(pub.registrations)

    def test_partial_or_foreign_peer_receipts_cannot_close_source_publication(self):
        parts = fixture()
        publishers, manifests = publish_all(parts)
        stage = receiver(parts, free_receiver(parts))
        stage.prepare()
        stage.stage(manifests, timeout_s=1)
        pub = next(p for p in publishers.values() if p.moves)
        receipts = [r for r in stage.receipts if r.mode == "peer" and r.source_owner == pub.owner.owner_id]
        with self.assertRaises(ModelContextError): pub.close_after_peer_receipts(receipts)
        if receipts:
            with self.assertRaises(ModelContextError):
                pub.close_after_peer_receipts([replace(receipts[0], transaction_id="foreign")])
        self.assertEqual(pub.status, "published")

    def test_source_allocation_replacement_or_topology_change_prevents_publication(self):
        parts = fixture()
        pub = publisher(parts, "owner-0")
        move = pub.moves[0]
        pin = parts[3]["owner-0"].pins[parts[0].source_bindings[0][3]]
        pin[move.source.shard.name] = pin[move.source.shard.name].clone()
        with self.assertRaisesRegex(ModelContextError, "allocation_changed"):
            pub.publish()
        self.assertEqual(pub.status, "publication_in_doubt_keep_source_pins")
        parts = fixture()
        parts[2]["topology_epoch"] = "replaced"
        with self.assertRaisesRegex(ModelContextError, "replan_required"):
            publisher(parts, "owner-0")

    def test_cleanup_error_after_DONE_is_not_reported_as_staged_or_safe_discard(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        stage = receiver(parts, free_receiver(parts))
        stage.prepare()
        parts[4].cleanup_failure = True
        with self.assertRaisesRegex(OSError, "cleanup_failure"):
            stage.stage(manifests, timeout_s=1)
        self.assertEqual(stage.status, "completed_transport_cleanup_requires_reconciliation")
        self.assertTrue(stage.targets and stage.handles)
        with self.assertRaises(ModelContextError): stage.discard()

    def test_prepare_and_publication_are_single_use_and_small_map_budget_is_rejected(self):
        parts = fixture()
        pub = publisher(parts, "owner-0")
        pub.publish()
        with self.assertRaisesRegex(ModelContextError, "cannot_be_replayed"): pub.publish()
        stage = receiver(parts, free_receiver(parts))
        stage.prepare()
        with self.assertRaisesRegex(ModelContextError, "cannot_be_replayed"): stage.prepare()
        parts = fixture()
        plan = parts[0]
        owner = free_receiver(parts)
        moves = [m for m in plan.plan.moves if m.target.owner == owner]
        weight_bytes = sum(m.target.shard.nbytes for m in moves if m.mode != "retain")
        lowered = replace(plan, stage_bytes_by_owner=tuple((o, weight_bytes if o == owner else b)
            for o, b in plan.stage_bytes_by_owner))
        parts = (lowered, *parts[1:])
        stage = receiver(parts, owner)
        with self.assertRaisesRegex(ModelContextError, "overhead_does_not_cover"):
            stage.prepare()
        self.assertEqual(stage.status, "prepare_failed_no_transfer")
        stage.discard()

    def test_publisher_owns_tensor_references_even_if_external_pin_ledger_changes(self):
        parts = fixture()
        pub = publisher(parts, "owner-0")
        manifest = pub.publish()
        held = dict(pub.tensors)
        parts[3]["owner-0"].pins.clear()
        self.assertTrue(pub.tensors)
        for name, tensor in held.items():
            self.assertIs(pub.tensors[name], tensor)
            self.assertEqual(tensor.data_ptr(), manifest["views"][name]["address"])

    def test_retained_source_unpin_after_prepare_stops_before_any_peer_READ(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        stage = receiver(parts, "owner-0")
        stage.prepare()
        parts[3]["owner-0"].pins.clear()
        with self.assertRaisesRegex(ModelContextError, "allocation_changed"):
            stage.stage(manifests, timeout_s=1)
        self.assertEqual(stage.status, "prepared")
        self.assertFalse(any(e[1] == "READ" for e in parts[4].events))
        stage.discard()

    def test_completed_READ_after_local_deadline_cannot_report_staged(self):
        parts = fixture()
        _, manifests = publish_all(parts)
        ticks = iter([0.0, .1, 2.0])
        stage = receiver(parts, free_receiver(parts), clock=lambda: next(ticks))
        stage.prepare()
        with self.assertRaisesRegex(ModelContextError, "completed_after_deadline"):
            stage.stage(manifests, timeout_s=1)
        self.assertEqual(stage.status, "transport_in_doubt_keep_all_buffers_and_sources")
        self.assertTrue(stage.targets and stage.handles)

    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM source")
    def test_sixty_expert_maps_match_actual_pinned_vLLM_linear_layout(self):
        path = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"]) / "moe_layer.py"
        tree = ast.parse(path.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "determine_expert_map")
        namespace = {"torch": torch, "ExpertPlacementStrategy": str}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        for size in (2, 3, 4):
            parts = fixture(target_ep=size, expert_count=60)
            for slot, owner in parts[0].target_assignment:
                stage = receiver(parts, owner)
                stage.prepare()
                count, expected, _ = namespace["determine_expert_map"](size, int(slot), 60)
                for buffers in stage.buffers.values():
                    self.assertEqual(buffers["w13_weight"].shape[0], count)
                    torch.testing.assert_close(buffers["expert_map"], expected, rtol=0, atol=0)
                stage.discard()


if __name__ == "__main__":
    unittest.main()
