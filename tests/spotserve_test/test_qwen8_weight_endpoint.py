"""Serialized bindings over CPU buffer transport doubles, not a Ray GPU pass."""

import copy
import json
import pickle
import unittest

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen8_weight_endpoint import Qwen8WeightEndpoint, receipt_from_wire
from sllm.vllm_qwen8_weight_stage import Qwen8WeightPublisher, Qwen8WeightReceiver
from test_qwen8_weight_stage import fixture, free_receiver


def endpoint(parts, owner, role):
    plan, report, evidence, owners, transport = parts
    worker = next(w for w in evidence["workers"] if w["owner"] == owner)
    identity = dict(actor_id="actor-" + owner, ray_node_id=worker["ray_node_id"], pid=101,
                    owner=owner, gpu_uuid=worker["gpu_uuid"])
    result = Qwen8WeightEndpoint(owners[owner], "cpu", role, _identity=lambda *_: copy.deepcopy(identity),
        _publisher=lambda *args: Qwen8WeightPublisher(*args, agent_factory=transport.agent),
        _receiver=lambda *args: Qwen8WeightReceiver(*args, agent_factory=transport.agent))
    return result, identity


def bind(result, parts):
    return json.loads(json.dumps(result.bind(pickle.loads(pickle.dumps(parts[0])), parts[2], parts[1])))


class EndpointTests(unittest.TestCase):
    def test_complete_serialized_endpoint_flow_and_all_peer_receipts_close_source(self):
        parts = fixture()
        sources, targets, bindings, manifests = {}, {}, {}, {}
        for _, owner, _, _ in parts[0].source_bindings:
            source, _ = endpoint(parts, owner, "source")
            sources[owner] = source
            bindings["source", owner] = bind(source, parts)
            manifests[owner] = source.publish(bindings["source", owner], parts[2], parts[1])
        all_receipts = []
        for _, owner in parts[0].target_assignment:
            target, _ = endpoint(parts, owner, "target")
            targets[owner] = target
            bindings["target", owner] = bind(target, parts)
            target.prepare(bindings["target", owner], parts[2], parts[1])
            result = target.stage(bindings["target", owner], parts[2], parts[1], manifests, 1)
            self.assertEqual(result["binding"], bindings["target", owner])
            all_receipts.extend(json.loads(json.dumps(result["local_receipts"])))
            self.assertGreater(target.owned_candidate_bytes(), 0)
        for owner, source in sources.items():
            selected = [r for r in all_receipts if r["mode"] == "peer" and r["source_owner"] == owner]
            result = source.close_publication(bindings["source", owner], selected)
            self.assertFalse(result["source_release_authorized"])
        for owner, target in targets.items():
            target.discard(bindings["target", owner])
            self.assertEqual(target.owned_candidate_bytes(), 0)
        self.assertTrue(all(parts[3][b[1]].pins for b in parts[0].source_bindings))

    def test_worker_replacement_or_binding_replay_is_not_accepted(self):
        for fault in ("actor_id", "ray_node_id", "gpu_uuid", "pid", "binding"):
            parts = fixture()
            target, identity = endpoint(parts, free_receiver(parts), "target")
            binding = bind(target, parts)
            if fault == "binding": binding["session_id"] = "foreign"
            elif fault == "pid": identity[fault] += 1
            else: identity[fault] += "-replaced"
            with self.subTest(fault=fault), self.assertRaises(ModelContextError):
                target.prepare(binding, parts[2], parts[1])
            self.assertIsNone(target.transport)
        parts = fixture()
        target, _ = endpoint(parts, free_receiver(parts), "target")
        bind(target, parts)
        with self.assertRaisesRegex(ModelContextError, "cannot_be_replayed"): bind(target, parts)

    def test_changed_epoch_or_source_before_READ_is_rejected_without_starting_transfer(self):
        for fault in ("epoch", "source"):
            parts = fixture()
            target, _ = endpoint(parts, free_receiver(parts), "target")
            binding = bind(target, parts)
            target.prepare(binding, parts[2], parts[1])
            if fault == "epoch": parts[2]["topology_epoch"] = "next"
            else: parts[1]["workers"][0]["shards"][0]["allocation"] = "changed"
            with self.assertRaises(ModelContextError): target.stage(binding, parts[2], parts[1], {}, 1)
            self.assertEqual(target.phase, "prepared")
            self.assertFalse(any(e[1] == "READ" for e in parts[4].events))
            target.discard(binding)

    def test_unaffected_worker_or_wrong_role_cannot_bind(self):
        parts = fixture()
        for role in ("source", "target"):
            value, _ = endpoint(parts, "owner-2", role)
            with self.assertRaisesRegex(ModelContextError, "unaffected"): bind(value, parts)
        source, _ = endpoint(parts, "owner-0", "source")
        binding = bind(source, parts)
        with self.assertRaises(ModelContextError): source.prepare(binding, parts[2], parts[1])

    def test_candidate_storage_replacement_cannot_create_false_stage_budget_credit(self):
        parts = fixture()
        target, _ = endpoint(parts, free_receiver(parts), "target")
        binding = bind(target, parts)
        target.prepare(binding, parts[2], parts[1])
        self.assertEqual(target.owned_candidate_bytes(), target.transport.allocated_bytes)
        name = next(iter(target.transport.targets))
        target.transport.targets[name] = target.transport.targets[name].clone()
        with self.assertRaisesRegex(ModelContextError, "storage_changed"): target.owned_candidate_bytes()
        with self.assertRaises(ModelContextError): target.discard(binding)

    def test_publication_failure_keeps_owned_transport_object_and_forbids_replay(self):
        parts = fixture()
        source, _ = endpoint(parts, "owner-0", "source")
        binding = bind(source, parts)
        def fail(): raise OSError("registration_outcome_unknown")
        source.publisher_factory = lambda *args: type("Failed", (), {"publish": staticmethod(fail)})()
        with self.assertRaises(OSError): source.publish(binding, parts[2], parts[1])
        self.assertIsNotNone(source.transport)
        self.assertEqual(source.phase, "reconciliation_required")
        with self.assertRaises(ModelContextError): source.publish(binding, parts[2], parts[1])

    def test_bad_wire_receipt_cannot_deregister_source(self):
        for row in ({}, {"target": {}}, {"target": {"shard": {"shape": []}}}):
            with self.assertRaises(ModelContextError): receipt_from_wire(row)


if __name__ == "__main__":
    unittest.main()
