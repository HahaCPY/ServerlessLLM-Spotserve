"""Small logical-weight fixtures, not Qwen/GPU or successful F1/F2 evidence."""

import copy
from dataclasses import asdict
import hashlib
import unittest

from sllm.spot.model_context import ModelContextError, Shard
from sllm.spot.qwen8_transition_plan import plan_qwen8_transition


def fixture(source_ep=2, expert_count=12):
    names = ["model.embed_tokens.weight", "layers.0.self_attn.qkv_proj.weight",
             "layers.0.shared_expert.gate_up_proj.weight", "layers.0.gate.weight"]
    names += [f"layers.0.experts.{weight}/logical-expert:{expert}"
              for weight in ("w13_weight", "w2_weight") for expert in range(expert_count)]
    specs = [Shard("qwen-fixture", n, (2, 2), "torch.bfloat16", "contiguous", 8) for n in names]
    report, pool = {"worker_count": source_ep, "workers": []}, []
    for i in range(8):
        owner, gpu = f"owner-{i}", f"GPU-{i}"
        instance = "A" if i < source_ep else ("B" if i < source_ep + 2 else None)
        pool.append({"owner": owner, "ray_node_id": f"ray-node-{i}", "gpu_uuid": gpu,
            "state": "ALIVE", "GPU_capacity": 1, "CPU_capacity": 4,
            "instance_id": instance, "target_eligible": True, "source_readable": True,
            "stage_budget_bytes": 10000, "pod_uid": f"pod-uid-{i}",
            "kubernetes_node": None, "physical_host_identity": None})
        if i >= source_ep:
            continue
        shards = []
        for spec in specs:
            if "/logical-expert:" in spec.name and int(spec.name.rsplit(":", 1)[1]) // (expert_count // source_ep) != i:
                continue
            shards.append({"shard": asdict(spec), "owner": owner, "device": gpu,
                "allocation": f"allocation-{i}-" + spec.name,
                "digest": hashlib.sha256(spec.name.encode()).hexdigest()})
        report["workers"].append({"owner": owner, "device": gpu, "data_parallel_size": source_ep,
            "data_parallel_rank": i, "snapshot_id": f"weights-{i}", "pinned": True,
            "owner_lifetime": "worker_process", "inventory_kind": "loaded_tensor_views_not_checkpoint_metadata",
            "content_digests_available": True, "shards": shards, "shard_count": len(shards)})
    return specs, report, {"topology_epoch": "epoch-current", "workers": pool}


def build(specs, report, pool, target_ep=4):
    return plan_qwen8_transition("tx", "A", report, pool, required_shards=specs,
        target_ep_size=target_ep, stage_overhead_bytes={str(r): 16 for r in range(target_ep)})


class Qwen8PlanTests(unittest.TestCase):
    def test_EP2_to_EP4_reuses_surviving_source_and_protects_existing_B(self):
        specs, report, evidence = fixture()
        before = copy.deepcopy((report, evidence))
        result = build(specs, report, evidence)
        targets = {owner for _, owner in result.target_assignment}
        self.assertEqual(len(targets), 4)
        self.assertTrue({"owner-0", "owner-1"} <= targets)
        self.assertFalse(targets & {"owner-2", "owner-3"})
        self.assertEqual(result.protected_instances, ("B",))
        self.assertEqual({m.source.owner for m in result.plan.moves}, {"owner-0", "owner-1"})
        self.assertEqual({m.mode for m in result.plan.moves}, {"retain", "local_repack", "peer"})
        self.assertEqual(result.plan.checkpoint_bytes, 0)
        self.assertTrue(all(r.owner in {"owner-0", "owner-1"} for r in result.plan.releases))
        self.assertEqual((report, evidence), before)
        self.assertFalse(hasattr(result, "source_release_authorized"))

    def test_EP2_EP3_EP4_candidates_and_source_sizes_use_complete_model(self):
        for old_ep in (2, 3, 4):
            for new_ep in (2, 3, 4):
                with self.subTest(old=old_ep, new=new_ep):
                    specs, report, evidence = fixture(old_ep)
                    result = build(specs, report, evidence, new_ep)
                    per_owner = {}
                    for move in result.plan.moves:
                        per_owner.setdefault(move.target.owner, []).append(move)
                    self.assertEqual(len(per_owner), new_ep)
                    self.assertEqual({m.target.shard for m in result.plan.moves}, set(specs))
                    for moves in per_owner.values():
                        self.assertEqual(sum("/logical-expert:" in m.target.shard.name for m in moves), 24 // new_ep)
                        self.assertEqual(sum("/logical-expert:" not in m.target.shard.name for m in moves), 4)

    def test_all_expert_buffers_are_charged_as_new_even_when_logically_local(self):
        specs, report, evidence = fixture()
        result = build(specs, report, evidence)
        for move in result.plan.moves:
            if "/logical-expert:" in move.target.shard.name:
                self.assertNotEqual(move.mode, "retain")
        stage = dict(result.stage_bytes_by_owner)
        for owner in stage:
            additional = sum(m.target.shard.nbytes for m in result.plan.moves
                             if m.target.owner == owner and m.mode != "retain")
            self.assertEqual(stage[owner], additional + 16)

    def test_sixty_experts_accept_Qwen_EP2_EP3_EP4_partitions_without_EP1(self):
        for target_ep in (2, 3, 4):
            specs, report, evidence = fixture(expert_count=60)
            result = build(specs, report, evidence, target_ep)
            counts = {}
            for move in result.plan.moves:
                if "/logical-expert:" in move.target.shard.name:
                    counts[move.target.owner] = counts.get(move.target.owner, 0) + 1
            self.assertEqual(set(counts.values()), {120 // target_ep})
        with self.assertRaisesRegex(ModelContextError, "supported_target_EP"):
            build(specs, report, evidence, 1)

    def test_same_one_two_or_three_physical_hosts_are_not_a_planning_failure(self):
        for hosts in (1, 2, 3):
            specs, report, evidence = fixture()
            for i, worker in enumerate(evidence["workers"]):
                worker.update(kubernetes_node=f"kube-node-{i % hosts}",
                              physical_host_identity=f"verified-host-{i % hosts}")
            self.assertEqual(len(build(specs, report, evidence).target_assignment), 4)
        specs, report, evidence = fixture()  # Host identity may remain unknown.
        self.assertEqual(len(build(specs, report, evidence).target_assignment), 4)

    def test_departing_source_can_supply_pinned_weights_but_not_be_a_target(self):
        specs, report, evidence = fixture()
        evidence["workers"][0]["target_eligible"] = False
        result = build(specs, report, evidence)
        self.assertNotIn("owner-0", dict(result.target_assignment).values())
        self.assertIn("owner-0", {m.source.owner for m in result.plan.moves})
        evidence["workers"][0]["source_readable"] = False
        with self.assertRaisesRegex(ModelContextError, "live_copy"):
            build(specs, report, evidence)

    def test_no_stage_headroom_fails_without_borrowing_B_or_a_ninth_GPU(self):
        specs, report, evidence = fixture()
        for worker in evidence["workers"]:
            worker["stage_budget_bytes"] = 0
        with self.assertRaisesRegex(ModelContextError, "no_memory_feasible"):
            build(specs, report, evidence)
        for worker in evidence["workers"]:
            worker["target_eligible"] = worker["instance_id"] == "B"
        with self.assertRaisesRegex(ModelContextError, "insufficient_unprotected"):
            build(specs, report, evidence)

    def test_missing_dense_or_expert_and_conflicting_dense_digest_rejected(self):
        for name in ("attention", "shared", "embedding", "expert", "digest"):
            specs, report, evidence = fixture()
            worker = report["workers"][0]
            if name == "digest":
                worker["shards"][0]["digest"] = "f" * 64
            else:
                index = {"attention": 1, "shared": 2, "embedding": 0, "expert": 4}[name]
                del worker["shards"][index]
                worker["shard_count"] -= 1
            with self.subTest(name=name), self.assertRaises(ModelContextError):
                build(specs, report, evidence)

    def test_reordered_dynamic_nodes_and_shards_are_valid_not_historical_identity(self):
        specs, report, evidence = fixture()
        result = build(specs, report, evidence)
        report["workers"].reverse()
        evidence["workers"].reverse()
        for worker in report["workers"]:
            worker["shards"].reverse()
        result.verify_before_staging(evidence, report)

    def test_replaced_worker_epoch_or_ownership_requires_replan(self):
        specs, report, evidence = fixture()
        result = build(specs, report, evidence)
        for fault in ("epoch", "ray_node_id", "gpu_uuid", "pod_uid", "instance_id", "CPU_capacity", "host"):
            current = copy.deepcopy(evidence)
            if fault == "epoch":
                current["topology_epoch"] = "next-epoch"
            elif fault == "host":
                current["workers"][7]["physical_host_identity"] = "changed"
            elif fault == "CPU_capacity":
                current["workers"][7][fault] = 2
            else:
                current["workers"][7][fault] = "changed"
            with self.subTest(fault=fault), self.assertRaisesRegex(ModelContextError, "replan_required"):
                result.verify_before_staging(current, report)

    def test_staging_headroom_and_source_pin_allocation_revalidated(self):
        specs, report, evidence = fixture()
        result = build(specs, report, evidence)
        owner, needed = result.stage_bytes_by_owner[0]
        next(w for w in evidence["workers"] if w["owner"] == owner)["stage_budget_bytes"] = needed - 1
        with self.assertRaisesRegex(ModelContextError, "headroom_no_longer"):
            result.verify_before_staging(evidence, report)
        specs, report, evidence = fixture()
        for fault in ("snapshot_id", "allocation", "pinned"):
            current = copy.deepcopy(report)
            worker = current["workers"][0]
            if fault == "allocation": worker["shards"][0][fault] = "new-allocation"
            elif fault == "pinned": worker[fault] = False
            else: worker[fault] = "other-pin"
            with self.subTest(fault=fault), self.assertRaises(ModelContextError):
                result.verify_before_staging(evidence, current)

    def test_duplicate_GPU_or_Ray_node_and_missing_capacity_rejected(self):
        for field in ("gpu_uuid", "ray_node_id", "owner", "CPU_capacity", "GPU_capacity", "stage_budget_bytes"):
            specs, report, evidence = fixture()
            if field in ("owner", "ray_node_id", "gpu_uuid"):
                evidence["workers"][7][field] = evidence["workers"][0][field]
            else:
                evidence["workers"][7].pop(field)
            with self.subTest(field=field), self.assertRaises(ModelContextError):
                build(specs, report, evidence)

    def test_four_GPU_or_ninth_worker_layout_is_not_this_eight_worker_plan(self):
        for count in (4, 9):
            specs, report, evidence = fixture()
            evidence["workers"] = (evidence["workers"] * 2)[:count]
            with self.assertRaisesRegex(ModelContextError, "exact_eight_worker"):
                build(specs, report, evidence)

    def test_non_linear_source_expert_maps_are_valid_if_w13_w2_ownership_agrees(self):
        specs, report, evidence = fixture()
        for worker in report["workers"]:
            for row in worker["shards"]:
                if "/logical-expert:" in row["shard"]["name"]:
                    name, expert = row["shard"]["name"].rsplit(":", 1)
                    row["shard"]["name"] = name + ":" + str(11 - int(expert))
                    row["digest"] = hashlib.sha256(row["shard"]["name"].encode()).hexdigest()
        result = build(specs, report, evidence, 3)
        self.assertEqual(result.plan.checkpoint_bytes, 0)
        self.assertEqual({m.target.shard for m in result.plan.moves}, set(specs))

    def test_explicit_model_manifest_and_KV_stage_overhead_cannot_be_inferred_away(self):
        specs, report, evidence = fixture()
        for invalid in ([], specs + [specs[0]], specs[:-1]):
            with self.assertRaises(ModelContextError): build(invalid, report, evidence)
        with self.assertRaisesRegex(ModelContextError, "per_rank_KV"):
            plan_qwen8_transition("tx", "A", report, evidence, required_shards=specs,
                                 target_ep_size=4, stage_overhead_bytes={})


if __name__ == "__main__":
    unittest.main()
