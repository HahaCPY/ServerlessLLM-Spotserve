"""Declared-model reuse contract only; CPU fixtures are not native KV evidence."""

import copy
from dataclasses import asdict, replace
import hashlib
import unittest

from sllm.spot.model_context import ModelContextError, Shard
from sllm.spot.qwen4_existing_target import plan_existing_ep2_target


def fixture():
    required = [Shard("qwen-revision", name, (2, 2), "torch.bfloat16", "contiguous", 8)
                for name in ("layers.0.attention.qkv", "layers.0.shared_expert.w13",
                             "layers.0.gate", "model.embed_tokens.weight")]
    required += [Shard("qwen-revision", f"layers.0.experts.{weight}/logical-expert:{expert}",
                       (2, 2), "torch.bfloat16", "contiguous", 8)
                 for weight in ("w13_weight", "w2_weight") for expert in range(4)]

    def report(instance, *, reverse=False):
        workers = []
        for rank in (0, 1):
            owner = f"{instance}-rank-{rank}"
            shards = []
            for spec in required:
                if "/logical-expert:" in spec.name:
                    expert = int(spec.name.rsplit(":", 1)[1])
                    if expert // 2 != (1 - rank if reverse else rank):
                        continue
                shards.append({"shard": asdict(spec), "owner": owner, "device": "GPU-" + owner,
                    "allocation": owner + ":" + spec.name,
                    "digest": hashlib.sha256(spec.name.encode()).hexdigest()})
            workers.append({"owner": owner, "device": "GPU-" + owner,
                "data_parallel_size": 2, "data_parallel_rank": rank,
                "snapshot_id": "transaction:" + instance, "owner_lifetime": "worker_process",
                "inventory_kind": "loaded_tensor_views_not_checkpoint_metadata",
                "pinned": True, "content_digests_available": True,
                "shards": shards, "shard_count": len(shards)})
        return {"workers": workers, "worker_count": 2}

    return required, report("A"), report("B", reverse=True)


def remove(report, predicate):
    for worker in report["workers"]:
        worker["shards"] = [row for row in worker["shards"] if not predicate(row["shard"]["name"])]
        worker["shard_count"] = len(worker["shards"])


class ExistingEp2TargetTests(unittest.TestCase):
    def build(self, required=None, source=None, target=None):
        defaults = fixture()
        return plan_existing_ep2_target("transaction", source or defaults[1], target or defaults[2],
            required_shards=required if required is not None else defaults[0])

    def test_existing_B_retains_all_weights_and_only_A_is_in_release_plan(self):
        required, source, target = fixture()
        original = copy.deepcopy((source, target))
        result = self.build(required, source, target)
        self.assertEqual({m.mode for m in result.plan.moves}, {"retain"})
        self.assertEqual(result.plan.peer_bytes, 0)
        self.assertEqual(result.plan.checkpoint_bytes, 0)
        self.assertEqual(result.plan.local_repack_bytes, 0)
        self.assertEqual(result.plan.retained_bytes, sum(row["shard"]["nbytes"]
            for worker in target["workers"] for row in worker["shards"]))
        self.assertEqual({r.owner for r in result.plan.releases}, {"A-rank-0", "A-rank-1"})
        self.assertTrue(all(m.source.owner.startswith("B-") for m in result.plan.moves))
        self.assertTrue(all(m.source.allocation == m.target.owner + ":" + m.target.shard.name
                            for m in result.plan.moves))
        self.assertEqual((source, target), original)
        self.assertFalse(hasattr(result, "source_release_authorized"))

    def test_different_valid_expert_placement_does_not_require_peer_reload(self):
        result = self.build()
        routed = [m for m in result.plan.moves if "/logical-expert:" in m.target.shard.name]
        self.assertEqual(len(routed), 8)
        self.assertTrue(all(m.mode == "retain" for m in routed))

    def test_target_revalidation_accepts_same_owner_allocations_in_different_row_order(self):
        result = self.build()
        _, _, current = fixture()
        current["workers"].reverse()
        for worker in current["workers"]:
            worker["shards"].reverse()
        result.verify_target_unchanged(current)

    def test_missing_attention_or_shared_expert_is_not_full_model_reuse(self):
        for fragment in ("attention", "shared_expert", "embed_tokens", "gate"):
            with self.subTest(fragment=fragment):
                required, source, target = fixture()
                remove(target, lambda name: fragment in name)
                with self.assertRaisesRegex(ModelContextError, "nonrouted_replica_coverage"):
                    self.build(required, source, target)

    def test_matching_incomplete_A_B_subsets_do_not_replace_declared_requirements(self):
        required, source, target = fixture()
        for report in (source, target):
            remove(report, lambda name: "shared_expert" in name)
        with self.assertRaisesRegex(ModelContextError, "nonrouted_replica_coverage"):
            self.build(required, source, target)

    def test_missing_expert_or_mismatched_w13_w2_partition_is_rejected(self):
        required, source, target = fixture()
        remove(target, lambda name: name.endswith("w2_weight/logical-expert:0"))
        with self.assertRaisesRegex(ModelContextError, "expert_partition"):
            self.build(required, source, target)

    def test_duplicate_expert_on_both_ranks_is_not_complete_coverage(self):
        required, source, target = fixture()
        for worker in target["workers"]:
            for row in worker["shards"]:
                if row["shard"]["name"].endswith("logical-expert:0"):
                    row["shard"]["name"] = row["shard"]["name"].removesuffix("0") + "2"
                elif row["shard"]["name"].endswith("logical-expert:1"):
                    row["shard"]["name"] = row["shard"]["name"].removesuffix("1") + "3"
        with self.assertRaisesRegex(ModelContextError, "model_coverage"):
            self.build(required, source, target)

    def test_cross_instance_or_replicated_dense_digest_mismatch_rejected(self):
        for scope in ("target", "source"):
            required, source, target = fixture()
            report = target if scope == "target" else source
            for worker in report["workers"]:
                worker["shards"][0]["digest"] = "f" * 64
            with self.assertRaisesRegex(ModelContextError, "weight_content_mismatch"):
                self.build(required, source, target)
        required, source, target = fixture()
        target["workers"][0]["shards"][0]["digest"] = "f" * 64
        with self.assertRaisesRegex(ModelContextError, "replicated_weight_digest"):
            self.build(required, source, target)

    def test_metadata_only_or_unpinned_inventory_rejected(self):
        for field, value in (("content_digests_available", False), ("pinned", False),
                             ("snapshot_id", ""), ("owner_lifetime", "engine_process_unknown")):
            required, source, target = fixture()
            target["workers"][0][field] = value
            with self.assertRaises(ModelContextError):
                self.build(required, source, target)

    def test_four_physical_gpu_owners_must_be_distinct(self):
        required, source, target = fixture()
        worker = target["workers"][0]
        worker["device"] = source["workers"][0]["device"]
        for row in worker["shards"]:
            row["device"] = worker["device"]
        with self.assertRaisesRegex(ModelContextError, "four_distinct"):
            self.build(required, source, target)

    def test_EP1_or_duplicate_rank_cannot_masquerade_as_EP2(self):
        for field, value in (("data_parallel_size", 1), ("data_parallel_rank", 1),
                             ("data_parallel_rank", False)):
            required, source, target = fixture()
            source["workers"][0][field] = value
            with self.assertRaisesRegex(ModelContextError, "two_native_EP2"):
                self.build(required, source, target)

    def test_wrong_model_shape_revision_or_dtype_rejected(self):
        for field, value in (("revision", "another-model"), ("shape", (4, 1)),
                             ("dtype", "torch.float16")):
            required, source, target = fixture()
            target["workers"][0]["shards"][0]["shard"][field] = value
            with self.assertRaisesRegex(ModelContextError, "not_in_model_requirements"):
                self.build(required, source, target)

    def test_target_replacement_reallocation_unpin_or_digest_change_rejected(self):
        result = self.build()
        for fault in ("allocation", "owner", "device", "snapshot", "digest", "unpin"):
            with self.subTest(fault=fault):
                _, _, target = fixture()
                worker = target["workers"][0]
                if fault in ("allocation", "digest"):
                    worker["shards"][0][fault] = "changed"
                elif fault in ("owner", "device"):
                    worker[fault] += "-replaced"
                    for row in worker["shards"]:
                        row[fault] = worker[fault]
                elif fault == "snapshot":
                    worker["snapshot_id"] = "different-pin"
                else:
                    worker["pinned"] = False
                with self.assertRaises(ModelContextError):
                    result.verify_target_unchanged(target)

    def test_declared_manifest_must_be_unique_BF16_and_paired_experts(self):
        required, _, _ = fixture()
        for invalid in ([], required + [required[0]], [replace(r, dtype="torch.float16") for r in required],
                        [r for r in required if not r.name.endswith("w2_weight/logical-expert:0")]):
            with self.assertRaises(ModelContextError):
                self.build(required=invalid)


if __name__ == "__main__":
    unittest.main()
