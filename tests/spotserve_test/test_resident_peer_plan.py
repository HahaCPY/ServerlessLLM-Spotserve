"""Necessary joining-worker identity/coverage checks; no GPU transport claims."""

import copy
from dataclasses import asdict
import unittest

from sllm.spot.model_context import ModelContextError, Shard
from sllm.spot.resident_peer_plan import joining_peer_plan, verify_peer_agent_identity


def fixtures(rank=0):
    source = {"snapshot_id": "pin", "owner": "source", "device": "gpu0",
              "inventory_kind": "loaded_tensor_views_not_checkpoint_metadata",
              "content_digests_available": True, "pinned": True,
              "data_parallel_rank": 0, "data_parallel_size": 1, "shards": []}
    target = dict(source, owner="target", device="gpu2", data_parallel_size=2,
                  data_parallel_rank=rank, pinned=False, content_digests_available=False, shards=[])
    for name in ["attention.weight", "embedding.weight"] + [
            f"layers.0.experts.{weight}/logical-expert:{expert}"
            for weight in ("w13_weight", "w2_weight") for expert in range(40)]:
        spec = asdict(Shard("fingerprint", name, (2, 2), "torch.bfloat16", "contiguous", 8))
        row = {"shard": spec, "owner": "source", "device": "gpu0", "allocation": name, "digest": "a" * 64}
        source["shards"].append(row)
        if "/logical-expert:" not in name or int(name.rsplit(":", 1)[1]) // 20 == rank:
            target["shards"].append(dict(row, owner="target", device="gpu2", allocation="new:" + name, digest=None))
    return {"transaction_id": "txn", "model_fingerprint": "fingerprint", "inventory": source}, target


def plan(source, target):
    return joining_peer_plan(source, target, expected_fingerprint="fingerprint", expected_transaction="txn")


class JoiningPeerPlanTests(unittest.TestCase):
    def test_SDK_bytes_identity_is_compared_strictly_without_changing_the_SDK_key(self):
        self.assertEqual(verify_peer_agent_identity(b"source", "source"), b"source")
        self.assertEqual(verify_peer_agent_identity("source", "source"), "source")
        for value in (b"other", "other", b"\xff", None):
            with self.subTest(value=value), self.assertRaises(ModelContextError):
                verify_peer_agent_identity(value, "source")

    def test_both_ranks_cover_all_experts_and_all_nonrouted_weights_without_checkpoint(self):
        names = set()
        for rank in (0, 1):
            source, target = fixtures(rank)
            result = plan(source, target)
            self.assertTrue(all(move.mode == "peer" for move in result.moves))
            names.update(move.target.shard.name for move in result.moves)
        self.assertEqual(names, {row["shard"]["name"] for row in source["inventory"]["shards"]})

    def test_missing_attention_or_expert_shard_cannot_pass(self):
        for index in (0, 10):
            source, target = fixtures()
            del target["shards"][index]
            with self.subTest(index=index), self.assertRaises(ModelContextError):
                plan(source, target)

    def test_wrong_transaction_revision_shape_and_duplicate_shard_rejected(self):
        for change in ("txn", "revision", "shape", "duplicate"):
            source, target = fixtures()
            if change == "txn":
                source["transaction_id"] = "stale"
            elif change == "revision":
                target["shards"][0]["shard"] = dict(target["shards"][0]["shard"], revision="wrong")
            elif change == "shape":
                target["shards"][0]["shard"] = dict(target["shards"][0]["shard"], shape=(4, 1))
            else:
                target["shards"].append(copy.deepcopy(target["shards"][0]))
            with self.subTest(change=change), self.assertRaises(ModelContextError):
                plan(source, target)

    def test_unpinned_or_same_GPU_source_is_not_joining_peer_evidence(self):
        for change in ("unpinned", "same_GPU"):
            source, target = fixtures()
            if change == "unpinned":
                source["inventory"]["pinned"] = False
            else:
                target["device"] = "gpu0"
            with self.subTest(change=change), self.assertRaises(ModelContextError):
                plan(source, target)


if __name__ == "__main__":
    unittest.main()
