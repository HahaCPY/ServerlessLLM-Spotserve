"""Explicit diagnostic outcomes; synthetic CPU evidence is not GPU validation."""

import asyncio
import copy
import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("topology_evidence", ROOT / "deploy/cscc-ray/topology_evidence.py")
topology = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = topology
spec.loader.exec_module(topology)


def ranks(hosts=("a", "a", "b", "c"), *, stage="engine", epoch="epoch1"):
    return [dict(rank=i, topology_epoch=epoch, evidence_stage=stage,
        ray_node_id=f"ray-{i}", actor_id=f"actor-{i}", pod_name=f"pod-{i}", pod_uid=f"uid-{i}",
        kubernetes_node_name=f"k8s-{host}", physical_host_id=host, host_identity_verified=True,
        placement_group_id=f"pg-{i}", bundle_index=1, gpu_uuid=f"gpu-{i}",
        gpu_resource_request=1, full_physical_gpu_verified=True,
        GPU_capacity=1, is_head=False) for i, host in enumerate(hosts)]


class OutcomeTests(unittest.TestCase):
    def check(self, rows, **kwargs):
        return topology.validate(rows, epoch="epoch1", count=4, **kwargs)

    def test_four_independent_GPUs_same_host_pass_agnostic_and_same_host(self):
        for requested in ("topology_agnostic", "same_host"):
            row = self.check(ranks(("a",) * 4), requested=requested)
            self.assertEqual(row["status"], "passed")
            self.assertEqual(row["observed_host_count"], 1)
            self.assertTrue(row["gpu_isolation_verified"])

    def test_2_2_and_2_1_1_pass_without_fixed_host_names_or_node_ids(self):
        for hosts in (("x", "x", "y", "y"), ("m", "m", "n", "o")):
            for requested in ("topology_agnostic", "cross_host"):
                row = self.check(ranks(hosts), requested=requested)
                self.assertEqual(row["status"], "passed")
                self.assertEqual(row["observed_host_count"], len(set(hosts)))

    def test_duplicate_GPU_is_failed_not_merely_blocked(self):
        rows = ranks()
        rows[3]["gpu_uuid"] = rows[0]["gpu_uuid"]
        row = self.check(rows)
        self.assertEqual(row["status"], "failed")
        self.assertEqual(row["reason"], "duplicate_physical_GPU")

    def test_missing_host_metadata_is_unknown_and_does_not_block_numerics(self):
        rows = ranks()
        for row in rows:
            row.update(pod_uid=None, kubernetes_node_name=None, physical_host_id=None, host_identity_verified=False)
        result = self.check(rows)
        self.assertEqual(result["status"], "passed")
        self.assertIsNone(result["observed_host_count"])
        self.assertFalse(result["host_identity_verified"])
        self.assertTrue(result["gpu_isolation_verified"])
        self.assertEqual(self.check(rows, requested="cross_host")["status"], "blocked")

    def test_single_host_cross_host_is_blocked_not_waiting(self):
        result = self.check(ranks(("a",) * 4), requested="cross_host")
        self.assertEqual(result["status"], "blocked")
        self.assertIn("no_wait", result["reason"])

    def test_worker_replacement_PG_mismatch_and_epoch_change_fail(self):
        before = ranks()
        for key, value in (("pod_uid", "replaced"), ("ray_node_id", "other-node"),
                           ("gpu_uuid", "new-gpu"), ("topology_epoch", "epoch2"),
                           ("actor_id", "restarted")):
            rows = copy.deepcopy(before)
            rows[1][key] = value
            with self.subTest(key=key):
                result = self.check(rows, expected=before)
                self.assertEqual(result["status"], "failed")
                self.assertFalse(result["topology_verified"])

    def test_released_reservation_probe_cannot_certify_engine(self):
        result = self.check(ranks(stage="pg_probe"))
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reason"], "actual_actor_stage_not_verified")

    def test_new_engine_actors_can_use_same_planned_devices_but_need_fresh_evidence(self):
        result = self.check(ranks(), expected=ranks(stage="pg_probe"))
        self.assertEqual(result["status"], "passed")
        rows = ranks()
        rows[0]["gpu_uuid"] = None
        self.assertEqual(self.check(rows, expected=ranks(stage="pg_probe"))["status"], "blocked")

    def test_PG_ready_but_actor_not_bound_to_owned_bundle_is_blocked(self):
        rows = topology.bind_engine_bundles(ranks(), [])
        result = self.check(rows)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["reason"], "actual_actor_bundle_allocation_unverified")

    def test_rank_count_resource_request_and_actor_duplicates_are_failed(self):
        self.assertEqual(self.check(ranks()[:3])["status"], "blocked")
        for key, value in (("rank", 0), ("gpu_resource_request", .5), ("actor_id", "actor-0")):
            rows = ranks()
            rows[1][key] = value
            self.assertEqual(self.check(rows)["status"], "failed")

    def test_hostnames_and_boot_ids_do_not_become_host_proof(self):
        row = topology.attach_host(dict(pod_name="gpu1", kernel_boot_id="boot-x", hostname="gpu1"), {})
        self.assertIsNone(row["physical_host_id"])
        self.assertFalse(row["host_identity_verified"])

    def test_attestation_needs_runtime_Pod_UID_and_node_not_just_file_claim(self):
        attested = {"k8s-a": dict(physical_host_id="host-a", verified=True,
            source="platform_attested_mapping", evidence_reference="admin-inventory-20261115")}
        unknown = topology.attach_host(dict(pod_name="pod", kubernetes_node_name="k8s-a"), attested)
        self.assertFalse(unknown["host_identity_verified"])
        known = topology.attach_host(dict(pod_name="pod", pod_uid="uid", kubernetes_node_name="k8s-a"), attested)
        self.assertTrue(known["host_identity_verified"])

    def test_cross_host_selection_requires_GPU_workers_and_verified_hosts(self):
        rows = ranks(("a", "a", "b", "c"))
        self.assertEqual(topology.cross_host_pair(rows), (0, 2))
        for key, value in (("is_head", True), ("GPU_capacity", 0), ("host_identity_verified", False)):
            changed = copy.deepcopy(rows)
            changed[1][key] = value
            self.assertEqual(topology.cross_host_pair(changed), (0, 2))
            changed = copy.deepcopy(rows[:2])
            changed[1][key] = value
            with self.assertRaises(RuntimeError):
                topology.cross_host_pair(changed)

    def test_current_launcher_blocks_multi_GPU_Ray_nodes_without_changing_strategy(self):
        nodes = [dict(Alive=True, Resources={"GPU": 2, "CPU": 4})] * 2
        self.assertEqual(topology.launcher_layout(nodes, 4)["reason"], "unsupported_runtime_layout")
        nodes = [dict(Alive=True, Resources={"GPU": 1, "CPU": 4})] * 4
        self.assertEqual(topology.launcher_layout(nodes, 4)["status"], "passed")

    def test_GPU_bundle_readback_uses_actual_owned_PG(self):
        rows = ranks()
        tables = [dict(placement_group_id=f"pg-{i}", state="CREATED",
            bundles={0: {"CPU": 1}, 1: {"GPU": 1}}, bundles_to_node_id={0: f"ray-{i}", 1: f"ray-{i}"})
            for i in range(4)]
        self.assertEqual(self.check(topology.bind_engine_bundles(rows, tables))["status"], "passed")
        tables[0]["bundles_to_node_id"][1] = "wrong-node"
        self.assertEqual(self.check(topology.bind_engine_bundles(rows, tables))["status"], "blocked")

    def test_wrong_actual_PG_node_against_requested_bundle_is_failed(self):
        result = self.check(ranks(), expected_nodes={i: "wrong-node" for i in range(4)})
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["reason"], "PG_actor_assignment_mismatch")

    def test_capacity_or_epoch_changes_fail_but_free_resource_fluctuations_do_not(self):
        before = dict(topology_epoch="epoch1", nodes=[dict(NodeID="n", Alive=True, Resources={"CPU": 4, "GPU": 1})])
        after = copy.deepcopy(before)
        after["available_resources"] = {"GPU": 0}
        topology.verify_capacity(before, after, ["n"])
        after["nodes"][0]["Resources"]["GPU"] = 2
        with self.assertRaisesRegex(topology.TopologyError, "resource_topology_changed"):
            topology.verify_capacity(before, after, ["n"])
        after = copy.deepcopy(before)
        after["topology_epoch"] = "epoch2"
        with self.assertRaisesRegex(topology.TopologyError, "topology_epoch_changed"):
            topology.verify_capacity(before, after, ["n"])


class RuntimeContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_DP_cores_queried_not_only_first_LB_result(self):
        calls = []
        async def call(*args, engine):
            calls.append((args, engine))
            return [dict(rank=engine)]
        result = await topology.engine_evidence(NS(core_engines=[0, 1, 2, 3], _call_utility_async=call), "epoch")
        self.assertEqual([row["rank"] for row in result], [0, 1, 2, 3])
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(row[0][0] == "collective_rpc" for row in calls))

    async def test_runtime_identity_without_GPU_mode_does_not_import_torch(self):
        context = NS(get_node_id=lambda: "ray", get_actor_id=lambda: "actor",
            get_placement_group_id=lambda: None, get_assigned_resources=lambda: {},
            get_accelerator_ids=lambda: {})
        with patch.dict(sys.modules, {"ray": NS(is_initialized=lambda: True, get_runtime_context=lambda: context),
                                     "torch": None}), patch.dict(os.environ, {}, clear=True):
            row = topology.runtime_identity("epoch", 0)
        self.assertIsNone(row["pod_uid"])
        self.assertIsNone(row["kubernetes_node_name"])
        self.assertIsNone(row["gpu_uuid"])
        self.assertEqual(row["actor_id"], "actor")


if __name__ == "__main__":
    unittest.main()
