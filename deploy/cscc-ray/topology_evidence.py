"""Diagnostic-only topology contracts. No cluster connection at import time.

Host names/boot IDs are never promoted to physical-host proof. Optional host
attestations are a caller-supplied trust boundary, not hardware authentication.
"""

import asyncio
import json
import os
import socket
from pathlib import Path

KINDS = ("topology_agnostic", "same_host", "cross_host")


class TopologyError(RuntimeError):
    def __init__(self, result):
        self.result = result
        super().__init__(result["reason"])


def host_attestations(path=None):
    if path is None:
        return {}
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict) or set(value) != {"node_to_physical_host"}:
        raise ValueError("explicit_node_to_physical_host_attestations_required")
    rows = value["node_to_physical_host"]
    if not isinstance(rows, dict):
        raise ValueError("host_attestations_must_be_object")
    for node, row in rows.items():
        if (not node or not isinstance(row, dict) or row.get("verified") is not True
                or row.get("source") not in ("platform_attested_mapping", "verified_node_inventory")
                or not row.get("physical_host_id") or not row.get("evidence_reference")):
            raise ValueError("unverified_physical_host_attestation")
    return rows


def attach_host(row, attestations):
    """Requires runtime Downward API Pod UID AND node name, plus attestation."""
    row = dict(row)
    row.update(physical_host_id=None, host_identity_verified=False, host_evidence=None)
    node = row.get("kubernetes_node_name")
    evidence = attestations.get(node)
    if row.get("pod_uid") and row.get("pod_name") and node and evidence:
        if (evidence.get("verified") is True and evidence.get("physical_host_id")
                and evidence.get("evidence_reference")
                and evidence.get("source") in ("platform_attested_mapping", "verified_node_inventory")):
            row.update(physical_host_id=evidence["physical_host_id"],
                       host_identity_verified=True, host_evidence=dict(evidence))
    return row


def runtime_identity(epoch, rank, *, gpu=False, stage="actor"):
    """Execute ONLY inside an already scheduled owned actor/real GPU worker."""
    import ray

    if not ray.is_initialized():
        raise RuntimeError("runtime_identity_requires_existing_Ray_context_no_auto_init")
    context = ray.get_runtime_context()
    assigned = context.get_assigned_resources()
    row = dict(topology_epoch=epoch, rank=rank, evidence_stage=stage,
        ray_node_id=str(context.get_node_id()), actor_id=context.get_actor_id(),
        placement_group_id=context.get_placement_group_id(), pid=os.getpid(),
        pod_name=os.environ.get("POD_NAME"), pod_uid=os.environ.get("POD_UID"),
        kubernetes_node_name=os.environ.get("K8S_NODE_NAME"),
        hostname_hint=socket.gethostname(),
        assigned_resources=assigned, gpu_resource_request=assigned.get("GPU", 0),
        logical_gpu_ids=context.get_accelerator_ids().get("GPU", []),
        gpu_uuid=None, gpu_parent_uuid=None)
    if gpu:
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("one_visible_GPU_per_rank_required")
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        row.update(gpu_uuid=str(getattr(props, "uuid", "") or "") or None,
                   gpu_name=props.name)
        # This diagnostic is explicitly full RTX 5090 GPUs; no MIG/vGPU claim.
        row["full_physical_gpu_verified"] = props.name in (
            "NVIDIA GeForce RTX 5090", "GeForce RTX 5090")
    return row


def engine_rank_identity(worker, epoch):
    rank = worker.vllm_config.parallel_config.data_parallel_rank
    return runtime_identity(epoch, rank, gpu=True, stage="engine")


async def engine_evidence(client, epoch, timeout_s=30):
    """Query EVERY DP core: the public LB utility discards all but core zero."""
    engines = list(client.core_engines)
    if not engines or not callable(getattr(client, "_call_utility_async", None)):
        raise RuntimeError("all_DP_topology_RPC_unavailable")
    rows = await asyncio.wait_for(asyncio.gather(*(
        client._call_utility_async("collective_rpc", engine_rank_identity, timeout_s,
                                  (epoch,), {}, engine=engine)
        for engine in engines)), timeout=timeout_s)
    return [row for group in rows for row in group]


def bundle_allocations(table):
    assignments = table.get("bundles_to_node_id", {})
    return [dict(placement_group_id=table.get("placement_group_id"),
        bundle_index=int(index), ray_node_id=assignments.get(index, assignments.get(str(index))),
        resources=resources)
        for index, resources in table.get("bundles", {}).items()]


def bind_engine_bundles(rows, tables):
    """Match real actor PG ID/node to an owned CREATED GPU bundle, not old PG."""
    result = []
    for row in rows:
        matches = [bundle for table in tables if table.get("state") == "CREATED"
            for bundle in bundle_allocations(table)
            if bundle["placement_group_id"] == row.get("placement_group_id")
            and bundle["ray_node_id"] == row.get("ray_node_id")
            and bundle["resources"].get("GPU", 0) == 1]
        item = dict(row)
        item["bundle_index"] = matches[0]["bundle_index"] if len(matches) == 1 else None
        result.append(item)
    return result


def validate(rows, *, epoch, count, requested="topology_agnostic", require_gpu=True,
             stage="engine", expected=None, require_bundle=True, expected_nodes=None):
    if (requested not in KINDS or not isinstance(epoch, str) or not epoch
            or type(count) is not int or not 1 <= count <= 8):
        raise ValueError("valid_requested_topology_and_epoch_required")
    result = dict(requested_topology=requested, topology_epoch=epoch,
        observed_host_count=None, observed_ray_node_count=None, observed_gpu_count=None,
        topology_verified=False, host_identity_verified=False, gpu_isolation_verified=False,
        status="blocked", reason="runtime_evidence_incomplete", participants=rows)

    def finish(status, reason):
        result.update(status=status, reason=reason)
        return result

    if not rows or len(rows) < count:
        return result
    ranks = [row.get("rank") for row in rows]
    if len(rows) != count or any(type(rank) is not int for rank in ranks) or set(ranks) != set(range(count)):
        return finish("failed", "rank_coverage_mismatch")
    if any(row.get("topology_epoch") != epoch for row in rows):
        return finish("failed", "topology_epoch_changed")
    if any(row.get("evidence_stage") != stage for row in rows):
        return finish("blocked", "actual_actor_stage_not_verified")
    if any(not row.get("ray_node_id") or not row.get("actor_id") for row in rows):
        return finish("blocked", "actual_actor_identity_missing")
    if len({row["actor_id"] for row in rows}) != count:
        return finish("failed", "duplicate_actor_identity")
    result["observed_ray_node_count"] = len({row["ray_node_id"] for row in rows})
    if require_bundle and any(not row.get("placement_group_id") or row.get("bundle_index") is None for row in rows):
        return finish("blocked", "actual_actor_bundle_allocation_unverified")
    if expected_nodes is not None and any(expected_nodes.get(row["rank"]) != row["ray_node_id"] for row in rows):
        return finish("failed", "PG_actor_assignment_mismatch")
    if require_gpu:
        if any(row.get("gpu_resource_request") != 1 for row in rows):
            return finish("failed", "GPU_resource_request_must_be_one_per_rank")
        ids = [row.get("gpu_uuid") for row in rows]
        if not all(ids) or any(row.get("full_physical_gpu_verified") is not True for row in rows):
            return finish("blocked", "physical_GPU_identity_unverified")
        result["observed_gpu_count"] = len(set(ids))
        if len(set(ids)) != count:
            return finish("failed", "duplicate_physical_GPU")
        result["gpu_isolation_verified"] = True
    if expected is not None:
        before = {row["rank"]: row for row in expected}
        for row in rows:
            prior = before.get(row["rank"])
            if prior is None:
                return finish("failed", "expected_rank_missing")
            for key in ("ray_node_id", "pod_uid", "kubernetes_node_name", "gpu_uuid", "physical_host_id"):
                if prior.get(key) != row.get(key):
                    return finish("failed", "worker_or_placement_changed:" + key)
            if prior.get("topology_epoch") != row.get("topology_epoch"):
                return finish("failed", "topology_epoch_changed")
            if prior.get("evidence_stage") == row.get("evidence_stage") and prior.get("actor_id") != row.get("actor_id"):
                return finish("failed", "actor_replaced_within_epoch")
    hosts_known = all(row.get("host_identity_verified") is True and row.get("physical_host_id")
        and row.get("kubernetes_node_name") and row.get("pod_uid") for row in rows)
    result["host_identity_verified"] = hosts_known
    if hosts_known:
        result["observed_host_count"] = len({row["physical_host_id"] for row in rows})
    if requested != "topology_agnostic":
        if not hosts_known:
            return finish("blocked", "verified_physical_host_identity_required")
        if requested == "cross_host" and result["observed_host_count"] < 2:
            return finish("blocked", "only_one_verified_host_no_wait_for_more_hosts")
        if requested == "same_host" and result["observed_host_count"] != 1:
            return finish("failed", "same_host_contract_violated")
    result["topology_verified"] = True
    return finish("passed", "requested_topology_contract_verified")


def require(result):
    if result["status"] != "passed":
        raise TopologyError(result)
    return result


def cross_host_pair(rows):
    """Inputs must already describe runtime actors on eligible GPU workers."""
    verified = [(i, row) for i, row in enumerate(rows) if row.get("host_identity_verified") is True
        and row.get("physical_host_id") and row.get("pod_uid") and row.get("kubernetes_node_name")
        and row.get("GPU_capacity", 0) >= 1 and not row.get("is_head", False)]
    for i, left in verified:
        for j, right in verified:
            if left["physical_host_id"] != right["physical_host_id"]:
                return i, j
    if len(verified) != len(rows):
        raise RuntimeError("eligible_GPU_workers_have_unknown_host_identity")
    raise RuntimeError("only_one_verified_host_no_wait_for_more_hosts")


def resource_snapshot(ray, epoch):
    return dict(scope="resource_pool", topology_epoch=epoch, nodes=ray.nodes(),
                cluster_resources=ray.cluster_resources(), available_resources=ray.available_resources())


def verify_capacity(before, after, participants):
    """Only participating nodes; free-resource fluctuations are not epoch changes."""
    for key in ("topology_epoch",):
        if before.get(key) != after.get(key):
            raise TopologyError({"status": "failed", "reason": "topology_epoch_changed"})
    def indexed(snapshot):
        return {row["NodeID"]: {key: row.get("Resources", {}).get(key, 0) for key in ("CPU", "GPU")}
                for row in snapshot["nodes"] if row.get("Alive")}
    old, new = indexed(before), indexed(after)
    for node_id in participants:
        if node_id not in old or node_id not in new or old[node_id] != new[node_id]:
            raise TopologyError({"status": "failed", "reason": "resource_topology_changed",
                                 "ray_node_id": node_id})


def launcher_layout(nodes, count):
    live = [row for row in nodes if row.get("Alive") and row.get("Resources", {}).get("GPU", 0) >= 1]
    if any(row["Resources"]["GPU"] != 1 for row in live):
        return {"status": "blocked", "reason": "unsupported_runtime_layout",
                "detail": "current_launcher_requires_one_GPU_per_Ray_node_and_unique_IPs"}
    return {"status": "passed" if len(live) >= count else "blocked",
            "reason": "supported_one_GPU_per_Ray_node" if len(live) >= count else "registered_capacity_incomplete"}
