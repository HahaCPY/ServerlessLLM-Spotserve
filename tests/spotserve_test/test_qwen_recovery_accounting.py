"""Scheduler state changes only after exact retirement; no GPU execution."""

import asyncio
import copy
from types import SimpleNamespace as NS

import pytest

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_recovery_accounting import prepare, release


def scheduler():
    rows = {}
    for instance, nodes in (("source", ["0", "1"]), ("healthy", ["2", "3"]),
                            ("target", ["4", "5", "6", "7"])):
        rows[instance] = dict(node_id=nodes[0], num_gpus=len(nodes), distributed=True,
                              node_allocations={node: 1 for node in nodes})
    return NS(metadata_lock=asyncio.Lock(), worker_nodes={str(node): dict(total_gpu=1,
        free_gpu=0, state="preempting" if node == 0 else "ready") for node in range(8)},
        model_instance_resources={"m": rows},
        model_instance={"m": {instance: row["node_id"] for instance, row in rows.items()}})


INVENTORY = dict(source_actor_id="frontend", dead_actor_ids=["core0", "core1", "frontend", "gpu0", "gpu1"],
                 removed_pg_ids=["PG0", "PG1"])


def proof():
    return dict(INVENTORY, status="source_ray_resources_retired", transaction_id="tx", confirmed=True,
                receipt_set_digest="a"*64)


@pytest.mark.asyncio
async def test_release_ACK_is_idempotent_and_never_refunds_target_or_healthy():
    s = scheduler()
    prepared = await prepare(s, "m", "tx", "source", "target", INVENTORY)
    ack = await release(s, "tx", prepared["reservation_digest"], proof())
    after = copy.deepcopy(s.worker_nodes)
    assert await release(s, "tx", prepared["reservation_digest"], proof()) == ack
    assert s.worker_nodes == after
    assert all(s.worker_nodes[str(node)]["free_gpu"] == (1 if node < 2 else 0) for node in range(8))
    assert s.worker_nodes["0"]["state"] == "preempting"
    assert set(s.model_instance_resources["m"]) == {"healthy", "target"}
    with pytest.raises(ModelContextError):
        await release(s, "tx", prepared["reservation_digest"], dict(proof(), receipt_set_digest="b"*64))


@pytest.mark.parametrize("fault", ["missing_actor", "missing_PG", "missing_worker", "changed_target", "capacity"])
@pytest.mark.asyncio
async def test_bad_proof_or_changed_reservation_fails_before_any_credit(fault):
    s = scheduler()
    prepared = await prepare(s, "m", "tx", "source", "target", INVENTORY)
    report = copy.deepcopy(proof())
    if fault == "missing_actor": report["dead_actor_ids"].pop()
    if fault == "missing_PG": report["removed_pg_ids"].pop()
    if fault == "missing_worker": del s.worker_nodes["0"]
    if fault == "changed_target": s.model_instance_resources["m"]["target"]["node_id"] = "changed"
    if fault == "capacity": s.worker_nodes["0"]["free_gpu"] = 1
    before = copy.deepcopy((s.worker_nodes, s.model_instance, s.model_instance_resources))
    with pytest.raises(ModelContextError): await release(s, "tx", prepared["reservation_digest"], report)
    assert (s.worker_nodes, s.model_instance, s.model_instance_resources) == before


@pytest.mark.asyncio
async def test_missing_or_overlapping_reservations_do_not_prepare():
    for fault in ("missing_source", "target_overlap", "healthy_not_EP2"):
        s = scheduler()
        if fault == "missing_source": del s.model_instance_resources["m"]["source"]
        if fault == "target_overlap": s.model_instance_resources["m"]["target"]["node_allocations"] = {"0": 1, "5": 1, "6": 1, "7": 1}
        if fault == "healthy_not_EP2": s.model_instance_resources["m"]["healthy"]["num_gpus"] = 1
        with pytest.raises(ModelContextError): await prepare(s, "m", "tx", "source", "target", INVENTORY)
        assert not s._qwen_recovery_reservations
