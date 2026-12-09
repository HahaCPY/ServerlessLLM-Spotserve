"""CAS-style scheduler accounting after exact source Ray retirement.

Both reservations must exist before preparing. Unknown/missing records are not
success. A duplicate release returns its stored ACK, never credits GPUs twice.
"""

import copy

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import digest


def require(ok, reason):
    if not ok:
        raise ModelContextError("qwen_accounting_" + reason)


async def prepare(scheduler, model, transaction, source, target, inventory):
    async with scheduler.metadata_lock:
        ledger = getattr(scheduler, "_qwen_recovery_reservations", None)
        if ledger is None:
            ledger = scheduler._qwen_recovery_reservations = {}
        require(transaction not in ledger and source != target, "single_use_owned_reservations_required")
        resources = scheduler.model_instance_resources.get(model, {})
        snapshots = copy.deepcopy(resources)
        for instance, count in ((source, 2), (target, 4)):
            row = snapshots.get(instance, {})
            require(row.get("distributed") is True and row.get("num_gpus") == count
                    and len(row.get("node_allocations", {})) == count
                    and all(value == 1 for value in row["node_allocations"].values())
                    and scheduler.model_instance.get(model, {}).get(instance) == row.get("node_id"),
                    "exact_distributed_source_and_target_allocations_required")
        require(len(snapshots) == 3 and len(set(snapshots) - {source, target}) == 1,
                "two_serving_instances_plus_prepared_target_required")
        healthy = next(iter(set(snapshots) - {source, target}))
        require(snapshots[healthy].get("num_gpus") == 2, "healthy_EP2_reservation_required")
        nodes = [node for row in snapshots.values() for node in row.get("node_allocations", {})]
        require(len(nodes) == len(set(nodes)) == 8 and all(node in scheduler.worker_nodes for node in nodes),
                "eight_disjoint_owned_worker_reservations_required")
        require(inventory.get("source_actor_id") and len(inventory.get("dead_actor_ids", [])) == 5
                and len(set(inventory["dead_actor_ids"])) == 5
                and inventory["source_actor_id"] in inventory["dead_actor_ids"]
                and len(set(inventory.get("removed_pg_ids", []))) == 2,
                "exact_native_retirement_inventory_required")
        row = dict(model=model, transaction_id=transaction, source=source, target=target,
                   snapshots=snapshots, inventory=copy.deepcopy(inventory), released=False)
        row["reservation_digest"] = digest(row)
        ledger[transaction] = row
        return dict(status="qwen_reservations_prepared", transaction_id=transaction,
                    reservation_digest=row["reservation_digest"], source_instance_id=source,
                    target_instance_id=target)


async def release(scheduler, transaction, reservation_digest, proof):
    async with scheduler.metadata_lock:
        row = getattr(scheduler, "_qwen_recovery_reservations", {}).get(transaction)
        require(row is not None and row["reservation_digest"] == reservation_digest,
                "owned_prepared_reservation_required")
        require(proof.get("status") == "source_ray_resources_retired"
                and proof.get("confirmed") is True and proof.get("transaction_id") == transaction
                and isinstance(proof.get("receipt_set_digest"), str) and len(proof["receipt_set_digest"]) == 64
                and all(proof.get(key) == value for key, value in row["inventory"].items()),
                "exact_source_death_and_PG_proof_required")
        if row["released"]:
            require(row["proof_digest"] == digest(proof), "different_release_proof_no_retry")
            return copy.deepcopy(row["ACK"])
        model, source = row["model"], row["source"]
        require(scheduler.model_instance_resources.get(model) == row["snapshots"]
                and all(scheduler.model_instance.get(model, {}).get(instance) == entry["node_id"]
                        for instance, entry in row["snapshots"].items()), "reservation_changed_keep_ownership")
        allocations = row["snapshots"][source]["node_allocations"]
        updates = {}
        for node_id, count in allocations.items():
            node = scheduler.worker_nodes.get(node_id)
            require(node is not None, "worker_missing_keep_reservation")
            free = float(node.get("free_gpu", 0)) + count
            require(0 <= free <= float(node.get("total_gpu", 0)), "capacity_inconsistent_keep_reservation")
            updates[node_id] = free
        # All validation completed before a single bookkeeping mutation.
        for node_id, free in updates.items():
            scheduler.worker_nodes[node_id]["free_gpu"] = free
        del scheduler.model_instance_resources[model][source]
        del scheduler.model_instance[model][source]
        row["released"], row["proof_digest"] = True, digest(proof)
        row["ACK"] = dict(status="qwen_source_reservation_released", transaction_id=transaction,
            reservation_digest=reservation_digest, source_instance_id=source,
            target_instance_id=row["target"], released_node_allocations=copy.deepcopy(allocations),
            receipt_set_digest=proof["receipt_set_digest"], unaffected_reservations_preserved=True)
        return copy.deepcopy(row["ACK"])
