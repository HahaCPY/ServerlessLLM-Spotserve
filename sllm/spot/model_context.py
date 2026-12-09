"""Model-context planning and transaction contracts, independent of GPU transport.

This module never loads a checkpoint, creates an engine, or declares GPU transfer
success. A runtime adapter must supply real inventory and receiver receipts.
Whole logical shards are supported; TP/PP slicing must be represented explicitly
in shard names/layouts by a later adapter, not guessed from GPU counts.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Callable, Iterable


class ModelContextError(RuntimeError):
    pass


def formal_model_context_readiness() -> dict[str, Any]:
    """Implementation status, not an environment/configuration override.

    Update this boundary only when the real worker transport and KV ownership
    acknowledgement are connected and their GPU correctness gate is recorded.
    The existence of the CPU transaction implementation alone is insufficient.
    """
    return {
        "formal_ready": False,
        "control_plane_contract_available": True,
        "worker_weight_transport_connected": False,
        "target_owned_kv_ack_connected": False,
        "gpu_correctness_gate_passed": False,
        "reason": "resident_model_context_runtime_not_connected",
    }


@dataclass(frozen=True)
class Shard:
    revision: str
    name: str
    shape: tuple[int, ...]
    dtype: str
    layout: str
    nbytes: int

    def __post_init__(self):
        if not all((self.revision, self.name, self.dtype, self.layout)):
            raise ValueError("model_shard_identity_required")
        if type(self.nbytes) is not int or self.nbytes <= 0:
            raise ValueError("model_shard_size_required")
        if not isinstance(self.shape, tuple) or any(
            type(value) is not int or value <= 0 for value in self.shape
        ):
            raise ValueError("model_shard_shape_invalid")


@dataclass(frozen=True)
class ResidentShard:
    shard: Shard
    owner: str
    device: str
    allocation: str
    digest: str

    def __post_init__(self):
        if not all((self.owner, self.device, self.allocation, self.digest)):
            raise ValueError("resident_model_shard_evidence_required")


@dataclass(frozen=True)
class RequiredShard:
    shard: Shard
    owner: str
    device: str
    digest: str

    def __post_init__(self):
        if not all((self.owner, self.device, self.digest)):
            raise ValueError("target_model_shard_identity_required")


def residents_from_runtime_inventory(report: dict[str, Any], expected_workers: int):
    """Decode full-content inventories; metadata-only snapshots cannot plan reuse."""
    workers = report.get("workers", [])
    if (type(expected_workers) is not int or expected_workers < 1
            or report.get("worker_count") != expected_workers
            or len(workers) != expected_workers
            or len({w.get("owner") for w in workers}) != expected_workers):
        raise ModelContextError("model_context_inventory_worker_coverage_invalid")
    residents = []
    for worker in workers:
        if (worker.get("inventory_kind") != "loaded_tensor_views_not_checkpoint_metadata"
                or worker.get("content_digests_available") is not True
                or not worker.get("shards")):
            raise ModelContextError("verified_loaded_model_inventory_required")
        for row in worker["shards"]:
            if row.get("owner") != worker.get("owner") or row.get("device") != worker.get("device"):
                raise ModelContextError("model_context_inventory_owner_mismatch")
            spec = dict(row["shard"])
            spec["shape"] = tuple(spec["shape"])
            residents.append(ResidentShard(Shard(**spec), row["owner"], row["device"],
                                           row["allocation"], row["digest"]))
    keys = [(row.owner, row.shard) for row in residents]
    if len(keys) != len(set(keys)):
        raise ModelContextError("duplicate_runtime_model_shard")
    return tuple(residents)


def map_context_devices(
    positions: dict[str, tuple[tuple[Shard, str], ...]],
    residents: Iterable[ResidentShard],
    target_devices: dict[str, str],
    stage_budget_bytes: dict[str, int],
    *,
    kv_overlap_bytes: dict[tuple[str, str], int] | None = None,
    repack_shards: Iterable[Shard] = (),
    stage_overhead_bytes: dict[str, int] | None = None,
):
    """Exact small-pool device mapping by reusable model/KV byte intersection.

    Each target position occupies one retained worker/GPU. The caller supplies
    real free staging budgets (after reserving KV/transfer buffers); unavailable
    or preempting target workers must already be excluded. Sources may still
    include departing workers while their grace-period lease is valid.

    This is an exact bitmask assignment for the <= 8 GPU experiment, not a
    request-to-instance assignment or a claim of measured GPU migration.
    ``repack_shards`` must name every weight requiring a new packed allocation,
    even if its data is already local. Per-position overhead includes new maps
    or transport metadata. Old allocations remain alive until commit/rollback.
    """
    slots, owners = sorted(positions), sorted(target_devices)
    if not slots or len(slots) > len(owners) or len(owners) > 12:
        raise ModelContextError("unsupported_context_mapping_pool_size")
    if any(type(stage_budget_bytes.get(owner)) is not int
           or stage_budget_bytes[owner] < 0 for owner in owners):
        raise ModelContextError("observed_staging_budget_required")
    if not all(target_devices.values()) or len(set(target_devices.values())) != len(owners):
        raise ModelContextError("one_physical_gpu_per_target_owner_required")
    rows = tuple(residents)
    copies = {(r.owner, r.shard):r for r in rows}
    if len(copies) != len(rows):
        raise ModelContextError("duplicate_resident_model_shard")
    overlap = kv_overlap_bytes or {}
    if any(type(value) is not int or value < 0 for value in overlap.values()):
        raise ModelContextError("kv_overlap_must_be_observed_bytes")
    revisions = set()
    for slot in slots:
        needs = positions[slot]
        if not needs or len({spec for spec, _ in needs}) != len(needs):
            raise ModelContextError("complete_unique_position_shards_required")
        if any(not digest for _, digest in needs):
            raise ModelContextError("position_model_digests_required")
        revisions.update(spec.revision for spec, _ in needs)
    if len(revisions) != 1:
        raise ModelContextError("mixed_target_model_revisions")
    repack = set(repack_shards)
    needed = {spec for needs in positions.values() for spec, _ in needs}
    overhead = dict(stage_overhead_bytes or {})
    if (not repack <= needed or not set(overhead) <= set(slots)
            or any(type(value) is not int or value < 0 for value in overhead.values())):
        raise ModelContextError("invalid_repack_shards_or_staging_overhead")

    model_bytes, kv_bytes = {}, {}
    feasible, stage_bytes, local_repack_bytes = {}, {}, {}
    for slot in slots:
        for owner in owners:
            retained = 0
            for spec, digest in positions[slot]:
                row = copies.get((owner, spec))
                if row is not None:
                    if row.device != target_devices[owner] or row.digest != digest:
                        raise ModelContextError("context_mapping_resident_identity_mismatch")
                    retained += spec.nbytes
            model_bytes[slot, owner] = retained
            kv_bytes[slot, owner] = overlap.get((owner, slot), 0)
            local_repack = sum(spec.nbytes for spec, _ in positions[slot]
                               if spec in repack and (owner, spec) in copies)
            local_repack_bytes[slot, owner] = local_repack
            additional = (sum(spec.nbytes for spec, _ in positions[slot]) - retained
                          + local_repack + overhead.get(slot, 0))
            stage_bytes[slot, owner] = additional
            feasible[slot, owner] = additional <= stage_budget_bytes[owner]

    @lru_cache(None)
    def solve(index, used):
        if index == len(slots):
            return 0, ()
        best = None
        slot = slots[index]
        for bit, owner in enumerate(owners):
            if used & (1 << bit) or not feasible[slot, owner]:
                continue
            rest = solve(index + 1, used | (1 << bit))
            if rest is None:
                continue
            score = model_bytes[slot, owner] + kv_bytes[slot, owner] + rest[0]
            candidate = score, (owner, *rest[1])
            if best is None or score > best[0] or (score == best[0] and candidate[1] < best[1]):
                best = candidate
        return best

    solution = solve(0, 0)
    if solution is None:
        raise ModelContextError("no_memory_feasible_context_device_mapping")
    assignment = dict(zip(slots, solution[1]))
    requirements = tuple(RequiredShard(spec, assignment[slot],
                                      target_devices[assignment[slot]], digest)
                         for slot in slots for spec, digest in positions[slot])
    return requirements, {
        "assignment": assignment,
        "reused_model_bytes": sum(model_bytes[slot, owner] for slot, owner in assignment.items()),
        "retained_allocation_bytes": sum(model_bytes[slot, owner] - local_repack_bytes[slot, owner]
                                         for slot, owner in assignment.items()),
        "locally_repacked_model_bytes": sum(local_repack_bytes[slot, owner]
                                            for slot, owner in assignment.items()),
        "stage_bytes_by_owner": {owner: stage_bytes[slot, owner]
                                 for slot, owner in assignment.items()},
        "reused_kv_bytes": sum(kv_bytes[slot, owner] for slot, owner in assignment.items()),
        "kv_overlap_observed": kv_overlap_bytes is not None,
        "algorithm": "exact_bitmask_context_overlap",
        "scope": "small_pool_assignment_not_gpu_transfer_evidence",
    }


@dataclass(frozen=True)
class Movement:
    target: RequiredShard
    mode: str
    source: ResidentShard | None


@dataclass(frozen=True)
class ModelContextPlan:
    transaction_id: str
    moves: tuple[Movement, ...]
    releases: tuple[ResidentShard, ...]

    def __post_init__(self):
        if not self.transaction_id or not self.moves:
            raise ValueError("nonempty_model_context_plan_required")
        keys = [(m.target.owner, m.target.shard) for m in self.moves]
        if len({m.target.shard.revision for m in self.moves}) != 1:
            raise ValueError("mixed_target_model_revisions")
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate_model_context_move")
        for move in self.moves:
            if move.mode not in {"retain", "local_repack", "peer", "checkpoint"}:
                raise ValueError("unsupported_model_context_movement")
            if (move.source is None) != (move.mode == "checkpoint"):
                raise ValueError("model_context_source_required")
            if move.source is not None:
                if (move.source.shard != move.target.shard
                        or move.source.digest != move.target.digest):
                    raise ValueError("model_context_source_identity_mismatch")
                same_owner = move.source.owner == move.target.owner
                if (move.mode in {"retain", "local_repack"}) != same_owner:
                    raise ValueError("model_context_retention_owner_mismatch")
                if same_owner and move.source.device != move.target.device:
                    raise ValueError("retained_model_device_changed")
        retained = {(m.source.owner, m.source.allocation) for m in self.moves
                    if m.mode == "retain" and m.source is not None}
        if any((r.owner, r.allocation) in retained for r in self.releases):
            raise ValueError("retained_model_allocation_cannot_be_released")

    @property
    def retained_bytes(self):
        return sum(m.target.shard.nbytes for m in self.moves if m.mode == "retain")

    @property
    def peer_bytes(self):
        return sum(m.target.shard.nbytes for m in self.moves if m.mode == "peer")

    @property
    def local_repack_bytes(self):
        return sum(m.target.shard.nbytes for m in self.moves if m.mode == "local_repack")

    @property
    def checkpoint_bytes(self):
        return sum(m.target.shard.nbytes for m in self.moves if m.mode == "checkpoint")


def plan_model_context(
    transaction_id: str,
    residents: Iterable[ResidentShard],
    targets: Iterable[RequiredShard],
    live_owners: Iterable[str],
    *,
    allow_checkpoint_fallback: bool = False,
    repack_shards: Iterable[tuple[str, Shard]] = (),
) -> ModelContextPlan:
    """Prefer exact local retention, then a live peer, then explicit fallback.

    Expert, attention, shared-expert and other parameters use the same contract.
    Digests/revisions must describe the actual model, not a placement prediction.
    """
    if not transaction_id:
        raise ValueError("model_context_transaction_id_required")
    live = set(live_owners)
    repack = set(repack_shards)
    residents, targets = tuple(residents), tuple(targets)
    if not targets:
        raise ModelContextError("empty_model_context_target")
    source_keys = [(r.owner, r.shard) for r in residents]
    target_keys = [(r.owner, r.shard) for r in targets]
    if len(set(source_keys)) != len(source_keys):
        raise ModelContextError("duplicate_resident_model_shard")
    if len(set(target_keys)) != len(target_keys):
        raise ModelContextError("duplicate_target_model_shard")
    if len({t.shard.revision for t in targets}) != 1:
        raise ModelContextError("mixed_target_model_revisions")
    owner_devices: dict[str, str] = {}
    for row in (*residents, *targets):
        previous = owner_devices.setdefault(row.owner, row.device)
        if previous != row.device:
            raise ModelContextError("model_owner_device_identity_changed")
    moves = []
    for target in targets:
        copies = [r for r in residents if r.owner in live and r.shard == target.shard]
        if any(r.digest != target.digest for r in copies):
            raise ModelContextError(f"resident_model_digest_conflict:{target.shard.name}")
        local = [r for r in copies if r.owner == target.owner]
        if local:
            mode = "local_repack" if (target.owner, target.shard) in repack else "retain"
            moves.append(Movement(target, mode, local[0]))
        elif copies:
            # Deterministic selection; this is not yet the paper's global KM
            # device mapper. Device/topology assignment precedes this function.
            moves.append(Movement(target, "peer", min(copies, key=lambda r: r.owner)))
        elif allow_checkpoint_fallback:
            moves.append(Movement(target, "checkpoint", None))
        else:
            raise ModelContextError(f"model_shard_has_no_live_copy:{target.shard.name}")
    retained = {(m.source.owner, m.source.allocation) for m in moves
                if m.mode == "retain" and m.source is not None}
    revision = targets[0].shard.revision
    releases = tuple(r for r in residents if r.owner in live and r.shard.revision == revision
                     and (r.owner, r.allocation) not in retained)
    return ModelContextPlan(transaction_id, tuple(moves), releases)


def model_context_plan_to_wire(plan: ModelContextPlan):
    return asdict(plan)


def model_context_plan_from_wire(payload: dict[str, Any]):
    def shard(data):
        data = dict(data)
        data["shape"] = tuple(data["shape"])
        return Shard(**data)

    def resident(data):
        return ResidentShard(**{**data, "shard": shard(data["shard"])})

    moves = []
    for row in payload["moves"]:
        target = RequiredShard(**{**row["target"], "shard": shard(row["target"]["shard"])})
        moves.append(Movement(target, row["mode"], resident(row["source"]) if row["source"] else None))
    return ModelContextPlan(payload["transaction_id"], tuple(moves),
                            tuple(resident(row) for row in payload["releases"]))


@dataclass(frozen=True)
class WeightReceipt:
    transaction_id: str
    target: RequiredShard
    mode: str
    source_owner: str | None
    source_allocation: str | None
    target_allocation: str
    digest: str
    checkpoint_bytes: int
    receiver_owned: bool


@dataclass(frozen=True)
class KVRequirement:
    request_id: str
    source_owner: str
    target_owner: str
    cached_tokens: int
    prefix_digest: str

    def __post_init__(self):
        if (not all((self.request_id, self.source_owner,
                     self.target_owner, self.prefix_digest))
                or type(self.cached_tokens) is not int or self.cached_tokens <= 0):
            raise ValueError("committed_kv_prefix_identity_required")


@dataclass(frozen=True)
class KVReceipt:
    transaction_id: str
    requirement: KVRequirement
    target_allocation: str
    target_owned: bool
    # A lease that still depends on the old source does not authorize release.
    depends_on_source: bool


def validate_weight_receipt(plan: ModelContextPlan, move: Movement, receipt: WeightReceipt):
    if not isinstance(receipt, WeightReceipt):
        raise ModelContextError("model_weight_receipt_required")
    source = move.source
    if (
        receipt.transaction_id != plan.transaction_id
        or receipt.target != move.target
        or receipt.mode != move.mode
        or receipt.source_owner != (source.owner if source else None)
        or receipt.source_allocation != (source.allocation if source else None)
        or not receipt.target_allocation
        or receipt.digest != move.target.digest
        or receipt.receiver_owned is not True
        or type(receipt.checkpoint_bytes) is not int
        or receipt.checkpoint_bytes != (
            move.target.shard.nbytes if move.mode == "checkpoint" else 0
        )
    ):
        raise ModelContextError("model_weight_receipt_mismatch")
    if move.mode == "retain" and receipt.target_allocation != source.allocation:
        raise ModelContextError("retained_model_allocation_changed")
    if move.mode == "local_repack" and receipt.target_allocation == source.allocation:
        raise ModelContextError("local_repack_requires_distinct_allocation")


async def _call(fn, *args):
    result = fn(*args)
    return await result if inspect.isawaitable(result) else result


class ModelContextTransaction:
    """Two-phase control-plane boundary for a future real runtime transport.

    ``prepare`` must reserve memory and pin source allocations. ``abort`` must
    undo staging and restore request ownership/admission; a successful return
    is the adapter's acknowledgement, not an automatic mark-READY operation.
    A failed/ambiguous commit never releases or rolls back source allocations.
    """

    def __init__(self, *, prepare, stage, handoff_kv, commit, release, abort,
                 clock: Callable[[], float] = time.monotonic,
                 abort_timeout_s: float = 5.0):
        self.prepare, self.stage, self.handoff_kv = prepare, stage, handoff_kv
        self.commit, self.release, self.abort = commit, release, abort
        if not all(callable(fn) for fn in (
            prepare, stage, handoff_kv, commit, release, abort
        )):
            raise ValueError("complete_model_context_transport_required")
        self.clock = clock
        if not math.isfinite(abort_timeout_s) or abort_timeout_s <= 0:
            raise ValueError("finite_abort_timeout_required")
        self.abort_timeout_s = abort_timeout_s
        self.status = "new"
        self.events: list[str] = []

    async def run(self, plan: ModelContextPlan, *,
                  required_kv: Iterable[KVRequirement] = (),
                  deadline: float):
        if self.status != "new":
            raise ModelContextError("model_context_transaction_cannot_be_replayed")
        required_kv = tuple(required_kv)
        if not math.isfinite(deadline):
            raise ValueError("finite_model_context_deadline_required")
        if len({r.request_id for r in required_kv}) != len(required_kv):
            raise ModelContextError("duplicate_required_kv_receipt")
        if any(r.target_owner not in {m.target.owner for m in plan.moves}
               for r in required_kv):
            raise ModelContextError("invalid_required_kv_target")

        def check_deadline():
            if self.clock() >= deadline:
                raise ModelContextError("model_context_deadline_expired")

        async def bounded(fn, *args):
            check_deadline()
            return await asyncio.wait_for(_call(fn, *args),
                                          timeout=deadline - self.clock())

        check_deadline()
        self.status = "preparing"
        try:
            self.events.append("prepare")
            await bounded(self.prepare, plan)
            self.status = "staging"
            receipts = []
            for move in plan.moves:
                check_deadline()
                receipt = await bounded(self.stage, plan, move)
                validate_weight_receipt(plan, move, receipt)
                receipts.append(receipt)
            self.events.append("weights_verified")
            check_deadline()
            kv_receipts = tuple(await bounded(self.handoff_kv, plan, required_kv))
            observed = []
            for receipt in kv_receipts:
                if not isinstance(receipt, KVReceipt) or (
                    receipt.transaction_id != plan.transaction_id
                    or receipt.target_owned is not True
                    or receipt.depends_on_source is not False
                    or not receipt.target_allocation
                ):
                    raise ModelContextError("target_owned_kv_ack_required")
                observed.append(receipt.requirement)
            if len(observed) != len(set(observed)) or set(observed) != set(required_kv):
                raise ModelContextError("kv_ack_coverage_mismatch")
            self.events.append("kv_verified")
            check_deadline()
        except BaseException:
            self.status = "aborting"
            try:
                await asyncio.wait_for(_call(self.abort, plan), self.abort_timeout_s)
                self.status = "aborted"
            except BaseException as exc:
                self.status = "abort_failed"
                raise ModelContextError("model_context_abort_failed") from exc
            raise

        # Once commit is attempted, an RPC timeout may mean it actually took
        # effect. Preserve both sides until the adapter can reconcile the epoch.
        self.status = "committing"
        self.events.append("commit")
        try:
            await bounded(self.commit, plan)
        except BaseException:
            self.status = "commit_in_doubt"
            raise
        self.status = "committed"
        try:
            await bounded(self.release, plan)
        except BaseException:
            self.status = "committed_cleanup_pending"
            raise
        self.events.append("release")
        self.status = "released"
        return {"status": self.status, "transaction_id": plan.transaction_id,
                "retained_bytes": plan.retained_bytes, "peer_bytes": plan.peer_bytes,
                "local_repack_bytes": plan.local_repack_bytes,
                "checkpoint_bytes": plan.checkpoint_bytes,
                "weight_receipt_count": len(receipts),
                "kv_receipt_count": len(kv_receipts),
                "gpu_transfer_verified": False,
                "scope": "transport_receipt_contract_not_gpu_validation"}
