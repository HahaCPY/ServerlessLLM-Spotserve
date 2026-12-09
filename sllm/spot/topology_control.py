"""Preparation checks for a future joint native serving-topology transaction.

Control-group readiness is not permission to change frontend/coordinator
membership or resume target inference. Worker installation and real request/KV
ownership remain separate prerequisites. No formal gate is enabled here.
"""

from collections.abc import Mapping
import hashlib
import json

from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import ControlGroupSpec


def guard_native_resize(client):
    """Reject legacy scale APIs BEFORE they mutate local frontend identities."""
    fence = getattr(client, "_spotserve_context_admission", None)
    if fence is not None and (fence.transaction is not None or not fence.gate.is_set()
                              or fence.phase not in ("open", "resumed")):
        raise ModelContextError("native_resize_forbidden_during_source_context_transaction")


def validate_prepared_control_groups(spec, source_snapshots, receipts):
    """All four old Core acknowledgements are required, even for target EP2.

    This checks transaction/descriptor/source/rank coverage, not native GPU
    execution. It cannot manufacture worker installation or target KV ACKs.
    """
    if not isinstance(spec, ControlGroupSpec):
        raise ModelContextError("control_group_cohort_spec_required")
    for rows in (source_snapshots, receipts):
        if (not isinstance(rows, (tuple, list)) or len(rows) != 4
                or any(not isinstance(row, Mapping) for row in rows)):
            raise ModelContextError("control_group_cohort_requires_four_source_cores")
    if (any(type(row.get("dp_rank")) is not int for row in source_snapshots)
            or any(type(row.get("rank")) is not int for row in receipts)
            or {row.get("dp_rank") for row in source_snapshots} != set(range(4))
            or {row.get("rank") for row in receipts} != set(range(4))):
        raise ModelContextError("control_group_cohort_rank_coverage_invalid")
    sources = {row["dp_rank"]: row for row in source_snapshots}
    if any(type(row.get("wave")) is not int or row["wave"] < 0 for row in source_snapshots):
        raise ModelContextError("control_group_cohort_source_snapshots_invalid")
    waves = {row["wave"] for row in source_snapshots}
    if len(waves) != 1:
        raise ModelContextError("control_group_cohort_source_snapshots_invalid")
    for row in source_snapshots:
        snapshot = row.get("source_snapshot")
        if (row.get("transaction_id") != spec.transaction_id or row.get("status") != "frozen"
                or row.get("target_owned_kv_ack") is not False or row.get("resize_committed") is not False
                or not isinstance(snapshot, Mapping)):
            raise ModelContextError("control_group_cohort_source_snapshots_invalid")
        geometry = snapshot.get("geometry")
        if (not isinstance(geometry, list) or len(geometry) != 5
                or any(type(value) is not int for value in geometry[:4])
                or geometry != [4, 1, 1, row["dp_rank"], False] or geometry[4] is not False):
            raise ModelContextError("control_group_cohort_source_snapshots_invalid")
        try:
            # Same canonical encoding as the source fence. A receipt matching
            # only the supplied digest must not hide a changed snapshot body.
            encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        except (TypeError, ValueError) as exc:
            raise ModelContextError("control_group_cohort_source_snapshot_not_json") from exc
        if row.get("metadata_digest") != hashlib.sha256(encoded).hexdigest():
            raise ModelContextError("control_group_cohort_source_snapshot_digest_mismatch")
    for row in receipts:
        rank = row["rank"]
        if (row.get("status") != "probe_verified"
                or row.get("transaction_id") != spec.transaction_id
                or row.get("descriptor_id") != spec.identity
                or row.get("source_metadata_digest") != sources[rank]["metadata_digest"]
                or row.get("candidate_size") != spec.target_size
                or row.get("candidate_member") is not (rank < spec.target_size)
                or row.get("candidate_group_present") is not (rank < spec.target_size)
                or any(row.get(key) is not True for key in (
                    "source_control_group_unchanged", "source_configuration_unchanged",
                    "source_request_metadata_unchanged", "source_still_frozen"))
                or any(row.get(key) is not False for key in (
                    "serving_topology_activated", "kv_recovery_verified", "formal_ready"))):
            raise ModelContextError("control_group_cohort_acknowledgement_invalid")
    return {"status": "control_groups_prepared_only", "transaction_id": spec.transaction_id,
            "descriptor_id": spec.identity, "candidate_core_ranks": list(range(spec.target_size)),
            "acknowledged_old_core_ranks": list(range(4)), "source_wave": next(iter(waves)),
            "worker_installation_verified": False, "target_owned_kv_ack": False,
            "frontend_membership_changed": False, "coordinator_membership_changed": False,
            "serving_topology_activated": False, "kv_recovery_verified": False, "formal_ready": False}
