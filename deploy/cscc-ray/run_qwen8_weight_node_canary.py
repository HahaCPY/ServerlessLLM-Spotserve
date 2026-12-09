#!/usr/bin/env python3
"""Eight-node tiny CUDA/NIXL staging; NOT Qwen, KV, engine resize or F1/F2."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
import weight_node_diagnostics as diagnostics

COUNT = 8
RESERVE = 64 * 1024 * 1024


def write_json(path, row):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def raise_on_interrupt(signum, state):
    state["stop_reason"] = signal.Signals(signum).name + "_user_or_platform_cancellation"
    state["phase"] = "cancelled"
    raise KeyboardInterrupt(state["stop_reason"])


def protocol():
    return dict(scope="tiny_CUDA_NIXL_weight_buffers_across_Ray_nodes_not_Qwen_KV_resize_or_formal",
        gpu_workers=COUNT, placement="STRICT_SPREAD", GPU_per_actor=1, CPU_per_actor=1,
        synthetic_source_EP=2, synthetic_target_EP=4, logical_experts=60,
        model_checkpoint=None, requested_topology="topology_agnostic", observed_host_count=None,
        observed_ray_node_count=None, observed_gpu_count=None, topology_verified=False,
        host_identity_verified=False, gpu_isolation_verified=False, cross_host_transfer_verified=False,
        native_engine_quiescence_verified=False, native_engine_ranks_tested=False,
        candidate_forward_tested=False, kv_handoff_verified=False, resize_committed=False,
        formal_ready=False, automatic_retry=False, wait_for_additional_hosts=False,
        worker_registration_started_at=None, worker_registration_elapsed_s=0,
        worker_registration_max_wait_s=None, worker_registration_timeout=False,
        registered_GPU_nodes_initial=None, registered_GPU_nodes_last_observed=None,
        eligible_GPU_worker_nodes_initial=None, eligible_GPU_worker_nodes_last_observed=None,
        worker_first_eight_at=None, worker_first_eight_elapsed_s=None,
        stop_reason=None, pg_ready_wait_started_at=None,
        pg_ready_wait_elapsed_s=0, placement_group_ready_timeout=False,
        registered_GPU_nodes_at_transition=None, worker_node_ids_at_transition=None,
        pg_bundle_node_mapping_at_ready=None,
        cleanup_confirmed=None, cleanup_errors=[], checks={})


def toy_specs():
    from sllm.spot.model_context import Shard

    names = ["model.embed_tokens.weight", "lm_head.weight", "model.layers.0.self_attn.qkv_proj.weight",
             "model.layers.0.mlp.shared_expert.gate_up_proj.weight", "model.layers.0.mlp.gate.weight"]
    result = [Shard("synthetic-not-Qwen", n, (128, 128), "torch.bfloat16", "contiguous", 32768) for n in names]
    for weight, shape in (("w13_weight", (256, 128)), ("w2_weight", (128, 128))):
        for expert in range(60):
            result.append(Shard("synthetic-not-Qwen", f"model.layers.0.mlp.experts.{weight}/logical-expert:{expert}",
                shape, "torch.bfloat16", "contiguous", math.prod(shape) * 2))
    return result


def choose_roles(rows, requested):
    if requested == "cross_host":
        import topology_evidence as topology
        source = topology.cross_host_pair([dict(r, GPU_capacity=1, is_head=False) for r in rows])
    else:
        source = (0, 1)
    protected = tuple(i for i in range(COUNT) if i not in source)[:2]
    return tuple(source), protected


def pool_evidence(rows, resources, source, protected, epoch):
    nodes = {n["NodeID"]: n for n in resources["nodes"] if n.get("Alive")}
    workers = []
    for i, row in enumerate(rows):
        node = nodes.get(row["ray_node_id"])
        if node is None:
            raise RuntimeError("participating_Ray_node_no_longer_alive")
        total = node.get("Resources", {})
        workers.append(dict(owner=row["owner"], ray_node_id=row["ray_node_id"], gpu_uuid=row["gpu_uuid"],
            state="ALIVE", CPU_capacity=total.get("CPU", 0), GPU_capacity=total.get("GPU", 0),
            instance_id="synthetic-A" if i in source else ("protected-sentinel-only" if i in protected else None),
            stage_budget_bytes=row["stage_budget_bytes"], target_eligible=True, source_readable=True,
            pod_uid=row.get("pod_uid"), kubernetes_node=row.get("kubernetes_node_name"),
            physical_host_identity=row.get("physical_host_id")))
    return dict(topology_epoch=epoch, workers=workers)


def peer_edges(transition, rows):
    indexed = {r["owner"]: r for r in rows}
    edges = {}
    for move in transition.plan.moves:
        if move.mode != "peer":
            continue
        left, right = indexed[move.source.owner], indexed[move.target.owner]
        key = move.source.owner, move.target.owner
        edge = edges.setdefault(key, dict(source_owner=key[0], target_owner=key[1],
            source_Ray_node=left["ray_node_id"], target_Ray_node=right["ray_node_id"],
            source_host=left.get("physical_host_id"), target_host=right.get("physical_host_id"), bytes=0,
            verified_cross_host=bool(left.get("host_identity_verified") and right.get("host_identity_verified")
                and left.get("physical_host_id") != right.get("physical_host_id"))))
        edge["bytes"] += move.target.shard.nbytes
    return list(edges.values())


def received_peer_edges(planned_edges, rows, stage_results):
    """Join completed peer receipts to planned transfers and attested hosts."""
    indexed = {row["owner"]: row for row in rows}
    planned = {(edge["source_owner"], edge["target_owner"]): edge for edge in planned_edges}
    observed = {}
    for result in stage_results:
        target_owner = result["owner"]
        for receipt in result["local_receipts"]:
            if receipt.get("mode") != "peer":
                continue
            source_owner = receipt.get("source_owner")
            key = source_owner, target_owner
            if key not in planned or receipt.get("target", {}).get("owner") != target_owner:
                raise RuntimeError("peer_receipt_not_in_transition_plan")
            left, right = indexed[source_owner], indexed[target_owner]
            edge = observed.setdefault(key, dict(source_owner=source_owner, target_owner=target_owner,
                source_Ray_node=left["ray_node_id"], target_Ray_node=right["ray_node_id"],
                source_host=left.get("physical_host_id"), target_host=right.get("physical_host_id"),
                receipt_count=0, receipt_bytes=0,
                verified_cross_host=bool(left.get("host_identity_verified") and right.get("host_identity_verified")
                    and left.get("physical_host_id") and right.get("physical_host_id")
                    and left["physical_host_id"] != right["physical_host_id"])))
            edge["receipt_count"] += 1
            edge["receipt_bytes"] += int(receipt["target"]["shard"]["nbytes"])
    return list(observed.values())


def actor_role(index, row, source_indices, protected, target_owners):
    is_source = bool(source_indices and index in source_indices)
    is_target = row.get("owner") in set(target_owners or ())
    if is_source and is_target:
        return "source_and_target"
    if is_source:
        return "source"
    if protected and index in protected:
        return "sentinel"
    if is_target:
        return "target"
    return "reserved_idle" if source_indices and protected and target_owners else "unassigned"


class WeightActor:
    def __init__(self):
        import torch
        from sllm.vllm_model_context import WorkerModelContext

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("canary_requires_one_visible_CUDA_GPU_per_actor")
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.owner = WorkerModelContext(str(torch.cuda.get_device_properties(self.device).uuid))
        self.sentinel = torch.tensor([17, 29, 43], dtype=torch.bfloat16, device=self.device)
        self.source, self.source_rank, self.endpoints, self.inventory_pin = None, None, {}, None

    def identity(self, epoch, rank):
        import importlib.util
        from importlib.metadata import version, PackageNotFoundError
        import torch
        import topology_evidence as topology
        from sllm.vllm_model_context import tensor_digest

        row = topology.runtime_identity(epoch, rank, gpu=True, stage="weight_actor")
        packages = {}
        for name in ("ray", "torch", "nixl"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        credit = sum(endpoint.owned_candidate_bytes() for endpoint in self.endpoints.values())
        row.update(owner=self.owner.owner_id, stage_budget_bytes=max(0, int(torch.cuda.mem_get_info(self.device)[0]) - RESERVE + credit),
            stage_budget_note="observed_free_minus_reserve_plus_verified_owned_candidate_storage",
            candidate_owned_bytes=credit, sentinel_digest=tensor_digest(self.sentinel), packages=packages,
            peak_Torch_CUDA_allocated_bytes=torch.cuda.max_memory_allocated(self.device),
            nixl_import_available=importlib.util.find_spec("nixl") is not None,
            endpoint_phases={k: v.phase for k, v in self.endpoints.items()})
        return row

    def seed_source(self, transaction, rank):
        import torch
        from sllm.spot.resident_peer_plan import EXPERT

        if self.inventory_pin is not None or type(rank) is not int or rank not in (0, 1):
            raise RuntimeError("synthetic_source_is_single_use_EP2_only")
        self.source_rank = rank
        self.inventory_pin = "tiny-source:" + transaction
        self.owner.pins[self.inventory_pin] = {}
        tensors = self.owner.pins[self.inventory_pin]
        specs = toy_specs()
        for weight in ("w13_weight", "w2_weight"):
            selected = [s for s in specs if (m := EXPERT.fullmatch(s.name)) and m[2] == weight
                        and rank * 30 <= int(m[3]) < (rank + 1) * 30]
            packed = torch.empty((30, *selected[0].shape), dtype=torch.bfloat16, device=self.device)
            for slot, spec in enumerate(selected):
                packed[slot].fill_(1 + hashlib.sha256(spec.name.encode()).digest()[0] % 64)
                tensors[spec.name] = packed[slot]
        for spec in specs:
            if EXPERT.fullmatch(spec.name) is None:
                tensors[spec.name] = torch.full(spec.shape, 1 + hashlib.sha256(spec.name.encode()).digest()[0] % 64,
                                                dtype=torch.bfloat16, device=self.device)
        return self.source_inventory()

    def source_inventory(self):
        from sllm.vllm_model_context import allocation_identity, tensor_digest

        if self.inventory_pin not in self.owner.pins:
            raise RuntimeError("synthetic_source_pin_missing")
        specs = {s.name: s for s in toy_specs()}
        rows = [{"shard": asdict(specs[name]), "owner": self.owner.owner_id, "device": self.owner.device_identity,
                 "allocation": allocation_identity(self.owner.owner_id, tensor), "digest": tensor_digest(tensor)}
                for name, tensor in sorted(self.owner.pins[self.inventory_pin].items())]
        return dict(owner=self.owner.owner_id, device=self.owner.device_identity,
            data_parallel_size=2, data_parallel_rank=self.source_rank, snapshot_id=self.inventory_pin,
            owner_lifetime="worker_process", pinned=True, content_digests_available=True,
            inventory_kind="loaded_tensor_views_not_checkpoint_metadata", shards=rows, shard_count=len(rows),
            source_scope="synthetic_GPU_buffers_not_Qwen_engine")

    def bind(self, role, transition, evidence, report):
        from sllm.spot.qwen8_weight_endpoint import Qwen8WeightEndpoint

        if role in self.endpoints:
            raise RuntimeError("endpoint_cannot_be_replaced_or_replayed")
        endpoint = Qwen8WeightEndpoint(self.owner, self.device, role)
        self.endpoints[role] = endpoint
        return endpoint.bind(transition, evidence, report)

    def control(self, role, action, binding, *args):
        allowed = {"source": {"publish", "close_publication"}, "target": {"prepare", "stage", "discard"}}
        if action not in allowed.get(role, ()):
            raise RuntimeError("canary_endpoint_action_not_allowed")
        return getattr(self.endpoints[role], action)(binding, *args)

    def ping(self):
        return True


def wait_pg(ray, pg, worker_max_wait_s, pg_timeout_s, save, recorder=None,
            state=None, on_transition=None):
    """One PG demand; registration is unbounded unless explicitly capped."""
    state = {} if state is None else state
    started, ref = time.monotonic(), pg.ready()
    worker_deadline = None if worker_max_wait_s is None else started + worker_max_wait_s
    pg_deadline = None
    ready_seen = False
    failed_node_probes = 0
    state["worker_registration_started_at"] = datetime.now(timezone.utc).isoformat()
    state["worker_registration_max_wait_s"] = worker_max_wait_s
    state.setdefault("worker_registration_elapsed_s", 0)

    def persist(sample, *, final=None, timeout_stage=None):
        if recorder is not None:
            try:
                recorder.observe(sample, ray, force_kubernetes=final == "timeout")
                if final == "timeout":
                    recorder.timeout(sample, worker_max_wait_s if timeout_stage == "worker_registration"
                                     else pg_timeout_s, stage=timeout_stage)
                elif final == "ready":
                    recorder.success(sample)
            except Exception as exc:
                recorder.errors.append(dict(file="diagnostic_observation", error_type=type(exc).__name__))
        try:
            save(sample)
        except Exception as exc:
            if recorder is None:
                raise
            recorder.errors.append(dict(file="weight-node-state.json", error_type=type(exc).__name__))

    while True:
        now = time.monotonic()
        sample = diagnostics.safe_snapshot(ray, pg, now - started)
        try:
            connected = ray.is_initialized()
        except Exception:
            connected = False
        if not connected:
            state["stop_reason"] = "ray_driver_disconnected"
            state["phase"] = "ray_session_unavailable"
            persist(sample)
            raise RuntimeError("ray_driver_disconnected_during_worker_or_PG_wait")
        failed_node_probes = failed_node_probes + 1 if (sample.get("nodes") is None) else 0
        if failed_node_probes >= 3:
            state["stop_reason"] = "ray_node_api_unavailable_three_consecutive_observations"
            state["phase"] = "ray_session_unavailable"
            persist(sample)
            raise RuntimeError(state["stop_reason"])
        nodes = sample.get("nodes") or []
        if any(n.get("alive") and n.get("GPU_total", 0) > 1 for n in nodes):
            persist(sample)
            raise RuntimeError("unsupported_runtime_layout_requires_eight_one_GPU_Ray_nodes")
        workers = diagnostics.qualified_gpu_workers(sample)
        if sample.get("registered_GPU_nodes") is not None:
            if state.get("registered_GPU_nodes_initial") is None:
                state["registered_GPU_nodes_initial"] = sample["registered_GPU_nodes"]
            state["registered_GPU_nodes_last_observed"] = sample["registered_GPU_nodes"]
        if workers is not None:
            if state.get("eligible_GPU_worker_nodes_initial") is None:
                state["eligible_GPU_worker_nodes_initial"] = len(workers)
            state["eligible_GPU_worker_nodes_last_observed"] = len(workers)
        state["worker_registration_elapsed_s"] = round(now - started, 3) if pg_deadline is None else state["worker_registration_elapsed_s"]
        if pg_deadline is None and workers is not None and len(workers) >= COUNT:
            state["worker_registration_elapsed_s"] = round(now - started, 3)
            state["worker_first_eight_at"] = datetime.now(timezone.utc).isoformat()
            state["worker_first_eight_elapsed_s"] = state["worker_registration_elapsed_s"]
            state["registered_GPU_nodes_at_transition"] = len(workers)
            state["worker_node_ids_at_transition"] = sorted(workers)
            state["pg_ready_wait_started_at"] = datetime.now(timezone.utc).isoformat()
            pg_deadline = now + pg_timeout_s
            if on_transition is not None:
                on_transition()
        if pg_deadline is not None:
            state["pg_ready_wait_elapsed_s"] = round(now - (pg_deadline - pg_timeout_s), 3)
        sample["worker_registration_elapsed_s"] = state["worker_registration_elapsed_s"]
        sample["registered_GPU_nodes_initial"] = state.get("registered_GPU_nodes_initial")
        sample["registered_GPU_nodes_last_observed"] = state.get("registered_GPU_nodes_last_observed")
        sample["eligible_GPU_worker_nodes_initial"] = state.get("eligible_GPU_worker_nodes_initial")
        sample["eligible_GPU_worker_nodes_last_observed"] = state.get("eligible_GPU_worker_nodes_last_observed")
        sample["pg_ready_wait_elapsed_s"] = state.get("pg_ready_wait_elapsed_s", 0)
        sample["wait_phase"] = "worker_registration" if pg_deadline is None else "placement_group_ready_wait"
        try:
            ready, _ = ray.wait([ref], timeout=0)
        except Exception as exc:
            state["stop_reason"] = "ray_wait_failed:" + type(exc).__name__
            state["phase"] = "ray_session_unavailable"
            persist(sample)
            raise
        if ready:
            try:
                ray.get(ref, timeout=0)
            except BaseException:
                persist(sample)
                raise
            ready_seen = True
            mapping = diagnostics.verified_ready_bundles(sample, COUNT)
            if mapping is not None:
                state["pg_bundle_node_mapping_at_ready"] = mapping
                persist(sample, final="ready")
                return
            state["pg_ready_observed_but_topology_not_verified"] = True
            if pg_deadline is not None and workers is not None and not set(
                    state["worker_node_ids_at_transition"]).issubset(workers):
                state["stop_reason"] = "PG_ready_but_worker_lost"
                state["phase"] = "PG_ready_worker_lost"
                persist(sample)
                raise RuntimeError(state["stop_reason"])

        now = time.monotonic()
        deadline = worker_deadline if pg_deadline is None else pg_deadline
        if deadline is not None and now >= deadline:
            final = diagnostics.safe_snapshot(ray, pg, now - started)
            final["wait_phase"] = sample["wait_phase"]
            stage = "worker_registration" if pg_deadline is None else "placement_group_ready"
            state["worker_registration_timeout" if pg_deadline is None
                  else "placement_group_ready_timeout"] = True
            state["phase"] = ("worker_registration_wait_limit_reached" if pg_deadline is None
                              else "placement_group_ready_timeout")
            state["timeout_reason"] = state["phase"]
            if pg_deadline is None:
                state["worker_registration_elapsed_s"] = round(now - started, 3)
            else:
                state["pg_ready_wait_elapsed_s"] = round(now - (pg_deadline - pg_timeout_s), 3)
            persist(final, final="timeout", timeout_stage=stage)
            raise TimeoutError(state["phase"] + ":registered_GPU_nodes="
                               + str(final.get("registered_GPU_nodes"))
                               + ":eligible_GPU_worker_nodes="
                               + str(final.get("eligible_GPU_worker_nodes")))
        persist(sample)
        next_sample_at = now + diagnostics.INTERVAL_S
        pause = max(0, min(next_sample_at - now,
                           deadline - now if deadline is not None else diagnostics.INTERVAL_S))
        if ready_seen:
            time.sleep(pause)
        else:
            try:
                ready, _ = ray.wait([ref], timeout=pause)
            except Exception as exc:
                state["stop_reason"] = "ray_wait_failed:" + type(exc).__name__
                state["phase"] = "ray_session_unavailable"
                persist(sample)
                raise
            ready_seen = bool(ready)


def verify_ready_before_actors(ray, pg, expected_mapping):
    """Reject a lost or remapped node between PG readiness and actor creation."""
    sample = diagnostics.safe_snapshot(ray, pg, 0)
    mapping = diagnostics.verified_ready_bundles(sample, COUNT)
    if mapping is None or mapping != expected_mapping:
        raise RuntimeError("PG_ready_but_runtime_nodes_or_bundles_changed_before_actors")
    return sample


def cleanup(ray, actors, pg, actor_metadata=None, *, actor_wait_s=30, pg_wait_s=30,
            post_pg_actor_wait_s=5):
    """Kill owned actors, then poll for death before removing only the owned PG."""
    errors = []
    metadata = actor_metadata or [{} for _ in actors]
    observations = [dict(rank=i, actor_id=metadata[i].get("actor_id"),
        ray_node_id=metadata[i].get("ray_node_id"), role=metadata[i].get("role", "unknown"),
        kill_requested=False, death_observed=False, last_observation=None, probes=0)
        for i in range(len(actors))]
    for i, actor in enumerate(actors):
        try:
            ray.kill(actor, no_restart=True)
            observations[i]["kill_requested"] = True
        except Exception as exc:
            observations[i]["last_observation"] = "kill_failed:" + type(exc).__name__
            errors.append("owned_actor_kill:rank=" + str(i) + ":" + type(exc).__name__)
    pending = set(range(len(actors)))
    actor_deadline = time.monotonic() + actor_wait_s
    while pending:
        for i in tuple(sorted(pending)):
            remaining = actor_deadline - time.monotonic()
            if remaining <= 0:
                break
            observations[i]["probes"] += 1
            try:
                ray.get(actors[i].ping.remote(), timeout=min(.2, remaining))
                observations[i]["last_observation"] = "ping_succeeded_after_kill"
            except ray.exceptions.RayActorError:
                observations[i]["death_observed"] = True
                observations[i]["last_observation"] = "RayActorError"
                pending.remove(i)
            except Exception as exc:
                observations[i]["last_observation"] = type(exc).__name__
        if not pending or time.monotonic() >= actor_deadline:
            break
        time.sleep(min(.2, actor_deadline - time.monotonic()))
    removed = pg is None
    if pg is not None:
        try:
            ray.util.remove_placement_group(pg)
            pg_deadline = time.monotonic() + pg_wait_s
            while ray.util.placement_group_table(pg).get("state") != "REMOVED":
                if time.monotonic() >= pg_deadline:
                    raise TimeoutError("owned_PG_removal_not_acknowledged")
                time.sleep(.2)
            removed = True
        except Exception as exc:
            errors.append("owned_PG_cleanup:" + repr(exc))
    # PG removal can itself invalidate a delayed actor task. Recheck any
    # unconfirmed actors before declaring them live, without hiding failure.
    post_pg_deadline = time.monotonic() + post_pg_actor_wait_s
    while pending and time.monotonic() < post_pg_deadline:
        for i in tuple(sorted(pending)):
            remaining = post_pg_deadline - time.monotonic()
            if remaining <= 0:
                break
            observations[i]["probes"] += 1
            try:
                ray.get(actors[i].ping.remote(), timeout=min(.2, remaining))
                observations[i]["last_observation"] = "ping_succeeded_after_kill"
            except ray.exceptions.RayActorError:
                observations[i]["death_observed"] = True
                observations[i]["last_observation"] = "RayActorError_after_PG_removal"
                pending.remove(i)
            except Exception as exc:
                observations[i]["last_observation"] = type(exc).__name__
        if pending and time.monotonic() < post_pg_deadline:
            time.sleep(min(.2, post_pg_deadline - time.monotonic()))
    for i in sorted(pending):
        marker = ("owned_actor_still_alive" if observations[i]["last_observation"] == "ping_succeeded_after_kill"
                  else "owned_actor_death_unconfirmed")
        errors.append(marker + ":rank=" + str(i) + ":actor_id=" + str(observations[i]["actor_id"]))
    return dict(owned_actor_count=len(actors), actor_death_observed=len(actors) - len(pending),
                actor_cleanup=observations, PG_removal_acknowledged=removed,
                scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation", errors=errors)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--requested-topology", choices=("topology_agnostic", "cross_host"), default="topology_agnostic")
    parser.add_argument("--host-attestations", type=Path)
    parser.add_argument("--worker-registration-max-wait-s", type=float, default=None,
        help="Optional overall worker-registration limit in seconds; default waits until ready or interrupted")
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not math.isfinite(args.gpu_wait_timeout_s) or not 0 < args.gpu_wait_timeout_s <= 600:
        parser.error("GPU_wait_budget_must_be_positive_and_at_most_600_seconds")
    if args.worker_registration_max_wait_s is not None and (
            not math.isfinite(args.worker_registration_max_wait_s)
            or args.worker_registration_max_wait_s <= 0):
        parser.error("worker_registration_max_wait_must_be_positive_when_set")
    state = protocol()
    state["requested_topology"] = args.requested_topology
    if args.dry_run:
        print(json.dumps(dict(state, status="dry_run_no_cluster_or_GPU_contact"), indent=2))
        return 0
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "payload-manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("uploaded_payload_hash_mismatch_no_Ray_init:" + name)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "weight-node-state.json"
    recorder = diagnostics.Recorder(output)
    state.update(status="running", started_at=datetime.now(timezone.utc).isoformat(),
        payload_sha256=manifest["sha256"], topology_epoch="weight-node-" + uuid.uuid4().hex)
    state["storage_evidence"] = diagnostics.storage_evidence(
        output, personal_storage=diagnostics.PERSONAL_STORAGE)
    epoch = state["topology_epoch"]
    driver_started = time.monotonic()
    ray, pg, actors = None, None, []
    def phase(name):
        state["phase"] = name
        state.setdefault("phase_history", []).append({"phase": name, "driver_elapsed_s": time.monotonic() - driver_started})
        write_json(path, state)
        print("WEIGHT_NODE_PHASE:", name, flush=True)
    def interrupted(signum, frame):
        raise_on_interrupt(signum, state)
    previous_term = signal.signal(signal.SIGTERM, interrupted)
    previous_int = signal.signal(signal.SIGINT, interrupted)
    try:
        phase("existing_runtime_and_eight_worker_reservation")
        if not (state["storage_evidence"]["documented_personal_storage_path"]
                and state["storage_evidence"]["dedicated_personal_storage_mount"]):
            raise RuntimeError("shared_personal_storage_mount_not_verified_no_GPU_request")
        import ray
        import topology_evidence as topology
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
        from sllm.spot.qwen8_transition_plan import plan_qwen8_transition
        from sllm.vllm_nixl_handoff import digest
        if ray.__version__ != "2.58.0":
            raise RuntimeError("pinned_Ray_2_58_0_required")
        attestations = topology.host_attestations(args.host_attestations)
        ray.init(address="auto", namespace=epoch)
        # Read-after-write proves the driver sees the result, while the mount
        # check above prevents an accidental /tmp or root-overlay-only run.
        write_json(path, state)
        state["storage_evidence"]["driver_write_read_verified"] = path.is_file() and bool(path.read_bytes())
        state["resources_before_reservation"] = topology.resource_snapshot(ray, epoch)
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_exist_do_not_interfere")
        pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * COUNT, strategy="STRICT_SPREAD", name=epoch)
        phase("worker_registration")
        def progress(sample):
            state["reservation_snapshot_before_cleanup"] = sample
            write_json(path, state)
        wait_pg(ray, pg, args.worker_registration_max_wait_s, args.gpu_wait_timeout_s,
                progress, recorder, state=state,
                on_transition=lambda: phase("placement_group_ready_wait"))
        # A PG-ready observation is not a license to use stale node identity.
        try:
            verify_ready_before_actors(ray, pg, state["pg_bundle_node_mapping_at_ready"])
        except RuntimeError:
            state["stop_reason"] = "PG_ready_nodes_or_bundles_changed_before_actors"
            state["phase"] = "PG_ready_pre_actor_validation_failed"
            raise
        table = ray.util.placement_group_table(pg)
        state["bundle_allocations"] = topology.bundle_allocations(table)
        remote = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(WeightActor)
        for rank in range(COUNT):
            actors.append(remote.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=rank)).remote())
        phase("actual_actor_GPU_and_topology_validation")
        source_indices = protected = None
        def observe(label, expected=None, timeout_s=60):
            rows = ray.get([a.identity.remote(epoch, i) for i, a in enumerate(actors)], timeout=timeout_s)
            rows = topology.bind_engine_bundles([topology.attach_host(r, attestations) for r in rows],
                                                [ray.util.placement_group_table(pg)])
            checked = topology.validate(rows, epoch=epoch, count=COUNT, stage="weight_actor", requested=args.requested_topology,
                expected=expected, expected_nodes={b["bundle_index"]: b["ray_node_id"] for b in state["bundle_allocations"]})
            state[label] = checked
            write_json(path, state)
            topology.require(checked)
            if checked["observed_ray_node_count"] != COUNT:
                raise RuntimeError("eight_distinct_Ray_nodes_required")
            resources = topology.resource_snapshot(ray, epoch)
            topology.verify_capacity(state["resources_after_reservation"], resources,
                [r["ray_node_id"] for r in rows]) if expected is not None else None
            return rows, resources
        rows, resources = observe("topology_initial")
        state["resources_after_reservation"] = resources
        if any(not r["nixl_import_available"] or r["packages"].get("ray") != "2.58.0"
               or not (r["packages"].get("torch") or "").startswith("2.9.0") for r in rows):
            raise RuntimeError("worker_requires_Ray2_58_Torch2_9_and_NIXL_no_package_install_or_fallback")
        source_indices, protected = choose_roles(rows, args.requested_topology)
        state.update(source_pool_ranks=list(source_indices), protected_sentinel_ranks=list(protected))
        phase("synthetic_source_pin_and_runtime_plan")
        transaction = "tiny-" + uuid.uuid4().hex
        inventories = ray.get([actors[i].seed_source.remote(transaction, rank) for rank, i in enumerate(source_indices)], timeout=60)
        report = dict(worker_count=2, workers=inventories)
        evidence = pool_evidence(rows, resources, source_indices, protected, epoch)
        transition = plan_qwen8_transition(transaction, "synthetic-A", report, evidence,
            required_shards=toy_specs(), target_ep_size=4, stage_overhead_bytes={str(r): 1024 * 1024 for r in range(4)})
        state["plan"] = asdict(transition)
        edges = state["peer_edges"] = peer_edges(transition, rows)
        if args.requested_topology == "cross_host" and not any(e["verified_cross_host"] for e in edges):
            raise RuntimeError("no_actual_cross_host_peer_edge_do_not_claim_cross_host_success")
        by_owner = {r["owner"]: i for i, r in enumerate(rows)}
        source_owners = [inventories[r]["owner"] for r in range(2)]
        target_owners = [owner for _, owner in transition.target_assignment]
        bindings = {}
        def refresh(label, budget=30):
            started = time.monotonic()
            fresh, resources = observe(label, expected=rows, timeout_s=budget)
            left = budget - (time.monotonic() - started)
            if left <= 0:
                raise TimeoutError("fresh_topology_observation_consumed_phase_budget")
            current = dict(worker_count=2, workers=ray.get([actors[i].source_inventory.remote() for i in source_indices], timeout=left))
            fresh_evidence = pool_evidence(fresh, resources, source_indices, protected, epoch)
            transition.verify_before_staging(fresh_evidence, current)
            return fresh, fresh_evidence, current
        phase("binding_source_and_target_endpoints")
        for role, owners in (("source", source_owners), ("target", target_owners)):
            replies = ray.get([actors[by_owner[o]].bind.remote(role, transition, evidence, report) for o in owners], timeout=30)
            for owner, binding in zip(owners, replies):
                if (binding.get("owner") != owner or binding.get("role") != role
                        or binding.get("actor_id") != rows[by_owner[owner]]["actor_id"]):
                    raise RuntimeError("native_endpoint_binding_actor_mismatch")
                bindings[role, owner] = binding
        # This is a diagnostic duration, not a measured preemption recovery latency.
        deadline = time.monotonic() + 30
        def remaining():
            value = deadline - time.monotonic()
            if value <= 0:
                raise TimeoutError("combined_publication_prepare_transfer_budget_exhausted_no_retry")
            return value
        _, evidence, report = refresh("topology_before_publication", remaining())
        phase("native_NIXL_source_publication")
        manifests_list = ray.get([actors[by_owner[o]].control.remote("source", "publish", bindings["source", o], evidence, report)
                                 for o in source_owners], timeout=remaining())
        manifests = dict(zip(source_owners, manifests_list))
        _, evidence, report = refresh("topology_before_prepare", remaining())
        phase("allocate_candidate_weight_buffers")
        state["prepare_receipts"] = ray.get([actors[by_owner[o]].control.remote("target", "prepare", bindings["target", o], evidence, report)
                                             for o in target_owners], timeout=remaining())
        _, evidence, report = refresh("topology_before_READ", remaining())
        phase("native_NIXL_multi_source_READ_and_digest_verification")
        results = ray.get([actors[by_owner[o]].control.remote("target", "stage", bindings["target", o], evidence, report,
                                                             manifests, remaining()) for o in target_owners], timeout=remaining())
        state["stage_results"] = results
        receipts = [receipt for result in results for receipt in result["local_receipts"]]
        if any(r.get("status") != "staged" or r.get("transport_scope") != "CUDA_NIXL_UCX"
               or r.get("binding") != bindings["target", o] for r, o in zip(results, target_owners)):
            raise RuntimeError("all_native_target_stage_receipts_required")
        state["received_peer_edges"] = received_peer_edges(edges, rows, results)
        write_json(path, state)
        phase("receiver_ACK_then_source_transport_deregistration")
        state["source_close"] = ray.get([actors[by_owner[o]].control.remote("source", "close_publication", bindings["source", o],
            [r for r in receipts if r["mode"] == "peer" and r["source_owner"] == o]) for o in source_owners], timeout=30)
        state["candidate_discard"] = ray.get([actors[by_owner[o]].control.remote("target", "discard", bindings["target", o])
                                              for o in target_owners], timeout=30)
        after, _, current_report = refresh("topology_final")
        checks = dict(source_weights_pointers_and_pins_unchanged=digest(current_report) == digest(dict(worker_count=2, workers=inventories)),
            all_receipts_native_CUDA=all(r["transport_scope"] == "CUDA_NIXL_UCX" for r in results),
            peer_byte_accounting=sum(r["peer_received_bytes"] for r in results) == transition.plan.peer_bytes,
            local_repack_accounting=sum(r["local_repack_bytes"] for r in results) == transition.plan.local_repack_bytes,
            protected_sentinels_unchanged=all(rows[i]["sentinel_digest"] == after[i]["sentinel_digest"]
                and not after[i]["endpoint_phases"] for i in protected),
            candidate_buffers_discarded=all(r["status"] == "discarded_source_unchanged" for r in state["candidate_discard"]),
            source_publications_closed_pins_held=all(r["status"] == "closed_source_still_pinned" for r in state["source_close"]))
        state["checks"] = checks
        if not all(checks.values()):
            raise RuntimeError("native_weight_stage_audit_failed")
        for key in ("observed_host_count", "observed_ray_node_count", "observed_gpu_count", "topology_verified",
                    "host_identity_verified", "gpu_isolation_verified"):
            state[key] = state["topology_final"][key]
        state["cross_host_transfer_verified"] = any(e["verified_cross_host"] for e in state["received_peer_edges"])
        state["cross_host_validation"] = {"status": "passed" if state["cross_host_transfer_verified"] else "blocked",
            "reason": "verified_host_edge_transferred" if state["cross_host_transfer_verified"] else "physical_host_evidence_missing_or_no_cross_host_edge",
            "missing_evidence": sorted({key for row in after for key in
                ("pod_name", "pod_uid", "kubernetes_node_name", "physical_host_id") if not row.get(key)}),
            "verified_peer_receipt_count": sum(edge["receipt_count"] for edge in state["received_peer_edges"]
                if edge["verified_cross_host"])}
        state.update(status="passed_tiny_native_weight_stage_only", phase="completed")
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
        if isinstance(exc, KeyboardInterrupt) and state.get("stop_reason"):
            state["status"] = "cancelled"
        if state.get("stop_reason") and ray is not None and pg is not None:
            try:
                final = diagnostics.safe_snapshot(ray, pg, time.monotonic() - driver_started)
                final["wait_phase"] = state.get("phase")
                if final.get("registered_GPU_nodes") is not None:
                    state["registered_GPU_nodes_last_observed"] = final["registered_GPU_nodes"]
                if final.get("eligible_GPU_worker_nodes") is not None:
                    state["eligible_GPU_worker_nodes_last_observed"] = final["eligible_GPU_worker_nodes"]
                recorder.observe(final, ray, force_kubernetes=True)
                recorder.event("CANARY_STOPPED", final)
            except Exception as diagnostic_exc:
                recorder.errors.append(dict(file="terminal_diagnostic_observation",
                                            error_type=type(diagnostic_exc).__name__))
        if not isinstance(exc, TimeoutError) or recorder.previous is None:
            recorder._save("failure-summary.json", dict(status="failed_before_PG_ready_or_later",
                error_type=type(exc).__name__, phase=state.get("phase"), stop_reason=state.get("stop_reason"),
                last_snapshot_timestamp_utc=(recorder.previous or {}).get("timestamp_utc"),
                note="diagnostic_classification_not_a_Kubernetes_root_cause"))
        if hasattr(exc, "result"):
            state["topology_failure"] = exc.result
            state["status"] = exc.result["status"]
    finally:
        if ray is not None:
            try:
                connected = ray.is_initialized()
            except Exception as exc:
                connected = False
                state["cleanup_errors"].append("Ray_connection_check:" + type(exc).__name__)
            if connected:
                try:
                    prior_rows = locals().get("rows", [])
                    assigned_targets = set(locals().get("target_owners", []))
                    actor_metadata = []
                    for i, actor in enumerate(actors):
                        row = prior_rows[i] if i < len(prior_rows) else {}
                        role = actor_role(i, row, source_indices, protected, assigned_targets)
                        actor_metadata.append(dict(actor_id=row.get("actor_id") or str(getattr(actor, "_actor_id", "")) or None,
                            ray_node_id=row.get("ray_node_id"), role=role))
                    state["cleanup"] = cleanup(ray, actors, pg, actor_metadata)
                except Exception as exc:
                    state["cleanup"] = dict(owned_actor_count=len(actors), actor_death_observed=0,
                        PG_removal_acknowledged=False, scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation",
                        errors=["owned_cleanup_unconfirmed:" + type(exc).__name__])
                state["cleanup_errors"].extend(state["cleanup"]["errors"])
                state["cleanup_confirmed"] = (state["cleanup"]["PG_removal_acknowledged"]
                    and state["cleanup"]["actor_death_observed"] == len(actors)
                    and not state["cleanup"]["errors"])
                if not state["cleanup"]["PG_removal_acknowledged"]:
                    state["status"] = "cleanup_unconfirmed"
                elif state["cleanup_errors"]:
                    state["status"] = "cleanup_needs_review"
                try:
                    ray.shutdown()
                except Exception as exc:
                    state["cleanup_errors"].append("Ray_shutdown:" + type(exc).__name__)
                    if state["status"] != "cleanup_unconfirmed":
                        state["status"] = "cleanup_needs_review"
            elif pg is not None or actors:
                state["cleanup"] = dict(owned_actor_count=len(actors), actor_death_observed=0,
                    PG_removal_acknowledged=False, scope="owned_Ray_actors_and_PG_only_not_session_GPU_deallocation",
                    errors=["Ray_connection_lost_cleanup_unconfirmed"])
                state["cleanup_errors"].extend(state["cleanup"]["errors"])
                state["cleanup_confirmed"] = False
                state["status"] = "cleanup_unconfirmed"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        recorder.finish(state.get("cleanup"))
        state["diagnostic_errors"] = recorder.errors
        write_json(path, state)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGINT, previous_int)
        print("WEIGHT_NODE_RESULT:", path, flush=True)
        print("WEIGHT_NODE_STATUS:", state["status"], flush=True)
        print("WEIGHT_NODE_SUMMARY:", json.dumps({k: state.get(k) for k in (
            "status", "phase", "error", "checks", "observed_ray_node_count", "observed_gpu_count",
            "observed_host_count", "cross_host_validation", "cleanup_errors")}), flush=True)
    return 0 if state["status"] == "passed_tiny_native_weight_stage_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
