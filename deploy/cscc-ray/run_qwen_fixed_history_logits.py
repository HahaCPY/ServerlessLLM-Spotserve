#!/usr/bin/env python3
"""One diagnostic: sequential EP2/EP4 next-token raw logits, not KV handoff.

Uses the installed image unchanged. At most four GPU workers, two cold engine
loads, no retry, no benchmark/profile, no numeric-tolerance correctness gate.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
from pathlib import Path
import signal
import socket
import sys
import time
import traceback
import uuid


def topology():
    if "topology_evidence" not in sys.modules:
        spec = importlib.util.spec_from_file_location("topology_evidence",
            Path(__file__).with_name("topology_evidence.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return sys.modules["topology_evidence"]


def topology_probe(epoch, rank):
    import ray
    row = topology().runtime_identity(epoch, rank, gpu=True, stage="pg_probe")
    row.update(node_id=row["ray_node_id"], ip=ray.util.get_node_ip_address())
    return row


class ReservationProbe:
    def identify(self, model, signature, epoch, rank, topology_only):
        return (topology_probe(epoch, rank) if topology_only else
                inspect_worker(model, signature, epoch, rank))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def pending_demands():
    """Read an existing autoscaler snapshot; never request resources or run tasks."""
    from ray.experimental.internal_kv import _internal_kv_get
    from ray._private.ray_constants import DEBUG_AUTOSCALING_STATUS
    raw = _internal_kv_get(DEBUG_AUTOSCALING_STATUS)
    if not raw:
        return {"status": "unavailable_not_evidence_of_no_demands"}
    value = json.loads(raw)
    report = value.get("load_metrics_report", {})
    return {"status": "cached_autoscaler_v1_snapshot_not_atomic",
            "snapshot_time": value.get("time"),
            "resource_demand": report.get("resource_demand"),
            "pg_demand": report.get("pg_demand")}


def reservation_snapshot(ray, reservation, elapsed_s):
    """Best-effort logical Ray resources, not Kubernetes Pod status or GPU use."""
    errors = {}

    def read(label, callback, fallback):
        try:
            return callback()
        except Exception as exc:
            errors[label] = type(exc).__name__
            return fallback

    nodes = read("nodes", ray.nodes, [])
    rows = []
    for node in nodes:
        resources = node.get("Resources", {})
        rows.append({"node_id": node.get("NodeID"), "alive": node.get("Alive"),
            "ip": node.get("NodeManagerAddress"), "hostname": node.get("NodeManagerHostname"),
            "CPU_total": resources.get("CPU", 0), "GPU_total": resources.get("GPU", 0)})
    gpu_nodes = [row for row in rows if row["alive"] and row["GPU_total"] >= 1]
    return {"elapsed_s": round(elapsed_s, 3), "nodes": rows,
        "registered_GPU_nodes": len(gpu_nodes),
        "nodes_with_total_bundle_capacity": sum(row["CPU_total"] >= 1 for row in gpu_nodes),
        "cluster_resources": read("cluster_resources", ray.cluster_resources, None),
        "available_resources": read("available_resources", ray.available_resources, None),
        "placement_group": read("placement_group", lambda: ray.util.placement_group_table(reservation), {}),
        "pending_demands": read("pending_demands", pending_demands,
                                {"status": "unavailable_not_evidence_of_no_demands"}),
        "reservation_kind": "placement_group_not_actor",
        "actor_state": "not_applicable_no_reservation_actor",
        "available_resources_note": "aggregate_free_resources_exclude_PG_reservations_not_per_node_free_capacity",
        "observation_errors": errors}


def reservation_timeout_reason(snapshot):
    if "nodes" in snapshot["observation_errors"]:
        return "registration_observation_failed_cause_unknown"
    if snapshot["registered_GPU_nodes"] < 4:
        return "fewer_than_four_GPU_nodes_registered_at_deadline"
    if snapshot["nodes_with_total_bundle_capacity"] < 4:
        return "fewer_than_four_nodes_have_total_CPU1_GPU1_capacity"
    if snapshot["placement_group"].get("state") == "CREATED":
        return "PG_CREATED_but_ready_ref_not_observed_ready_requires_GCS_investigation"
    return "PG_not_ready_with_registered_capacity_contention_or_scheduler_unproven"


def wait_for_reservation(ray, reservation, timeout_s, report, *, clock=time.monotonic,
                         snapshot=reservation_snapshot):
    """Two observable phases sharing the original single timeout, not 600+600.

    Create the PG BEFORE waiting for registration: its demand is what triggers
    autoscaling. ready() is Ray's native PG ObjectRef, not an actor RPC/task.
    """
    started = clock()
    deadline = started + timeout_s
    reference = reservation.ready()  # Exactly once; no new resource requests.
    observed_registration_s = None
    history = []
    while True:
        now = clock()
        sample = snapshot(ray, reservation, now - started)
        # This is first observation, not a precise raylet registration timestamp.
        if (observed_registration_s is None and "nodes" not in sample["observation_errors"]
                and sample["registered_GPU_nodes"] >= 4):
            observed_registration_s = now - started
        stage = ("waiting_for_worker_registration" if observed_registration_s is None
                 else "waiting_for_placement_group_ready")
        history.append(sample)
        history = history[-80:]
        details = {"kind": "placement_group_not_actor", "total_wait_budget_s": timeout_s,
            "registration_first_observed_s": observed_registration_s,
            "placement_group_wait_after_registration_s": (None if observed_registration_s is None
                else max(0, clock() - started - observed_registration_s)),
            "last_snapshot": sample, "snapshots": history}
        if any(row.get("alive") and row.get("GPU_total", 0) > 1 for row in sample.get("nodes", [])):
            details.update(reason="unsupported_runtime_layout", ready=False)
            report("unsupported_runtime_layout", details)
            raise RuntimeError("unsupported_runtime_layout")
        report(stage, details)
        remaining = deadline - clock()
        # A zero-time wait at the boundary distinguishes a ready PG from an
        # unready PG; no second independent registration/reservation timeout.
        ready, _ = ray.wait([reference], timeout=max(0, min(15, remaining)))
        if ready:
            ray.get(reference, timeout=0)
            final = snapshot(ray, reservation, clock() - started)
            if (observed_registration_s is None and "nodes" not in final["observation_errors"]
                    and final["registered_GPU_nodes"] >= 4):
                observed_registration_s = clock() - started
            details.update(last_snapshot=final, snapshots=(history + [final])[-80:],
                registration_first_observed_s=observed_registration_s,
                placement_group_wait_after_registration_s=(None if observed_registration_s is None
                    else max(0, clock() - started - observed_registration_s)))
            details.update(ready_observed_s=clock() - started,
                           timeout_reason=None, ready=True)
            report("placement_group_ready", details)
            return details
        if clock() >= deadline:
            # Keep the final state BEFORE cleanup removes the PG.
            final = snapshot(ray, reservation, clock() - started)
            details["last_snapshot"] = final
            details["snapshots"] = (history + [final])[-80:]
            reason = reservation_timeout_reason(final)
            if (observed_registration_s is None and "nodes" not in final["observation_errors"]
                    and final["registered_GPU_nodes"] >= 4):
                observed_registration_s = clock() - started
                stage = "waiting_for_placement_group_ready"
            details.update(timeout_reason=reason, ready=False,
                           registration_first_observed_s=observed_registration_s,
                           placement_group_wait_after_registration_s=(None if observed_registration_s is None
                               else max(0, clock() - started - observed_registration_s)),
                           total_elapsed_s=clock() - started)
            report(stage, details)
            raise TimeoutError("reservation_deadline_exceeded:" + reason)


def remove_reservation(ray, reservation, *, clock=time.monotonic, pause=time.sleep):
    """Remove only this job's PG and observe its asynchronous removal ACK."""
    ray.util.remove_placement_group(reservation)
    deadline = clock() + 15  # Existing normal-path cleanup budget, not GPU wait.
    while ray.util.placement_group_table(reservation).get("state") != "REMOVED":
        if clock() >= deadline:
            raise TimeoutError("reservation_release_not_acknowledged")
        pause(.2)
    return {"removal_requested": True, "acknowledged_removed": True}


def engine_arguments(model, ips, vocab):
    if len(ips) not in (2, 4) or len(set(ips)) != len(ips):
        raise ValueError("two_or_four_distinct_reserved_Ray_node_IPs_required")
    return dict(
        model=model, load_format="safetensors", skip_tokenizer_init=True,
        dtype="bfloat16", seed=17, enforce_eager=True,
        enable_prefix_caching=False, enable_chunked_prefill=False,
        tensor_parallel_size=1, pipeline_parallel_size=1,
        data_parallel_size=len(ips), data_parallel_size_local=1,
        data_parallel_address=ips[0], data_parallel_backend="ray",
        distributed_executor_backend="ray", enable_expert_parallel=True,
        enable_eplb=False, enable_dbo=False, async_scheduling=False,
        all2all_backend="allgather_reducescatter",
        max_model_len=512, max_num_batched_tokens=512, max_num_seqs=2,
        gpu_memory_utilization=.85, num_gpu_blocks_override=64,
        logprobs_mode="raw_logits", max_logprobs=vocab, disable_log_stats=True,
    )


def protocol():
    return dict(
        scope="Qwen_fixed_token_prefix_recompute_EP2_EP4_logits_only",
        status="dry_run_not_executed", gpu_workers=4, maximum_engine_loads=2,
        ep_order=[2, 4], repeats_per_prefix=2, reference_continuation_tokens=16,
        prefix_history_kind="recomputed_token_prefix_not_imported_historical_KV",
        physical_host_topology_verified=False, checkpoint_io_measured=False,
        retained_weights_tested=False, kv_handoff_verified=False,
        resize_committed=False, root_cause_proven=False, formal_ready=False,
    )


def load_metadata(path, model):
    row = json.loads(Path(path).read_text())
    if (row.get("status") != "metadata_preflight_only"
            or Path(row.get("model_dir", "")).resolve() != Path(model).resolve()
            or row.get("configured_torch_dtype") != "bfloat16"
            or row.get("supported_even_EP_candidates_from_expert_count_only") != [2, 4]):
        raise ValueError("saved_Qwen_BF16_EP2_EP4_metadata_required")
    signature = hashlib.sha256(json.dumps(row["checkpoint_metadata_identity"],
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if signature != row.get("metadata_signature"):
        raise ValueError("saved_metadata_identity_signature_invalid")
    vocab = row["geometry"]["vocab_size"]
    if type(vocab) is not int or not 2 <= vocab <= 262144:
        raise ValueError("bounded_Qwen_vocabulary_required")
    return row


def fixed_prompt(model, vocab):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True,
                                              trust_remote_code=False)
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nExplain in two sentences why retaining model weights "
            "can reduce interruption when a distributed inference service loses "
            "one GPU.<|im_end|>\n<|im_start|>assistant\n")
    tokens = tokenizer.encode(text, add_special_tokens=False)
    if (not 1 <= len(tokens) <= 256
            or any(type(token) is not int or not 0 <= token < vocab for token in tokens)):
        raise ValueError("bounded_explicit_Qwen_prompt_required")
    return tokens


def inspect_worker(model, signature, epoch, rank):
    import ray
    import torch
    from inspect_qwen_numerics_model import inspect_model

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("one_visible_GPU_per_reserved_worker_required")
    props = torch.cuda.get_device_properties(0)
    gpu_uuid = str(getattr(props, "uuid", "") or "")
    root = Path(__import__("vllm").__file__).parent
    utils = (root / "v1/engine/utils.py").read_text()
    if (not gpu_uuid or inspect_model(model)["metadata_signature"] != signature
            or version("ray") != "2.58.0" or version("vllm") != "0.11.2"
            or "VLLM_RAY_DP_PLACEMENT_NODE_IPS" not in (root / "envs.py").read_text()
            or "placement_node_ips =" not in utils or utils.count("uuid.uuid4().hex") < 2):
        raise RuntimeError("worker_runtime_placement_or_checkpoint_metadata_mismatch")
    # Kernel identity is topology evidence, not a Kubernetes node inventory.
    boot = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    return dict(**topology_probe(epoch, rank),
        hostname=socket.gethostname(), torch=version("torch"),
        kernel_boot_id_sha256=hashlib.sha256(boot).hexdigest(),
        metadata_signature=signature)


class Frontend:
    def __init__(self, output, namespace):
        self.output, self.namespace, self.engine = Path(output), namespace, None

    def engine_args(self, model, ips, vocab):
        return engine_arguments(model, ips, vocab)

    async def start(self, model, ips, vocab):
        import ray
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.core import DPEngineCoreActor
        from run_native_context_fence_canary import OwnedResources

        # Reuse the previously exercised diagnostic ownership tracker. It only
        # names this actor's cores/groups; it does not patch files or serving.
        owner = OwnedResources(self.namespace, self.output)
        restore = owner.install(ray, DPEngineCoreActor)
        try:
            self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
                **self.engine_args(model, ips, vocab)))
            if list(self.engine.engine_core.engine_ranks_managed) != list(range(len(ips))):
                raise RuntimeError("frontend_rank_coverage_invalid")
            return dict(ep_size=len(ips), engine_ready=True)
        finally:
            restore()

    async def measure(self, prompt, signature, cases=None):
        from vllm import SamplingParams
        from fixed_history_logits import capture_next_token

        if cases is None:
            final = None
            async for row in self.engine.generate({"prompt_token_ids": prompt},
                    SamplingParams(temperature=0, max_tokens=16, ignore_eos=True,
                                   detokenize=False, seed=17),
                    "reference-history-16", data_parallel_rank=0):
                final = row
            if (final is None or not final.finished or len(final.outputs) != 1
                    or list(final.prompt_token_ids) != prompt
                    or len(final.outputs[0].token_ids) != 16):
                raise RuntimeError("reference_history_not_complete")
            cases = {"prompt": prompt,
                     "continuation16": prompt + list(final.outputs[0].token_ids)}
        rows = []
        for case, prefix in cases.items():
            for repeat in (0, 1):
                record = await capture_next_token(self.engine, prefix, case_id=case,
                    repeat=repeat, model_metadata_signature=signature)
                write_json(self.output / (case + f"-r{repeat}.json"), record)
                rows.append(record)
        return dict(cases=cases, measurements=rows)

    async def topology(self, epoch):
        import ray
        rows = await topology().engine_evidence(self.engine.engine_core, epoch)
        owner = json.loads((self.output / "owned-resources.json").read_text())
        tables = [ray.util.placement_group_table(ray.util.get_placement_group(name))
                  for name in owner["placement_groups"]]
        return {"ranks": topology().bind_engine_bundles(rows, tables), "placement_groups": tables}

    async def shutdown(self):
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None


def comparisons(measurements):
    from fixed_history_logits import compare
    result = []
    for case in ("prompt", "continuation16"):
        keyed = {(row["ep_size"], row["repeat"]): row for row in measurements
                 if row["case_id"] == case}
        if len(keyed) != 4:
            raise ValueError("complete_EP2_EP4_repeats_required")
        for left, right, label in (((2, 0), (2, 1), "EP2_repeat"),
                ((4, 0), (4, 1), "EP4_repeat"), ((2, 0), (4, 0), "EP2_vs_EP4")):
            result.append(dict(comparison=label, **compare(keyed[left], keyed[right])))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--metadata-report", type=Path)
    parser.add_argument("--topology-only", action="store_true", help="No tokenizer, model or engine load")
    parser.add_argument("--host-attestations", type=Path,
                        help="Optional trusted K8s-node to physical-host attestation JSON")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--startup-timeout-s", type=float, default=1800)
    parser.add_argument("--inference-timeout-s", type=float, default=180)
    parser.add_argument("--probe-timeout-s", type=float, default=120)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.topology_only and args.metadata_report is None:
        parser.error("--metadata-report required unless --topology-only")
    if any(not math.isfinite(value) or not 0 < value <= limit for value, limit in (
            (args.gpu_wait_timeout_s, 1800), (args.startup_timeout_s, 2400),
            (args.inference_timeout_s, 300), (args.probe_timeout_s, 120))):
        parser.error("finite bounded timeouts required")
    state = protocol()
    state.update(requested_topology="topology_agnostic", observed_host_count=None,
        observed_ray_node_count=None, observed_gpu_count=None, topology_verified=False,
        host_identity_verified=False, gpu_isolation_verified=False,
        gpu_wait_timeout_s=args.gpu_wait_timeout_s, probe_timeout_s=args.probe_timeout_s)
    if args.topology_only:
        state.update(scope="four_GPU_topology_only_no_model_or_engine", maximum_engine_loads=0,
            ep_order=[], repeats_per_prefix=0, reference_continuation_tokens=0,
            prefix_history_kind="not_applicable_no_token_requests", engine_rank_topology_verified=False)
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", phase="local_metadata_and_tokenizer",
        started_at=datetime.now(timezone.utc).isoformat(), cleanup_errors=[])
    namespace = "qwen-logits-" + uuid.uuid4().hex
    epoch = namespace
    state["topology_epoch"] = epoch
    ray, reservation, frontend, active_output, active_namespace = None, None, None, None, None
    keepers, measurements, probes = [], [], []

    def save():
        write_json(output / "qwen-logits-state.json", state)

    def phase(name):
        state["phase"] = name
        save()
        print("QWEN_LOGITS_PHASE:", name, flush=True)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("diagnostic_interrupted_no_retry")

    previous_signal = signal.signal(signal.SIGTERM, interrupted)
    save()
    try:
        evidence = topology()
        attestations = evidence.host_attestations(args.host_attestations)
        vocab, signature, prompt = None, None, None
        if not args.topology_only:
            metadata = load_metadata(args.metadata_report, args.model)
            vocab, signature = metadata["geometry"]["vocab_size"], metadata["metadata_signature"]
            prompt = fixed_prompt(args.model, vocab)
        state.update(metadata_signature=signature, prompt_token_ids=prompt,
                     namespace=namespace, payload_sha256={
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(__file__).parent.glob("*.py")})
        import ray
        from ray.util.scheduling_strategies import (NodeAffinitySchedulingStrategy,
                                                   PlacementGroupSchedulingStrategy)
        from run_native_context_fence_canary import Keeper, cleanup_owned
        ray.init(address="auto", namespace=namespace)
        state["topology_before_reservation"] = evidence.resource_snapshot(ray, epoch)
        layout = evidence.launcher_layout(state["topology_before_reservation"]["nodes"], 4)
        state["launcher_layout"] = layout
        if layout["reason"] == "unsupported_runtime_layout":
            raise RuntimeError("unsupported_runtime_layout")
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_exist_stop_without_interfering")
        reservation = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 4,
            strategy="STRICT_SPREAD", name=namespace + "-reservation")
        state["reservation_spec"] = {"name": namespace + "-reservation",
            "kind": "placement_group_not_actor", "strategy": "STRICT_SPREAD",
            "bundles": [{"CPU": 1, "GPU": 1}] * 4,
            "physical_host_constraint": "none_Ray_nodes_not_Kubernetes_hosts"}

        def reservation_progress(stage, details):
            state["reservation_diagnostics"] = details
            phase(stage)

        phase("waiting_for_worker_registration")
        wait_for_reservation(ray, reservation, args.gpu_wait_timeout_s, reservation_progress)
        table = ray.util.placement_group_table(reservation)
        state["topology_after_reservation"] = dict(
            **evidence.resource_snapshot(ray, epoch), placement_group=table,
            bundle_allocations=evidence.bundle_allocations(table))
        phase("inspecting_reserved_workers")
        probe = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(ReservationProbe)
        for i in range(4):
            probes.append(probe.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=reservation, placement_group_bundle_index=i)).remote())
        workers = ray.get([actor.identify.remote(args.model, signature, epoch, i, args.topology_only)
                          for i, actor in enumerate(probes)], timeout=args.probe_timeout_s)
        workers = [evidence.attach_host(row, attestations) for row in workers]
        workers = evidence.bind_engine_bundles(workers, [table])
        state["probe_topology"] = evidence.validate(workers, epoch=epoch, count=4, stage="pg_probe",
            expected_nodes={row["bundle_index"]: row["ray_node_id"]
                            for row in state["topology_after_reservation"]["bundle_allocations"]})
        evidence.require(state["probe_topology"])
        if len({row["node_id"] for row in workers}) != 4 or len({row["gpu_uuid"] for row in workers}) != 4:
            raise RuntimeError("four_distinct_reserved_GPU_workers_required")
        state["workers"] = workers
        if args.topology_only:
            # Probe actors stay reserved for simultaneous isolation evidence.
            again = ray.get([actor.identify.remote(args.model, signature, epoch, i, True)
                            for i, actor in enumerate(probes)], timeout=args.probe_timeout_s)
            again = evidence.bind_engine_bundles(
                [evidence.attach_host(row, attestations) for row in again],
                [ray.util.placement_group_table(reservation)])
            state["probe_topology_after"] = evidence.validate(again, epoch=epoch, count=4,
                stage="pg_probe", expected=workers)
            evidence.require(state["probe_topology_after"])
            current = evidence.resource_snapshot(ray, epoch)
            evidence.verify_capacity(state["topology_after_reservation"], current,
                                     [row["ray_node_id"] for row in workers])
            live = {row["NodeID"] for row in current["nodes"] if row.get("Alive")}
            if any(row["ray_node_id"] not in live for row in workers):
                raise RuntimeError("worker_replaced_after_probe")
            for key in ("requested_topology", "observed_host_count", "observed_ray_node_count",
                        "observed_gpu_count", "topology_verified", "host_identity_verified", "gpu_isolation_verified"):
                state[key] = state["probe_topology"][key]
            state.update(status="passed_topology_only_not_engine", phase="completed",
                         engine_rank_topology_verified=False, topology_after_probe=current,
                         physical_host_topology_verified=state["host_identity_verified"])
        else:
            phase("starting_worker_keepers")
            keeper = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0)(Keeper)
            for row in workers:
                keepers.append(keeper.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node_id=row["node_id"], soft=False)).remote())
            ray.get([actor.ping.remote() for actor in keepers], timeout=30)
            for actor in probes:
                ray.kill(actor, no_restart=True)
            probes = []
            phase("releasing_initial_reservation")
            state["reservation_cleanup"] = remove_reservation(ray, reservation)
            reservation = None
        cases = None
        for ep in (() if args.topology_only else (2, 4)):
            active_namespace = namespace + f"-ep{ep}"
            engine_epoch = active_namespace
            state["active_topology_epoch"] = engine_epoch
            active_output = output / f"ep{ep}"
            active_output.mkdir()
            ips = [row["ip"] for row in workers[:ep]]
            frontend = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0,
                max_task_retries=0)(Frontend).options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=workers[0]["node_id"], soft=False),
                runtime_env={"env_vars": {"VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                    "VLLM_RAY_DP_PACK_STRATEGY": "fill", "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}},
            ).remote(str(active_output), active_namespace)
            phase(f"EP{ep}_cold_engine_startup")
            ray.get(frontend.start.remote(args.model, ips, vocab), timeout=args.startup_timeout_s)
            plan = [dict(row, rank=i, topology_epoch=engine_epoch) for i, row in enumerate(workers[:ep])]
            phase(f"EP{ep}_engine_topology_validation")
            actual = ray.get(frontend.topology.remote(engine_epoch), timeout=35)
            actual["ranks"] = [evidence.attach_host(row, attestations) for row in actual["ranks"]]
            result_topology = evidence.validate(actual["ranks"], epoch=engine_epoch, count=ep, expected=plan)
            actual["resources"] = evidence.resource_snapshot(ray, epoch)
            state[f"EP{ep}_engine_topology"] = dict(actual, validation=result_topology)
            evidence.verify_capacity(state["topology_after_reservation"], actual["resources"],
                                     [row["ray_node_id"] for row in actual["ranks"]])
            evidence.require(result_topology)
            save()
            phase(f"EP{ep}_fixed_history_logits")
            result = ray.get(frontend.measure.remote(prompt, signature, cases), timeout=args.inference_timeout_s)
            after = ray.get(frontend.topology.remote(engine_epoch), timeout=35)
            after["resources"] = evidence.resource_snapshot(ray, epoch)
            evidence.verify_capacity(actual["resources"], after["resources"],
                                     [row["ray_node_id"] for row in after["ranks"]])
            after["ranks"] = [evidence.attach_host(row, attestations) for row in after["ranks"]]
            checked = evidence.validate(after["ranks"], epoch=engine_epoch, count=ep,
                                        expected=actual["ranks"])
            state[f"EP{ep}_engine_topology_after"] = dict(after, validation=checked)
            evidence.require(checked)
            cases = result["cases"]
            write_json(output / "fixed-prefixes.json", cases)
            measurements.extend(result["measurements"])
            ray.get(frontend.shutdown.remote(), timeout=30)
            ray.kill(frontend, no_restart=True)
            frontend = None
            errors = cleanup_owned(ray, active_output, active_namespace)
            if errors:
                state["cleanup_errors"].extend(errors)
                raise RuntimeError("owned_EP_cleanup_failed_do_not_start_next_engine")
            active_output, active_namespace = None, None
        if not args.topology_only:
            state.update(comparisons=comparisons(measurements),
                status="measured_only_no_correctness_gate", phase="completed",
                topology_epoch=checked["topology_epoch"])
            for key in ("observed_host_count", "observed_ray_node_count", "observed_gpu_count",
                        "topology_verified", "host_identity_verified", "gpu_isolation_verified"):
                state[key] = checked[key]
            state["physical_host_topology_verified"] = checked["host_identity_verified"]
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
        if hasattr(exc, "result"):
            state.update(status=exc.result["status"], topology_failure=exc.result)
    finally:
        if ray is not None and ray.is_initialized():
            if frontend is not None:
                try:
                    ray.get(frontend.shutdown.remote(), timeout=20)
                except Exception as exc:
                    state["cleanup_errors"].append("frontend_shutdown: " + repr(exc))
                try:
                    ray.kill(frontend, no_restart=True)
                except Exception as exc:
                    state["cleanup_errors"].append("frontend_kill: " + repr(exc))
            if active_output is not None:
                try:
                    state["cleanup_errors"].extend(cleanup_owned(ray, active_output, active_namespace))
                except Exception as exc:
                    state["cleanup_errors"].append("owned_resources: " + repr(exc))
            for actor in keepers:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    state["cleanup_errors"].append("keeper: " + repr(exc))
            for actor in probes:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    state["cleanup_errors"].append("probe: " + repr(exc))
            if reservation is not None:
                try:
                    state["reservation_cleanup"] = remove_reservation(ray, reservation)
                except Exception as exc:
                    state["reservation_cleanup"] = {"acknowledged_removed": False}
                    state["cleanup_errors"].append("reservation: " + repr(exc))
            ray.shutdown()
        if state["cleanup_errors"] and state["status"] != "blocked":
            state["status"] = "cleanup_needs_review"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        save()
        signal.signal(signal.SIGTERM, previous_signal)
        print("RESULT_FILE:", output / "qwen-logits-state.json", flush=True)
        print("QWEN_LOGITS_STATUS:", state["status"], flush=True)
    return 0 if state["status"] in ("measured_only_no_correctness_gate", "passed_topology_only_not_engine") else 2


if __name__ == "__main__":
    raise SystemExit(main())
