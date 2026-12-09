#!/usr/bin/env python3
"""Real Qwen EP2 cold-load/fixed-prefix baseline, one load, no migration."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid

import weight_node_diagnostics as diagnostics
from qwen_ep2_baseline_runtime import cleanup_native, terminate_actors, verify_ready, wait_ready, wait_rpc
from run_qwen_fixed_history_logits import (
    Frontend as FixedPrefixFrontend, ReservationProbe, fixed_prompt, load_metadata, remove_reservation,
    topology, write_json,
)

PASS = "passed_Qwen_EP2_load_and_fixed_prefix_repeatability_only"
PERSONAL_RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")


def protocol():
    return dict(scope="real_Qwen_EP2_cold_load_fixed_prefix_inference_baseline",
        canary_revision="real_qwen_EP2_baseline_r3_bf16_numpy_export",
        status="dry_run_not_executed", phase="not_started", maximum_GPU_demand=2,
        maximum_engine_loads=1, tensor_parallel_size=1, expert_parallel_size=2,
        worker_registration_max_wait_s=None, pg_ready_timeout_s=600,
        native_model_load_verified=False, fixed_prefix_inference_verified=False,
        chosen_token_repeatability_verified=False, weight_migration_verified=False,
        active_model_rebound=False, gpu_transition_verified=False,
        cross_host_validation={"status": "not_tested_no_peer_transfer"},
        reference_model_correctness_verified=False, formal_ready=False,
        cleanup_confirmed=False, cleanup_unconfirmed=True)


def evaluate(result, vocab, signature):
    """Require both fixed prefixes, completed captures, and repeatable choices."""
    from fixed_history_logits import compare
    cases, rows = result["cases"], result["measurements"]
    if (set(cases) != {"prompt", "continuation16"}
            or cases["continuation16"][:len(cases["prompt"])] != cases["prompt"]
            or len(cases["continuation16"]) != len(cases["prompt"]) + 16
            or any(type(t) is not int or not 0 <= t < vocab for p in cases.values() for t in p)
            or len(rows) != 4):
        raise ValueError("complete_fixed_prefix_measurements_required")
    comparisons = []
    for case, prefix in cases.items():
        selected = [r for r in rows if r.get("case_id") == case]
        if (len(selected) != 2 or {r.get("repeat") for r in selected} != {0, 1}
                or any(r.get("ep_size") != 2 or r.get("vocab_size") != vocab
                       or r.get("model_metadata_signature") != signature
                       or r.get("prefix_tokens") != len(prefix) for r in selected)):
            raise ValueError("EP2_measurement_identity_mismatch")
        from fixed_history_logits import token_digest
        if any(r.get("prefix_digest") != token_digest(prefix) for r in selected):
            raise ValueError("fixed_prefix_digest_mismatch")
        comparison = compare(*sorted(selected, key=lambda r: r["repeat"]))
        if not comparison["chosen_tokens_equal"]:
            raise ValueError("EP2_chosen_token_repeatability_failed:" + case)
        comparisons.append(comparison)
    return comparisons


class Probe(ReservationProbe):
    def inspect(self, model, signature, epoch, rank, output, nonce):
        row = self.identify(model, signature, epoch, rank, False)
        import torch
        free, total = torch.cuda.mem_get_info(0)
        row.update(free_GPU_bytes=free, total_GPU_bytes=total)
        # Prove driver/worker sharing of this exact result directory before load.
        write_json(Path(output) / f"worker-storage-{rank}.json", {"nonce": nonce, "rank": rank})
        return row


class Frontend(FixedPrefixFrontend):
    def engine_args(self, model, ips, vocab):
        from qwen_ep2_topology_rpc import EXTENSION
        args = super().engine_args(model, ips, vocab)
        args["worker_extension_cls"] = EXTENSION
        return args

    async def output_compat(self, mode):
        from qwen_ep2_topology_rpc import export_evidence
        rows = await export_evidence(self.engine.engine_core, mode)
        write_json(self.output / ("bf16-export-" + mode + ".json"), rows)
        return rows

    async def topology(self, epoch):
        import ray
        from qwen_ep2_topology_rpc import engine_evidence
        rows = await engine_evidence(self.engine.engine_core, epoch)
        owner = json.loads((self.output / "owned-resources.json").read_text())
        if owner["namespace"] != self.namespace:
            raise RuntimeError("topology_resource_namespace_mismatch")
        tables = [ray.util.placement_group_table(ray.util.get_placement_group(name))
                  for name in owner["placement_groups"]]
        return {"ranks": topology().bind_engine_bundles(rows, tables), "placement_groups": tables}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--metadata-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--worker-registration-max-wait-s", type=float)
    parser.add_argument("--startup-timeout-s", type=float, default=1800)
    parser.add_argument("--inference-timeout-s", type=float, default=180)
    parser.add_argument("--probe-timeout-s", type=float, default=120)
    parser.add_argument("--expected-head-node-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.gpu_wait_timeout_s != 600:
        parser.error("PG ready timeout must remain 600 seconds")
    if any(not math.isfinite(v) or not 0 < v <= limit for v, limit in (
            (args.startup_timeout_s, 2400), (args.inference_timeout_s, 300),
            (args.probe_timeout_s, 120))):
        parser.error("bounded positive startup/inference/probe timeouts required")
    if args.worker_registration_max_wait_s is not None and (
            not math.isfinite(args.worker_registration_max_wait_s) or args.worker_registration_max_wait_s <= 0):
        parser.error("explicit worker wait cap must be finite and positive")
    state = protocol()
    state["worker_registration_max_wait_s"] = args.worker_registration_max_wait_s
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    output = args.output_dir.resolve()
    personal = PERSONAL_RESULTS.resolve()
    if not output.is_relative_to(personal):
        parser.error("output-dir must be under personal persistent results")
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", phase="metadata_and_tokenizer", error=None,
                 started_at=diagnostics.utc_now(), cleanup_errors=[])
    nonce = uuid.uuid4().hex
    namespace = "qwen-ep2-baseline-" + nonce
    state["namespace"] = namespace
    native_output = output / "ep2"
    ray, pg, frontend = None, None, None
    probes, keepers = [], []
    native_attempted = False
    recorder = diagnostics.Recorder(output)

    def save():
        write_json(output / "qwen-ep2-baseline-state.json", state)

    def phase(name):
        state["phase"] = name
        save()
        print("QWEN_EP2_PHASE:", name, flush=True)

    def interrupted(signum, frame):
        state["stop_reason"] = signal.Signals(signum).name + "_user_or_platform_cancellation"
        raise KeyboardInterrupt(state["stop_reason"])

    old_signals = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    save()
    try:
        metadata = load_metadata(args.metadata_report, args.model)
        from inspect_qwen_numerics_model import inspect_model
        if inspect_model(args.model)["metadata_signature"] != metadata["metadata_signature"]:
            raise RuntimeError("checkpoint_metadata_changed_since_preflight")
        vocab, signature = metadata["geometry"]["vocab_size"], metadata["metadata_signature"]
        prompt = fixed_prompt(args.model, vocab)
        state.update(metadata_signature=signature, prompt_token_ids=prompt,
                     tensor_bytes=metadata["tensor_bytes"], payload_sha256={
                         p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in Path(__file__).parent.glob("*.py")})
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
        from run_native_context_fence_canary import Keeper
        ray.init(address="auto", namespace=namespace)  # Never start a local runtime.
        heads = [n["NodeID"] for n in ray.nodes() if n.get("Alive")
                 and n.get("Resources", {}).get("node:__internal_head__")]
        if len(heads) != 1 or (args.expected_head_node_id and heads[0] != args.expected_head_node_id):
            raise RuntimeError("existing_cluster_head_identity_mismatch")
        state["ray_head_node_id"] = heads[0]
        state["resource_pool_before"] = topology().resource_snapshot(ray, namespace)
        groups = ray.util.placement_group_table()
        if any(t.get("state") != "REMOVED" for t in groups.values()):
            raise RuntimeError("other_active_PG_present_stop_without_interference")
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_present")
        pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 2,
            strategy="STRICT_SPREAD", name=namespace + "-probe")
        phase("worker_registration")
        mapping = wait_ready(ray, pg, state, save, recorder,
            worker_max_wait_s=args.worker_registration_max_wait_s)
        verify_ready(ray, pg, mapping)
        phase("worker_runtime_checkpoint_and_storage_probe")
        probe_class = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(Probe)
        for i in range(2):
            probes.append(probe_class.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=i)).remote())
        workers = ray.get([p.inspect.remote(args.model, signature, namespace, i, str(output), nonce)
                           for i, p in enumerate(probes)], timeout=args.probe_timeout_s)
        table = ray.util.placement_group_table(pg)
        workers = topology().bind_engine_bundles(
            [topology().attach_host(w, {}) for w in workers], [table])
        topology().require(topology().validate(workers, epoch=namespace, count=2,
            stage="pg_probe", expected_nodes=mapping))
        for i in range(2):
            if json.loads((output / f"worker-storage-{i}.json").read_text()) != {"nonce": nonce, "rank": i}:
                raise RuntimeError("driver_worker_persistent_storage_not_shared")
        if len({w["ip"] for w in workers}) != 2:
            raise RuntimeError("distinct_worker_IPs_required")
        capacities = {n["NodeID"]: n.get("Resources", {}).get("CPU", 0) for n in ray.nodes() if n.get("Alive")}
        if any(capacities.get(w["ray_node_id"], 0) < (3 if i == 0 else 2)
               for i, w in enumerate(workers)):
            raise RuntimeError("insufficient_CPU_for_frontend_native_cores_and_keepers")
        state["workers"] = workers
        state["resource_pool_after_probe"] = topology().resource_snapshot(ray, namespace)
        # Keep the selected raylets alive through the reservation/engine handoff.
        keeper_class = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0)(Keeper)
        for w in workers:
            keepers.append(keeper_class.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=w["ray_node_id"], soft=False)).remote())
        ray.get([k.ping.remote() for k in keepers], timeout=30)
        probe_cleanup = terminate_actors(ray, probes)
        state["probe_actor_cleanup"] = probe_cleanup
        if not probe_cleanup["confirmed"]:
            raise RuntimeError("probe_actor_death_unconfirmed_do_not_load_model")
        probes = []
        state["initial_PG_cleanup"] = remove_reservation(ray, pg)
        pg = None
        # The engine uses native vLLM per-rank PGs; the initial PG is removed
        # before engine creation. Peak GPU demand remains two, not four.
        phase("EP2_native_model_load")
        native_output.mkdir()
        ips = [w["ip"] for w in workers]
        state["resource_pool_before_engine"] = topology().resource_snapshot(ray, namespace)
        topology().verify_capacity(state["resource_pool_after_probe"], state["resource_pool_before_engine"],
                                   [w["ray_node_id"] for w in workers])
        frontend = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(Frontend).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=workers[0]["ray_node_id"], soft=False),
            runtime_env={"env_vars": {"VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                "VLLM_RAY_DP_PACK_STRATEGY": "fill", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                "VLLM_ALLOW_INSECURE_SERIALIZATION": "0"}},
        ).remote(str(native_output), namespace)
        native_attempted = True
        started = time.monotonic()
        state["engine_start"] = wait_rpc(ray, frontend.start.remote(args.model, ips, vocab),
            args.startup_timeout_s, state, save, recorder)
        state["model_load_elapsed_s"] = time.monotonic() - started
        state["native_model_load_verified"] = True
        expected = [dict(w, rank=i) for i, w in enumerate(workers)]

        def check_engine():
            actual = ray.get(frontend.topology.remote(namespace), timeout=35)
            actual["ranks"] = [topology().attach_host(w, {}) for w in actual["ranks"]]
            checked = topology().validate(actual["ranks"], epoch=namespace, count=2, expected=expected)
            topology().require(checked)
            current = topology().resource_snapshot(ray, namespace)
            topology().verify_capacity(state["resource_pool_before_engine"], current,
                                       [w["ray_node_id"] for w in workers])
            return dict(actual, validation=checked)

        phase("EP2_engine_topology_before")
        state["engine_topology_before"] = check_engine()
        phase("EP2_output_export_compatibility")
        state["output_export_before"] = ray.get(frontend.output_compat.remote("install"), timeout=35)
        phase("EP2_fixed_prompt_inference")
        started = time.monotonic()
        result = wait_rpc(ray, frontend.measure.remote(prompt, signature),
            args.inference_timeout_s, state, save, recorder)
        state["inference_elapsed_s"] = time.monotonic() - started
        phase("EP2_engine_topology_after")
        state["engine_topology_after"] = check_engine()
        state["output_export_after"] = ray.get(frontend.output_compat.remote("status"), timeout=35)
        if sum(r.get("successful_exports", 0) for r in state["output_export_after"]) < 4:
            raise RuntimeError("four_logit_exports_not_observed")
        state["comparisons"] = evaluate(result, vocab, signature)
        write_json(output / "fixed-prefixes.json", result["cases"])
        state.update(status=PASS, phase="completed", fixed_prefix_inference_verified=True,
                     chosen_token_repeatability_verified=True)
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        phase_at_cleanup = state["phase"]
        state["failure_phase"] = phase_at_cleanup if state["status"] != PASS else None
        passed_before_cleanup = state["status"] == PASS
        if passed_before_cleanup:
            state["status"] = "cleanup_in_progress"
        # Persist uncertainty before cleanup; SIGKILL cannot run finally.
        save()
        for s in old_signals:
            signal.signal(s, signal.SIG_IGN)
        if ray is not None:
            if frontend is not None:
                try:
                    ray.get(frontend.shutdown.remote(), timeout=30)
                except Exception as exc:
                    state["frontend_shutdown_error"] = repr(exc)
            for label, actors in (("probes", probes), ("frontend", [frontend] if frontend else []),
                                  ("keepers", keepers)):
                try:
                    record = terminate_actors(ray, actors)
                    state[label + "_cleanup"] = record
                    if not record["confirmed"]:
                        state["cleanup_errors"].append(label + "_death_unconfirmed")
                except Exception as exc:
                    state["cleanup_errors"].append(label + ":" + repr(exc))
            if native_attempted:
                try:
                    record = cleanup_native(ray, native_output, namespace)
                    state["native_cleanup"] = record
                    state["cleanup_errors"].extend(record["errors"])
                except Exception as exc:
                    state["cleanup_errors"].append("native_cleanup:" + repr(exc))
            if pg is not None:
                try:
                    state["initial_PG_cleanup"] = remove_reservation(ray, pg)
                except Exception as exc:
                    state["cleanup_errors"].append("initial_PG:" + repr(exc))
            try:
                ray.shutdown()
            except Exception as exc:
                state["cleanup_errors"].append("ray_shutdown:" + repr(exc))
        state["cleanup_confirmed"] = not state["cleanup_errors"]
        state["cleanup_unconfirmed"] = not state["cleanup_confirmed"]
        if passed_before_cleanup:
            state["status"] = "cleanup_needs_review" if state["cleanup_unconfirmed"] else PASS
        state["completed_at"] = diagnostics.utc_now()
        recorder.finish(dict(confirmed=state["cleanup_confirmed"], errors=state["cleanup_errors"],
            scope="owned_resources_only_not_session_GPU_deallocation"))
        save()
        for s, previous in old_signals.items():
            signal.signal(s, previous)
        print("RESULT_FILE:", output / "qwen-ep2-baseline-state.json", flush=True)
        print("QWEN_EP2_STATUS:", state["status"], flush=True)
    return 0 if state["status"] == PASS else 2


if __name__ == "__main__":
    raise SystemExit(main())
