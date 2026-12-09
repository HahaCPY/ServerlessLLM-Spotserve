#!/usr/bin/env python3
"""Fresh idle EP2 NIXL + detached Expert kernel; no model inference/rebind."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid

import inspect_qwen_runtime_contract as sources
import qwen_ep2_layout_rpc as layout
import weight_node_diagnostics as diagnostics
import qwen_loaded_tensor_core as loaded
import qwen_loaded_tensor_rpc_r4 as loaded_rpc
import qwen_loaded_tensor_protocol_r4 as transfer
import qwen_loaded_import_gate_r4 as import_gate
import inspect_qwen_candidate_kernel as kernel_sources
from qwen_checkpoint_tensor_plan import make_plan, read_selected_payloads
from qwen_ep2_baseline_runtime import cleanup_native, terminate_actors, verify_ready, wait_ready, wait_rpc
from run_qwen_ep2_baseline import Frontend as BaselineFrontend, Probe as BaselineProbe
from run_qwen_fixed_history_logits import load_metadata, remove_reservation, topology, write_json

PERSONAL_RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")
PASS = "passed_model_owned_NIXL_and_detached_Expert_kernel_only"
CPU_PASS = "passed_CPU_loaded_candidate_selection_only"


def protocol():
    return dict(revision=loaded.REVISION, package_revision=import_gate.PACKAGE_REVISION, status="dry_run_not_executed", phase="not_started",
        scope="fresh_idle_EP2_NIXL_to_detached_single_Expert_kernel_not_rebinding",
        native_model_owned_transfer_verified=False, selected_source_preservation_verified=False,
        candidate_discard_verified=False, READ_may_be_active=False,
        kernel_may_be_active=False, detached_kernel_verified=False,
        detached_probe_discard_verified=False, kernel_RPC_timeout_s=transfer.KERNEL_RPC_TIMEOUT_S,
        maximum_GPU_demand=2, maximum_engine_loads=1, user_inference_requests=0,
        engine_internal_warmup_may_execute=True, automatic_retry=False,
        worker_registration_max_wait_s=None, pg_ready_timeout_s=600,
        native_model_load_verified=False, selected_loaded_layout_verified=False,
        weight_migration_verified=False, native_inference_verified=False,
        runtime_rebinding_verified=False, active_model_rebound=False,
        gpu_transition_verified=False, formal_ready=False,
        cross_host_validation=dict(status="blocked", reason="trusted_physical_host_mapping_not_provided"),
        cleanup_confirmed=False, cleanup_unconfirmed=True, cleanup_errors=[])


def verify_payload():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "payload-manifest.json").read_text())
    if (manifest.get("revision") != loaded.REVISION
            or manifest.get("package_revision") != import_gate.PACKAGE_REVISION):
        raise RuntimeError("wrong_layout_probe_payload_revision")
    for name, checksum in manifest["sha256"].items():
        path = root / name
        if (not path.resolve().is_relative_to(root) or path.is_symlink()
                or hashlib.sha256(path.read_bytes()).hexdigest() != checksum):
            raise RuntimeError("layout_probe_payload_hash_mismatch:" + name)
    return manifest["sha256"]


def source_check(on_report=None):
    dependency = {}
    try:
        import_gate.inspect(on_report=dependency.update)
    except Exception:
        if on_report is not None:
            on_report(dict(runtime_import_gate=dependency))
        raise
    report = sources.inspect(allowed_profiles=layout.SOURCE_PROFILES)
    report["runtime_import_gate"] = dependency
    report["kernel_source_report"] = kernel_sources.inspect()
    if on_report is not None:
        on_report(report)
    if not sources.installed_profile_matches(report, report.get("matched_source_profile")):
        raise RuntimeError("installed_loader_source_gate_blocked_before_model_load")
    kernel_sources.require_installed(report["kernel_source_report"])
    return report


def payload_for(model, saved, layer, epoch):
    plans = [make_plan(model, saved, layer, expert) for expert in (0, 30)]
    expected = [{name: hashlib.sha256(raw).hexdigest()
                 for name, raw in read_selected_payloads(plan).items()} for plan in plans]
    return dict(revision=layout.REVISION, epoch=epoch, plans=plans, expected=expected)


class Probe(BaselineProbe):
    def inspect(self, *args):
        report = source_check(lambda report: write_json(
            Path(args[4]) / f"worker-source-{args[3]}.json", report))
        return dict(super().inspect(*args), loader_source_report=report)


class Frontend(BaselineFrontend):
    def engine_args(self, *args):
        result = super().engine_args(*args)
        result["worker_extension_cls"] = loaded_rpc.EXTENSION
        return result

    async def transfer_action(self, request):
        return await loaded_rpc.engine_action(self.engine.engine_core, request)

    async def measure(self, *args, **kwargs):
        raise RuntimeError("user_inference_forbidden_in_idle_model_source_canary")

    async def layout_records(self, payload):
        rows = await layout.engine_layout(self.engine.engine_core, payload)
        write_json(self.output / "loaded-expert-layout.json", rows)
        return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--metadata-report", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-head-node-id")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--worker-registration-max-wait-s", type=float)
    parser.add_argument("--startup-timeout-s", type=float, default=1800)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--inspect-only", action="store_true",
                      help="Only metadata and selected checkpoint CPU hashes; no Ray/torch/Image access")
    args = parser.parse_args(argv)
    if (args.gpu_wait_timeout_s != 600 or args.layer < 0
            or not math.isfinite(args.startup_timeout_s) or not 0 < args.startup_timeout_s <= 2400
            or (args.worker_registration_max_wait_s is not None and (
                not math.isfinite(args.worker_registration_max_wait_s)
                or args.worker_registration_max_wait_s <= 0))):
        parser.error("600s PG deadline, nonnegative layer and bounded explicit waits required")
    state = protocol()
    state["worker_registration_max_wait_s"] = args.worker_registration_max_wait_s
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    if not args.inspect_only and not args.expected_head_node_id:
        parser.error("approved existing Head required; do not create a local Ray runtime")
    output = args.output_dir.resolve()
    if not output.is_relative_to(PERSONAL_RESULTS.resolve()):
        parser.error("output-dir must be under personal persistent results")
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", started_at=diagnostics.utc_now(), error=None)
    if args.inspect_only:
        state.update(scope="CPU_checkpoint_selections_for_EP2_layout_probe_only",
            maximum_GPU_demand=0, maximum_engine_loads=0, GPU_requests_added=False,
            actual_engine_loads=0, inspect_only=True)
    namespace = "qwen-EP2-loaded-candidate-" + uuid.uuid4().hex
    state["namespace"] = namespace
    native_output = output / "ep2"
    recorder = diagnostics.Recorder(output)
    ray, pg, frontend, native_attempted = None, None, None, False
    probes, keepers = [], []

    def save():
        write_json(output / "qwen-loaded-candidate-state.json", state)

    def phase(name):
        state["phase"] = name
        save()
        print("QWEN_LOADED_CANDIDATE_PHASE:", name, flush=True)

    def interrupted(signum, frame):
        state["stop_reason"] = signal.Signals(signum).name + "_user_or_platform_cancellation"
        save()
        raise KeyboardInterrupt(state["stop_reason"])

    old_signals = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    save()
    try:
        phase("payload_integrity")
        state["payload_sha256"] = verify_payload()
        if not args.inspect_only:
            phase("installed_Head_source_gate")
            source_check(lambda report: state.update(head_loader_source_report=report))
        phase("checkpoint_metadata_and_selected_CPU_hashes")
        metadata = load_metadata(args.metadata_report, args.model)
        g = metadata["geometry"]
        if (g["num_experts"] != 60 or g["hidden_size"] != 2048
                or g["moe_intermediate_size"] != 1408 or g["num_hidden_layers"] != 24):
            raise RuntimeError("approved_real_Qwen_checkpoint_geometry_required")
        payload = payload_for(args.model, args.metadata_report, args.layer, namespace)
        if not args.inspect_only:
            payload["loader_source_profile"] = state["head_loader_source_report"]["matched_source_profile"]
        payload["output_dir"] = str(native_output)
        state["selection_payload"] = payload
        write_json(output / "selected-checkpoint-projections.json", payload)
        if args.inspect_only:
            state.update(status=CPU_PASS, phase="CPU_selections_completed")
            return 0
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
        from run_native_context_fence_canary import Keeper
        if ray.__version__ != "2.58.0":
            raise RuntimeError("pinned_Ray_2_58_0_required")
        ray.init(address="auto", namespace=namespace)
        heads = [n["NodeID"] for n in ray.nodes() if n.get("Alive")
                 and n.get("Resources", {}).get("node:__internal_head__")]
        if heads != [args.expected_head_node_id]:
            raise RuntimeError("approved_existing_Head_identity_mismatch")
        state["ray_head_node_id"] = heads[0]
        head_row = next(n for n in ray.nodes() if n.get("NodeID") == heads[0])
        head_ip = head_row.get("NodeManagerAddress")
        if not head_ip or any(c not in "0123456789." for c in head_ip):
            raise RuntimeError("current_cluster_internal_Dashboard_IP_required")
        state["internal_state_Dashboard"] = "http://" + head_ip + ":8265"
        if any(t.get("state") != "REMOVED" for t in ray.util.placement_group_table().values()):
            raise RuntimeError("other_active_PG_present")
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_present")
        pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 2,
                                     strategy="STRICT_SPREAD", name=namespace + "-probe")
        phase("worker_registration")
        mapping = wait_ready(ray, pg, state, save, recorder,
            worker_max_wait_s=args.worker_registration_max_wait_s)
        verify_ready(ray, pg, mapping)
        phase("worker_source_checkpoint_and_shared_storage_gate")
        cls = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(Probe)
        for rank in range(2):
            probes.append(cls.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=rank)).remote())
        refs = [p.inspect.remote(args.model, metadata["metadata_signature"], namespace,
                rank, str(output), namespace) for rank, p in enumerate(probes)]
        workers = [wait_rpc(ray, ref, 120, state, save, recorder) for ref in refs]
        workers = topology().bind_engine_bundles([topology().attach_host(w, {}) for w in workers],
                                               [ray.util.placement_group_table(pg)])
        topology().require(topology().validate(workers, epoch=namespace, count=2,
            stage="pg_probe", expected_nodes=mapping))
        for rank, worker in enumerate(workers):
            if (not sources.installed_profile_matches(
                    worker.get("loader_source_report"), payload["loader_source_profile"])
                    or json.loads((output / f"worker-storage-{rank}.json").read_text()) != {
                        "nonce": namespace, "rank": rank}):
                raise RuntimeError("worker_source_or_persistent_storage_gate_failed")
        state["workers"] = workers
        state["probe_GPU_actor_State_API"] = transfer.require_live_workers(
            workers, state["internal_state_Dashboard"])
        capacities = {n["NodeID"]: n.get("Resources", {}).get("CPU", 0)
                      for n in ray.nodes() if n.get("Alive")}
        if len({w["ip"] for w in workers}) != 2 or any(
                capacities.get(w["ray_node_id"], 0) < (3 if i == 0 else 2)
                for i, w in enumerate(workers)):
            raise RuntimeError("two_distinct_worker_IPs_and_native_CPU_capacity_required")
        before_handoff = topology().resource_snapshot(ray, namespace)
        cls = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0)(Keeper)
        for w in workers:
            keepers.append(cls.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=w["ray_node_id"], soft=False)).remote())
        ray.get([k.ping.remote() for k in keepers], timeout=30)
        state["probe_actor_cleanup"] = terminate_actors(ray, probes)
        if not state["probe_actor_cleanup"]["confirmed"]:
            raise RuntimeError("probe_actor_death_unconfirmed_do_not_load_model")
        probes = []
        state["initial_PG_cleanup"] = remove_reservation(ray, pg)
        if not state["initial_PG_cleanup"]["acknowledged_removed"]:
            raise RuntimeError("initial_PG_removal_unconfirmed_do_not_load_model")
        pg = None
        # Native per-rank PGs are created only AFTER the initial demand is gone.
        phase("single_fresh_EP2_model_load_no_user_requests")
        native_output.mkdir()
        snapshot = topology().resource_snapshot(ray, namespace)
        topology().verify_capacity(before_handoff, snapshot, [w["ray_node_id"] for w in workers])
        ips = [w["ip"] for w in workers]
        frontend = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(Frontend).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=workers[0]["ray_node_id"], soft=False),
            runtime_env={"env_vars": {"VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                "VLLM_RAY_DP_PACK_STRATEGY": "fill", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                "VLLM_ALLOW_INSECURE_SERIALIZATION": "0"}},
        ).remote(str(native_output), namespace)
        native_attempted = True
        started = time.monotonic()
        state["engine_start"] = wait_rpc(ray, frontend.start.remote(args.model, ips, g["vocab_size"]),
                                        args.startup_timeout_s, state, save, recorder)
        if state["engine_start"] != dict(ep_size=2, engine_ready=True):
            raise RuntimeError("native_EP2_load_not_acknowledged")
        state.update(native_model_load_verified=True, actual_engine_loads=1,
                     model_load_elapsed_s=time.monotonic() - started)

        def check_engine():
            actual = wait_rpc(ray, frontend.topology.remote(namespace), 60, state, save, recorder)
            actual["ranks"] = [topology().attach_host(r, {}) for r in actual["ranks"]]
            topology().require(topology().validate(actual["ranks"], epoch=namespace, count=2,
                                                   expected=[dict(w, rank=i) for i, w in enumerate(workers)]))
            topology().verify_capacity(snapshot, topology().resource_snapshot(ray, namespace),
                                       [w["ray_node_id"] for w in workers])
            state["last_GPU_actor_observations"] = transfer.require_live_workers(
                actual["ranks"], state["internal_state_Dashboard"])
            return actual

        phase("actual_engine_identity_before_read_only_layout_RPC")
        before = state["engine_topology_before"] = check_engine()
        phase("selected_loaded_expert_layout_and_checkpoint_hash_comparison")
        rows = wait_rpc(ray, frontend.layout_records.remote(payload), 150, state, save, recorder)
        state["loaded_expert_rows"] = rows
        state["checks"] = layout.evaluate(rows, payload, before["ranks"])
        write_json(output / "loaded-expert-layout.json", rows)
        after = state["engine_topology_after"] = check_engine()
        state["checks_after"] = layout.evaluate(rows, payload, after["ranks"])
        refreshed = payload_for(args.model, args.metadata_report, args.layer, namespace)
        refreshed["output_dir"] = str(native_output)
        refreshed["loader_source_profile"] = payload["loader_source_profile"]
        if refreshed != payload:
            raise RuntimeError("selected_checkpoint_changed_during_model_load_or_probe")
        state.update(selected_loaded_layout_verified=True, selected_checkpoint_stable_after_load=True)
        transfer.execute(lambda request: wait_rpc(ray, frontend.transfer_action.remote(request),
                         transfer.KERNEL_RPC_TIMEOUT_S if request["action"] == "kernel_probe" else 150,
                         state, save, recorder), payload, before["ranks"], state, save,
                         phase, check_engine)
        phase("verify_source_and_target_model_experts_unchanged_after_candidate_discard")
        final_rows = wait_rpc(ray, frontend.layout_records.remote(payload), 150, state, save, recorder)
        state["loaded_expert_rows_after_candidate"] = final_rows
        state["checks_after_candidate"] = layout.evaluate(final_rows, payload, check_engine()["ranks"])
        refreshed = payload_for(args.model, args.metadata_report, args.layer, namespace)
        refreshed.update(output_dir=str(native_output), loader_source_profile=payload["loader_source_profile"])
        if refreshed != payload:
            raise RuntimeError("checkpoint_changed_during_model_owned_candidate_transfer")
        state.update(status=PASS, phase="completed")
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        completed_status = state["status"]
        passed = completed_status in (PASS, CPU_PASS)
        state["failure_phase"] = None if passed else state["phase"]
        state.update(cleanup_confirmed=False, cleanup_unconfirmed=True)
        if passed:
            state["status"] = "cleanup_in_progress"
        save()
        for sig in old_signals:
            signal.signal(sig, signal.SIG_IGN)
        safe_native_cleanup = not (state.get("READ_may_be_active") or state.get("kernel_may_be_active"))
        state["uncertain_receiver_reasons"] = [k for k in ("READ_may_be_active", "kernel_may_be_active")
                                               if state.get(k)]
        if ray is not None:
            if not safe_native_cleanup:
                try:
                    target = state["engine_topology_before"]["ranks"][1]
                    state["uncertain_receiver_cleanup"] = transfer.reconcile_uncertain_receiver(
                        ray, native_output, namespace, target, state["internal_state_Dashboard"])
                    safe_native_cleanup = state["uncertain_receiver_cleanup"]["confirmed"]
                except Exception as exc:
                    state["uncertain_receiver_cleanup"] = dict(confirmed=False, error=repr(exc))
                if not safe_native_cleanup:
                    state["cleanup_errors"].append("receiver_GPU_death_unconfirmed_no_explicit_source_teardown")
                save()
            if frontend is not None and safe_native_cleanup:
                try:
                    ray.get(frontend.shutdown.remote(), timeout=30)
                except Exception as exc:
                    state["frontend_shutdown_error"] = repr(exc)
            for label, actors in (("probes", probes), ("frontend", [frontend] if frontend and safe_native_cleanup else []),
                                  ("keepers", keepers)):
                try:
                    record = terminate_actors(ray, actors)
                    state[label + "_cleanup"] = record
                    if not record["confirmed"]:
                        state["cleanup_errors"].append(label + "_death_unconfirmed")
                except Exception as exc:
                    state["cleanup_errors"].append(label + ":" + repr(exc))
            if native_attempted and safe_native_cleanup:
                try:
                    record = cleanup_native(ray, native_output, namespace)
                    state["native_cleanup"] = record
                    state["cleanup_errors"].extend(record["errors"])
                    if not record["confirmed"] and not record["errors"]:
                        state["cleanup_errors"].append("native_cleanup_unconfirmed")
                except Exception as exc:
                    state["cleanup_errors"].append("native_cleanup:" + repr(exc))
            if state.get("engine_topology_before") and safe_native_cleanup:
                state["GPU_worker_cleanup"] = transfer.confirm_GPU_deaths(
                    state["engine_topology_before"]["ranks"], state["internal_state_Dashboard"])
                if not state["GPU_worker_cleanup"]["confirmed"]:
                    state["cleanup_errors"].append("actual_model_GPU_worker_death_unconfirmed")
            if pg is not None:
                try:
                    state["initial_PG_cleanup"] = remove_reservation(ray, pg)
                    if not state["initial_PG_cleanup"]["acknowledged_removed"]:
                        state["cleanup_errors"].append("initial_PG_removal_unconfirmed")
                except Exception as exc:
                    state["cleanup_errors"].append("initial_PG:" + repr(exc))
            try:
                ray.shutdown()
            except Exception as exc:
                state["cleanup_errors"].append("ray_shutdown:" + repr(exc))
        state["cleanup_confirmed"] = not state["cleanup_errors"]
        state["cleanup_unconfirmed"] = not state["cleanup_confirmed"]
        state["cleanup_scope"] = "owned_actors_and_PGs_only_not_Session_GPU_deallocation"
        if passed:
            state["status"] = completed_status if state["cleanup_confirmed"] else "cleanup_needs_review"
        state["completed_at"] = diagnostics.utc_now()
        recorder.finish(dict(confirmed=state["cleanup_confirmed"], errors=state["cleanup_errors"]))
        save()
        for sig, old in old_signals.items():
            signal.signal(sig, old)
        print("RESULT_FILE:", output / "qwen-loaded-candidate-state.json", flush=True)
        print("QWEN_LOADED_CANDIDATE_STATUS:", state["status"], flush=True)
    return 0 if state["status"] in (PASS, CPU_PASS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
