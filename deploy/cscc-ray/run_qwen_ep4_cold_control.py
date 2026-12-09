#!/usr/bin/env python3
"""ONE four-GPU EP4 checkpoint-load control of the saved r2 numeric failure."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
import signal
import time
import traceback
import uuid

import qwen_ep4_cold_control as control
import qwen_peer_experiment_gate as gate
import qwen_peer_experiment_worker as worker_rpc
import weight_node_diagnostics as diagnostics
from qwen_ep2_baseline_runtime import cleanup_native, terminate_actors, wait_rpc
from qwen_peer_experiment import Journal as PeerJournal
from run_qwen_ep2_baseline import Frontend as BaselineFrontend
from run_qwen_ep2_ep4_peer_experiment import Frontend as PeerFrontend, Probe, confirm_deaths
from run_qwen_fixed_history_logits import load_metadata, remove_reservation, topology, write_json


class Journal(PeerJournal):
    def save(self):
        write_json(self.output / "qwen-ep4-cold-control-state.json", self.state)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=("stage", "elapsed_s", "outcome"))
        writer.writeheader()
        writer.writerows(self.rows)
        temp = self.output / "stages.csv.tmp"
        temp.write_text(stream.getvalue())
        temp.replace(self.output / "stages.csv")


class ColdFrontend(PeerFrontend):
    def engine_args(self, model, ips, vocab):
        control.require(len(ips) == 4, "cold_control_requires_exactly_four_ranks")
        # Same r2 base arguments and actual worker RPC class; ONLY the native
        # checkpoint loader replaces the peer loader/its registration entrypoint.
        result = BaselineFrontend.engine_args(self, model, ips, vocab)
        result["worker_extension_cls"] = worker_rpc.EXTENSION
        result["additional_config"] = dict(
            spotserve_qwen_peer_evidence_dir=str(Path(self.manifest_path).parent))
        control.require(result["load_format"] == "safetensors"
            and "model_loader_extra_config" not in result, "native_checkpoint_loader_required")
        write_json(self.output / "engine-arguments.json", result)
        return result


def wait_four(ray, pg, state, save, recorder, *, cap=None,
              clock=time.monotonic, pause=time.sleep):
    started, pg_started, failures = clock(), None, 0
    ref = pg.ready()  # One demand, never a second reservation.
    while True:
        now = clock()
        sample = diagnostics.safe_snapshot(ray, pg, now - started)
        workers = diagnostics.qualified_gpu_workers(sample)
        failures = failures + 1 if workers is None else 0
        recorder.observe(sample, ray)
        state.update(last_snapshot=sample,
            worker_registration_elapsed_s=(now if pg_started is None else pg_started) - started,
            pg_ready_wait_elapsed_s=0 if pg_started is None else now - pg_started)
        save()
        control.require(ray.is_initialized() and failures < 3
            and (workers is None or any(n.get("alive")
                and n.get("node_id") == state["ray_head_node_id"] for n in sample["nodes"])),
            "approved_Ray_session_lost_no_reconnect")
        control.require(not any(n.get("alive") and n.get("GPU_total", 0) > 1
            for n in sample.get("nodes") or []), "one_GPU_per_worker_required")
        if pg_started is None and workers is not None and len(workers) >= 4:
            pg_started = now
        ready, _ = ray.wait([ref], timeout=0)
        if ready:
            ray.get(ref, timeout=0)
            mapping = diagnostics.verified_ready_bundles(sample, 4)
            if mapping is not None:
                state["pg_bundle_node_mapping_at_ready"] = mapping
                save()
                return mapping
        deadline = (None if cap is None else started + cap) if pg_started is None else pg_started + 600
        if deadline is not None and clock() >= deadline:
            raise TimeoutError("worker_registration_wait_limit_reached" if pg_started is None
                               else "placement_group_ready_timeout")
        delay = 10 if deadline is None else min(10, max(0, deadline - clock()))
        if ready:
            pause(delay)
        else:
            ray.wait([ref], timeout=delay)


class Runtime:
    def __init__(self, ray, args, metadata, journal):
        self.ray, self.args, self.metadata, self.journal = ray, args, metadata, journal
        self.state, self.output = journal.state, journal.output
        self.namespace = self.state["namespace"]
        self.recorder = diagnostics.Recorder(self.output)
        self.pg, self.frontend = None, None
        self.probes, self.keepers, self.identities = [], [], []
        self.native_attempted = False
        self.native_output = self.output / "cold"

    def call(self, ref, timeout):
        return wait_rpc(self.ray, ref, timeout, self.state, self.journal.save, self.recorder)

    def prepare(self):
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
        from run_native_context_fence_canary import Keeper
        ray = self.ray
        control.require(not any(t.get("state") != "REMOVED"
            for t in ray.util.placement_group_table().values()), "other_active_PG_present")
        control.require(ray.available_resources().get("GPU", 0)
            >= ray.cluster_resources().get("GPU", 0), "other_GPU_allocations_present")
        self.pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 4,
            strategy="STRICT_SPREAD", name=self.namespace + "-reservation")
        mapping = wait_four(ray, self.pg, self.state, self.journal.save, self.recorder,
                            cap=self.args.worker_registration_max_wait_s)
        control.require(diagnostics.verified_ready_bundles(
            diagnostics.safe_snapshot(ray, self.pg, 0), 4) == mapping, "workers_changed_before_probes")
        cls = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(Probe)
        for i in range(4):
            self.probes.append(cls.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=self.pg, placement_group_bundle_index=i)).remote())
        rows = [self.call(p.inspect.remote(self.args.model, self.metadata["metadata_signature"],
            self.namespace, i, str(self.output), self.namespace), 120)
            for i, p in enumerate(self.probes)]
        self.workers = topology().bind_engine_bundles(
            [topology().attach_host(r, {}) for r in rows], [ray.util.placement_group_table(self.pg)])
        topology().require(topology().validate(self.workers, epoch=self.namespace,
            count=4, stage="pg_probe", expected_nodes=mapping))
        capacity = {n["NodeID"]: n.get("Resources", {}).get("CPU", 0)
                    for n in ray.nodes() if n.get("Alive")}
        control.require(len({w["ip"] for w in self.workers}) == 4
            and all(capacity.get(w["ray_node_id"], 0) >= (3 if i == 0 else 2)
                for i, w in enumerate(self.workers)), "four_distinct_workers_and_native_CPU_capacity_required")
        cls = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0, max_task_retries=0)(Keeper)
        for i, w in enumerate(self.workers):
            control.require(json.loads((self.output / f"worker-storage-{i}.json").read_text())
                == dict(nonce=self.namespace, rank=i), "persistent_storage_not_shared")
            self.keepers.append(cls.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=w["ray_node_id"], soft=False)).remote())
        for keeper in self.keepers:
            self.call(keeper.ping.remote(), 30)
        self.state["probe_cleanup"] = terminate_actors(ray, self.probes)
        control.require(self.state["probe_cleanup"]["confirmed"], "probe_death_unconfirmed_no_model_load")
        self.probes = []
        self.state["initial_PG_cleanup"] = remove_reservation(ray, self.pg)
        control.require(self.state["initial_PG_cleanup"]["acknowledged_removed"], "reservation_removal_unconfirmed")
        self.pg = None
        self.state["workers"] = self.workers

    def start(self):
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        control.require(all(any(n.get("Alive") and n["NodeID"] == w["ray_node_id"]
            for n in self.ray.nodes()) for w in self.workers), "selected_worker_lost_no_replacement")
        self.native_output.mkdir()
        ips = [w["ip"] for w in self.workers]
        self.frontend = self.ray.remote(num_cpus=1, num_gpus=0, max_restarts=0,
            max_task_retries=0)(ColdFrontend).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=self.workers[0]["ray_node_id"], soft=False),
            runtime_env={"env_vars": {"VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                "VLLM_RAY_DP_PACK_STRATEGY": "fill", "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
                "VLLM_ALLOW_INSECURE_SERIALIZATION": "0"}},
        ).remote(str(self.native_output), self.namespace, "target", self.namespace,
                 self.metadata["metadata_signature"], str(self.output / "unused-manifest.json"))
        self.native_attempted = True
        result = self.call(self.frontend.start.remote(self.args.model, ips,
            self.metadata["geometry"]["vocab_size"]), self.args.startup_timeout_s)
        control.require(result == dict(ep_size=4, engine_ready=True), "cold_engine_not_ready")
        self.identities = self.call(self.frontend.topology.remote(self.namespace), 60)["ranks"]
        self.state["cold_engine_workers"] = self.identities
        topology().require(topology().validate(self.identities, epoch=self.namespace, count=4,
            expected=[dict(w, rank=i) for i, w in enumerate(self.workers)]))
        exports = self.call(self.frontend.rpc.remote(4, "qwen_peer_experiment_export", ("install",), 30), 40)
        control.require(len(exports) == 4 and all(r.get("rank") == i
            and r.get("installed") is True and r.get("vllm_version") == "0.11.2"
            and r.get("model_dtype_changed") is False and r.get("score_values_recomputed") is False
            for i, r in enumerate(exports)), "cold_full_vocab_export_guard_failed")
        self.state["native_cold_EP4_load_verified"] = True

    def measure(self, reference):
        cases = reference["source"]["cases"]
        return self.call(self.frontend.measured.remote(cases["prompt"],
            self.metadata["metadata_signature"], cases), 300)

    def cleanup(self):
        evidence, errors = {}, []
        if self.frontend is not None:
            try:
                try:
                    self.ray.get(self.frontend.shutdown.remote(), timeout=30)
                except Exception as exc:
                    evidence["shutdown_error"] = repr(exc)
                evidence["frontend"] = terminate_actors(self.ray, [self.frontend])
                evidence["native"] = cleanup_native(self.ray, self.native_output, self.namespace)
                evidence["GPU_workers"] = confirm_deaths(self.identities, self.state["internal_Dashboard"])
                control.require(len(self.identities) == 4
                    and len({r["actor_id"] for r in self.identities}) == 4
                    and all(evidence[k]["confirmed"] for k in ("frontend", "native", "GPU_workers")),
                    "four_exact_GPU_actor_deaths_unconfirmed")
            except Exception as exc:
                errors.append(repr(exc))
        elif self.native_attempted:
            errors.append("native_attempt_owner_not_recorded")
        for label, actors in (("probes", self.probes), ("CPU_keepers", self.keepers)):
            try:
                evidence[label] = terminate_actors(self.ray, actors)
                if not evidence[label]["confirmed"]:
                    errors.append(label + "_death_unconfirmed")
            except Exception as exc:
                errors.append(label + ":" + repr(exc))
        if self.pg is not None:
            try:
                evidence["reservation"] = remove_reservation(self.ray, self.pg)
                if not evidence["reservation"]["acknowledged_removed"]:
                    errors.append("reservation_removal_unconfirmed")
            except Exception as exc:
                errors.append(repr(exc))
        self.state.update(cleanup_evidence=evidence, cleanup_errors=errors,
            cleanup_confirmed=not errors, cleanup_unconfirmed=bool(errors),
            cleanup_scope="owned_actors_and_PGs_only_not_Session_GPU_deallocation")
        self.recorder.finish(dict(confirmed=not errors, errors=errors))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--metadata-report", type=Path)
    parser.add_argument("--peer-result-dir", type=Path, default=control.RESULTS / control.REFERENCE_JOB)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-head-node-id")
    parser.add_argument("--worker-registration-max-wait-s", type=float)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--startup-timeout-s", type=float, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    from qwen_peer_experiment import validate_waits
    validate_waits(args.worker_registration_max_wait_s, args.gpu_wait_timeout_s)
    if not math.isfinite(args.startup_timeout_s) or not 0 < args.startup_timeout_s <= 2400:
        parser.error("finite_bounded_startup_timeout_required")
    state = control.protocol()
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    if not args.metadata_report or not args.output_dir or not args.expected_head_node_id:
        parser.error("metadata/output/approved_Head_required")
    output = args.output_dir.resolve()
    if not output.is_relative_to(control.RESULTS):
        parser.error("personal_persistent_output_required")
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", error=None, started_at=diagnostics.utc_now(),
        namespace="qwen-ep4-cold-control-" + uuid.uuid4().hex,
        worker_registration_max_wait_s=args.worker_registration_max_wait_s)
    journal, ray, runtime = Journal(output, state), None, None
    def interrupted(signum, frame):
        raise KeyboardInterrupt(signal.Signals(signum).name + "_no_retry")
    old = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    completed = False
    journal.save()
    try:
        journal.run("control_and_unchanged_r2_payload_integrity", control.payload)
        metadata = load_metadata(args.metadata_report, args.model)
        from inspect_qwen_numerics_model import inspect_model
        control.require(inspect_model(args.model)["metadata_signature"] == metadata["metadata_signature"],
                        "checkpoint_metadata_changed")
        signature, vocab = metadata["metadata_signature"], metadata["geometry"]["vocab_size"]
        reference = journal.run("saved_r2_results_identity_and_original_policy", lambda:
            control.load_reference(args.peer_result_dir, signature=signature, vocab=vocab))
        state["reference_artifact_sha256"] = reference["artifact_sha256"]
        state["head_source_gate"] = journal.run("unchanged_Image_source_gate", gate.inspect)
        import ray
        control.require(ray.__version__ == "2.58.0", "Ray_2_58_0_required")
        ray.init(address="auto", namespace=state["namespace"])
        heads = [n for n in ray.nodes() if n.get("Alive")
                 and n.get("Resources", {}).get("node:__internal_head__")]
        control.require(len(heads) == 1 and heads[0]["NodeID"] == args.expected_head_node_id,
                        "approved_Head_changed_no_reconnect")
        state.update(ray_head_node_id=heads[0]["NodeID"],
            internal_Dashboard="http://" + heads[0]["NodeManagerAddress"] + ":8265")
        runtime = Runtime(ray, args, metadata, journal)
        journal.run("four_worker_registration_and_reservation", runtime.prepare)
        journal.run("single_cold_checkpoint_EP4_model_load", runtime.start)
        cold = journal.run("same_saved_prefixes_four_native_captures", lambda: runtime.measure(reference))
        result = journal.run("unchanged_numeric_policy_three_way_comparison", lambda:
            control.evaluate_control(reference, cold, signature=signature, vocab=vocab))
        write_json(output / "cold-control-comparisons.json", result)
        state["control_comparisons"] = result
        state["status"] = control.COMPLETE
        completed = True  # Measurements completed, NOT proof of model correctness.
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc(),
                     failure_phase=state["phase"])
    finally:
        state["status_before_cleanup"] = state["status"]
        state.update(cleanup_unconfirmed=True, cleanup_confirmed=False)
        for sig in old:
            signal.signal(sig, signal.SIG_IGN)
        journal.save()
        try:
            if runtime is not None:
                journal.run("owned_four_GPU_cleanup", runtime.cleanup)
            else:
                state.update(cleanup_confirmed=True, cleanup_unconfirmed=False)
        except BaseException as exc:
            state["cleanup_errors"].append(repr(exc))
            state.update(cleanup_confirmed=False, cleanup_unconfirmed=True)
        if ray is not None and ray.is_initialized():
            try:
                ray.shutdown()
            except Exception as exc:
                state["cleanup_errors"].append("ray_shutdown:" + repr(exc))
                state.update(cleanup_confirmed=False, cleanup_unconfirmed=True)
        if completed:
            state.update(status=control.COMPLETE if state["cleanup_confirmed"] else "cleanup_needs_review",
                         phase="completed")
        state["completed_at"] = diagnostics.utc_now()
        journal.save()
        for sig, handler in old.items():
            signal.signal(sig, handler)
        print("RESULT_FILE:", output / "qwen-ep4-cold-control-state.json", flush=True)
        print("QWEN_EP4_COLD_CONTROL_STATUS:", state["status"], flush=True)
    return 0 if state["status"] == control.COMPLETE else 2


if __name__ == "__main__":
    raise SystemExit(main())
