#!/usr/bin/env python3
"""One real full-model EP2 -> fresh peer-loaded EP4 inference experiment on Ray.

Six distinct GPU workers, one cold source load, no target checkpoint fallback,
no live requests/KV handoff/production route switch, no automatic retry.
"""

import argparse
import json
import math
import signal
import time
import traceback
import uuid
from pathlib import Path

import qwen_peer_experiment as experiment
import qwen_peer_experiment_gate as gate
import qwen_peer_experiment_worker as worker_rpc
import weight_node_diagnostics as diagnostics
from qwen_ep2_baseline_runtime import cleanup_native, terminate_actors, wait_rpc
from run_qwen_ep2_baseline import Frontend as BaselineFrontend, Probe as BaselineProbe
from run_qwen_fixed_history_logits import fixed_prompt, load_metadata, remove_reservation, topology, write_json

PERSONAL_RESULTS = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")


def wait_six(ray, pg, state, save, recorder, *, cap=None, clock=time.monotonic, pause=time.sleep):
    """One reservation; independent unbounded registration then 600s readiness."""
    started, pg_started, failures, previous = clock(), None, 0, set()
    ref = pg.ready()
    state["worker_registration_started_at"] = diagnostics.utc_now()
    while True:
        now = clock()
        sample = diagnostics.safe_snapshot(ray, pg, now - started)
        workers = diagnostics.qualified_gpu_workers(sample)
        failures = failures + 1 if workers is None else 0
        recorder.observe(sample, ray)
        state.update(last_snapshot=sample, worker_registration_elapsed_s=(now if pg_started is None else pg_started) - started,
                     pg_ready_wait_elapsed_s=0 if pg_started is None else now - pg_started)
        if workers is not None:
            current = set(workers)
            if previous - current:
                state.setdefault("disappeared_worker_events", []).append(dict(
                    elapsed_s=now - started, node_ids=sorted(previous - current)))
                recorder.event("GPU_WORKERS_DISAPPEARED", sample)
            state.setdefault("initial_registered_GPU_worker_count", len(current))
            state["registered_GPU_worker_count"] = len(current)
            previous = current
        save()
        if not ray.is_initialized() or failures >= 3 or (workers is not None and not any(
                n.get("alive") and n.get("node_id") == state["ray_head_node_id"] for n in sample["nodes"])):
            raise RuntimeError("approved_Ray_session_lost_no_reconnect_or_retry")
        if any(n.get("alive") and n.get("GPU_total", 0) > 1 for n in sample.get("nodes") or []):
            raise RuntimeError("one_GPU_per_Ray_worker_required")
        if pg_started is None and workers is not None and len(workers) >= 6:
            pg_started = now
            state.update(pg_ready_wait_started_at=diagnostics.utc_now(),
                         worker_node_ids_at_transition=sorted(workers))
        ready, _ = ray.wait([ref], timeout=0)
        if ready:
            ray.get(ref, timeout=0)
            mapping = diagnostics.verified_ready_bundles(sample, 6)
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


def confirm_deaths(rows, dashboard, *, observe=None, clock=time.monotonic, pause=time.sleep):
    """Exact native GPU Actor DEAD is required; registry absence is not proof."""
    if observe is None:
        from ray.util.state import get_actor
        def observe(actor_id):
            r = get_actor(actor_id, address=dashboard, timeout=3)
            return {} if r is None else dict(actor_id=r.actor_id, node_id=r.node_id, state=r.state)
    pending = {r["actor_id"]: r for r in rows}
    result = dict(confirmed=False, observations=[], owned_GPU_actor_count=len(rows))
    deadline = clock() + 30
    try:
        while pending and clock() < deadline:
            for actor_id, expected in list(pending.items()):
                row = observe(actor_id)
                result["observations"].append(row)
                if (row.get("actor_id") == actor_id and row.get("node_id") == expected["ray_node_id"]
                        and row.get("state") == "DEAD"):
                    pending.pop(actor_id)
            if pending:
                pause(min(.5, max(0, deadline - clock())))
    except Exception as exc:
        result["error"] = repr(exc)
    result.update(confirmed=not pending, actor_death_observed=len(rows) - len(pending))
    return result


class Probe(BaselineProbe):
    def inspect(self, *args):
        report = gate.inspect()  # Before any model load; no Image mutation.
        return dict(super().inspect(*args), source_gate=report)


class Frontend(BaselineFrontend):
    def __init__(self, output, namespace, role, transaction, fingerprint, manifest_path):
        super().__init__(output, namespace)
        self.role, self.transaction = role, transaction
        self.fingerprint, self.manifest_path = fingerprint, manifest_path

    def engine_args(self, model, ips, vocab):
        result = super().engine_args(model, ips, vocab)
        result["worker_extension_cls"] = worker_rpc.EXTENSION
        result["additional_config"] = dict(spotserve_qwen_peer_evidence_dir=str(Path(self.manifest_path).parent))
        if self.role == "target":
            from sllm.vllm_qwen_peer_loader import LOAD_FORMAT, register_qwen_ep4_peer_loader
            register_qwen_ep4_peer_loader()
            result.update(load_format=LOAD_FORMAT,
                worker_extension_cls="qwen_peer_experiment_install.PeerExperimentWorker",
                model_loader_extra_config=dict(manifest_path=self.manifest_path,
                    transaction_id=self.transaction, model_fingerprint=self.fingerprint, peer_load_timeout_s=600))
        return result

    async def rpc(self, size, method, args=(), timeout=120):
        return await worker_rpc.all_workers(self.engine.engine_core, size, method, args, timeout)

    async def topology(self, epoch):
        import ray
        size = 2 if self.role == "source" else 4
        rows = await self.rpc(size, "qwen_peer_experiment_identity", (epoch,))
        owner = json.loads((self.output / "owned-resources.json").read_text())
        tables = [ray.util.placement_group_table(ray.util.get_placement_group(name))
                  for name in owner["placement_groups"]]
        return dict(ranks=topology().bind_engine_bundles(rows, tables), placement_groups=tables)

    async def measured(self, prompt, signature, cases=None):
        from vllm import SamplingParams
        from fixed_history_logits import capture_next_token
        started = time.monotonic()
        history_elapsed = None
        if cases is None:
            history_started, final = time.monotonic(), None
            async for row in self.engine.generate({"prompt_token_ids": prompt},
                    SamplingParams(temperature=0, max_tokens=16, ignore_eos=True,
                                   detokenize=False, seed=17),
                    "peer-reference-history-16", data_parallel_rank=0):
                final = row
            if (final is None or not final.finished or len(final.outputs) != 1
                    or list(final.prompt_token_ids) != prompt or len(final.outputs[0].token_ids) != 16):
                raise RuntimeError("source_reference_continuation_incomplete")
            history_elapsed = time.monotonic() - history_started
            cases = dict(prompt=prompt, continuation16=prompt + list(final.outputs[0].token_ids))
        rows = []
        for case, prefix in cases.items():
            for repeat in (0, 1):
                request_started = time.monotonic()
                row = await capture_next_token(self.engine, prefix, case_id=case, repeat=repeat,
                                                model_metadata_signature=signature)
                row.update(request_elapsed_s=time.monotonic() - request_started,
                    timing_scope="native_generate_plus_full_vocab_CPU_export_not_streaming_TTFT")
                write_json(self.output / (case + f"-r{repeat}.json"), row)
                rows.append(row)
        result = dict(cases=cases, measurements=rows, history_generation_elapsed_s=history_elapsed,
                      frontend_elapsed_s=time.monotonic() - started)
        write_json(self.output / "inference.json", result)
        return result


class RayExperiment:
    def __init__(self, ray, args, metadata, journal):
        self.ray, self.args, self.metadata, self.journal = ray, args, metadata, journal
        self.state, self.output = journal.state, journal.output
        self.transaction = self.state["transaction_id"]
        self.recorder = diagnostics.Recorder(self.output)
        self.pg, self.probes, self.keepers, self.frontends = None, [], [], {}
        self.workers, self.identities, self.attempted = [], {}, set()
        self.manifests = None
        self.fingerprint = metadata["metadata_signature"]
        self.config_sha = metadata["checkpoint_metadata_identity"]["config_sha256"]
        self.prompt = fixed_prompt(args.model, metadata["geometry"]["vocab_size"])

    def call(self, ref, timeout=180):
        failed_observations = 0
        def save():
            nonlocal failed_observations
            self.journal.save()
            sample = self.state.get("last_RPC_snapshot")
            failed_observations = failed_observations + 1 if sample and sample.get("nodes") is None else 0
            if failed_observations >= 3 or not self.ray.is_initialized():
                raise RuntimeError("Ray_connection_or_node_observation_lost_during_RPC")
            if sample and sample.get("nodes") is not None and not any(
                    n.get("alive") and n.get("node_id") == self.state["ray_head_node_id"]
                    for n in sample["nodes"]):
                raise RuntimeError("approved_Head_lost_during_RPC_no_reconnect")
        return wait_rpc(self.ray, ref, timeout, self.state, save, self.recorder)

    def prepare(self):
        ray = self.ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
        from run_native_context_fence_canary import Keeper
        if any(t.get("state") != "REMOVED" for t in ray.util.placement_group_table().values()):
            raise RuntimeError("conflicting_placement_group_do_not_interfere")
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_GPU_allocations_present")
        self.pg = ray.util.placement_group([{"CPU": 1, "GPU": 1}] * 6,
            strategy="STRICT_SPREAD", name=self.transaction + "-reservation")
        mapping = wait_six(ray, self.pg, self.state, self.journal.save, self.recorder,
                           cap=self.args.worker_registration_max_wait_s)
        if diagnostics.verified_ready_bundles(diagnostics.safe_snapshot(ray, self.pg, 0), 6) != mapping:
            raise RuntimeError("workers_changed_before_probes")
        cls = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(Probe)
        for rank in range(6):
            self.probes.append(cls.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=self.pg, placement_group_bundle_index=rank)).remote())
        rows = [self.call(p.inspect.remote(self.args.model, self.fingerprint, self.transaction,
                rank, str(self.output), self.transaction), 120) for rank, p in enumerate(self.probes)]
        self.workers = topology().bind_engine_bundles(
            [topology().attach_host(row, {}) for row in rows], [ray.util.placement_group_table(self.pg)])
        topology().require(topology().validate(self.workers, epoch=self.transaction, count=6,
            stage="pg_probe", expected_nodes=mapping))
        capacity = {n["NodeID"]: n.get("Resources", {}).get("CPU", 0) for n in ray.nodes() if n.get("Alive")}
        if len({w["ip"] for w in self.workers}) != 6 or any(
                capacity.get(w["ray_node_id"], 0) < (3 if rank in (0, 2) else 2)
                for rank, w in enumerate(self.workers)):
            raise RuntimeError("six_distinct_worker_IPs_and_native_CPU_capacity_required")
        cls = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0, max_task_retries=0)(Keeper)
        for rank, w in enumerate(self.workers):
            if json.loads((self.output / f"worker-storage-{rank}.json").read_text()) != {
                    "nonce": self.transaction, "rank": rank}:
                raise RuntimeError("persistent_storage_not_shared")
            self.keepers.append(cls.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=w["ray_node_id"], soft=False)).remote())
        for keeper in self.keepers:
            self.call(keeper.ping.remote(), 30)
        self.state["reservation_probe_cleanup"] = terminate_actors(ray, self.probes)
        if not self.state["reservation_probe_cleanup"]["confirmed"]:
            raise RuntimeError("probe_death_unconfirmed_no_native_model_load")
        self.probes = []
        self.state["initial_PG_cleanup"] = remove_reservation(ray, self.pg)
        if not self.state["initial_PG_cleanup"]["acknowledged_removed"]:
            raise RuntimeError("initial_PG_not_removed_no_duplicate_demand")
        self.pg = None
        self.state["workers"] = self.workers
        self.state["resource_pool_after_reservation"] = topology().resource_snapshot(ray, self.transaction)

    def start(self, role):
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
        rows = self.workers[:2] if role == "source" else self.workers[2:]
        if not all(any(n.get("Alive") and n["NodeID"] == w["ray_node_id"] for n in self.ray.nodes()) for w in rows):
            raise RuntimeError("selected_worker_disappeared_no_replacement")
        output = self.output / role
        output.mkdir()
        ips = [w["ip"] for w in rows]
        frontend = self.ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(Frontend).options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=rows[0]["ray_node_id"], soft=False),
            runtime_env={"env_vars": {"VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                "VLLM_RAY_DP_PACK_STRATEGY": "fill", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "VLLM_NO_USAGE_STATS": "1", "VLLM_ALLOW_INSECURE_SERIALIZATION": "0"}},
        ).remote(str(output), self.transaction + "-" + role, role, self.transaction, self.fingerprint,
                 str(self.output / "source-manifests.json"))
        self.frontends[role] = frontend
        self.attempted.add(role)
        result = self.call(frontend.start.remote(self.args.model, ips, self.metadata["geometry"]["vocab_size"]),
                           self.args.startup_timeout_s)
        if result != dict(ep_size=len(rows), engine_ready=True):
            raise RuntimeError("native_engine_readiness_not_acknowledged")
        identities = self.call(frontend.topology.remote(self.transaction), 60)["ranks"]
        topology().require(topology().validate(identities, epoch=self.transaction, count=len(rows),
            expected=[dict(w, rank=i) for i, w in enumerate(rows)]))
        self.identities[role] = identities
        self.state[role + "_engine_workers"] = identities
        export = self.ranked(role, "qwen_peer_experiment_export", ("install",), timeout=30)
        if any(r.get("rank") != rank or r.get("installed") is not True
               or r.get("vllm_version") != "0.11.2" or r.get("model_dtype_changed") is not False
               or r.get("score_values_recomputed") is not False for rank, r in enumerate(export)):
            raise RuntimeError("all_native_logit_export_guards_must_be_confirmed")

    def ranked(self, role, method, args=(), timeout=180):
        return self.call(self.frontends[role].rpc.remote(2 if role == "source" else 4,
                         method, args, timeout - 10), timeout)

    def start_source(self):
        self.start("source")

    def start_target(self):
        self.start("target")

    def source_measure(self):
        return self.call(self.frontends["source"].measured.remote(self.prompt, self.fingerprint), 300)

    def target_measure(self, cases):
        return self.call(self.frontends["target"].measured.remote(self.prompt, self.fingerprint, cases), 300)

    def publish(self):
        from sllm.spot.qwen_peer_load import validate_sources
        self.manifests = self.ranked("source", "export_qwen_ep2_peer_weights",
                                    (self.transaction, self.fingerprint, self.config_sha), timeout=600)
        validate_sources(self.manifests, transaction=self.transaction, fingerprint=self.fingerprint,
                         config_sha256=self.config_sha)
        if {r["inventory"]["device"] for r in self.manifests} != {w["gpu_uuid"] for w in self.identities["source"]}:
            raise RuntimeError("publication_not_from_approved_source_GPUs")
        write_json(self.output / "source-manifests.json", self.manifests)
        self.state["source_manifest_digests"] = [m["manifest_digest"] for m in self.manifests]

    def receipts(self):
        from sllm.spot.qwen_peer_load import verify_ep4_receipts
        rows = self.ranked("target", "qwen_peer_experiment_receipts", timeout=600)
        write_json(self.output / "target-peer-receipts.json", rows)
        for rank, row in enumerate(rows):
            if (row["target_inventory"].get("data_parallel_rank") != rank
                    or row.get("live_runtime_weight_audit_verified") is not True
                    or row["target_inventory"].get("device") != self.identities["target"][rank]["gpu_uuid"]):
                raise RuntimeError("target_receipt_rank_or_GPU_mismatch")
        result = verify_ep4_receipts(self.manifests, rows, transaction=self.transaction,
            fingerprint=self.fingerprint, config_sha256=self.config_sha)
        self.state["weight_coverage"] = result
        self.state["unique_peer_bytes"] = sum(r["unique_peer_bytes"] for r in rows)
        return result

    def audit(self):
        rows = self.ranked("source", "audit_qwen_ep2_peer_source", (self.transaction,), timeout=600)
        write_json(self.output / "source-preservation.json", rows)
        return rows

    def cleanup(self):
        """Receiver-first; a failed target load must not release live Source pins."""
        errors, evidence = [], {}
        target_confirmed = "target" not in self.attempted
        for role in ("target", "source"):
            if role == "source" and not target_confirmed:
                errors.append("target_death_unconfirmed_no_explicit_source_teardown")
                break
            if role not in self.attempted:
                continue
            record = {}
            try:
                try:
                    self.ray.get(self.frontends[role].shutdown.remote(), timeout=30)
                except Exception as exc:
                    record["shutdown_error"] = repr(exc)
                record["frontend"] = terminate_actors(self.ray, [self.frontends[role]])
                record["native"] = cleanup_native(self.ray, self.output / role, self.transaction + "-" + role)
                owners = self.identities.get(role, [])
                if role == "target":
                    # Always read pre-READ journals, even if start() never returned.
                    owners = []
                    for path in sorted(self.output.glob("target-load-owner-*.json")):
                        row = json.loads(path.read_text())
                        if type(row.get("rank")) is not int or row["rank"] not in range(4):
                            raise RuntimeError("invalid_target_cleanup_rank")
                        expected = self.workers[2 + row["rank"]]
                        if (row["transaction_id"] != self.transaction
                                or row["ray_node_id"] != expected["ray_node_id"]
                                or row["gpu_uuid"] != expected["gpu_uuid"]):
                            raise RuntimeError("target_cleanup_owner_journal_mismatch")
                        owners.append(row)
                record["GPU_workers"] = confirm_deaths(owners, self.state["internal_Dashboard"])
                required = 4 if role == "target" else 2
                record["confirmed"] = (len(owners) == required and len({r["actor_id"] for r in owners}) == required
                    and all(record[k]["confirmed"] for k in ("frontend", "native", "GPU_workers")))
            except Exception as exc:
                record.update(confirmed=False, error=repr(exc))
            evidence[role] = record
            if not record["confirmed"]:
                errors.append(role + "_cleanup_unconfirmed")
            if role == "target":
                target_confirmed = record["confirmed"]
            self.state["cleanup_evidence"] = evidence
            self.journal.save()
        for label, actors in (("reservation_probes", self.probes),
                              ("CPU_keepers", self.keepers if target_confirmed else [])):
            try:
                evidence[label] = terminate_actors(self.ray, actors)
                if not evidence[label]["confirmed"]:
                    errors.append(label + "_death_unconfirmed")
            except Exception as exc:
                errors.append(label + ":" + repr(exc))
        if self.pg is not None:
            try:
                evidence["initial_PG"] = remove_reservation(self.ray, self.pg)
                if not evidence["initial_PG"]["acknowledged_removed"]:
                    errors.append("initial_PG_removal_unconfirmed")
            except Exception as exc:
                errors.append("initial_PG:" + repr(exc))
        self.state.update(cleanup_evidence=evidence, cleanup_errors=errors,
            cleanup_confirmed=not errors, cleanup_unconfirmed=bool(errors),
            cleanup_scope="owned_actors_and_PGs_only_not_Session_GPU_deallocation")
        self.recorder.finish(dict(confirmed=not errors, errors=errors))


def main(argv=None, *, runtime_env=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat")
    parser.add_argument("--metadata-report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--expected-head-node-id")
    parser.add_argument("--worker-registration-max-wait-s", type=float)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--startup-timeout-s", type=float, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    experiment.validate_waits(args.worker_registration_max_wait_s, args.gpu_wait_timeout_s)
    if not math.isfinite(args.startup_timeout_s) or not 0 < args.startup_timeout_s <= 2400:
        parser.error("finite_bounded_startup_deadline_required")
    state = experiment.protocol()
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    if not args.metadata_report or not args.output_dir or not args.expected_head_node_id:
        parser.error("metadata/output/approved_existing_Head_required")
    output = args.output_dir.resolve()
    if not output.is_relative_to(PERSONAL_RESULTS):
        parser.error("personal_persistent_output_required")
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", started_at=diagnostics.utc_now(), error=None,
        transaction_id="qwen-peer-" + uuid.uuid4().hex,
        worker_registration_max_wait_s=args.worker_registration_max_wait_s)
    journal = experiment.Journal(output, state)
    ray, runtime = None, None
    def interrupted(signum, frame):
        state["stop_reason"] = signal.Signals(signum).name
        journal.save()
        raise KeyboardInterrupt(state["stop_reason"])
    old = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
    journal.save()
    try:
        journal.run("payload_integrity", gate.payload)
        state["head_source_gate"] = journal.run("installed_Head_source_and_startup_gate", gate.inspect)
        metadata = load_metadata(args.metadata_report, args.model)
        from inspect_qwen_numerics_model import inspect_model
        if inspect_model(args.model)["metadata_signature"] != metadata["metadata_signature"]:
            raise RuntimeError("checkpoint_metadata_changed_since_preflight")
        import ray
        if ray.__version__ != "2.58.0":
            raise RuntimeError("Ray_2_58_0_required")
        ray.init(address="auto", namespace=state["transaction_id"],
                 **({"runtime_env": runtime_env} if runtime_env is not None else {}))
        heads = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("node:__internal_head__")]
        if len(heads) != 1 or heads[0]["NodeID"] != args.expected_head_node_id:
            raise RuntimeError("approved_existing_Head_changed_no_reconnect")
        state["ray_head_node_id"] = heads[0]["NodeID"]
        state["internal_Dashboard"] = "http://" + heads[0]["NodeManagerAddress"] + ":8265"
        runtime = RayExperiment(ray, args, metadata, journal)
        experiment.execute(runtime, journal, signature=metadata["metadata_signature"],
                           vocab=metadata["geometry"]["vocab_size"])
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc(),
                     failure_phase=state["phase"])
    finally:
        passed = state["status"] == experiment.PASS
        state["status_before_cleanup"] = state["status"]
        state["cleanup_unconfirmed"] = True
        if passed:
            state["status"] = "cleanup_in_progress"
        for sig in old:
            signal.signal(sig, signal.SIG_IGN)
        journal.save()
        try:
            if runtime is not None:
                journal.run("owned_receiver_first_cleanup", runtime.cleanup)
            elif ray is None or not ray.is_initialized():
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
        if passed:
            state.update(status=experiment.PASS if state["cleanup_confirmed"] else "cleanup_needs_review",
                         phase="completed")
        state["completed_at"] = diagnostics.utc_now()
        journal.save()
        for sig, handler in old.items():
            signal.signal(sig, handler)
        print("RESULT_FILE:", output / "qwen-peer-experiment-state.json", flush=True)
        print("QWEN_PEER_STATUS:", state["status"], flush=True)
    return 0 if state["status"] == experiment.PASS else 2


if __name__ == "__main__":
    raise SystemExit(main())
