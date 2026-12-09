#!/usr/bin/env python3
"""Four-GPU real vLLM fused-layer check, not EngineCore/Qwen/KV/F1/F2.

Uses the existing vLLM 0.11.2 image; does not apply runtime patches. Every actor
and placement group is owned by this job, with no automatic retries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SOURCE_FILES = (
    "sllm/spot/model_context.py", "sllm/vllm_model_context.py",
    "sllm/vllm_retained_ep.py", "sllm/vllm_retained_install.py",
    "sllm/spot/retained_vllm_kernel_canary.py",
)
PASS = "passed_vllm_fused_layer_nccl_only"
NUMERICS = "measured_ep4_numerics_only"
ORACLE_ID = "vllm_0.11.2_bf16_two_stage_activation_v2"


def digest_sources():
    return {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def protocol(numerics_only=False):
    result = {"scope": "synthetic_vllm_fused_layer_not_engine_qwen_kv_or_formal",
            "gpu_workers": 4, "placement": "STRICT_SPREAD", "gpu_per_worker": 1,
            "logical_experts": 12, "hidden_size": 128, "intermediate_size": 128,
            "tokens_per_rank": 24, "dtype": "torch.bfloat16", "top_k": 2,
            "old_ep_size": 4, "new_ep_size": 3, "rollback_ep_size": 4,
            "checkpoint_model": None, "checkpoint_io_measured": False,
            "engine_core_tested": False, "kv_recovery_verified": False,
            "formal_ready": False, "oracle_id": ORACLE_ID,
            "rtol": .02, "atol": .002, "thresholds_unchanged": True}
    if numerics_only:
        result.update(scope="initial_ep4_numerics_not_resize_or_canary_pass",
                      mode="ep4_numerics_only", new_ep_size=None, rollback_ep_size=None,
                      resize_tested=False)
    return result


class KernelWorker:
    def __init__(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("kernel_canary_requires_one_reserved_visible_gpu")
        torch.cuda.set_device(0)
        self.store = None

    def identity(self):
        import importlib
        import ray
        import socket
        import torch
        from importlib.metadata import version
        from pathlib import Path

        props = torch.cuda.get_device_properties(0)
        gpu_uuid = str(getattr(props, "uuid", "") or "")
        if not gpu_uuid or version("vllm") != "0.11.2":
            raise RuntimeError("kernel_canary_requires_physical_uuid_and_vllm_0112")
        sources = {}
        for name in SOURCE_FILES:
            module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
            sources[name] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        installed = {}
        for name in ("vllm.distributed.parallel_state", "vllm.forward_context",
                     "vllm.model_executor.layers.fused_moe.layer",
                     "vllm.model_executor.layers.fused_moe.fused_moe",
                     "vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method"):
            module = importlib.import_module(name)
            installed[name] = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
        return {"node_id": str(ray.get_runtime_context().get_node_id()),
                "ip": ray.util.get_node_ip_address(), "hostname": socket.gethostname(),
                "gpu_uuid": gpu_uuid, "gpu_name": props.name, "torch": torch.__version__,
                "vllm": version("vllm"), "source_sha256": sources,
                "installed_vllm_sha256": installed}

    def rendezvous(self, timeout_s):
        import ray
        import torch.distributed as dist
        from datetime import timedelta

        host = ray.util.get_node_ip_address()
        self.store = dist.TCPStore(host, 0, world_size=4, is_master=True,
                                   wait_for_workers=False, timeout=timedelta(seconds=timeout_s))
        return {"host": host, "port": self.store.port}

    def execute(self, rank, endpoint, timeout_s, numerics_output_dir=None, diagnostic_output_dir=None):
        import torch
        import torch.distributed as dist
        from datetime import timedelta
        from sllm.spot.retained_vllm_kernel_canary import run_vllm_kernel_rank

        progress = {"rank": rank, "status": "running", "phase": "identity_check"}

        def record(phase):
            progress["phase"] = phase
            output_dir = diagnostic_output_dir or numerics_output_dir
            if output_dir is not None:
                temporary = Path(output_dir) / ("rank-%d-state.tmp" % rank)
                temporary.write_text(json.dumps(progress, indent=2) + "\n")
                temporary.replace(Path(output_dir) / ("rank-%d-state.json" % rank))
                print("VLLM_KERNEL_PHASE:", rank, phase, flush=True)

        try:
            record("identity_check")
            identity = self.identity()
            record("initial_nccl_rendezvous")
            store = self.store if rank == 0 else dist.TCPStore(
                endpoint["host"], endpoint["port"], world_size=4, is_master=False,
                timeout=timedelta(seconds=timeout_s))
            torch.cuda.reset_peak_memory_stats()
            dist.init_process_group("nccl", store=store, rank=rank, world_size=4,
                                    timeout=timedelta(seconds=timeout_s))
            result = run_vllm_kernel_rank(
                rank, torch.device("cuda:0"), identity["gpu_uuid"],
                numerics_output_dir=numerics_output_dir, progress=record)
            torch.cuda.synchronize()
            if dist.is_initialized():
                raise RuntimeError("kernel_canary_native_group_cleanup_not_completed")
            progress["status"] = "measurement_completed" if numerics_output_dir is not None else PASS
            record("completed")
            return {**result, "worker_identity": identity,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()}
        except Exception:
            import traceback

            progress.update(status="blocked", traceback=traceback.format_exc())
            record(progress["phase"])
            raise


def validate_identities(rows, sources):
    if (len(rows) != 4 or len({row["node_id"] for row in rows}) != 4
            or len({row["gpu_uuid"] for row in rows}) != 4
            or any(row.get("source_sha256") != sources or row.get("vllm") != "0.11.2" for row in rows)
            or any(row["installed_vllm_sha256"] != rows[0]["installed_vllm_sha256"] for row in rows)):
        raise RuntimeError("kernel_canary_worker_identity_or_source_mismatch")


def validate_rows(rows, identities):
    if len(rows) != 4 or {row.get("rank") for row in rows} != set(range(4)):
        raise RuntimeError("kernel_canary_incomplete_rank_coverage")
    for row in rows:
        if (row.get("status") != PASS or row.get("worker_identity") != identities[row["rank"]]
                or row.get("oracle_id") != ORACLE_ID
                or row.get("vllm") != "0.11.2" or row.get("dtype") != "torch.bfloat16"
                or row.get("vllm_kernels_tested") is not True
                or row.get("engine_core_tested") is not False
                or row.get("kv_recovery_verified") is not False or row.get("formal_ready") is not False
                or row.get("target_member") is not (row["rank"] < 3)
                or row.get("native_ep3_reference_matches") is not (True if row["rank"] < 3 else None)
                or not all(row.get(key) is True for key in (
                    "native_ep4_reference_matches",
                    "old_storage_and_output_restored", "injected_failure_reverted"))):
            raise RuntimeError("kernel_canary_invalid_worker_result")
    expected = 6 * (2 * 128 * 128 + 128 * 128) * 2
    if (sum(row["peer_sent_bytes"] for row in rows) != expected
            or sum(row["peer_received_bytes"] for row in rows) != expected):
        raise RuntimeError("kernel_canary_transfer_accounting_mismatch")


def validate_numerics_rows(rows, identities):
    if len(rows) != 4 or {row.get("rank") for row in rows} != set(range(4)):
        raise RuntimeError("numerics_diagnostic_incomplete_rank_coverage")
    for row in rows:
        if (row.get("status") != NUMERICS or row.get("worker_identity") != identities[row["rank"]]
                or row.get("native_ep_size") != 4 or row.get("dtype") != "torch.bfloat16"
                or row.get("resident_weights_unchanged") is not True
                or row.get("vllm_kernels_tested") is not True
                or any(row.get(key) is not False for key in (
                    "resize_tested", "engine_core_tested", "kv_recovery_verified", "formal_ready"))):
            raise RuntimeError("numerics_diagnostic_invalid_scope_or_identity")
        checks = row.get("weight_checks", [])
        if (len(checks) != 3 or {check["expert"] for check in checks} !=
                set(range(row["rank"] * 3, row["rank"] * 3 + 3))
                or not all(check["w13_exact"] and check["w2_exact"] for check in checks)):
            raise RuntimeError("numerics_diagnostic_resident_weight_check_missing")
        for label in ("original_fp32", "bf16_intermediates"):
            measurement = row.get("comparisons", {}).get(label, {})
            if (measurement.get("rtol") != .02 or measurement.get("atol") != .002
                    or measurement.get("elements") != 24 * 128
                    or type(measurement.get("matches")) is not bool
                    or type(measurement.get("mismatched_elements")) is not int
                    or not 0 <= measurement["mismatched_elements"] <= measurement["elements"]
                    or measurement["matches"] is not (measurement["mismatched_elements"] == 0)
                    or measurement.get("all_finite") is not True):
                raise RuntimeError("numerics_diagnostic_incomplete_or_nonfinite_measurement")
        artifact = Path(row.get("artifact", ""))
        if (not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() !=
                row.get("artifact_sha256")):
            raise RuntimeError("numerics_diagnostic_tensor_artifact_missing_or_changed")
    # Deliberately do not turn either comparison into a canary pass. A complete
    # measurement may contain numerical failures; preserve them for diagnosis.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--collective-timeout-s", type=float, default=90)
    parser.add_argument("--actor-timeout-s", type=float, default=240)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--numerics-only", action="store_true",
                        help="measure one initial EP4 forward; no resize or canary acceptance")
    args = parser.parse_args(argv)
    values = (args.gpu_wait_timeout_s, args.collective_timeout_s, args.actor_timeout_s)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        parser.error("timeouts must be finite and positive")
    if args.actor_timeout_s <= args.collective_timeout_s:
        parser.error("actor timeout must exceed collective timeout")
    sources = digest_sources()
    if args.dry_run:
        print(json.dumps({**protocol(args.numerics_only), "status": "dry_run_not_executed", "sources": sources}, indent=2))
        return 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {**protocol(args.numerics_only), "status": "running", "phase": "connecting_ray", "sources": sources}

    def write():
        temporary = output / "kernel-canary-state.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(output / "kernel-canary-state.json")

    actors, group, ray = [], None, None
    write()
    try:
        import ray
        from ray.util.placement_group import placement_group, remove_placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        ray.init(address="auto", namespace="retained-vllm-" + uuid.uuid4().hex)
        group = placement_group([{"CPU": 1, "GPU": 1} for _ in range(4)], strategy="STRICT_SPREAD")
        state["phase"] = "waiting_for_four_reserved_gpu_workers"
        write()
        ready, deadline = group.ready(), time.monotonic() + args.gpu_wait_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("four_worker_reservation_not_ready_no_retry")
            done, _ = ray.wait([ready], timeout=min(15, remaining))
            if done:
                ray.get(ready)
                break
            print("VLLM_KERNEL_WAITING_GPUS:", ray.cluster_resources().get("GPU", 0), flush=True)
        worker_class = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(KernelWorker)
        for index in range(4):
            actors.append(worker_class.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=index)).remote())
        identities = ray.get([actor.identity.remote() for actor in actors], timeout=args.actor_timeout_s)
        validate_identities(identities, sources)
        state.update(phase="initial_ep4_numerics" if args.numerics_only else
                     "vllm_fused_layer_transfer_install_rollback", workers=identities)
        write()
        endpoint = ray.get(actors[0].rendezvous.remote(args.collective_timeout_s), timeout=30)
        rows = ray.get([actor.execute.remote(rank, endpoint, args.collective_timeout_s,
                                            str(output) if args.numerics_only else None, str(output))
                        for rank, actor in enumerate(actors)], timeout=args.actor_timeout_s)
        state["results"] = rows
        if args.numerics_only:
            validate_numerics_rows(rows, identities)
            state.update(status=NUMERICS, phase="completed", measurement_complete=True,
                         vllm_kernels_tested=True)
        else:
            validate_rows(rows, identities)
            state.update(status=PASS, phase="completed", vllm_kernels_tested=True)
    except Exception as exc:
        import traceback

        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        errors = []
        if ray is not None:
            for actor in actors:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    errors.append(repr(exc))
            if group is not None:
                try:
                    remove_placement_group(group)
                    deadline = time.monotonic() + 10
                    while ray.util.placement_group_table(group).get("state") != "REMOVED":
                        if time.monotonic() >= deadline:
                            raise TimeoutError("owned_placement_group_removal_not_acknowledged")
                        time.sleep(.2)
                except Exception as exc:
                    errors.append(repr(exc))
            if ray.is_initialized():
                ray.shutdown()
        state["cleanup_errors"] = errors
        if errors and state["status"] in (PASS, NUMERICS):
            state["status"] = "cleanup_pending"
        write()
        print("VLLM_KERNEL_CANARY_STATE:", str(output / "kernel-canary-state.json"), flush=True)
        print("VLLM_KERNEL_CANARY_STATUS:", state["status"], flush=True)
    return 0 if state["status"] in (PASS, NUMERICS) else 2


if __name__ == "__main__":
    raise SystemExit(main())
