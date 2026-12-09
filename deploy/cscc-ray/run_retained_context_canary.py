#!/usr/bin/env python3
"""Four reserved GPU workers, tiny NCCL weights only; not F1/F2 or Qwen/KV.

No image patch, model download, checkpoint path, HTTP controller or detached
actor is used. A unique output directory and scoped cleanup are mandatory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SCOPE = "tiny_nccl_resident_weights_ep4_ep3_rollback_not_qwen_kv_or_formal"
SOURCE_FILES = (
    "sllm/spot/model_context.py", "sllm/vllm_model_context.py",
    "sllm/vllm_retained_ep.py", "sllm/vllm_retained_install.py",
    "sllm/spot/retained_context_canary.py",
)


def digest_sources():
    return {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in SOURCE_FILES}


def protocol():
    return {"scope": SCOPE, "gpu_workers": 4, "placement": "STRICT_SPREAD",
            "gpu_per_worker": 1, "logical_experts": 12, "hidden_size": 4,
            "dtypes": ["float32", "bfloat16"], "new_ep_size": 3,
            "rollback_ep_size": 4, "checkpoint_model": None,
            "vllm_kernels_tested": False, "kv_recovery_verified": False,
            "formal_ready": False}


class CanaryWorker:
    def __init__(self):
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("canary_requires_exactly_one_reserved_visible_cuda_gpu")
        torch.cuda.set_device(0)
        self.store = None

    def identity(self):
        import ray
        import socket
        import torch
        import sllm.spot.retained_context_canary as canary
        import sllm.vllm_retained_ep as stage
        import sllm.vllm_retained_install as install
        import sllm.vllm_model_context as inventory
        import sllm.spot.model_context as contract

        props = torch.cuda.get_device_properties(0)
        gpu_uuid = str(getattr(props, "uuid", "") or "")
        if not gpu_uuid:
            raise RuntimeError("physical_gpu_uuid_required")
        modules = (contract, inventory, stage, install, canary)
        return {"node_id": str(ray.get_runtime_context().get_node_id()),
                "ip": ray.util.get_node_ip_address(), "hostname": socket.gethostname(),
                "gpu_uuid": gpu_uuid, "gpu_name": props.name, "torch": torch.__version__,
                "source_sha256": {name: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
                                  for name, module in zip(SOURCE_FILES, modules)}}

    def rendezvous(self, timeout_s):
        import ray
        import torch.distributed as dist
        from datetime import timedelta

        host = ray.util.get_node_ip_address()
        self.store = dist.TCPStore(host, 0, world_size=4, is_master=True,
                                   wait_for_workers=False, timeout=timedelta(seconds=timeout_s))
        return {"host": host, "port": self.store.port}

    def execute(self, rank, endpoint, timeout_s):
        import torch
        import torch.distributed as dist
        from datetime import timedelta
        from sllm.spot.retained_context_canary import run_tiny_rank

        identity = self.identity()
        if rank == 0:
            store = self.store
        else:
            store = dist.TCPStore(endpoint["host"], endpoint["port"], world_size=4,
                                  is_master=False, timeout=timedelta(seconds=timeout_s))
        torch.cuda.reset_peak_memory_stats()
        dist.init_process_group("nccl", store=store, rank=rank, world_size=4,
                                timeout=timedelta(seconds=timeout_s))
        # On uncertain collective failure the driver kills only these four
        # actors; do not blindly retry/destroy a possibly active NCCL group.
        result = run_tiny_rank(rank, torch.device("cuda:0"), identity["gpu_uuid"])
        torch.cuda.synchronize()
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        dist.destroy_process_group()
        return {**result, "worker_identity": identity}


def validate_rows(rows, identities):
    if len(rows) != 4 or {row.get("rank") for row in rows} != {0, 1, 2, 3}:
        raise RuntimeError("incomplete_canary_rank_coverage")
    for row in rows:
        if (row.get("status") != "passed_tiny_tensor_diagnostic"
                or row.get("torch_backend") != "nccl" or row.get("formal_ready") is not False
                or row.get("kv_recovery_verified") is not False
                or not str(row.get("device", "")).startswith("cuda:")
                or row.get("worker_identity") != identities[row["rank"]]
                or len(row.get("cases", [])) != 2):
            raise RuntimeError("invalid_canary_worker_report")
    for index in range(2):
        cases = [row["cases"][index] for row in rows]
        expected_bytes = 6 * (32 + 16) * (4 if index == 0 else 2)
        if (sum(case["peer_sent_bytes"] for case in cases) != expected_bytes
                or sum(case["peer_received_bytes"] for case in cases) != expected_bytes
                or not all(case["new_group_size"] == 3 and case["old_group_size"] == 4
                           and case["dtype"] == ("torch.float32" if index == 0 else "torch.bfloat16")
                           for case in cases)
                or not all(case["routed_output_matches"] and case["rollback_output_matches"]
                           and case["injected_failure_reverted"] for case in cases)):
            raise RuntimeError("canary_output_or_transfer_accounting_failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--collective-timeout-s", type=float, default=90)
    parser.add_argument("--actor-timeout-s", type=float, default=240)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for value in (args.gpu_wait_timeout_s, args.collective_timeout_s, args.actor_timeout_s):
        if not math.isfinite(value) or value <= 0:
            parser.error("timeouts must be finite and positive")
    if args.actor_timeout_s <= args.collective_timeout_s:
        parser.error("actor timeout must exceed collective timeout")
    sources = digest_sources()
    if args.dry_run:
        print(json.dumps({**protocol(), "status": "dry_run_not_executed", "sources": sources}, indent=2))
        return 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = {**protocol(), "status": "running", "phase": "connecting_ray", "sources": sources}

    def write():
        temporary = output / "canary-state.tmp"
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(output / "canary-state.json")

    write()
    actors, group = [], None
    ray = None
    try:
        import ray
        from ray.util.placement_group import placement_group, remove_placement_group
        from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

        ray.init(address="auto", namespace="retained-tiny-" + uuid.uuid4().hex)
        group = placement_group([{"CPU": 1, "GPU": 1} for _ in range(4)], strategy="STRICT_SPREAD")
        state["phase"] = "waiting_for_four_reserved_gpu_workers"
        write()
        ready = group.ready()
        deadline = time.monotonic() + args.gpu_wait_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("four GPU worker reservation not ready; no retry")
            done, _ = ray.wait([ready], timeout=min(15, remaining))
            if done:
                ray.get(ready)
                break
            print("TINY_CANARY_WAITING_GPUS:", ray.cluster_resources().get("GPU", 0), flush=True)
        worker_class = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0, max_task_retries=0)(CanaryWorker)
        for index in range(4):
            actors.append(worker_class.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=index)).remote())
        identities = ray.get([actor.identity.remote() for actor in actors], timeout=args.actor_timeout_s)
        if (len({row["gpu_uuid"] for row in identities}) != 4
                or len({row["node_id"] for row in identities}) != 4
                or any(row["source_sha256"] != sources for row in identities)):
            raise RuntimeError("worker_identity_or_source_version_mismatch")
        state.update(phase="tiny_nccl_transfer_install_rollback", workers=identities)
        write()
        endpoint = ray.get(actors[0].rendezvous.remote(args.collective_timeout_s), timeout=30)
        rows = ray.get([actor.execute.remote(rank, endpoint, args.collective_timeout_s)
                        for rank, actor in enumerate(actors)], timeout=args.actor_timeout_s)
        validate_rows(rows, identities)
        state.update(status="passed_tiny_nccl_only", phase="completed", results=rows)
    except Exception as exc:
        state.update(status="blocked", error=repr(exc))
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
                    cleanup_deadline = time.monotonic() + 10
                    while ray.util.placement_group_table(group).get("state") != "REMOVED":
                        if time.monotonic() >= cleanup_deadline:
                            raise TimeoutError("owned_placement_group_removal_not_acknowledged")
                        time.sleep(.2)
                except Exception as exc:
                    errors.append(repr(exc))
            if ray.is_initialized():
                ray.shutdown()
        state["cleanup_errors"] = errors
        if errors and state["status"] == "passed_tiny_nccl_only":
            state["status"] = "cleanup_pending"
        write()
        print("TINY_CANARY_STATE:", str(output / "canary-state.json"), flush=True)
        print("TINY_CANARY_STATUS:", state["status"], flush=True)
    return 0 if state["status"] == "passed_tiny_nccl_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
