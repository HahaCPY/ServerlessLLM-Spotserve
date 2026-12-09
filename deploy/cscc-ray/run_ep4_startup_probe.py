#!/usr/bin/env python3
"""One bounded EP4 startup; optional short inference, never a formal benchmark."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import uuid
from zoneinfo import ZoneInfo


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
WORKER_CLASS = "sllm.backends.vllm_startup_probe.InstrumentedWorker"
LABEL = "tp1-pp1-dp4-ep4-r1"


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def source_plan(source):
    source = source.resolve()
    matrix = read(source / "generated/profiles" / f"{LABEL}-matrix.json")
    first = matrix["runs"][0]
    if first["name"] != f"profile-{LABEL}-short-r1":
        raise ValueError("unexpected source run; refusing a different workload")
    deploy_path = Path(first["deploy_config"]).resolve()
    if not deploy_path.is_relative_to(source):
        raise ValueError("source deploy config is outside the experiment")
    deploy = read(deploy_path)
    backend = copy.deepcopy(deploy["backend_config"])
    required = {
        "tensor_parallel_size": 1, "pipeline_parallel_size": 1,
        "data_parallel_size": 4, "data_parallel_size_local": 1,
        "enable_expert_parallel": True, "enforce_eager": True,
        "enable_prefix_caching": False, "all2all_backend": "allgather_reducescatter",
        "torch_dtype": "bfloat16", "data_parallel_backend": "ray",
    }
    for key, value in required.items():
        if backend.get(key) != value:
            raise ValueError(f"source EP4 protocol differs: {key}")
    if backend.get("worker_cls") not in (None, "auto"):
        raise ValueError("source already has a custom worker_cls")
    return backend, float(first["ready_timeout_s"])


def configure_backend(original, rows):
    if len(rows) != 4 or len({row["node_id"] for row in rows}) != 4:
        raise ValueError("four distinct GPU workers are required")
    config = copy.deepcopy(original)
    nodes = [row["node_id"] for row in rows]
    config.update({
        "worker_cls": WORKER_CLASS,
        "spotserve_target_worker_nodes": nodes,
        "spotserve_reserved_worker_nodes": nodes,
        "spotserve_distributed_node_allocations": {node: 1 for node in nodes},
    })
    return config


class OwnedResources:
    """Name only this probe's actors/groups so timeout cleanup is scoped."""
    def __init__(self, namespace, path):
        self.namespace, self.path = namespace, Path(path)
        self.data = {"namespace": namespace, "actors": [], "placement_groups": []}
        write(self.path, self.data)

    def add(self, field, name):
        if name not in self.data[field]:
            self.data[field].append(name)
            write(self.path, self.data)

    def install(self, ray, core_class):
        original_remote = ray.remote
        original_pg = ray.util.placement_group
        owner = self

        class TrackedClass:
            def __init__(self, actor_class, options=None):
                self.actor_class, self.settings = actor_class, options or {}

            def options(self, **kwargs):
                return TrackedClass(self.actor_class, {**self.settings, **kwargs})

            def remote(self, *args, **kwargs):
                rank = int(kwargs["dp_rank"])
                if rank not in range(4):
                    raise ValueError("unexpected DP rank")
                name = f"{owner.namespace}-core-{rank}"
                owner.add("actors", name)
                options = {**self.settings, "name": name, "namespace": owner.namespace}
                return self.actor_class.options(**options).remote(*args, **kwargs)

        def tracked_remote(*args, **kwargs):
            result = original_remote(*args, **kwargs)
            if len(args) == 1 and args[0] is core_class and not kwargs:
                return TrackedClass(result)
            return result

        def tracked_pg(*args, **kwargs):
            name = kwargs.get("name", "")
            if not name.startswith("dp_rank_"):
                raise ValueError("unexpected vLLM placement group name")
            name = f"{owner.namespace}-{name}"
            owner.add("placement_groups", name)
            return original_pg(*args, **{**kwargs, "name": name})

        ray.remote, ray.util.placement_group = tracked_remote, tracked_pg

        def restore():
            ray.remote, ray.util.placement_group = original_remote, original_pg
        return restore


class EngineProbe:
    def __init__(self, output, namespace, interval):
        self.output, self.namespace, self.interval = output, namespace, interval
        self.backend = None

    async def start(self, config):
        from sllm.backends.startup_probe_trace import StartupTrace, forward_probe_environment
        trace = StartupTrace(self.output, "backend", stack_interval=self.interval)
        restore = None
        try:
            with trace.step("backend.imports"):
                import ray
                import vllm.envs as envs
                forward_probe_environment(envs)
                from vllm.v1.engine.core import DPEngineCoreActor
                from sllm.backends.vllm_backend import VllmBackend
                owner = OwnedResources(self.namespace, Path(self.output) / "owned-resources.json")
                restore = owner.install(ray, DPEngineCoreActor)
            with trace.step("backend.construct"):
                self.backend = VllmBackend(f"profile-{LABEL}", config)
                if getattr(self.backend.engine_args, "worker_cls", None) != WORKER_CLASS:
                    raise RuntimeError("instrumented worker_cls was not accepted")
            with trace.step("backend.init_backend"):
                await self.backend.init_backend()
            return {"engine_initialized": True, "requests_sent": 0}
        finally:
            if restore:
                restore()
            trace.close()

    async def shutdown(self):
        if self.backend is not None:
            await self.backend.shutdown()

    async def short_inference(self):
        from sllm.backends.ep4_short_inference import run_short_inference
        return await run_short_inference(self.backend, self.output, self.namespace)


class Reservation:
    def inspect(self, model, expected_hashes):
        import importlib.util
        from importlib.metadata import version
        import ray
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise RuntimeError("vllm not installed")
        root = Path(spec.origin).parent
        utils = (root / "v1/engine/utils.py").read_text()
        if version("vllm") != "0.11.2" or utils.count("uuid.uuid4().hex") < 2:
            raise RuntimeError("r8 vLLM markers missing")
        if "VLLM_RAY_DP_PLACEMENT_NODE_IPS" not in (root / "envs.py").read_text():
            raise RuntimeError("reserved placement marker missing")
        for relative, digest in expected_hashes.items():
            if hashlib.sha256((REPO / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"shared diagnostic source mismatch: {relative}")
        config = Path(model) / "config.json"
        if not config.is_file():
            raise RuntimeError("model config not visible")
        return {
            "node_id": str(ray.get_runtime_context().get_node_id()),
            "model_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
            "vllm_version": version("vllm"),
        }


class Keeper:
    def ping(self):
        return True


def cleanup_owned(ray, output, namespace):
    from ray.util import get_placement_group, remove_placement_group
    path = output / "owned-resources.json"
    if not path.exists():
        return []
    owned = read(path)
    if owned["namespace"] != namespace:
        raise RuntimeError("ownership namespace mismatch; refusing cleanup")
    errors = []
    for name in owned["actors"]:
        if not name.startswith(namespace + "-core-"):
            raise RuntimeError("unexpected owned actor name")
        try:
            ray.kill(ray.get_actor(name, namespace=namespace), no_restart=True)
        except ValueError:
            pass
        except Exception as exc:
            errors.append(f"actor {name}: {exc}")
    for name in owned["placement_groups"]:
        if not name.startswith(namespace + "-dp_rank_"):
            raise RuntimeError("unexpected owned placement group name")
        try:
            remove_placement_group(get_placement_group(name))
        except ValueError:
            pass
        except Exception as exc:
            errors.append(f"placement group {name}: {exc}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-output-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=3600)
    parser.add_argument("--stack-interval-s", type=float, default=120)
    parser.add_argument("--short-inference", action="store_true",
                        help="After startup, run one warmup and four short requests; not a benchmark")
    parser.add_argument("--load-gate-timeout-s", type=float, default=0,
                        help="Opt-in post-load rendezvous; zero preserves original diagnostic behavior")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.gpu_wait_timeout_s <= 0 or args.stack_interval_s < 30:
        parser.error("GPU wait must be positive; stack interval must be >=30 seconds")
    original, timeout = source_plan(args.source_output_dir)
    if timeout <= 0:
        raise ValueError("source ready timeout must be positive")
    if (not math.isfinite(args.load_gate_timeout_s) or args.load_gate_timeout_s < 0
            or args.load_gate_timeout_s >= timeout):
        parser.error("load gate must be zero or positive and shorter than the original startup timeout")
    if args.load_gate_timeout_s and not args.short_inference:
        parser.error("this controlled load-gate diagnostic requires --short-inference")
    output = args.output_dir.resolve()
    if output == args.source_output_dir.resolve() or output.is_relative_to(args.source_output_dir.resolve()):
        raise ValueError("diagnostic output must be separate from original evidence")
    output.mkdir(parents=True, exist_ok=False)
    namespace = "ep4-probe-" + uuid.uuid4().hex
    state = {
        "status": "planned", "namespace": namespace, "gpu_bundles": 4,
        "source_output": str(args.source_output_dir.resolve()),
        "startup_timeout_s": timeout, "requests_sent": 0,
        "scope": "instrumented_engine_startup_only_not_benchmark_or_formal_success",
        "started_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
        "source_backend_config": original,
    }
    state_path = output / "probe-state.json"
    if args.short_inference:
        from sllm.backends.ep4_short_inference import protocol
        state.update(scope="direct_backend_ep4_short_inference_not_http_or_formal",
                     short_inference_protocol=protocol())
    if args.load_gate_timeout_s:
        state["diagnostic_intervention"] = {
            "type": "post_load_shared_directory_gate", "ranks": 4,
            "timeout_s": args.load_gate_timeout_s, "changes_model_or_nccl_config": False,
        }
    write(state_path, state)
    if args.dry_run:
        state["status"] = "dry_run_passed_no_ray"
        write(state_path, state)
        print(json.dumps(state, indent=2))
        return 0

    import ray
    from ray.util import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy
    from sllm.backends.startup_probe_trace import latest_steps

    def interrupted(signum, frame):
        raise KeyboardInterrupt("diagnostic interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    group, reservations, keepers, engine = None, [], [], None
    code = 2
    try:
        ray.init(address="auto", namespace=namespace)
        try:
            ray.get_actor("controller", namespace="sllm")
        except ValueError:
            pass
        else:
            raise RuntimeError("a formal controller exists; do not run concurrently")
        cluster, available = ray.cluster_resources(), ray.available_resources()
        if available.get("GPU", 0) < cluster.get("GPU", 0):
            raise RuntimeError("other Ray GPU allocations exist; do not run concurrently")
        state.update(status="running", phase="waiting_for_four_gpu_workers")
        write(state_path, state)
        group = placement_group(
            [{"CPU": 1, "GPU": 1} for _ in range(4)],
            name=namespace + "-reservation", strategy="STRICT_SPREAD",
        )
        ready = group.ready()
        deadline = time.monotonic() + args.gpu_wait_timeout_s
        while not ray.wait([ready], timeout=15)[0]:
            if time.monotonic() >= deadline:
                raise TimeoutError("four GPU workers not provisioned")
            print("EP4_PROBE_WAITING_FOR_GPUS", ray.cluster_resources().get("GPU", 0), flush=True)
        ray.get(ready)
        expected_hashes = {
            name: hashlib.sha256((REPO / name).read_bytes()).hexdigest() for name in (
                "sllm/backends/startup_probe_trace.py", "sllm/backends/vllm_startup_probe.py",
            )
        }
        if args.short_inference:
            relative = "sllm/backends/ep4_short_inference.py"
            expected_hashes[relative] = hashlib.sha256((REPO / relative).read_bytes()).hexdigest()
        if args.load_gate_timeout_s:
            relative = "sllm/backends/ep4_load_gate.py"
            expected_hashes[relative] = hashlib.sha256((REPO / relative).read_bytes()).hexdigest()
        actor_class = ray.remote(num_cpus=1, num_gpus=1, max_restarts=0)(Reservation)
        for index in range(4):
            reservations.append(actor_class.options(
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=group, placement_group_bundle_index=index
                )
            ).remote())
        rows = ray.get([actor.inspect.remote(
            original["pretrained_model_name_or_path"], expected_hashes
        ) for actor in reservations], timeout=120)
        live_nodes = {row["NodeID"]: row for row in ray.nodes() if row.get("Alive")}
        for row in rows:
            node = live_nodes[row["node_id"]]
            row["address"] = node.get("NodeManagerAddress")
            row["resources"] = node.get("Resources", {})
        config = configure_backend(original, rows)
        if len({row["model_config_sha256"] for row in rows}) != 1:
            raise RuntimeError("model config differs across workers")
        keeper_class = ray.remote(num_cpus=0.1, num_gpus=0, max_restarts=0)(Keeper)
        for row in rows:
            keepers.append(keeper_class.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=row["node_id"], soft=False
            )).remote())
        ray.get([actor.ping.remote() for actor in keepers], timeout=60)
        for actor in reservations:
            ray.kill(actor, no_restart=True)
        reservations.clear()
        remove_placement_group(group)
        group = None
        state.update(phase="engine_startup", workers=rows, diagnostic_backend_config=config)
        write(state_path, state)
        env = {
            "PYTHONPATH": str(REPO), "SLLM_ALLOW_RAY_NODE_ID_WORKERS": "1",
            "SLLM_DIRECT_VLLM_NO_STORE": "1", "SLLM_EP4_PROBE_DIR": str(output),
            "SLLM_EP4_PROBE_NAMESPACE": namespace,
            "SLLM_EP4_PROBE_STACK_INTERVAL_S": str(args.stack_interval_s),
            "SLLM_EP4_LOAD_GATE_TIMEOUT_S": str(args.load_gate_timeout_s),
        }
        engine = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(EngineProbe).options(
            name=namespace + "-backend", namespace=namespace,
            runtime_env={"env_vars": env},
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=rows[0]["node_id"], soft=False),
        ).remote(str(output), namespace, args.stack_interval_s)
        ref = engine.start.remote(config)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("EP4 startup exceeded the original ready timeout")
            completed, _ = ray.wait([ref], timeout=min(15, remaining))
            state["latest_steps"] = latest_steps(output)
            state["remaining_startup_s"] = max(0, round(deadline - time.monotonic(), 1))
            write(state_path, state)
            print("EP4_PROBE_PROGRESS=" + json.dumps({
                "remaining_s": state["remaining_startup_s"], "steps": state["latest_steps"],
            }), flush=True)
            if completed:
                state.update(status="engine_initialized", result=ray.get(ref))
                if args.load_gate_timeout_s:
                    from sllm.backends.ep4_load_gate import require_release
                    state["load_gate"] = require_release(output, namespace)
                code = 0
                break
        if args.short_inference:
            from sllm.backends.ep4_short_inference import INFERENCE_TIMEOUT_S
            code = 2
            state.update(status="running", phase="short_inference")
            write(state_path, state)
            result = ray.get(engine.short_inference.remote(), timeout=INFERENCE_TIMEOUT_S)
            state.update(status="short_inference_passed", phase="complete",
                         requests_sent=result["requests_sent"],
                         result={"engine_initialized": True, "short_inference": result})
            code = 0
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc))
    finally:
        if args.load_gate_timeout_s:
            from sllm.backends.ep4_load_gate import collect_reports
            state["load_gate"] = collect_reports(output, namespace)
        if args.short_inference and (output / "short-inference-results.json").is_file():
            inference = read(output / "short-inference-results.json")
            state["requests_sent"] = len(inference.get("requests", []))
            state["short_inference_status"] = inference.get("status")
        state["latest_steps"] = latest_steps(output)
        write(output / "pre-cleanup-state.json", state)
        errors = []
        if engine is not None:
            if code == 0:
                try:
                    ray.get(engine.shutdown.remote(), timeout=15)
                except Exception as exc:
                    errors.append("graceful shutdown: " + str(exc))
            try:
                ray.kill(engine, no_restart=True)
            except Exception as exc:
                errors.append("backend cleanup: " + str(exc))
        try:
            errors.extend(cleanup_owned(ray, output, namespace))
        except Exception as exc:
            errors.append("owned resource cleanup: " + str(exc))
        for actor in reservations + keepers:
            try:
                ray.kill(actor, no_restart=True)
            except Exception as exc:
                errors.append("reservation/keeper cleanup: " + str(exc))
        if group is not None:
            try:
                remove_placement_group(group)
            except Exception as exc:
                errors.append("reservation group cleanup: " + str(exc))
        state["cleanup_errors"] = errors
        if errors:
            state.update(status="cleanup_needs_review", startup_result=state.get("status"))
            code = 2
        state["completed_at"] = datetime.now(ZoneInfo("Asia/Taipei")).isoformat()
        write(state_path, state)
        print("EP4_PROBE_RESULT=" + json.dumps(state), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
