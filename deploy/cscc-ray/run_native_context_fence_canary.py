#!/usr/bin/env python3
"""Tiny native DP4/EP4 request pause/resume; not resize, Qwen checkpoint or F1/F2.

Uses installed r9 modules, never patches a live pod, and never prepends the
shared project to sys.path. The checkpoint is synthetic and generated once on
CPU in the new result directory. Native KV bytes/migration are NOT verified.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid

PASS = "passed_tiny_native_source_pause_only"
HELPER = "/app/deploy/cscc-ray/context_fence_image.py"
MODEL_CONFIG = {
    "architectures": ["Qwen2MoeForCausalLM"],
    "model_type": "qwen2_moe", "torch_dtype": "bfloat16",
    "vocab_size": 512, "hidden_size": 256, "intermediate_size": 512,
    "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
    "hidden_act": "silu", "max_position_embeddings": 1024,
    "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
    "tie_word_embeddings": False, "attention_dropout": 0.0,
    "decoder_sparse_step": 1, "moe_intermediate_size": 256,
    "shared_expert_intermediate_size": 256, "num_experts_per_tok": 2,
    "num_experts": 8, "norm_topk_prob": True, "mlp_only_layers": [],
    "bos_token_id": 1, "eos_token_id": 2, "use_cache": True,
}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protocol():
    return {
        "scope": "tiny_native_dp4_source_pause_not_resize_kv_migration_qwen_or_formal",
        "gpu_workers": 4, "gpu_per_worker": 1, "placement": "STRICT_SPREAD",
        "tp": 1, "pp": 1, "dp": 4, "ep": 4,
        "checkpoint_kind": "synthetic_cpu_generated_qwen2_moe",
        "model_config": dict(MODEL_CONFIG), "prompt_tokens": 64,
        "output_tokens": 256, "pause_after_observed_tokens": 8,
        "native_kv_tensor_bytes_verified": False,
        "checkpoint_io_measured": False, "resize_committed": False,
        "target_owned_kv_ack": False, "kv_recovery_verified": False,
        "formal_ready": False,
    }


def checkpoint_tensors():
    """Canonical HF Qwen2-MoE names, including attention and shared experts."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(20261112)
    tensors = {}

    def normal(name, *shape):
        tensors[name] = (torch.randn(shape, generator=generator, device="cpu") * .02).to(torch.bfloat16)

    def norm(name):
        tensors[name] = torch.ones(256, dtype=torch.bfloat16, device="cpu")

    normal("model.embed_tokens.weight", 512, 256)
    normal("lm_head.weight", 512, 256)
    norm("model.norm.weight")
    for layer in range(2):
        prefix = f"model.layers.{layer}."
        norm(prefix + "input_layernorm.weight")
        norm(prefix + "post_attention_layernorm.weight")
        for projection, size in (("q_proj", 256), ("k_proj", 128), ("v_proj", 128)):
            normal(prefix + "self_attn." + projection + ".weight", size, 256)
            tensors[prefix + "self_attn." + projection + ".bias"] = torch.zeros(
                size, dtype=torch.bfloat16, device="cpu")
        normal(prefix + "self_attn.o_proj.weight", 256, 256)
        normal(prefix + "mlp.gate.weight", 8, 256)
        normal(prefix + "mlp.shared_expert_gate.weight", 1, 256)
        for expert in ["shared_expert", *(f"experts.{index}" for index in range(8))]:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                normal(prefix + "mlp." + expert + "." + projection + ".weight", 256, 256)
    return tensors


def make_checkpoint(directory):
    import torch

    directory = Path(directory)
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(MODEL_CONFIG, indent=2))
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        tensors = checkpoint_tensors()
        torch.save(tensors, directory / "pytorch_model.bin")
    finally:
        torch.set_num_threads(old_threads)
    size = sum(t.numel() * t.element_size() for t in tensors.values())
    if not 0 < size < 16 * 1024**2:
        raise RuntimeError("tiny_checkpoint_size_out_of_bounds")
    return {
        "tensor_count": len(tensors), "tensor_bytes": size,
        "files": {name: file_hash(directory / name) for name in ("config.json", "pytorch_model.bin")},
    }


def validate_checkpoint_cpu(directory):
    """Check exact names/shapes and a finite real HF forward before using GPUs."""
    import torch
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    config = Qwen2MoeConfig(**MODEL_CONFIG)
    config._attn_implementation = "eager"
    tensors = torch.load(Path(directory) / "pytorch_model.bin",
                         map_location="cpu", weights_only=True)
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = Qwen2MoeForCausalLM(config).eval().to(dtype=torch.bfloat16)
            model.load_state_dict(tensors, strict=True)
            with torch.inference_mode():
                logits = model(input_ids=torch.tensor([[10, 17, 24, 31]]),
                               use_cache=False).logits
            if tuple(logits.shape) != (1, 4, 512) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError("tiny_hf_cpu_forward_nonfinite_or_wrong_shape")
    finally:
        torch.set_num_threads(old_threads)
    return {"strict_state_dict": True, "finite_cpu_logits": True,
            "logits_shape": [1, 4, 512], "gpu_inference_verified": False}


def installed_support():
    process = subprocess.run(
        [sys.executable, HELPER, "--check"], text=True, capture_output=True, timeout=30,
    )
    if process.returncode:
        raise RuntimeError("installed_r9_check_failed: " + (process.stdout + process.stderr)[-6000:])
    row = json.loads(process.stdout)
    if (row.get("status") != "source_support_present_runtime_unverified"
            or row.get("all_source_checks_passed") is not True
            or row.get("formal_ready") is not False):
        raise RuntimeError("installed_r9_support_report_invalid")
    return row


def validate_frozen(result, prompt, token_count):
    rows = result.get("cores", [])
    if (result.get("status") != "source_frozen" or len(rows) != 4
            or {row.get("dp_rank") for row in rows} != set(range(4))):
        raise RuntimeError("native_fence_incomplete_core_coverage")
    requests = []
    for row in rows:
        if row.get("status") != "frozen" or not row.get("metadata_digest"):
            raise RuntimeError("native_fence_not_frozen")
        snapshot = row["source_snapshot"]
        if snapshot["geometry"] != [4, 1, 1, row["dp_rank"], False]:
            raise RuntimeError("native_fence_unexpected_geometry")
        requests.extend((row["dp_rank"], request) for request in snapshot["requests"])
    if len(requests) != 1 or requests[0][0] != 0:
        raise RuntimeError("native_fence_requires_one_live_request_on_rank_zero")
    request = requests[0][1]
    tokens, computed = request["all_token_ids"], request["num_computed_tokens"]
    if (tokens[:len(prompt)] != prompt
            or not 0 < len(request["output_token_ids"]) < token_count
            or not len(prompt) <= computed <= len(tokens)
            or tokens[computed:] != request["pending_token_ids"]
            or not any(request["kv_block_ids"])):
        raise RuntimeError("native_fence_request_prefix_or_kv_metadata_invalid")
    return request


async def exercise(engine, params_factory, *, fence_factory=None, progress=None,
                   token_count=256, pause_after=8, hold_s=.25, timeout_s=180):
    """CPU-testable orchestration. Mocks do not constitute native GPU evidence."""
    if fence_factory is None:
        from sllm.spot.context_fence_adapter import SourceContextFence
        fence_factory = SourceContextFence
    emit = progress or (lambda phase, data: None)
    prompt = [10 + (index * 7) % 400 for index in range(64)]
    tasks = []

    async def collect(request_id, count, *, first=None, observed=None, short=False):
        previous, finished = [], False
        async for output in engine.generate(
                {"prompt_token_ids": [17, 18] if short else prompt},
                params_factory(count), request_id, data_parallel_rank=0):
            if len(output.outputs) != 1:
                raise RuntimeError("native_canary_expected_single_greedy_output")
            tokens = list(output.outputs[0].token_ids)
            if tokens[:len(previous)] != previous:
                raise RuntimeError("native_canary_output_prefix_changed")
            previous, finished = tokens, output.finished
            if observed is not None:
                observed[:] = tokens
            if first is not None and len(tokens) >= pause_after:
                first.set()
        if not finished or len(previous) != count:
            raise RuntimeError("native_canary_incomplete_generation")
        return previous

    async def run():
        emit("uninterrupted_reference", {})
        reference = await collect("native-fence-reference", token_count)
        first, observed = asyncio.Event(), []
        active = asyncio.create_task(collect("native-fence-paused", token_count,
                                             first=first, observed=observed))
        tasks.append(active)
        first_seen = asyncio.create_task(first.wait())
        tasks.append(first_seen)
        done, _ = await asyncio.wait((active, first_seen), timeout=30,
                                     return_when=asyncio.FIRST_COMPLETED)
        if active in done:
            await active  # Preserve an actual generation failure as the cause.
            raise RuntimeError("native_request_completed_before_pause_inconclusive")
        if first_seen not in done:
            raise TimeoutError("native_request_no_initial_tokens")
        fence = fence_factory(engine.engine_core, uuid.uuid4().hex, timeout_s=30)
        emit("pausing_live_request", {"observed_tokens": len(observed)})
        frozen = await fence.pause()
        request = validate_frozen(frozen, prompt, token_count)
        emit("source_frozen", {"frozen": frozen})
        waiter = asyncio.create_task(collect("native-fence-blocked-admission", 8, short=True))
        tasks.append(waiter)
        # Drain frontend outputs already in flight, then measure a quiet hold.
        await asyncio.sleep(.05)
        count_before = len(observed)
        await asyncio.sleep(hold_s)
        if waiter.done() or active.done() or len(observed) != count_before:
            raise RuntimeError("native_fence_generation_or_admission_not_stopped")
        held = await fence._all("get_context_fence_state", time.monotonic() + 30)
        by_rank = lambda rows: {row["dp_rank"]: (row.get("metadata_digest"), row.get("source_snapshot"))
                                for row in rows}
        if by_rank(held) != by_rank(frozen["cores"]):
            raise RuntimeError("native_fence_source_metadata_changed_during_hold")
        # Cancel the blocked newcomer BEFORE resume, keeping reference and
        # continuation batching identical. Its deferred abort is harmless.
        waiter.cancel()
        cancelled = (await asyncio.gather(waiter, return_exceptions=True))[0]
        if not isinstance(cancelled, asyncio.CancelledError):
            raise RuntimeError("native_fence_new_admission_was_not_cancelled")
        emit("resuming_same_source", {})
        resumed = await fence.resume_source()
        if resumed.get("status") != "source_resumed":
            raise RuntimeError("native_fence_source_resume_not_acknowledged")
        actual = await active
        if actual != reference:
            mismatch = next(index for index, (a, b) in enumerate(zip(actual, reference)) if a != b)
            raise RuntimeError(f"native_fence_continuation_token_mismatch_at_{mismatch}")
        after = await collect("native-fence-admission-reopened", 8, short=True)
        return {
            "native_tiny_pause_resume_passed": True,
            "reference_output_tokens": len(reference), "resumed_output_tokens": len(actual),
            "exact_token_match": True, "baseline_token_ids": reference, "resumed_token_ids": actual,
            "source_request_id": request["request_id"], "frozen_cores": frozen["cores"],
            "source_kv_metadata_stable": True, "blocked_new_admission": True,
            "admission_reopened_output_tokens": len(after),
            "native_kv_tensor_bytes_verified": False, "target_owned_kv_ack": False,
            "kv_recovery_verified": False, "resize_committed": False, "formal_ready": False,
        }

    try:
        return await asyncio.wait_for(run(), timeout=timeout_s)
    finally:
        # Never automatically resume an uncertain transaction or label it a
        # rollback. Failed engines are shut down by the owner, not reused.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class OwnedResources:
    def __init__(self, namespace, output):
        self.namespace, self.path = namespace, Path(output) / "owned-resources.json"
        self.data = {"namespace": namespace, "actors": [], "placement_groups": []}
        write_json(self.path, self.data)

    def add(self, kind, name):
        if name not in self.data[kind]:
            self.data[kind].append(name)
            write_json(self.path, self.data)

    def install(self, ray, core_class):
        original_remote, original_pg, owner = ray.remote, ray.util.placement_group, self

        class Tracked:
            def __init__(self, actor_class, options=None):
                self.actor_class, self.settings = actor_class, options or {}

            def options(self, **kwargs):
                return Tracked(self.actor_class, {**self.settings, **kwargs})

            def remote(self, *args, **kwargs):
                rank = kwargs["dp_rank"]
                if type(rank) is not int or rank not in range(4):
                    raise RuntimeError("unexpected_native_canary_rank")
                name = f"{owner.namespace}-core-{rank}"
                owner.add("actors", name)
                return self.actor_class.options(**{
                    **self.settings, "name": name, "namespace": owner.namespace,
                }).remote(*args, **kwargs)

        def tracked_remote(*args, **kwargs):
            result = original_remote(*args, **kwargs)
            return Tracked(result) if len(args) == 1 and args[0] is core_class and not kwargs else result

        def tracked_pg(*args, **kwargs):
            name = kwargs.get("name", "")
            if not name.startswith("dp_rank_"):
                raise RuntimeError("unexpected_native_canary_group")
            name = owner.namespace + "-" + name
            owner.add("placement_groups", name)
            return original_pg(*args, **{**kwargs, "name": name})

        ray.remote, ray.util.placement_group = tracked_remote, tracked_pg

        def restore():
            ray.remote, ray.util.placement_group = original_remote, original_pg
        return restore


class Keeper:
    def ping(self):
        return True


def inspect_worker(model, files):
    import ray
    import socket
    import torch

    support = installed_support()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("native_canary_requires_one_visible_reserved_gpu")
    props = torch.cuda.get_device_properties(0)
    gpu_uuid = str(getattr(props, "uuid", "") or "")
    if not gpu_uuid or any(file_hash(Path(model) / name) != digest for name, digest in files.items()):
        raise RuntimeError("native_canary_worker_uuid_or_tiny_checkpoint_mismatch")
    return {
        "node_id": str(ray.get_runtime_context().get_node_id()),
        "ip": ray.util.get_node_ip_address(), "hostname": socket.gethostname(),
        "gpu_uuid": gpu_uuid, "gpu_name": props.name, "support": support,
    }


class NativeFrontend:
    def __init__(self, output, namespace):
        self.output, self.namespace, self.engine = Path(output), namespace, None

    def progress(self, phase, data):
        write_json(self.output / "native-progress.json", {
            "phase": phase, "at": datetime.now(timezone.utc).isoformat(), **data,
        })
        print("NATIVE_CONTEXT_PHASE:", phase, flush=True)

    async def start(self, model, ips):
        import ray
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.engine.core import DPEngineCoreActor

        self.progress("checking_frontend_image", {})
        support = installed_support()
        owner = OwnedResources(self.namespace, self.output)
        restore = owner.install(ray, DPEngineCoreActor)
        try:
            self.progress("native_engine_startup", {})
            arguments = AsyncEngineArgs(
                # The generated HF checkpoint is pytorch_model.bin; vLLM's
                # explicit "pt" format searches only *.pt, not *.bin.
                model=model, load_format="auto", skip_tokenizer_init=True,
                dtype="bfloat16", seed=20261112, enforce_eager=True,
                enable_prefix_caching=False, enable_chunked_prefill=False,
                tensor_parallel_size=1, pipeline_parallel_size=1,
                data_parallel_size=4, data_parallel_size_local=1,
                data_parallel_address=ips[0], data_parallel_backend="ray",
                # Native DP core actors occupy CPU bundles; the Ray executor
                # creates the GPU workers in their corresponding GPU bundles.
                distributed_executor_backend="ray", enable_expert_parallel=True,
                enable_eplb=False, enable_dbo=False, async_scheduling=False,
                all2all_backend="allgather_reducescatter",
                max_model_len=1024, max_num_batched_tokens=1024, max_num_seqs=2,
                gpu_memory_utilization=.4, num_gpu_blocks_override=128,
                disable_log_stats=True,
            )
            self.engine = AsyncLLM.from_engine_args(arguments)
            client = self.engine.engine_core
            if list(client.engine_ranks_managed) != list(range(4)) or len(client.core_engines) != 4:
                raise RuntimeError("native_frontend_does_not_manage_all_four_cores")
            self.progress("native_engine_ready", {})
            return {"support": support, "client_class": type(client).__name__,
                    "engine_ranks_managed": list(client.engine_ranks_managed)}
        finally:
            restore()

    async def execute(self, timeout_s):
        from vllm.sampling_params import SamplingParams

        def params(count):
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True,
                                  detokenize=False, seed=20261112)
        return await exercise(self.engine, params, progress=self.progress, timeout_s=timeout_s)

    async def shutdown(self):
        if self.engine is not None:
            self.engine.shutdown()
            self.engine = None


def cleanup_owned(ray, output, namespace):
    path = Path(output) / "owned-resources.json"
    if not path.is_file():
        return []
    row = json.loads(path.read_text())
    if row["namespace"] != namespace:
        raise RuntimeError("owned_resource_namespace_mismatch")
    actors, groups = row["actors"], row["placement_groups"]
    if (any(not name.startswith(namespace + "-core-") for name in actors)
            or any(not name.startswith(namespace + "-dp_rank_") for name in groups)):
        raise RuntimeError("owned_resource_name_mismatch")
    errors = []
    for name in actors:
        try:
            ray.kill(ray.get_actor(name, namespace=namespace), no_restart=True)
        except ValueError:
            pass
        except Exception as exc:
            errors.append(f"core {name}: {exc!r}")
    for name in groups:
        try:
            group = ray.util.get_placement_group(name)
            ray.util.remove_placement_group(group)
            deadline = time.monotonic() + 15
            while ray.util.placement_group_table(group).get("state") != "REMOVED":
                if time.monotonic() >= deadline:
                    raise TimeoutError("owned_native_group_removal_not_acknowledged")
                time.sleep(.2)
        except ValueError:
            pass
        except Exception as exc:
            errors.append(f"group {name}: {exc!r}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-wait-timeout-s", type=float, default=600)
    parser.add_argument("--startup-timeout-s", type=float, default=600)
    parser.add_argument("--inference-timeout-s", type=float, default=180)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if any(not math.isfinite(value) or value <= 0 for value in (
            args.gpu_wait_timeout_s, args.startup_timeout_s, args.inference_timeout_s)):
        parser.error("timeouts must be finite and positive")
    state = {**protocol(), "status": "dry_run_not_executed",
             "runner_sha256": file_hash(__file__)}
    if args.dry_run:
        print(json.dumps(state, indent=2))
        return 0
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    state.update(status="running", phase="head_support_and_tiny_checkpoint",
                 started_at=datetime.now(timezone.utc).isoformat())

    def save():
        write_json(output / "native-context-state.json", state)

    def interrupted(signum, frame):
        raise KeyboardInterrupt("native canary interrupted")

    save()
    signal.signal(signal.SIGTERM, interrupted)
    namespace = "native-fence-" + uuid.uuid4().hex
    state["namespace"] = namespace
    ray, group, frontend, keepers = None, None, None, []
    try:
        state["head_support"] = installed_support()
        state["checkpoint"] = make_checkpoint(output / "tiny-model")
        state["checkpoint"]["cpu_validation"] = validate_checkpoint_cpu(output / "tiny-model")
        import ray
        from ray.util.scheduling_strategies import (
            NodeAffinitySchedulingStrategy, PlacementGroupSchedulingStrategy,
        )
        ray.init(address="auto", namespace=namespace)
        if ray.available_resources().get("GPU", 0) < ray.cluster_resources().get("GPU", 0):
            raise RuntimeError("other_gpu_allocations_exist_do_not_run_concurrently")
        group = ray.util.placement_group(
            [{"CPU": 1, "GPU": 1} for _ in range(4)],
            strategy="STRICT_SPREAD", name=namespace + "-reservation",
        )
        ready, deadline = group.ready(), time.monotonic() + args.gpu_wait_timeout_s
        state["phase"] = "waiting_for_four_workers"
        save()
        while not ray.wait([ready], timeout=min(15, max(0, deadline - time.monotonic())))[0]:
            if time.monotonic() >= deadline:
                raise TimeoutError("four_gpu_reservation_not_ready_no_retry")
            print("NATIVE_CONTEXT_WAITING_GPUS:", ray.cluster_resources().get("GPU", 0), flush=True)
        ray.get(ready)
        inspect = ray.remote(num_cpus=1, num_gpus=1, max_retries=0)(inspect_worker)
        rows = ray.get([
            inspect.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=group, placement_group_bundle_index=index,
            )).remote(str(output / "tiny-model"), state["checkpoint"]["files"])
            for index in range(4)
        ], timeout=90)
        if (len({row["node_id"] for row in rows}) != 4
                or len({row["gpu_uuid"] for row in rows}) != 4
                or any(row["support"] != state["head_support"] for row in rows)):
            raise RuntimeError("four_worker_identity_or_installed_r9_source_mismatch")
        state["workers"] = rows
        keeper_class = ray.remote(num_cpus=.1, num_gpus=0, max_restarts=0)(Keeper)
        for row in rows:
            keepers.append(keeper_class.options(scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=row["node_id"], soft=False,
            )).remote())
        ray.get([actor.ping.remote() for actor in keepers], timeout=30)
        ray.util.remove_placement_group(group)
        deadline = time.monotonic() + 15
        while ray.util.placement_group_table(group).get("state") != "REMOVED":
            if time.monotonic() >= deadline:
                raise TimeoutError("reservation_release_not_acknowledged")
            time.sleep(.2)
        group = None
        ips = [row["ip"] for row in rows]
        frontend = ray.remote(num_cpus=1, num_gpus=0, max_restarts=0, max_task_retries=0)(
            NativeFrontend
        ).options(
            name=namespace + "-frontend", namespace=namespace,
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=rows[0]["node_id"], soft=False),
            runtime_env={"env_vars": {
                "VLLM_RAY_DP_PLACEMENT_NODE_IPS": ",".join(ips),
                "VLLM_RAY_DP_PACK_STRATEGY": "fill",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "VLLM_NO_USAGE_STATS": "1",
            }},
        ).remote(str(output), namespace)
        state["phase"] = "native_engine_startup"
        save()
        state["frontend"] = ray.get(
            frontend.start.remote(str(output / "tiny-model"), ips), timeout=args.startup_timeout_s,
        )
        state["phase"] = "native_request_pause_resume"
        save()
        state["result"] = ray.get(frontend.execute.remote(args.inference_timeout_s),
                                  timeout=args.inference_timeout_s + 15)
        state.update(status=PASS, phase="completed")
    except BaseException as exc:
        state.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
    finally:
        errors = []
        if ray is not None and ray.is_initialized():
            if frontend is not None:
                try:
                    ray.get(frontend.shutdown.remote(), timeout=20)
                except Exception as exc:
                    errors.append("frontend shutdown: " + repr(exc))
                try:
                    ray.kill(frontend, no_restart=True)
                except Exception as exc:
                    errors.append("frontend kill: " + repr(exc))
            try:
                errors.extend(cleanup_owned(ray, output, namespace))
            except Exception as exc:
                errors.append("owned resources: " + repr(exc))
            for actor in keepers:
                try:
                    ray.kill(actor, no_restart=True)
                except Exception as exc:
                    errors.append("keeper: " + repr(exc))
            if group is not None:
                try:
                    ray.util.remove_placement_group(group)
                except Exception as exc:
                    errors.append("reservation: " + repr(exc))
            ray.shutdown()
        state["cleanup_errors"] = errors
        if errors and state["status"] == PASS:
            state["status"] = "cleanup_needs_review"
        state["completed_at"] = datetime.now(timezone.utc).isoformat()
        save()
        print("NATIVE_CONTEXT_STATE:", output / "native-context-state.json", flush=True)
        print("NATIVE_CONTEXT_STATUS:", state["status"], flush=True)
    return 0 if state["status"] == PASS else 2


if __name__ == "__main__":
    raise SystemExit(main())
