"""Named worker RPCs for the isolated EP2 baseline.

The vLLM utility channel receives only strings/scalars/containers, never a
Python callable or pickled bytes. vLLM 0.11.2's worker_extension_cls adds this
methods to this experiment's workers before model load; no image file is patched.
Identity remains read-only; the separate export RPC explicitly opts into a
process-local NumPy boundary guard and records its counters on both workers.
"""

import asyncio

METHOD = "spotserve_ep2_baseline_identity"
EXTENSION = "qwen_ep2_topology_rpc.BaselineWorkerExtension"
EXPORT_METHOD = "spotserve_ep2_baseline_numpy_export"


class BaselineWorkerExtension:
    def spotserve_ep2_baseline_numpy_export(self, mode):
        if mode not in ("install", "status"):
            raise ValueError("export_mode_must_be_install_or_status")
        p = self.vllm_config.parallel_config
        if (p.data_parallel_size != 2 or p.tensor_parallel_size != 1
                or p.pipeline_parallel_size != 1 or not p.enable_expert_parallel):
            raise RuntimeError("baseline_export_requires_TP1_PP1_EP2")
        from importlib.metadata import version
        import torch
        from vllm.v1 import outputs
        from qwen_ep2_bf16_export import configure
        return dict(configure(outputs, torch, version("vllm"), install=mode == "install"),
                    rank=p.data_parallel_rank, torch_version=version("torch"))

    def spotserve_ep2_baseline_identity(self, epoch):
        if not isinstance(epoch, str) or not epoch or len(epoch) > 128 or not epoch.isascii():
            raise ValueError("bounded_topology_epoch_required")
        p = self.vllm_config.parallel_config
        if (p.data_parallel_size != 2 or p.tensor_parallel_size != 1
                or p.pipeline_parallel_size != 1 or not p.enable_expert_parallel):
            raise RuntimeError("baseline_identity_requires_TP1_PP1_EP2")
        from topology_evidence import engine_rank_identity
        return engine_rank_identity(self, epoch)


async def engine_evidence(client, epoch, timeout_s=30):
    return await _all_workers(client, METHOD, epoch, timeout_s)


async def export_evidence(client, mode, timeout_s=30):
    rows = await _all_workers(client, EXPORT_METHOD, mode, timeout_s)
    if any(r.get("installed") is not True or r.get("vllm_version") != "0.11.2"
           or r.get("model_dtype_changed") is not False
           or r.get("score_values_recomputed") is not False for r in rows):
        raise RuntimeError("all_EP2_export_guards_must_be_confirmed")
    return rows


async def _all_workers(client, method, argument, timeout_s):
    engines = list(client.core_engines)
    if (len(engines) != 2 or len(set(engines)) != 2
            or list(client.engine_ranks_managed) != [0, 1]
            or not callable(getattr(client, "_call_utility_async", None))):
        raise RuntimeError("two_distinct_EP2_core_routes_required")
    results = await asyncio.wait_for(asyncio.gather(*(
        client._call_utility_async("collective_rpc", method, timeout_s,
                                   (argument,), {}, engine=engine)
        for engine in engines)), timeout=timeout_s)
    rows = []
    for rank, result in enumerate(results):
        if (not isinstance(result, list) or len(result) != 1
                or not isinstance(result[0], dict) or result[0].get("rank") != rank):
            raise RuntimeError("one_actual_GPU_worker_per_EP2_core_required")
        rows.append(result[0])
    return rows
