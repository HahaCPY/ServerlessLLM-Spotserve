"""Named native RPCs; explicitly installed only for this peer experiment."""

import asyncio

from sllm.vllm_qwen_peer_loader import QwenPeerWorkerExtension, inference_only

EXTENSION = "qwen_peer_experiment_worker.PeerExperimentWorker"


class PeerExperimentWorker(QwenPeerWorkerExtension):
    @inference_only
    def qwen_peer_experiment_receipts(self):
        """Check the actual model after engine warmup, not only a cached load ACK."""
        from sllm.vllm_qwen_peer_loader import _plain_qwen, model_binding_metadata
        from sllm.spot.model_context import ModelContextError
        model = self.model_runner.model
        _plain_qwen(model, self.vllm_config, 4)
        report = self.qwen_ep4_peer_weight_receipt()
        owner = model._spotserve_qwen_peer_owner
        if model_binding_metadata(model, owner.owner_id) != model._spotserve_qwen_peer_bindings:
            raise ModelContextError("peer_target_bindings_changed_after_warmup")
        current = owner.inventory(model, report["model_fingerprint"], include_digests=True)
        receipts = {r["target"]["shard"]["name"]: r for r in report["receipts"]}
        if len(receipts) != current["shard_count"]:
            raise ModelContextError("peer_target_live_runtime_shard_coverage_changed")
        for row in current["shards"]:
            receipt = receipts.get(row["shard"]["name"], {})
            if (row["digest"] != receipt.get("digest")
                    or row["allocation"] != receipt.get("target_allocation")):
                raise ModelContextError("peer_target_live_runtime_weights_changed_after_warmup")
        report["live_runtime_weight_audit_verified"] = True
        return report

    def qwen_peer_experiment_identity(self, epoch):
        from topology_evidence import engine_rank_identity
        return engine_rank_identity(self, epoch)

    def qwen_peer_experiment_export(self, mode):
        if mode not in ("install", "status"):
            raise ValueError("explicit_export_mode_required")
        from importlib.metadata import version
        import torch
        from vllm.v1 import outputs
        from qwen_ep2_bf16_export import configure
        p = self.vllm_config.parallel_config
        if (p.data_parallel_size not in (2, 4) or p.tensor_parallel_size != 1
                or p.pipeline_parallel_size != 1 or not p.enable_expert_parallel):
            raise RuntimeError("native_TP1_PP1_EP2_or_EP4_required")
        return dict(configure(outputs, torch, version("vllm"), install=mode == "install"),
                    rank=p.data_parallel_rank)


async def all_workers(client, size, method, args=(), timeout=120):
    if (size not in (2, 4) or list(client.engine_ranks_managed) != list(range(size))
            or len(client.core_engines) != size or len(set(client.core_engines)) != size):
        raise RuntimeError("all_distinct_native_engine_routes_required")
    results = await asyncio.wait_for(asyncio.gather(*(
        client._call_utility_async("collective_rpc", method, timeout, tuple(args), {}, engine=engine)
        for engine in client.core_engines)), timeout=timeout)
    if any(not isinstance(r, list) or len(r) != 1 or not isinstance(r[0], dict) for r in results):
        raise RuntimeError("one_real_GPU_worker_per_engine_required")
    return [r[0] for r in results]
