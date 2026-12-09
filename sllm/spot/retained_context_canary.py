"""Tiny, checkpoint-free transport/install diagnostic; never formal evidence.

The reference expert arithmetic is ordinary PyTorch, not a vLLM MoE kernel.
The CUDA version exercises real NCCL, resident storage and subgroup rollback.
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace

from sllm.spot.model_context import ModelContextError
from sllm.vllm_model_context import WorkerModelContext, tensor_digest
from sllm.vllm_retained_ep import RetainedEPWeightStager, build_ep4_to_ep3_weight_plan
from sllm.vllm_retained_install import RetainedExpertBinding, TorchEPGroupCandidate


@dataclass
class TinyParallelLayout:
    tp_size: int = 1
    dp_size: int = 4
    ep_size: int = 4
    tp_rank: int = 0
    dp_rank: int = 0
    ep_rank: int = 0
    use_ep: bool = True
    all2all_backend: str = "allgather_reducescatter"


@dataclass
class TinyExpertConfig:
    num_experts: int
    num_local_experts: int
    moe_parallel_config: TinyParallelLayout


def make_tiny_model(rank, device, dtype):
    import torch

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([torch.nn.Module()])
    layer = model.layers[0]
    layer.global_num_experts, layer.local_num_experts = 12, 3
    layer.enable_eplb = False
    mapping = torch.full((12,), -1, dtype=torch.int32, device=device)
    mapping[rank * 3:rank * 3 + 3] = torch.arange(3, dtype=torch.int32, device=device)
    layer.register_buffer("expert_map", mapping)
    w13, w2 = [], []
    for expert in range(rank * 3, rank * 3 + 3):
        w13.append(torch.arange(32).reshape(8, 4).float() * .001 + expert * .01)
        w2.append(torch.arange(16).reshape(4, 4).float() * .002 + expert * .02)
    layer.w13_weight = torch.nn.Parameter(torch.stack(w13).to(device=device, dtype=dtype), requires_grad=False)
    layer.w2_weight = torch.nn.Parameter(torch.stack(w2).to(device=device, dtype=dtype), requires_grad=False)
    layer.moe_parallel_config = TinyParallelLayout(dp_rank=rank, ep_rank=rank)
    layer.moe_config = TinyExpertConfig(12, 3, layer.moe_parallel_config)
    layer.quant_method = SimpleNamespace(moe=layer.moe_config)
    layer.batched_hidden_states = layer.batched_router_logits = None
    model.attention = torch.nn.Linear(4, 4, bias=False, device=device, dtype=dtype)
    model.shared_expert = torch.nn.Linear(4, 4, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        model.attention.weight.fill_(.1)
        model.shared_expert.weight.fill_(.2)
    return model


def _metadata(module, rank, size, count):
    layout = replace(module.moe_parallel_config, dp_size=size, ep_size=size, dp_rank=rank, ep_rank=rank)
    config = replace(module.moe_config, num_local_experts=count, moe_parallel_config=layout)
    return {"moe_parallel_config": layout, "moe_config": config,
            "quant_method": SimpleNamespace(moe=config),
            "batched_hidden_states": None, "batched_router_logits": None}


def _expert(x, w13, w2):
    import torch.nn.functional as F

    gate, up = F.linear(x, w13).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * up, w2)


def tiny_forward(model, x, group):
    """All ranks have identical tiny inputs; evaluate the complete expert set."""
    import torch
    import torch.distributed as dist

    output = torch.zeros_like(x)
    layer = model.layers[0]
    for token, hidden in enumerate(x):
        expert = token % 12
        for expert_id, weight in ((expert, .6), ((expert + 5) % 12, .4)):
            slot = int(layer.expert_map[expert_id])
            if slot >= 0:
                output[token] += weight * _expert(hidden, layer.w13_weight[slot], layer.w2_weight[slot])
    dist.all_reduce(output, group=group)
    return output + model.attention(x) + model.shared_expert(x)


def run_tiny_rank(rank, device, physical_device_identity):
    """Called once per rank after four-rank torch.distributed initialization."""
    import torch
    import torch.distributed as dist

    if dist.get_world_size() != 4 or dist.get_rank() != rank:
        raise ModelContextError("tiny_canary_requires_four_matching_ranks")
    cases = []
    for dtype in (torch.float32, torch.bfloat16):
        model = make_tiny_model(rank, device, dtype)
        owner = WorkerModelContext(physical_device_identity)
        snapshot = "tiny-canary-" + str(dtype)
        row = owner.inventory(model, "synthetic-tiny-not-qwen", include_digests=True,
                              pin=True, snapshot_id=snapshot)
        row.update(data_parallel_rank=rank, data_parallel_size=4)
        workers = [None] * 4
        dist.all_gather_object(workers, row)
        plan, owners, snapshot = build_ep4_to_ep3_weight_plan(
            {"workers": workers, "worker_count": 4}, "tiny-install-" + str(dtype))
        original = {name: (id(param), param.data_ptr(), tensor_digest(param))
                    for name, param in model.named_parameters()}
        x = (torch.arange(48).reshape(12, 4).float() * .01).to(device=device, dtype=dtype)
        baseline = tiny_forward(model, x, dist.group.WORLD).detach().clone()
        stage_report = None
        for inject_failure in (False, True):
            stage = RetainedEPWeightStager(
                model=model, owner=owner, snapshot_id=snapshot, plan=plan,
                rank_owners=owners, group=dist.group.WORLD, stage_budget_bytes=1_048_576)
            stage_report = stage.stage()
            candidate = TorchEPGroupCandidate(stage, timeout_s=60)
            binding = RetainedExpertBinding(stage, candidate, model=model, metadata_factory=_metadata)
            if inject_failure and rank == 1:
                def fail():
                    raise ModelContextError("tiny_canary_injected_install_failure")
                binding.verify_local_weights = fail
            if inject_failure:
                try:
                    binding.install_collective()
                except ModelContextError as exc:
                    if "all_ranks_reverted_failed_installation" not in str(exc):
                        raise
                else:
                    raise ModelContextError("tiny_canary_failure_injection_not_detected")
            else:
                binding.install_collective()
                if rank < 3:
                    actual = tiny_forward(model, x, candidate.group)
                    torch.testing.assert_close(actual, baseline,
                                               rtol=1e-5 if dtype == torch.float32 else .02,
                                               atol=1e-6 if dtype == torch.float32 else .005)
                binding.rollback_local()
            dist.barrier()
            for name, param in model.named_parameters():
                if (id(param), param.data_ptr(), tensor_digest(param)) != original[name]:
                    raise ModelContextError("tiny_canary_original_storage_not_restored")
            candidate.dispose()
            stage.abort()
            recovered = tiny_forward(model, x, dist.group.WORLD)
            torch.testing.assert_close(recovered, baseline, rtol=0, atol=0)
        owner.unpin(snapshot)
        cases.append({"dtype": str(dtype), "new_group_size": 3, "old_group_size": 4,
                      "routed_output_matches": True, "rollback_output_matches": True,
                      "injected_failure_reverted": True,
                      "peer_sent_bytes": stage_report["sent_bytes"],
                      "peer_received_bytes": stage_report["received_bytes"]})
    return {"rank": rank, "status": "passed_tiny_tensor_diagnostic", "cases": cases,
            "torch_backend": str(dist.get_backend()), "device": str(device),
            "physical_device_identity": physical_device_identity,
            "scope": "synthetic_tensor_staging_binding_rollback_not_vllm_or_qwen",
            "checkpoint_io_measured": False, "kv_recovery_verified": False,
            "formal_ready": False}
