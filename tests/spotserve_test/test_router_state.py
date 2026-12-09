import asyncio
import json
from contextlib import suppress
from dataclasses import replace

import pytest

from sllm.routers.roundrobin_router import NativeKVRecoveryError, RoundRobinRouter
from sllm.spot.reparallelization import ParallelPlan
from sllm.spot.stateful_recovery import InferenceState
from sllm.spot.vllm_deployment_adapter import VllmDeployment
from sllm.utils import InstanceHandle, InstanceState


@pytest.mark.asyncio
async def test_prepared_resident_transaction_uses_actual_router_pool_and_epoch():
    """Real router/handles, fake native transport; never a GPU correctness pass."""
    from types import SimpleNamespace
    from sllm.spot.resident_router_transaction import ResidentRouterTransaction
    from test_resident_handoff_adapter import ResidentHandoffAdapterTests

    fixture, cleanups = ResidentHandoffAdapterTests(), []
    fixture.addAsyncCleanup = cleanups.append
    handoff, _, events, native = await fixture.build()
    router = RoundRobinRouter("m", {"num_gpus": 1}, "vllm", {}, {})
    source = InstanceHandle("source", 4, 1, node_id="node-0", backend_instance=object(),
                            ready=True, state=InstanceState.READY, concurrency=1)
    target = InstanceHandle("target", 4, 2, node_id="node-2", member_node_ids=["node-2", "node-3"],
                            backend_instance=object(), ready=True, state=InstanceState.READY)
    source_plan = ParallelPlan("m", "vllm", 1, data_parallel_size=1, replica_count=1,
                              num_gpus=1, enable_expert_parallel=True, target_nodes=["node-0"])
    target_plan = ParallelPlan("m", "vllm", 1, data_parallel_size=2, replica_count=1,
                              num_gpus=2, enable_expert_parallel=True, target_nodes=["node-2", "node-3"])
    source_deployment = VllmDeployment(source_plan, {"source": source}, {}, {"num_gpus": 1})
    target_deployment = VllmDeployment(target_plan, {"target": target},
        {"load_format": "spotserve_resident_peer"}, {"num_gpus": 2})
    router.ready_inference_instances = {"source": source}
    router.vllm_deployment_adapter = SimpleNamespace()
    async def workers():
        return {node: {"state": "ready"} for node in target_plan.target_nodes}
    router.model_loading_scheduler = SimpleNamespace(_get_worker_nodes=SimpleNamespace(remote=workers))
    transaction = ResidentRouterTransaction(router, source_deployment, target_deployment, handoff)
    try:
        result = await transaction.run(notice_deadline=native["notice_deadline"],
            admit_target=native["admit_target"], physical_release=native["release_source"])
        assert result["router_phase"] == "released"
        assert result["formal_ready"] is False
        assert router.ready_inference_instances == {"target": target}
        assert router.deleting_inference_instances == {}
        assert router._resident_route_epoch == 1
        assert router._resident_route_owner is None
        assert source.state == InstanceState.DEAD
        assert await target.can_accept_request()
        assert events.index("commit_target") < events.index("release_source")
    finally:
        for cleanup in reversed(cleanups):
            await cleanup()


@pytest.mark.asyncio
async def test_auto_scaler_waits_for_reparallelization_execution():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={"enable_reparallelization": True},
    )
    router.auto_scaling_config = {
        "min_instances": 1,
        "max_instances": 1,
        "target": 1,
    }
    router.loop_interval = 0.01
    created = []

    async def create_instance():
        created.append(True)

    router._create_instance = create_instance
    router._reparallelization_execution_active = True
    task = asyncio.create_task(router._auto_scaler_loop())
    try:
        await asyncio.sleep(0.05)
        assert not created
        router._reparallelization_execution_active = False
        await asyncio.sleep(0.05)
        assert created
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


class FakeContextBackend:
    async def get_current_tokens(self):
        return []

    async def get_context_metadata(
        self,
        instance_id: str = "",
        node_id: str = "",
    ):
        return [
            {
                "request_id": "request-live-0",
                "instance_id": instance_id,
                "node_id": node_id,
                "num_tokens": 8,
                "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
                "context_blocks": 2,
                "cache_block_size": 4,
                "cache_dtype": "torch.float16",
                "cache_layout": "NHD",
                "reusable_tokens_by_target": {"instance-target": 6},
                "reusable_blocks_by_target": {"instance-target": 2},
                "metadata": {
                    "cache_config_fingerprint": "cache-a",
                    "model_revision": "rev-a",
                    "tensor_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                    "cache_engine": "vllm_v1",
                },
            }
        ]


class FakeKvSourceBackend(FakeContextBackend):
    async def get_current_tokens(self):
        return [[1, 2, 3, 4]]


class FakeContextBackendNoExplicitReuse(FakeContextBackend):
    async def get_context_metadata(self, instance_id="", node_id=""):
        rows = await super().get_context_metadata(instance_id, node_id)
        for row in rows:
            row["reusable_tokens_by_target"] = {}
            row["reusable_blocks_by_target"] = {}
        return rows


class FakeMoeContextBackend(FakeContextBackendNoExplicitReuse):
    async def get_context_metadata(self, instance_id="", node_id=""):
        rows = await super().get_context_metadata(instance_id, node_id)
        for row in rows:
            row["metadata"].update(
                {
                    "moe_route_histogram_available": True,
                    "moe_route_histogram_source": "request_fixture",
                    "moe_route_histogram_kind": "request_instrumentation",
                    "per_request_expert_route_histogram": {
                        "request-live-0": {
                            "layer:0/expert:1": 8,
                            "layer:0/expert:2": 2,
                        }
                    },
                }
            )
        return rows


class FakeMoeRuntimeTargetBackend:
    def __init__(
        self,
        expert_ids,
        *,
        placement_epoch=1,
        expert_placement_fingerprint="placement-a",
        expert_placement_plan_fingerprint="",
        expert_placement_snapshot_fingerprint="",
        expert_placement_contract_available=False,
        expert_placement_plan_applied=False,
        expert_placement_plan_verified=False,
        expert_placement_contract_seen_by_runtime=False,
        expert_placement_contract_seen_by_all_workers=False,
        expert_placement_contract_seen_worker_count=0,
        expert_placement_contract_seen_worker_total=0,
        expert_placement_physical_weight_migration=False,
        expert_placement_runtime_verification_level="unavailable",
        expert_placement_runtime_verified_placement=False,
        expert_placement_runtime_can_verify_physical_placement=False,
        expert_placement_runtime_can_remap_live_ep_rank=False,
        expert_placement_runtime_can_measure_all_to_all=False,
        expert_placement_runtime_capability_reason="",
        expert_placement_contract_reason="no_expert_placement_contract",
    ):
        self.expert_ids = tuple(expert_ids)
        self.placement_epoch = placement_epoch
        self.expert_placement_fingerprint = expert_placement_fingerprint
        self.expert_placement_plan_fingerprint = (
            expert_placement_plan_fingerprint
        )
        self.expert_placement_snapshot_fingerprint = (
            expert_placement_snapshot_fingerprint
        )
        self.expert_placement_contract_available = (
            expert_placement_contract_available
        )
        self.expert_placement_plan_applied = expert_placement_plan_applied
        self.expert_placement_plan_verified = expert_placement_plan_verified
        self.expert_placement_contract_seen_by_runtime = (
            expert_placement_contract_seen_by_runtime
        )
        self.expert_placement_contract_seen_by_all_workers = (
            expert_placement_contract_seen_by_all_workers
        )
        self.expert_placement_contract_seen_worker_count = (
            expert_placement_contract_seen_worker_count
        )
        self.expert_placement_contract_seen_worker_total = (
            expert_placement_contract_seen_worker_total
        )
        self.expert_placement_physical_weight_migration = (
            expert_placement_physical_weight_migration
        )
        self.expert_placement_runtime_verification_level = (
            expert_placement_runtime_verification_level
        )
        self.expert_placement_runtime_verified_placement = (
            expert_placement_runtime_verified_placement
        )
        self.expert_placement_runtime_can_verify_physical_placement = (
            expert_placement_runtime_can_verify_physical_placement
        )
        self.expert_placement_runtime_can_remap_live_ep_rank = (
            expert_placement_runtime_can_remap_live_ep_rank
        )
        self.expert_placement_runtime_can_measure_all_to_all = (
            expert_placement_runtime_can_measure_all_to_all
        )
        self.expert_placement_runtime_capability_reason = (
            expert_placement_runtime_capability_reason
        )
        self.expert_placement_contract_reason = (
            expert_placement_contract_reason
        )

    async def get_context_metadata(self, instance_id="", node_id=""):
        return []

    async def get_runtime_metadata(self, instance_id="", node_id=""):
        profile = {
            "expert_placement_available": True,
            "expert_placement_snapshot": {
                f"layer:0/expert:{expert_id}": {
                    "rank_id": f"rank-{expert_id}",
                }
                for expert_id in self.expert_ids
            },
            "placement_epoch": self.placement_epoch,
            "expert_placement_epoch": self.placement_epoch,
            "expert_placement_fingerprint": (
                self.expert_placement_fingerprint
            ),
            "placement_source": "runtime_fixture",
        }
        if self.expert_placement_contract_available:
            profile.update(
                {
                    "expert_placement_plan_fingerprint": (
                        self.expert_placement_plan_fingerprint
                    ),
                    "expert_placement_snapshot_fingerprint": (
                        self.expert_placement_snapshot_fingerprint
                    ),
                    "expert_placement_contract_available": True,
                    "expert_placement_contract_bound": True,
                    "expert_placement_contract_source": (
                        "logical_reparallelization_planner"
                    ),
                    "expert_placement_contract_epoch": (
                        self.placement_epoch
                    ),
                    "expert_placement_contract_fingerprint": (
                        self.expert_placement_plan_fingerprint
                    ),
                    "expert_placement_contract_snapshot_fingerprint": (
                        self.expert_placement_snapshot_fingerprint
                    ),
                    "expert_placement_contract_snapshot_match": True,
                    "expert_placement_plan_applied": (
                        self.expert_placement_plan_applied
                    ),
                    "expert_placement_plan_verified": (
                        self.expert_placement_plan_verified
                    ),
                    "expert_placement_contract_seen_by_runtime": (
                        self.expert_placement_contract_seen_by_runtime
                    ),
                    "expert_placement_contract_seen_by_all_workers": (
                        self.expert_placement_contract_seen_by_all_workers
                    ),
                    "expert_placement_contract_seen_worker_count": (
                        self.expert_placement_contract_seen_worker_count
                    ),
                    "expert_placement_contract_seen_worker_total": (
                        self.expert_placement_contract_seen_worker_total
                    ),
                    "expert_placement_physical_weight_migration": (
                        self.expert_placement_physical_weight_migration
                    ),
                    "expert_placement_runtime_verification_level": (
                        self.expert_placement_runtime_verification_level
                    ),
                    "expert_placement_runtime_verified_placement": (
                        self.expert_placement_runtime_verified_placement
                    ),
                    "expert_placement_runtime_can_verify_physical_placement": (
                        self
                        .expert_placement_runtime_can_verify_physical_placement
                    ),
                    "expert_placement_runtime_can_remap_live_ep_rank": (
                        self.expert_placement_runtime_can_remap_live_ep_rank
                    ),
                    "expert_placement_runtime_can_measure_all_to_all": (
                        self.expert_placement_runtime_can_measure_all_to_all
                    ),
                    "expert_placement_runtime_capability_reason": (
                        self.expert_placement_runtime_capability_reason
                    ),
                    "expert_placement_contract_reason": (
                        self.expert_placement_contract_reason
                    ),
                    "expert_placement_apply_hook_available": False,
                    "expert_placement_apply_attempted": False,
                    "expert_placement_apply_success": False,
                    "expert_placement_apply_reason": (
                        "runtime_apply_hook_unavailable"
                    ),
                    "expert_placement_verify_hook_available": False,
                    "expert_placement_verify_attempted": False,
                    "expert_placement_verify_success": False,
                    "expert_placement_verify_reason": (
                        "runtime_verify_hook_unavailable"
                    ),
                }
            )
        return {
            "instance_id": instance_id,
            "node_id": node_id,
            "backend": "vllm",
            "model_name": "test-model",
            "model_resource_profile": profile,
        }


class FakeKvTargetBackend:
    def __init__(self):
        self.resumed_batches = []

    async def resume_kv_cache(self, request_datas):
        self.resumed_batches.append(request_datas)
        return True


class FakeChangingPlacementKvTargetBackend(FakeKvTargetBackend):
    def __init__(self):
        super().__init__()
        self.runtime_metadata_calls = 0

    async def get_context_metadata(self, instance_id="", node_id=""):
        return []

    async def get_runtime_metadata(self, instance_id="", node_id=""):
        self.runtime_metadata_calls += 1
        epoch = 1 if self.runtime_metadata_calls == 1 else 2
        fingerprint = "placement-a" if epoch == 1 else "placement-b"
        return {
            "instance_id": instance_id,
            "node_id": node_id,
            "backend": "vllm",
            "model_name": "test-model",
            "model_resource_profile": {
                "expert_placement_available": True,
                "expert_placement_snapshot": {
                    "layer:0/expert:1": {"rank_id": "rank-1"}
                },
                "placement_epoch": epoch,
                "expert_placement_epoch": epoch,
                "expert_placement_fingerprint": fingerprint,
                "placement_source": "runtime_fixture",
            },
        }


class FakeReusableTargetBackend:
    def __init__(self, *, context_blocks=2, cache_fingerprint="cache-a"):
        self.context_blocks = context_blocks
        self.cache_fingerprint = cache_fingerprint

    async def get_context_metadata(self, instance_id="", node_id=""):
        return [
            {
                "request_id": "target-live-0",
                "instance_id": instance_id,
                "node_id": node_id,
                "num_tokens": 8,
                "tokens": [1, 2, 3, 4, 5, 6, 7, 8],
                "context_blocks": self.context_blocks,
                "cache_block_size": 4,
                "cache_dtype": "torch.float16",
                "cache_layout": "NHD",
                "metadata": {
                    "cache_config_fingerprint": self.cache_fingerprint,
                    "model_revision": "rev-a",
                    "tensor_parallel_size": 1,
                    "pipeline_parallel_size": 1,
                    "cache_engine": "vllm_v1",
                },
            }
        ]


class FakeRouterRestoreBackend:
    def __init__(self, source=False):
        self.source = source
        self.restore_calls = 0
        self.export_calls = 0

    async def generate(self, request_data):
        if self.source:
            self.source = False
            return {
                "preempted": True,
                "current_output": [[1, 2, 3, 4]],
                "completed_tokens": 4,
            }
        return {"usage": {"completion_tokens": 2}, "choices": []}

    async def export_inference_state(
        self, request_data=None, current_output=None, completed_tokens=None
    ):
        self.export_calls += 1
        return {
            "request_id": (request_data or {}).get("request_id"),
            "tokens": [1, 2, 3, 4],
            "completed_tokens": completed_tokens or 4,
            "state_kind": "vllm_kv_snapshot",
            "supports_restore": True,
            "runtime_state": {"kv_transfer_params": {"remote_block_ids": [[1]]}},
            "metadata": {
                "can_restore_same_node": True,
                "can_restore_cross_node": False,
                "kv_block_count": 1,
            },
            "backend": "vllm",
            "model_name": "test-model",
            "node_id": "node-shared",
        }

    async def supports_state_restore(self):
        return True

    async def get_runtime_metadata(self, instance_id="", node_id=""):
        return {
            "instance_id": instance_id,
            "node_id": node_id,
            "backend": "vllm",
            "model_name": "test-model",
            "model_resource_profile": {
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "expert_parallel_enabled": False,
            },
        }

    async def restore_inference_state(self, state, request_data=None):
        self.restore_calls += 1
        return {
            "restored": True,
            "state_kind": "vllm_kv_snapshot",
            "restored_blocks": 1,
        }


class FakeRouterEmbeddedStateBackend(FakeRouterRestoreBackend):
    async def generate(self, request_data):
        if self.source:
            self.source = False
            return {
                "preempted": True,
                "current_output": [[1, 2, 3, 4]],
                "completed_tokens": 4,
                "_spotserve_inference_state": {
                    "request_id": request_data.get("request_id"),
                    "tokens": [1, 2, 3, 4],
                    "completed_tokens": 4,
                    "state_kind": "vllm_kv_snapshot",
                    "supports_restore": True,
                    "runtime_state": {
                        "kv_transfer_params": {"remote_block_ids": [[1]]}
                    },
                    "metadata": {
                        "can_restore_same_node": True,
                        "can_restore_cross_node": False,
                        "kv_block_count": 1,
                    },
                    "backend": "vllm",
                    "model_name": "test-model",
                    "node_id": "node-shared",
                },
            }
        return await super().generate(request_data)


class FakeReparallelizationBackend(FakeRouterRestoreBackend):
    def __init__(self):
        super().__init__()
        self.abort_calls = []

    async def abort_request(self, request_id, reason="preempted"):
        self.abort_calls.append((request_id, reason))
        return {"aborted": True, "request_id": request_id, "reason": reason}


class FakeShutdownBackend:
    def __init__(self):
        self.shutdown_calls = 0

    async def shutdown(self):
        self.shutdown_calls += 1


class FakeRemoteMethod:
    def __init__(self, callback):
        self.callback = callback

    async def remote(self, *args, **kwargs):
        return self.callback(*args, **kwargs)


class FakeModelLoadingScheduler:
    def __init__(self, node_id="node-1"):
        self.node_id = node_id
        self.allocations = []
        self.deallocations = []
        self.allocate_resource = FakeRemoteMethod(self._allocate_resource)
        self.deallocate_resource = FakeRemoteMethod(self._deallocate_resource)

    def _allocate_resource(self, model_name, instance_id, resources):
        self.allocations.append((model_name, instance_id, dict(resources)))
        return self.node_id

    def _deallocate_resource(self, model_name, instance_id, resources):
        self.deallocations.append((model_name, instance_id, dict(resources)))


class FakeFailingInitBackend:
    def __init__(self):
        self.shutdown_calls = 0

    async def init_backend(self):
        raise RuntimeError("cuda oom during init")

    async def shutdown(self):
        self.shutdown_calls += 1


class FakeFailingShutdownRayBackend:
    _ray_actor_id = "fake-ray-actor"

    async def shutdown(self):
        raise RuntimeError("shutdown failed")


class FakeHangingShutdownRayBackend:
    _ray_actor_id = "fake-ray-actor"

    async def shutdown(self):
        await asyncio.Event().wait()


class FakeStartInstanceRemote:
    def __init__(self, backend):
        self.backend = backend

    def options(self, **kwargs):
        return self

    async def remote(self, *args, **kwargs):
        return self.backend


@pytest.mark.asyncio
async def test_preempting_instance_cannot_accept_new_requests():
    instance = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=2,
        num_gpu=1,
    )
    await instance.mark_ready(node_id="node-0")

    assert await instance.can_accept_request()

    await instance.mark_preempting()

    assert instance.state == InstanceState.PREEMPTING
    assert not await instance.can_accept_request()


@pytest.mark.asyncio
async def test_mark_ready_does_not_revive_preempting_instance():
    instance = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=1,
        num_gpu=1,
    )

    await instance.mark_preempting()
    marked_ready = await instance.mark_ready(node_id="node-0")

    assert marked_ready is False
    assert instance.state == InstanceState.PREEMPTING
    assert not await instance.can_accept_request()


@pytest.mark.asyncio
async def test_recover_only_revives_preempting_instance():
    instance = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=1,
        num_gpu=1,
    )
    await instance.mark_ready(node_id="node-0")
    await instance.mark_preempting()

    recovered = await instance.mark_recovered()

    assert recovered is True
    assert instance.state == InstanceState.READY
    assert await instance.can_accept_request()


@pytest.mark.asyncio
async def test_recover_does_not_revive_dead_instance():
    instance = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=1,
        num_gpu=1,
    )
    await instance.mark_dead()

    recovered = await instance.mark_recovered()

    assert recovered is False
    assert instance.state == InstanceState.DEAD
    assert not await instance.can_accept_request()


@pytest.mark.asyncio
async def test_busy_instance_can_accept_when_concurrency_has_capacity():
    instance = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=2,
        num_gpu=1,
    )
    await instance.mark_ready(node_id="node-0")
    await instance.add_requests(1)
    instance.state = InstanceState.BUSY

    assert await instance.can_accept_request()


def test_parallel_plan_match_detects_expert_placement_change():
    base_kwargs = {
        "model_name": "tiny-moe",
        "backend": "vllm",
        "tensor_parallel_size": 2,
        "data_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "replica_count": 1,
        "enable_expert_parallel": True,
        "num_gpus": 2,
        "target_nodes": ["node-a", "node-b"],
    }
    left = ParallelPlan(
        **base_kwargs,
        placement_epoch=1,
        expert_placement_plan={
            "expert_placement_available": True,
            "placement_fingerprint": "placement-a",
        },
    )
    same = ParallelPlan(
        **base_kwargs,
        placement_epoch=2,
        expert_placement_plan={
            "expert_placement_available": True,
            "placement_fingerprint": "placement-a",
        },
    )
    changed = ParallelPlan(
        **base_kwargs,
        placement_epoch=2,
        expert_placement_plan={
            "expert_placement_available": True,
            "placement_fingerprint": "placement-b",
        },
    )
    unfingerprinted = ParallelPlan(
        **base_kwargs,
        placement_epoch=2,
        expert_placement_plan={
            "expert_placement_available": True,
            "expert_to_target_rank": {
                "layer:0/expert:1": "replica:0/ep-rank:1",
            },
        },
    )
    no_placement = ParallelPlan(**base_kwargs)

    assert RoundRobinRouter._parallel_plans_match(left, same)
    assert not RoundRobinRouter._parallel_plans_match(left, changed)
    assert not RoundRobinRouter._parallel_plans_match(
        no_placement,
        unfingerprinted,
    )


@pytest.mark.asyncio
async def test_router_marks_matching_node_instances_preempting():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={},
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
    )
    other = InstanceHandle(
        instance_id="instance-other",
        max_queue_length=1,
        num_gpu=0,
    )
    await target.mark_ready(node_id="node-0")
    await other.mark_ready(node_id="node-1")

    router.ready_inference_instances[target.instance_id] = target
    router.ready_inference_instances[other.instance_id] = other

    result = await router.handle_preemption(node_id="node-0")

    assert result["instances"] == ["instance-target"]
    assert target.state == InstanceState.PREEMPTING
    assert other.state == InstanceState.READY
    assert not await target.can_accept_request()
    assert await other.can_accept_request()


@pytest.mark.asyncio
async def test_router_marks_matching_node_instances_dead():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={},
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
    )
    other = InstanceHandle(
        instance_id="instance-other",
        max_queue_length=1,
        num_gpu=0,
    )
    await target.mark_ready(node_id="node-0")
    await other.mark_ready(node_id="node-1")

    router.ready_inference_instances[target.instance_id] = target
    router.ready_inference_instances[other.instance_id] = other

    result = await router.handle_dead(node_id="node-0")

    assert result["instances"] == ["instance-target"]
    assert target.state == InstanceState.DEAD
    assert other.state == InstanceState.READY
    assert not await target.can_accept_request()
    assert await other.can_accept_request()


@pytest.mark.asyncio
async def test_router_recovers_matching_preempting_instances():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={},
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
    )
    other = InstanceHandle(
        instance_id="instance-other",
        max_queue_length=1,
        num_gpu=0,
    )
    await target.mark_ready(node_id="node-0")
    await other.mark_ready(node_id="node-1")
    await target.mark_preempting()

    router.ready_inference_instances[target.instance_id] = target
    router.ready_inference_instances[other.instance_id] = other

    result = await router.handle_recover(node_id="node-0")

    assert result["instances"] == ["instance-target"]
    assert target.state == InstanceState.READY
    assert other.state == InstanceState.READY
    assert await target.can_accept_request()
    assert await other.can_accept_request()


@pytest.mark.asyncio
async def test_router_records_reparallelization_decision(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 2},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_reparallelization": True,
            "reparallelization_config": {
                "model_gpu_requirement": 2,
                "max_tensor_parallel_size": 4,
                "max_pipeline_parallel_size": 2,
                "synthetic_worker_nodes": {
                    "0": {
                        "ray_node_id": "node-0",
                        "address": "10.0.0.1",
                        "free_gpu": 2,
                        "total_gpu": 2,
                        "state": "ready",
                    },
                    "1": {
                        "ray_node_id": "node-1",
                        "address": "10.0.0.2",
                        "free_gpu": 2,
                        "total_gpu": 2,
                        "state": "ready",
                    },
                },
            },
        },
    )

    result = await router.handle_preemption(node_id="0")

    replanning = result["reparallelization"]
    assert replanning["action"] == "reparallelize"
    assert replanning["parallel_plan"]["backend"] == "dummy"
    assert replanning["parallel_plan"]["target_nodes"] == ["1"]

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[-1]["type"] == "reparallelization"
    assert rows[-1]["parallel_plan"] == replanning["parallel_plan"]


@pytest.mark.asyncio
async def test_router_replans_same_node_recreate_only_when_explicit(tmp_path):
    metrics_path = tmp_path / "router-recreate-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_reparallelization": True,
            "reparallelization_config": {
                "model_gpu_requirement": 1,
                "target_replica_gpus": 1,
                "max_tensor_parallel_size": 1,
                "max_pipeline_parallel_size": 1,
                "allow_stop_before_recreate": True,
                "allow_preempting_target_recreate": True,
                "synthetic_worker_nodes": {
                    "0": {
                        "ray_node_id": "node-0",
                        "address": "10.0.0.1",
                        "free_gpu": 1,
                        "total_gpu": 1,
                        "state": "ready",
                    }
                },
            },
        },
    )

    result = await router.handle_preemption(node_id="0")

    replanning = result["reparallelization"]
    assert replanning["action"] == "reparallelize"
    assert replanning["parallel_plan"]["target_nodes"] == ["0"]

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[-1]["type"] == "reparallelization"
    assert rows[-1]["parallel_plan"]["target_nodes"] == ["0"]
    assert rows[-1]["ready_worker_node_count"] == 1


@pytest.mark.asyncio
async def test_router_shutdown_deallocates_preempting_inference_instance():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="vllm",
        backend_config={},
        router_config={},
    )
    scheduler = FakeModelLoadingScheduler()
    router.model_loading_scheduler = scheduler
    backend = FakeShutdownBackend()
    instance = InstanceHandle(
        instance_id="instance-preempting",
        max_queue_length=1,
        num_gpu=1,
        backend_instance=backend,
    )
    await instance.mark_ready(node_id="node-1")
    await instance.mark_preempting()
    router.ready_inference_instances[instance.instance_id] = instance

    deleted = await router.shutdown()

    assert deleted == ["instance-preempting"]
    assert instance.state == InstanceState.DEAD
    assert backend.shutdown_calls == 1
    assert scheduler.deallocations == [
        (
            "test-model",
            "instance-preempting",
            {"num_cpus": 1, "num_gpus": 1},
        )
    ]


@pytest.mark.asyncio
async def test_start_instance_failure_moves_to_failed_and_deallocates(
    monkeypatch,
):
    # A fake scheduler/backend must not query a real, uninitialized Ray GCS.
    monkeypatch.setattr("sllm.utils._alive_ray_nodes", lambda: [
        {"Resources": {"worker_id_node-1": 1, "GPU": 1}}
    ])
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="vllm",
        backend_config={},
        router_config={},
    )
    scheduler = FakeModelLoadingScheduler(node_id="node-1")
    router.model_loading_scheduler = scheduler
    backend = FakeFailingInitBackend()
    monkeypatch.setattr(
        "sllm.routers.roundrobin_router.start_instance",
        FakeStartInstanceRemote(backend),
    )
    instance = InstanceHandle(
        instance_id="instance-starting",
        max_queue_length=1,
        num_gpu=1,
    )
    router.starting_inference_instances[instance.instance_id] = instance

    await router._start_instance(instance.instance_id)

    states = await router.get_instance_states()
    assert instance.instance_id not in router.starting_inference_instances
    assert states[instance.instance_id]["pool"] == "failed"
    assert states[instance.instance_id]["state"] == "dead"
    assert "cuda oom" in states[instance.instance_id]["failure_reason"]
    assert backend.shutdown_calls == 1
    assert scheduler.allocations == [
        ("test-model", "instance-starting", {"num_cpus": 1, "num_gpus": 1})
    ]
    assert scheduler.deallocations == [
        ("test-model", "instance-starting", {"num_cpus": 1, "num_gpus": 1})
    ]


@pytest.mark.asyncio
async def test_stop_backend_kills_ray_actor_when_shutdown_fails(monkeypatch):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="vllm",
        backend_config={},
        router_config={},
    )
    backend = FakeFailingShutdownRayBackend()
    killed = []

    monkeypatch.setattr(
        "sllm.routers.roundrobin_router.ray.kill",
        lambda actor: killed.append(actor),
    )

    with pytest.raises(RuntimeError):
        await router._stop_backend(backend, "shutdown")

    assert killed == [backend]


@pytest.mark.asyncio
async def test_stop_backend_kills_ray_actor_when_shutdown_times_out(monkeypatch):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="vllm",
        backend_config={},
        router_config={"backend_shutdown_timeout_s": 0.01},
    )
    backend = FakeHangingShutdownRayBackend()
    killed = []

    monkeypatch.setattr(
        "sllm.routers.roundrobin_router.ray.kill",
        lambda actor: killed.append(actor),
    )

    await router._stop_backend(backend, "shutdown")

    assert killed == [backend]


@pytest.mark.asyncio
async def test_create_instance_tracks_and_cancels_start_task(monkeypatch):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="dummy",
        backend_config={},
        router_config={"startup_task_cancel_timeout_s": 0.1},
    )
    started = asyncio.Event()

    async def pending_start(instance_id):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(router, "_start_instance", pending_start)

    instance_id = await router._create_instance()
    await started.wait()

    assert instance_id in router.instance_start_tasks

    await router._cancel_start_tasks()

    assert router.instance_start_tasks == {}


@pytest.mark.asyncio
async def test_router_replans_when_capacity_is_added_mid_run(tmp_path):
    metrics_path = tmp_path / "router-add-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_reparallelization": True,
            "reparallelization_config": {
                "model_gpu_requirement": 1,
                "target_replica_gpus": 2,
                "max_tensor_parallel_size": 2,
                "synthetic_worker_nodes": {
                    "node-0": {
                        "free_gpu": 1,
                        "total_gpu": 1,
                        "state": "ready",
                    }
                },
            },
        },
    )

    result = await router.handle_add(
        "node-1", {"free_gpu": 1, "total_gpu": 1}
    )

    replanning = result["reparallelization"]
    assert result["event"] == "add"
    assert result["spot_event_id"].startswith("add-")
    assert replanning["spot_event_id"] == result["spot_event_id"]
    assert replanning["planner_started_at_s"] >= replanning[
        "event_state_marked_at_s"
    ]
    assert replanning["action"] == "reparallelize"
    assert replanning["parallel_plan"]["num_gpus"] == 2
    assert replanning["parallel_plan"]["target_nodes"] == [
        "node-0",
        "node-1",
    ]


@pytest.mark.asyncio
async def test_router_plans_live_context_migration_on_preemption(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_context_migration": True,
            "context_migration_config": {
                "emit_candidate_component_costs": True,
                "target_warmup_cost": 1.0,
                "planner_config": {
                    "cross_node_penalty": 0.0,
                },
            },
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeContextBackend(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
    )
    await source.mark_ready(node_id="node-source")
    await target.mark_ready(node_id="node-target")

    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(node_id="node-source")

    decision = result["context_migration"]
    assert decision["action"] == "migrate"
    assert len(decision["plans"]) == 1
    assert decision["plans"][0]["old_instance_id"] == "instance-source"
    assert decision["plans"][0]["new_instance_id"] == "instance-target"
    assert decision["plans"][0]["reusable_tokens"] == 6
    assert decision["plans"][0]["reusable_context_blocks"] == 2
    assert decision["context_source_count"] == 1
    assert decision["context_target_count"] == 1
    assert decision["candidate_component_costs_enabled"] is True
    assert decision["candidate_component_costs"][
        "request-live-0"
    ]["instance-target"]["kv_migration_cost"] == 3.0

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    context_rows = [
        row for row in rows if row["type"] == "context_migration"
    ]
    assert len(context_rows) == 1
    assert context_rows[0]["action"] == "migrate"
    assert context_rows[0]["migration_plan_count"] == 1
    assert context_rows[0]["selected_target_ids"] == ["instance-target"]
    assert context_rows[0]["selected_plan_kv_migration_cost"] == 3.0
    assert context_rows[0]["selected_plan_expert_dispatch_cost"] == 0.0
    assert context_rows[0]["selected_plan_queue_penalty_cost"] == 0.0
    assert context_rows[0]["context_source_count"] == 1
    assert context_rows[0]["context_target_count"] == 1
    assert context_rows[0]["candidate_component_costs_enabled"] is True
    assert context_rows[0]["candidate_component_costs"][
        "request-live-0"
    ]["instance-target"]["kv_migration_cost"] == 3.0
    assert context_rows[0]["plans"][0]["new_instance_id"] == "instance-target"


@pytest.mark.asyncio
async def test_router_executes_prefix_warmup_on_preemption(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_context_migration": True,
            "enable_kv_cache_migration": True,
            "context_migration_config": {
                "target_warmup_cost": 1.0,
                "planner_config": {
                    "cross_node_penalty": 0.0,
                },
            },
        },
    )
    target_backend = FakeKvTargetBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeKvSourceBackend(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=target_backend,
    )
    await source.mark_ready(node_id="node-source")
    await target.mark_ready(node_id="node-target")

    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(node_id="node-source")

    execution = result["context_migration"]["prefix_warmup"]
    assert execution["action"] == "prefix_warmup"
    assert execution["legacy_action"] == "resume_kv_cache"
    assert execution["operation_kind"] == "prefix_warmup"
    assert execution["true_kv_block_transfer"] is False
    assert execution["attempted"] == 1
    assert execution["succeeded"] == 1
    assert execution["warmed_tokens"] == 4
    assert execution["total_tokens"] == 4
    assert target_backend.resumed_batches == [[[1, 2, 3, 4]]]
    legacy = result["context_migration"]["kv_cache_migration"]
    assert legacy["deprecated_alias"] is True
    assert legacy["operation_kind"] == "prefix_warmup"

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    context_rows = [
        row for row in rows if row["type"] == "context_migration"
    ]
    assert context_rows[-1]["prefix_warmup"]["succeeded"] == 1
    assert context_rows[-1]["prefix_warmup_attempts"] == 1
    assert context_rows[-1]["prefix_warmup_successes"] == 1
    assert context_rows[-1]["prefix_warmup_tokens"] == 4
    assert context_rows[-1]["true_kv_block_transfer"] is False
    assert context_rows[-1]["kv_cache_migration"]["deprecated_alias"] is True


@pytest.mark.asyncio
async def test_router_skips_prefix_warmup_when_placement_epoch_changes(
    tmp_path,
):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_context_migration": True,
            "enable_kv_cache_migration": True,
            "context_migration_config": {
                "target_warmup_cost": 0.0,
                "planner_config": {
                    "cross_node_penalty": 0.0,
                },
            },
        },
    )
    target_backend = FakeChangingPlacementKvTargetBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeKvSourceBackend(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=target_backend,
    )
    await source.mark_ready(node_id="node-source")
    await target.mark_ready(node_id="node-target")

    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(node_id="node-source")

    plan = result["context_migration"]["plans"][0]
    execution = result["context_migration"]["prefix_warmup"]
    assert plan["target_placement_epoch"] == 1
    assert plan["target_expert_placement_fingerprint"] == "placement-a"
    assert execution["attempted"] == 0
    assert execution["succeeded"] == 0
    assert execution["placement_handshake_attempts"] == 1
    assert execution["placement_handshake_successes"] == 0
    assert execution["placement_handshake_failures"] == 1
    assert execution["placement_handshake_stale"] == 1
    assert execution["skipped"][0]["reason"] == "target_placement_changed"
    assert target_backend.resumed_batches == []

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    context_rows = [
        row for row in rows if row["type"] == "context_migration"
    ]
    assert context_rows[-1]["placement_handshake_attempts"] == 1
    assert context_rows[-1]["placement_handshake_successes"] == 0
    assert context_rows[-1]["placement_handshake_failures"] == 1
    assert context_rows[-1]["placement_handshake_stale"] == 1
    assert context_rows[-1]["placement_handshake_reasons"] == [
        "target_placement_changed"
    ]


@pytest.mark.asyncio
async def test_router_derives_target_specific_reuse_from_runtime_prefix(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_context_migration": True,
            "context_migration_config": {"planner_config": {"cross_node_penalty": 0}},
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeContextBackend(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeReusableTargetBackend(),
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(instance_id="instance-source")
    plan = result["context_migration"]["plans"][0]

    assert plan["new_instance_id"] == "instance-target"
    assert plan["reusable_tokens"] == 8
    assert plan["reusable_context_blocks"] == 2


@pytest.mark.asyncio
async def test_router_derives_runtime_reuse_without_explicit_maps(tmp_path):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "enable_context_migration": True,
            "context_migration_config": {"planner_config": {"cross_node_penalty": 0}},
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeContextBackendNoExplicitReuse(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeReusableTargetBackend(),
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(instance_id="instance-source")
    plan = result["context_migration"]["plans"][0]

    assert plan["reusable_tokens"] == 8
    assert plan["reusable_context_blocks"] == 2


@pytest.mark.asyncio
async def test_router_requires_runtime_blocks_for_target_reuse(tmp_path):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "enable_context_migration": True,
            "context_migration_config": {"planner_config": {"cross_node_penalty": 0}},
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeContextBackendNoExplicitReuse(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeReusableTargetBackend(context_blocks=0),
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(instance_id="instance-source")
    plan = result["context_migration"]["plans"][0]

    assert plan["reusable_tokens"] == 0
    assert plan["reusable_context_blocks"] == 0


@pytest.mark.asyncio
async def test_router_rejects_incompatible_runtime_cache_metadata(tmp_path):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "enable_context_migration": True,
            "context_migration_config": {"planner_config": {"cross_node_penalty": 0}},
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeContextBackendNoExplicitReuse(),
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeReusableTargetBackend(
            context_blocks=2,
            cache_fingerprint="cache-b",
        ),
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    result = await router.handle_preemption(instance_id="instance-source")
    plan = result["context_migration"]["plans"][0]

    assert plan["reusable_tokens"] == 0
    assert plan["reusable_context_blocks"] == 0


@pytest.mark.asyncio
async def test_router_uses_runtime_moe_metadata_for_context_migration(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="dummy",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "enable_context_migration": True,
            "context_migration_config": {
                "emit_candidate_component_costs": True,
                "planner_config": {
                    "base_migration_cost": 0.0,
                    "token_transfer_cost": 0.0,
                    "context_block_transfer_cost": 0.0,
                    "cross_node_penalty": 0.0,
                    "enable_moe_expert_locality": True,
                    "expert_dispatch_weight": 10.0,
                },
            },
        },
    )
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeMoeContextBackend(),
    )
    cold_target = InstanceHandle(
        instance_id="instance-cold-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeMoeRuntimeTargetBackend(expert_ids=[3]),
    )
    local_target = InstanceHandle(
        instance_id="instance-local-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeMoeRuntimeTargetBackend(
            expert_ids=[1, 2],
            expert_placement_plan_fingerprint="plan-a",
            expert_placement_snapshot_fingerprint="snapshot-a",
            expert_placement_contract_available=True,
            expert_placement_contract_reason="runtime_not_applied",
        ),
    )
    await source.mark_ready(node_id="node-source")
    await cold_target.mark_ready(node_id="node-cold")
    await local_target.mark_ready(node_id="node-local")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[cold_target.instance_id] = cold_target
    router.ready_inference_instances[local_target.instance_id] = local_target

    result = await router.handle_preemption(instance_id="instance-source")

    plan = result["context_migration"]["plans"][0]
    assert plan["new_instance_id"] == "instance-local-target"
    assert plan["expert_locality_available"] is True
    assert plan["hot_expert_locality_ratio"] == 1.0
    assert plan["expert_dispatch_cost"] == 0.0
    assert plan["target_placement_epoch"] == 1
    assert plan["target_expert_placement_fingerprint"] == "placement-a"
    assert plan["target_expert_placement_plan_fingerprint"] == "plan-a"
    assert (
        plan["target_expert_placement_snapshot_fingerprint"] == "snapshot-a"
    )
    assert plan["target_expert_placement_contract_available"] is True
    assert plan["target_expert_placement_plan_applied"] is False
    assert plan["target_expert_placement_plan_verified"] is False
    assert plan["target_expert_placement_contract_seen_by_runtime"] is False
    assert (
        plan["target_expert_placement_contract_seen_by_all_workers"] is False
    )
    assert plan["target_expert_placement_contract_reason"] == (
        "runtime_not_applied"
    )
    assert plan["target_expert_placement_apply_hook_available"] is False
    assert plan["target_expert_placement_apply_attempted"] is False
    assert plan["target_expert_placement_apply_success"] is False
    assert plan["target_expert_placement_apply_reason"] == (
        "runtime_apply_hook_unavailable"
    )
    assert plan["target_expert_placement_verify_hook_available"] is False
    assert plan["target_expert_placement_verify_attempted"] is False
    assert plan["target_expert_placement_verify_success"] is False
    assert plan["target_expert_placement_verify_reason"] == (
        "runtime_verify_hook_unavailable"
    )
    assert plan["target_placement_source"] == "runtime_fixture"
    assert result["context_migration"][
        "moe_route_histogram_available_count"
    ] == 1
    assert result["context_migration"][
        "moe_target_placement_available_count"
    ] == 2

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    context_rows = [
        row for row in rows if row["type"] == "context_migration"
    ]
    assert context_rows[-1]["moe_route_histogram_available"] is True
    assert context_rows[-1]["moe_route_histogram_source"] == (
        "request_fixture"
    )
    assert context_rows[-1]["moe_route_histogram_kind"] == (
        "request_instrumentation"
    )
    assert context_rows[-1]["moe_hot_expert_locality_ratio"] == 1.0
    assert context_rows[-1]["selected_plan_target_placement_epochs"] == [
        "1"
    ]
    assert context_rows[-1][
        "selected_plan_target_expert_placement_fingerprints"
    ] == ["placement-a"]
    assert context_rows[-1][
        "selected_plan_target_expert_placement_plan_fingerprints"
    ] == ["plan-a"]
    assert context_rows[-1][
        "selected_plan_target_expert_placement_snapshot_fingerprints"
    ] == ["snapshot-a"]
    assert context_rows[-1][
        "selected_plan_target_expert_placement_contract_available_count"
    ] == 1
    assert context_rows[-1][
        "selected_plan_target_expert_placement_plan_applied_count"
    ] == 0
    assert context_rows[-1][
        "selected_plan_target_expert_placement_plan_verified_count"
    ] == 0
    assert context_rows[-1][
        "selected_plan_target_expert_placement_contract_reasons"
    ] == ["runtime_not_applied"]


@pytest.mark.asyncio
async def test_router_runtime_status_keeps_expert_contract_seen_fields():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={},
    )
    target = InstanceHandle(
        instance_id="instance-runtime-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeMoeRuntimeTargetBackend(
            expert_ids=[1],
            expert_placement_contract_available=True,
            expert_placement_contract_seen_by_runtime=True,
            expert_placement_contract_seen_by_all_workers=True,
            expert_placement_contract_seen_worker_count=1,
            expert_placement_contract_seen_worker_total=1,
            expert_placement_runtime_verification_level=(
                "contract_seen_only"
            ),
            expert_placement_runtime_capability_reason=(
                "vllm_live_ep_rank_remap_not_supported"
            ),
            expert_placement_contract_reason=(
                "physical_expert_placement_migration_not_supported"
            ),
        ),
    )
    deployment = VllmDeployment(
        plan=ParallelPlan(
            model_name="test-model",
            backend="vllm",
            tensor_parallel_size=1,
            data_parallel_size=1,
        ),
        instances={target.instance_id: target},
    )

    original_get_runtime_metadata = target.backend_instance.get_runtime_metadata

    async def get_runtime_metadata_with_actual_placement(**kwargs):
        metadata = await original_get_runtime_metadata(**kwargs)
        metadata["runtime_expert_placement_available"] = True
        metadata["runtime_expert_placement_worker_count"] = 1
        metadata["runtime_expert_placement_shard_count"] = 1
        metadata["runtime_expert_placement_shards"] = {
            "layer:0/expert:1": {"rank_id": "replica:0/ep-rank:0"}
        }
        return metadata

    target.backend_instance.get_runtime_metadata = (
        get_runtime_metadata_with_actual_placement
    )

    status = await router._deployment_expert_placement_runtime_status(
        deployment
    )

    assert status["metadata_count"] == 1
    assert status["contract_seen_count"] == 1
    assert status["contract_seen_all_workers_count"] == 1
    assert status["contract_seen_worker_count"] == 1
    assert status["contract_seen_worker_total"] == 1
    assert status["physical_weight_migration_count"] == 0
    assert status["verification_levels"] == "contract_seen_only"
    assert status["verified_placement_count"] == 0
    assert status["can_verify_physical_placement_count"] == 0
    assert status["can_remap_live_ep_rank_count"] == 0
    assert status["can_measure_all_to_all_count"] == 0
    assert status["runtime_expert_placement_available_count"] == 1
    assert status["runtime_expert_placement_worker_count"] == 1
    assert status["runtime_expert_placement_shard_count"] == 1
    assert status["capability_reasons"] == (
        "vllm_live_ep_rank_remap_not_supported"
    )


@pytest.mark.asyncio
async def test_reparallelization_runtime_metadata_uses_ready_actor_after_stale_match():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={"enable_reparallelization": True},
    )
    stale_match = InstanceHandle(
        instance_id="instance-replan",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=None,
    )
    ready = InstanceHandle(
        instance_id="instance-replan",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=FakeMoeRuntimeTargetBackend(expert_ids=[0, 1]),
    )
    await ready.mark_ready(node_id="node-a")
    router.ready_inference_instances[ready.instance_id] = ready

    metadata = await router._reparallelization_runtime_metadata_snapshot(
        [stale_match]
    )

    profile = metadata["model_resource_profile"]
    assert profile["placement_source"] == "runtime_fixture"
    assert profile["expert_placement_available"] is True
    assert profile["expert_placement_snapshot"] == {
        "layer:0/expert:0": {"rank_id": "rank-0"},
        "layer:0/expert:1": {"rank_id": "rank-1"},
    }


@pytest.mark.asyncio
async def test_first_replan_remaps_ready_vllm_actor_in_place(monkeypatch):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 2},
        backend="vllm",
        backend_config={
            "tensor_parallel_size": 2,
            "data_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "enable_expert_parallel": True,
        },
        router_config={"enable_reparallelization": True},
    )
    applied_plans = []

    class ApplyHook:
        async def remote(self, *, expert_placement_plan):
            applied_plans.append(expert_placement_plan)
            return {"success": True}

    class Backend:
        apply_expert_placement_plan = ApplyHook()

    ready = InstanceHandle(
        instance_id="instance-0",
        max_queue_length=1,
        num_gpu=2,
        node_id="0",
        backend_instance=Backend(),
    )
    await ready.mark_ready(node_id="0")
    router.ready_inference_instances[ready.instance_id] = ready
    router.model_loading_scheduler = object()
    plan = ParallelPlan(
        model_name="test-model",
        backend="vllm",
        tensor_parallel_size=2,
        data_parallel_size=1,
        enable_expert_parallel=True,
        num_gpus=2,
        target_nodes=["0"],
        expert_placement_plan={
            "placement_fingerprint": "new-placement",
            "live_expert_remap": True,
            "allow_active_requests": True,
        },
    )

    async def worker_nodes():
        return {"0": {"free_gpu": 2, "total_gpu": 4, "state": "ready"}}

    async def runtime_metadata(_matches):
        return {}

    async def runtime_status(_deployment):
        return {"metadata_count": 1, "active_request_remap_count": 1}

    router._snapshot_reparallelization_worker_nodes = worker_nodes
    router._reparallelization_runtime_metadata_snapshot = runtime_metadata
    router._deployment_expert_placement_runtime_status = runtime_status
    monkeypatch.setattr(
        "sllm.routers.roundrobin_router.plan_dynamic_reparallelization",
        lambda **_kwargs: {
            "action": "reparallelize",
            "parallel_plan": plan.to_dict(),
        },
    )

    decision = await router._replan_after_spot_event(
        event="add",
        node_id="0",
        instance_id=None,
        matches=[],
        worker_node_updates={"0": {"free_gpu": 2, "total_gpu": 4}},
    )

    assert len(applied_plans) == 1
    assert decision["execution"]["status"] == "applied"
    assert decision["execution"]["reparallelization_execution_model"] == (
        "in_place_expert_remap"
    )
    assert router.ready_inference_instances[ready.instance_id] is ready
    assert ready.state == InstanceState.READY


@pytest.mark.asyncio
async def test_router_stateful_restore_end_to_end_records_no_fallback(tmp_path):
    metrics_path = tmp_path / "router-metrics.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "recovery_policy": "stateful_recovery",
            "max_retries": 1,
        },
    )
    source_backend = FakeRouterRestoreBackend(source=True)
    target_backend = FakeRouterRestoreBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=source_backend,
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=target_backend,
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    allocations = iter([source, target])

    async def allocate():
        instance = next(allocations)
        return instance.instance_id, instance

    router._allocate_instance_for_request = allocate
    router.running = True
    result = await router.inference(
        {"request_id": "req-router-restore", "max_tokens": 2}, "generate"
    )

    assert result.get("usage", {}).get("completion_tokens") == 2, result
    assert target_backend.restore_calls == 1
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    request_row = next(row for row in rows if row["type"] == "request")
    assert request_row["state_restore_attempts"] == 1
    assert request_row["state_restore_successes"] == 1
    assert request_row["state_restore_fallback"] is False
    assert request_row["supports_state_restore"] is True
    assert request_row["state_kind"] == "vllm_kv_snapshot"
    assert request_row["state_restored_blocks"] == 1


@pytest.mark.asyncio
async def test_router_planner_reserves_compatible_target_before_state_restore(
    tmp_path,
):
    metrics_path = tmp_path / "planner-state-recovery.jsonl"
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={
            "metrics_path": str(metrics_path),
            "recovery_policy": "stateful_recovery",
            "max_retries": 1,
            "enable_stateful_target_planner": True,
        },
    )
    source_backend = FakeRouterRestoreBackend(source=True)
    target_backend = FakeRouterRestoreBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=source_backend,
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=target_backend,
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    allocations = iter([source])

    async def allocate_source_only():
        try:
            instance = next(allocations)
        except StopIteration as exc:
            raise AssertionError(
                "stateful recovery fell back to round-robin allocation"
            ) from exc
        return instance.instance_id, instance

    router._allocate_instance_for_request = allocate_source_only
    router.running = True
    result = await router.inference(
        {"request_id": "req-planner-restore", "max_tokens": 2},
        "generate",
    )

    assert result.get("usage", {}).get("completion_tokens") == 2, result
    assert target_backend.restore_calls == 1
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
    ]
    state_row = next(row for row in rows if row["type"] == "state_recovery")
    assert state_row["target_instance_id"] == "instance-target"
    assert state_row["reason"] == (
        "planner_selected_compatible_ready_target"
    )


@pytest.mark.asyncio
async def test_router_uses_embedded_preempted_inference_state(tmp_path):
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm",
        backend_config={},
        router_config={
            "recovery_policy": "stateful_recovery",
            "max_retries": 1,
        },
    )
    source_backend = FakeRouterEmbeddedStateBackend(source=True)
    target_backend = FakeRouterRestoreBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=source_backend,
    )
    target = InstanceHandle(
        instance_id="instance-target",
        max_queue_length=1,
        num_gpu=0,
        backend_instance=target_backend,
    )
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances[source.instance_id] = source
    router.ready_inference_instances[target.instance_id] = target

    allocations = iter([source, target])

    async def allocate():
        instance = next(allocations)
        return instance.instance_id, instance

    router._allocate_instance_for_request = allocate
    router.running = True
    result = await router.inference(
        {"request_id": "req-router-embedded-state", "max_tokens": 2},
        "generate",
    )

    assert result.get("usage", {}).get("completion_tokens") == 2, result
    assert source_backend.export_calls == 0
    assert target_backend.restore_calls == 1


@pytest.mark.asyncio
async def test_replan_snapshots_and_aborts_inflight_request():
    router = RoundRobinRouter(
        model_name="test-model",
        resource_requirements={"num_cpus": 1, "num_gpus": 1},
        backend="vllm",
        backend_config={},
        router_config={},
    )
    backend = FakeReparallelizationBackend()
    source = InstanceHandle(
        instance_id="instance-source",
        max_queue_length=1,
        num_gpu=1,
        node_id="node-source",
        backend_instance=backend,
    )
    await source.mark_ready(node_id="node-source")
    await router._track_inflight_request(
        "req-migrate",
        {"request_id": "req-migrate", "max_tokens": 8},
        "generate",
        source,
    )
    plan = ParallelPlan(
        model_name="test-model",
        backend="vllm",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        num_replicas=1,
        num_gpus=1,
        target_nodes=["node-target"],
    )
    deployment = VllmDeployment(
        plan=plan,
        instances={source.instance_id: source},
    )

    summary = await router._prepare_reparallelization_requests(deployment)

    assert summary["migratable"] == 1
    assert summary["state_exported"] == 1
    assert backend.abort_calls == [("req-migrate", "reparallelization")]


def native_router(config=None):
    return RoundRobinRouter(
        model_name="test-model", resource_requirements={"num_cpus": 1, "num_gpus": 0},
        backend="vllm", backend_config={},
        router_config={"recovery_policy": "stateful_recovery",
                       "require_native_kv_restore": True, **(config or {})},
    )


@pytest.mark.asyncio
async def test_native_mode_does_not_abort_unsupported_cross_worker_snapshot():
    router = native_router({"reparallelization_config": {"require_free_gpu_overlap": True}})
    backend = FakeReparallelizationBackend()
    source = InstanceHandle(instance_id="source", max_queue_length=1, num_gpu=1,
                            node_id="source-node", backend_instance=backend)
    await source.mark_ready(node_id="source-node")
    await router._track_inflight_request("r", {"request_id": "r"}, "generate", source)
    deployment = VllmDeployment(plan=ParallelPlan(
        model_name="test-model", backend="vllm", tensor_parallel_size=1,
        pipeline_parallel_size=1, data_parallel_size=1, num_replicas=1,
        num_gpus=1, target_nodes=["source-node"]), instances={"source": source})
    with pytest.raises(NativeKVRecoveryError, match="cross_node_kv_restore_not_validated"):
        await router._prepare_reparallelization_requests(deployment)
    assert backend.export_calls == 1
    assert backend.abort_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("restore_result", [
    {"restored": False, "reason": "cross_node_restore_unsupported"},
    {"restored": True, "restored_blocks": 0},
    {"staged": True, "expected_blocks": 0},
])
async def test_native_restore_failure_does_not_become_token_replay(restore_result):
    router = native_router()
    target = InstanceHandle(instance_id="target", max_queue_length=1, num_gpu=0,
                            backend_instance=FakeRouterRestoreBackend())
    state = InferenceState.from_dict(await target.backend_instance.export_inference_state())
    async def restore(*args):
        return restore_result
    router._restore_inference_state = restore
    with pytest.raises(NativeKVRecoveryError):
        await router._prepare_stateful_recovery("r", "source", target, state, {"max_tokens": 8})


@pytest.mark.asyncio
async def test_native_source_is_not_released_when_failed_request_disappears(tmp_path):
    router = native_router({"metrics_path": str(tmp_path / "metrics.jsonl")})
    router.vllm_deployment_adapter = type("Adapter", (), {
        "last_request_migration": {"request_ids": ["r"]}})()
    plan = ParallelPlan(model_name="test-model", backend="vllm", tensor_parallel_size=1,
                        pipeline_parallel_size=1, data_parallel_size=1, num_replicas=1,
                        num_gpus=1, target_nodes=["source-node"])
    source = InstanceHandle(instance_id="source", max_queue_length=1, num_gpu=1)
    deployment = VllmDeployment(plan=plan, instances={"source": source})
    with pytest.raises(NativeKVRecoveryError, match="receipt_missing"):
        await router._wait_for_reparallelization_requests(deployment, 1)
    router.native_kv_receipts["r"] = {"request_id": "r"}
    await router._wait_for_reparallelization_requests(deployment, 1)
    assert router.native_kv_receipts == {}
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows[-1]["type"] == "native_kv_source_release_authorized"
    assert rows[-1]["source_instance_ids"] == ["source"]


@pytest.mark.asyncio
async def test_native_request_carries_full_committed_output_boundary():
    router = native_router()
    state = InferenceState.from_dict({"tokens": [10, 11, 20, 21], "completed_tokens": 2})
    request = router._build_stateful_restore_request({"max_tokens": 4}, state)
    assert request["max_tokens"] == 2
    assert request["_spotserve_committed_output_tokens"] == [20, 21]
    assert request["_spotserve_original_prompt_tokens"] == 2
    state = replace(state, completed_tokens=5)
    with pytest.raises(NativeKVRecoveryError, match="committed_output_exceeds"):
        router._build_stateful_restore_request({"max_tokens": 4}, state)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached_tokens", [0, 3])
async def test_native_inference_requires_actual_cached_prefix_receipt(tmp_path, cached_tokens):
    router = native_router({"max_retries": 1, "metrics_path": str(tmp_path / "metrics.jsonl")})
    class Target(FakeRouterRestoreBackend):
        async def generate(self, request_data):
            return {"usage": {"completion_tokens": 2}, "choices": [],
                    "_spotserve_kv_restore": {"restored": cached_tokens > 0,
                    "restored_blocks": 1 if cached_tokens else 0, "cached_tokens": cached_tokens}}
    source = InstanceHandle(instance_id="source", max_queue_length=1, num_gpu=0,
                            backend_instance=FakeRouterRestoreBackend(source=True))
    target = InstanceHandle(instance_id="target", max_queue_length=1, num_gpu=0,
                            backend_instance=Target())
    await source.mark_ready(node_id="node-shared")
    await target.mark_ready(node_id="node-shared")
    router.ready_inference_instances.update(source=source, target=target)
    allocations = iter([source, target])
    async def allocate():
        instance = next(allocations)
        return instance.instance_id, instance
    router._allocate_instance_for_request = allocate
    router.running = True
    result = await router.inference({"request_id": "r", "max_tokens": 8}, "generate")
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    requests = [row for row in rows if row["type"] == "request"]
    assert len(requests) == 1
    if cached_tokens:
        assert not result.get("error")
        receipt = router.native_kv_receipts["r"]
        assert receipt["source_instance_id"] == "source"
        assert receipt["target_instance_id"] == "target"
        assert receipt["cached_tokens"] == 3
        assert requests[0]["success"] is True
    else:
        assert result.get("error")
        assert not router.native_kv_receipts
        assert requests[0]["success"] is False
