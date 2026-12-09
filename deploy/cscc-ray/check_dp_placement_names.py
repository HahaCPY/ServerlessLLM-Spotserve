#!/usr/bin/env python3
"""CPU-only regression of installed vLLM DP allocation methods with mocked Ray.

This executes the real create/add/scale-down/close methods extracted by AST.
It does not start Ray, import the vLLM engine, allocate GPUs, or load a model.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import json
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
import uuid


class RayRegistry:
    """Small deterministic resource/name registry, not a Ray runtime."""

    def __init__(self):
        self.resources = {
            f"node-{i}": {"GPU": 1.0, f"node:10.0.0.{i}": 1.0}
            for i in range(1, 7)
        }
        self.groups = {}
        self.history = []
        self.killed = []

    def available(self):
        return copy.deepcopy(self.resources)

    def total(self):
        return {key: {**row, "GPU": 1.0} for key, row in self.resources.items()}

    def nodes(self):
        return [
            SimpleNamespace(node_id=f"node-{i}", node_ip=f"10.0.0.{i}")
            for i in range(1, 7)
        ]

    def create(self, *, name, strategy, bundles):
        if name in self.groups:
            raise ValueError(f"placement group name already exists: {name}")
        allocations = []
        snapshot = self.available()
        for bundle in bundles:
            amount = bundle.get("GPU", 0)
            if not amount:
                continue
            node_keys = [key for key in bundle if key.startswith("node:")]
            candidates = [
                key for key, row in snapshot.items()
                if row["GPU"] >= amount
                and all(node_key in row for node_key in node_keys)
            ]
            if not candidates:
                raise ValueError("mock Ray has insufficient resources")
            node = candidates[0]
            snapshot[node]["GPU"] -= amount
            allocations.append((node, amount))
        self.resources = snapshot
        group = SimpleNamespace(
            name=name, bundle_specs=bundles, allocations=allocations
        )
        self.groups[name] = group
        self.history.append(group)
        return group

    def remove(self, group):
        assert self.groups.get(group.name) is group, "wrong or stale PG handle"
        del self.groups[group.name]
        for node, amount in group.allocations:
            self.resources[node]["GPU"] += amount

    def modules(self):
        ray = ModuleType("ray")
        ray.__path__ = []
        util = ModuleType("ray.util")
        util.__path__ = []
        state = ModuleType("ray._private.state")
        private = ModuleType("ray._private")
        private.__path__ = []
        util_state = ModuleType("ray.util.state")
        util.placement_group = self.create
        util.remove_placement_group = self.remove
        util_state.list_nodes = self.nodes
        state.available_resources_per_node = self.available
        state.total_resources_per_node = self.total
        ray.util = util
        ray._private = private
        ray.kill = self.killed.append
        return {
            "ray": ray, "ray.util": util, "ray.util.state": util_state,
            "ray._private": private, "ray._private.state": state,
        }


def check_source(source: str) -> dict:
    tree = ast.parse(source)
    manager = copy.deepcopy(next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "CoreEngineActorManager"
    ))
    wanted = {
        "create_dp_placement_groups", "add_dp_placement_groups",
        "scale_down_elastic_ep", "close",
    }
    manager.body = [
        node for node in manager.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert {node.name for node in manager.body} == wanted
    module = ast.Module(body=[
        ast.ImportFrom(module="__future__", names=[
            ast.alias(name="annotations")
        ], level=0), manager,
    ], type_ignores=[])
    envs = SimpleNamespace(
        VLLM_RAY_DP_PACK_STRATEGY="fill", VLLM_RAY_DP_PLACEMENT_NODE_IPS=""
    )
    namespace = {
        "envs": envs,
        "current_platform": SimpleNamespace(ray_device_key="GPU"),
        "logger": logging.getLogger(__name__),
    }
    if any(
        isinstance(node, ast.Import)
        and any(alias.name == "uuid" and alias.asname in (None, "uuid") for alias in node.names)
        for node in tree.body
    ):
        namespace["uuid"] = uuid
    exec(compile(ast.fix_missing_locations(module), "<vllm-dp-methods>", "exec"), namespace)
    cls = namespace["CoreEngineActorManager"]
    registry = RayRegistry()

    def config(master):
        return SimpleNamespace(parallel_config=SimpleNamespace(
            data_parallel_master_ip=f"10.0.0.{master}",
            data_parallel_size=2, data_parallel_size_local=1,
            world_size=1, all2all_backend="allgather_reducescatter",
        ))

    def create(master):
        envs.VLLM_RAY_DP_PLACEMENT_NODE_IPS = f"10.0.0.{master},10.0.0.{master + 1}"
        groups, _ = cls.create_dp_placement_groups(config(master))
        assert len(groups) == 2
        allocated = {node for group in groups for node, _ in group.allocations}
        assert allocated == {f"node-{master}", f"node-{master + 1}"}
        return groups

    def owner(groups, prefix):
        instance = cls.__new__(cls)
        instance.created_placement_groups = list(groups)
        instance.local_engine_actors = [prefix + "0"]
        instance.remote_engine_actors = [prefix + "1"]
        instance.placement_group_is_local = [True, False]
        return instance

    with patch.dict(sys.modules, registry.modules()):
        a = owner(create(1), "a")
        b = owner(create(3), "b")
        legacy = registry.create(name="dp_rank_0", strategy="PACK", bundles=[])
        for instance, master, prefix in [(a, 1, "a"), (b, 3, "b")]:
            added, _ = cls.add_dp_placement_groups(config(master), 3)
            assert len(added) == 1
            instance.created_placement_groups.extend(added)
            instance.remote_engine_actors.append(prefix + "2")
            instance.placement_group_is_local.append(False)

        removed_name = a.created_placement_groups[-1].name
        a.scale_down_elastic_ep(3, 2)
        assert removed_name not in registry.groups
        added, _ = cls.add_dp_placement_groups(config(1), 3)
        assert len(added) == 1 and added[0].name != removed_name
        a.created_placement_groups.extend(added)
        a.remote_engine_actors.append("a2-retry")
        a.placement_group_is_local.append(False)

        b_names = {group.name for group in b.created_placement_groups}
        a.close()
        assert set(registry.groups) == b_names | {legacy.name}
        assert not any(actor.startswith("b") for actor in registry.killed)
        retry = owner(create(1), "retry")
        retry.close()
        b.close()
        assert set(registry.groups) == {legacy.name}
        registry.remove(legacy)
        assert all(row["GPU"] == 1 for row in registry.resources.values())

    names = [group.name for group in registry.history if group is not legacy]
    assert len(names) == len(set(names)) == 9
    return {
        "status": "passed",
        "scope": "real_vllm_methods_with_mocked_ray_no_gpu",
        "checks": [
            "two_ep2_engines", "reserved_worker_selection",
            "two_elastic_scale_ups", "scale_down_and_rank_reuse",
            "owner_only_cleanup", "legacy_name_isolation", "startup_retry",
        ],
        "unique_dp_group_names": len(names),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utils-source", type=Path)
    args = parser.parse_args()
    source_path = args.utils_source
    if source_path is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise RuntimeError("vllm package not found")
        source_path = Path(spec.origin).parent / "v1/engine/utils.py"
    result = check_source(source_path.read_text(encoding="utf-8"))
    result["utils_source"] = str(source_path)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
