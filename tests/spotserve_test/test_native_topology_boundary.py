"""CPU diagnosis of the remaining serving-topology boundary, not a resize fix.

Execute pinned vLLM methods with lifecycle/network test doubles. The current
resident planner deliberately rejects these transitions; do not bypass it or
the source fence based on these diagnostic tests.
"""

import ast
import asyncio
import os
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace as NS
import sys
import unittest
from unittest.mock import patch

from sllm.spot.context_fence_adapter import SourceContextFence
from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import core_fence_control, guard_core_utility
from test_context_fence import make_core


def pinned_method(filename, class_name, method_name, namespace):
    root = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"])
    tree = ast.parse((root / filename).read_text())
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  and node.name == method_name)
    prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[prefix, method], type_ignores=[]))
    exec(compile(module, str(root / filename), "exec"), namespace)
    return namespace[method_name]


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM sources")
class NativeTopologyBoundaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_client_removes_engine_identity_before_failed_core_ack(self):
        # The patched native utility guard rejects reinitialize while frozen.
        # Calling the old frontend scale method nevertheless changes its local
        # identity list BEFORE that rejection is awaited. It is not a rollback
        # transaction and must not be used as the retained serving transition.
        core = make_core()
        core_fence_control(core, ("freeze", "tx"))
        before = [rank.to_bytes(2, "little") for rank in range(4)]
        client = NS(core_engines=list(before), vllm_config=NS(parallel_config=NS(
            data_parallel_size=4, data_parallel_master_ip="test-only-no-socket")))
        seen = []

        async def call(method, request, *, engine):
            seen.append((engine, list(client.core_engines)))
            guard_core_utility(core, method)

        client._call_utility_async = call
        namespace = {"asyncio": asyncio, "get_open_port": lambda: 27123,
                     "ReconfigureDistributedRequest": lambda **kwargs: NS(**kwargs),
                     "ReconfigureRankType": NS(KEEP_CURRENT_RANK=-1, SHUTDOWN_CURRENT_RANK=-2)}
        shrink = pinned_method("core_client.py", "DPLBAsyncMPClient", "_scale_down_elastic_ep", namespace)
        with self.assertRaisesRegex(ModelContextError, "mutating_utility_blocked"):
            await shrink(client, 4, 3)
        self.assertEqual(client.core_engines, before[:3])
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(identities == before[:3] for _, identities in seen))
        self.assertEqual(client.vllm_config.parallel_config.data_parallel_size, 4)

    async def test_legacy_core_calls_shutdown_before_new_group_and_worker_reinitialization(self):
        events = []
        shutdown = pinned_method("core.py", "EngineCore", "shutdown", {})
        namespace = {
            "stateless_destroy_torch_distributed_process_group": lambda group: events.append("destroy_old_dp"),
            "ReconfigureRankType": NS(KEEP_CURRENT_RANK=-1, SHUTDOWN_CURRENT_RANK=-2),
            "logger": NS(info=lambda *args: None),
        }
        reinitialize = pinned_method("core.py", "DPEngineCoreProc", "reinitialize_distributed", namespace)

        def create_group():
            events.append("create_new_dp")
            return object()

        config = NS(data_parallel_size=4, data_parallel_rank=0,
                    data_parallel_rank_local=0, stateless_init_dp_group=create_group)
        core = NS(dp_group=object(), vllm_config=NS(parallel_config=config),
                  structured_output_manager=NS(clear_backend=lambda: events.append("clear_structured_backend")),
                  model_executor=NS(shutdown=lambda: events.append("executor_shutdown"),
                                    reinitialize_distributed=lambda request: events.append("worker_reinitialize")),
                  scheduler=NS(shutdown=lambda: events.append("scheduler_shutdown")))
        # Execute the actual base shutdown body, without pretending its
        # scheduler/executor callbacks are safe for retained source state.
        core.shutdown = MethodType(shutdown, core)
        request = NS(new_data_parallel_size=3, new_data_parallel_rank=-1,
                     new_data_parallel_rank_local=-1,
                     new_data_parallel_master_ip="test-only-no-socket",
                     new_data_parallel_master_port=27123)
        reinitialize(core, request)
        self.assertEqual(events, ["destroy_old_dp", "clear_structured_backend", "executor_shutdown",
                                  "scheduler_shutdown", "create_new_dp", "worker_reinitialize"])

    async def test_worker_native_elastic_shrink_requires_eplb_state(self):
        method = pinned_method("gpu_worker.py", "Worker", "_eplb_before_scale_down", {})
        module = ModuleType("vllm.distributed.parallel_state")
        module.get_ep_group = lambda: NS(rank=1)
        # Rank 1 avoids logger-only branches; missing EPLB must fail before
        # entering CUDA or any collective. The r11 path has EPLB disabled.
        with patch.dict(sys.modules, {module.__name__: module}):
            with self.assertRaises(AssertionError):
                method(NS(model_runner=NS(eplb_state=None)), 4, 3)

    async def test_changing_parallel_size_does_not_change_engine_control_group(self):
        seen = []
        method = pinned_method("core.py", "DPEngineCoreProc", "_has_global_unfinished_reqs", {
            "ParallelConfig": NS(has_unfinished_dp=lambda group, unfinished:
                                 seen.append(group) or unfinished)})
        original = object()
        core = NS(dp_group=original, step_counter=31,
                  vllm_config=NS(parallel_config=NS(data_parallel_size=3)))
        self.assertFalse(method(core, False))
        self.assertEqual(seen, [original])

    async def test_current_source_resume_contract_cannot_be_relabelled_as_three_core_resize(self):
        client = NS(client_count=1, engine_ranks_managed=list(range(3)),
                    core_engines=[rank.to_bytes(2, "little") for rank in range(3)])
        fence = SourceContextFence(client, "tx")
        with self.assertRaisesRegex(ModelContextError, "all_four_cores"):
            fence._scope()


if __name__ == "__main__":
    unittest.main()
