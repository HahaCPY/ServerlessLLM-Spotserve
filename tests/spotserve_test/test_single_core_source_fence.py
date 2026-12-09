"""CPU contracts for a separate single-core source fence, not a KV handoff."""

import asyncio
import ast
import copy
import importlib.util
import logging
import os
from pathlib import Path
import queue
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest

from sllm.spot.model_context import ModelContextError
from sllm.vllm_single_core_fence import (
    SingleCoreSourceFence, capabilities, defer_message, fenced_add, freeze_source,
    frozen, guard_utility, prepare_resume, resume_source, source_state,
)
from test_context_fence import Kind, make_core


def single_core():
    core = make_core()
    del core.dp_group
    core.has_coordinator, core.client_count, core.engines_running = False, 1, False
    core.vllm_config.parallel_config.data_parallel_size = 1
    return core


class CoreContracts(unittest.TestCase):
    def test_freeze_preserves_request_KV_metadata_and_requires_prepared_resume(self):
        core = single_core()
        requests = core.scheduler.requests
        row = freeze_source(core, "tx")
        self.assertTrue(frozen(core))
        self.assertIs(core.scheduler.requests, requests)
        self.assertEqual(row["source_snapshot"]["requests"][0]["kv_block_ids"], [[7, 8]])
        self.assertFalse(row["target_owned_kv_ack"])
        with self.assertRaisesRegex(ModelContextError, "requires_prepare"):
            resume_source(core, "tx")
        self.assertEqual(prepare_resume(core, "tx")["status"], "resume_prepared")
        self.assertEqual(resume_source(core, "tx")["status"], "resumed")
        self.assertFalse(frozen(core))
        self.assertFalse(source_state(core, "tx")["formal_ready"])

    def test_existing_DP4_contract_is_not_silently_relaxed(self):
        for changed in ("dp", "group", "coordinator", "connector", "sampling"):
            core = single_core()
            if changed == "dp":
                core.vllm_config.parallel_config.data_parallel_size = 4
            elif changed == "group":
                core.dp_group = object()
            elif changed == "coordinator":
                core.has_coordinator = True
            elif changed == "connector":
                core.scheduler.get_kv_connector = lambda: object()
            else:
                core.scheduler.requests["request"].sampling_params.temperature = 1
            with self.subTest(changed=changed), self.assertRaises(ModelContextError):
                freeze_source(core, "tx")
            self.assertFalse(frozen(core))

    def test_transaction_replay_and_wrong_owner_rejected(self):
        core = single_core()
        freeze_source(core, "tx")
        self.assertEqual(freeze_source(core, "tx")["status"], "frozen")
        with self.assertRaisesRegex(ModelContextError, "transaction_mismatch"):
            freeze_source(core, "other")
        prepare_resume(core, "tx")
        resume_source(core, "tx")
        with self.assertRaisesRegex(ModelContextError, "transaction_replayed"):
            freeze_source(core, "tx")

    def test_metadata_mutation_blocks_resume_and_does_not_release(self):
        core = single_core()
        freeze_source(core, "tx")
        core.scheduler.requests["request"].num_computed_tokens -= 1
        with self.assertRaisesRegex(ModelContextError, "metadata_changed"):
            prepare_resume(core, "tx")
        self.assertTrue(frozen(core))

    def test_add_and_abort_deferred_and_mutating_utility_rejected(self):
        core = single_core()
        freeze_source(core, "tx")
        for kind in (Kind.ADD, Kind.ABORT):
            self.assertTrue(defer_message(core, kind, "payload", Kind))
        for method in ("collective_rpc", "reinitialize_distributed", "sleep", "reset_prefix_cache"):
            with self.assertRaisesRegex(ModelContextError, "mutating_utility_blocked"):
                guard_utility(core, method)
        prepare_resume(core, "tx")
        resume_source(core, "tx")
        self.assertEqual(core.delivered, [(Kind.ADD, "payload"), (Kind.ABORT, "payload")])

    def test_deferred_replay_failure_does_not_leave_source_stepping(self):
        core = single_core()
        freeze_source(core, "tx")
        defer_message(core, Kind.ADD, "payload", Kind)
        prepare_resume(core, "tx")
        def failed(*args):
            raise RuntimeError("injected_replay_failure")
        core._handle_client_request = failed
        with self.assertRaisesRegex(RuntimeError, "injected"):
            resume_source(core, "tx")
        self.assertTrue(frozen(core))
        with self.assertRaisesRegex(ModelContextError, "replay_failed"):
            source_state(core, "tx")


class ClientContracts(unittest.IsolatedAsyncioTestCase):
    def client(self, *, lose=None):
        self.core = single_core()
        client = NS(client_count=1, engine_ranks_managed=[0], core_engine=b"0", core_engines=[b"0"],
                    vllm_config=self.core.vllm_config)
        methods = {"get_single_core_context_capabilities": capabilities,
                   "freeze_single_core_source": freeze_source,
                   "get_single_core_source_state": source_state,
                   "prepare_single_core_source_resume": prepare_resume,
                   "resume_single_core_source": resume_source}

        async def rpc(method, *args):
            row = methods[method](self.core, *args)
            if method == lose:
                raise TimeoutError("injected_lost_reply")
            return row

        client.call_utility_async = rpc
        client._spotserve_single_core_add_unfenced = lambda request: asyncio.sleep(0, result=request)
        return client

    async def test_admission_blocks_until_source_resume(self):
        client = self.client()
        fence = SingleCoreSourceFence(client, "tx")
        await fence.pause()
        pending = asyncio.create_task(fenced_add(client, "new-request"))
        await asyncio.sleep(.01)
        self.assertFalse(pending.done())
        self.assertEqual((await fence.inspect())["status"], "frozen")
        await fence.resume_source()
        self.assertEqual(await pending, "new-request")

    async def test_lost_freeze_receipt_keeps_both_sides_closed(self):
        client = self.client(lose="freeze_single_core_source")
        fence = SingleCoreSourceFence(client, "tx")
        with self.assertRaises(TimeoutError):
            await fence.pause()
        self.assertTrue(frozen(self.core))
        self.assertFalse(fence.admission.gate.is_set())
        self.assertEqual(fence.status, "reconciliation_required")

    async def test_lost_resume_receipt_does_not_reopen_frontend(self):
        client = self.client(lose="resume_single_core_source")
        fence = SingleCoreSourceFence(client, "tx")
        await fence.pause()
        with self.assertRaises(TimeoutError):
            await fence.resume_source()
        self.assertFalse(fence.admission.gate.is_set())
        self.assertEqual(fence.status, "reconciliation_required")


class StrictPatchDiagnosis(unittest.TestCase):
    def test_asymmetric_insertion_context_is_not_a_source_mismatch(self):
        # GNU patch 2.8 with fuzz=0 interprets a short trailing context as a
        # boundary condition. Exact matching text alone did not make the
        # original hand-written insertion hunk applicable in the middle.
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "test.txt").write_text("before\na\nb\nc\nd\ne\nf\nafter\n")
            def check(text):
                return subprocess.run(["patch", "--batch", "--fuzz=0", "--dry-run", "-p0", "-d", str(root)],
                                      input=text, capture_output=True, text=True).returncode
            short = "--- test.txt\n+++ test.txt\n@@ -2,3 +2,4 @@\n a\n b\n c\n+inserted\n"
            complete = "--- test.txt\n+++ test.txt\n@@ -2,6 +2,7 @@\n a\n b\n c\n+inserted\n d\n e\n f\n"
            self.assertNotEqual(check(short), 0)
            self.assertEqual(check(complete), 0)


class SourcePauseOrchestration(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, fault=None):
        path = Path(__file__).resolve().parents[2] / "scripts/check_granite_source_pause.py"
        spec = importlib.util.spec_from_file_location("granite_source_pause_test", path)
        driver = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(driver)
        core = single_core()
        core.scheduler.requests = {}
        methods = {"get_single_core_context_capabilities": capabilities,
                   "freeze_single_core_source": freeze_source, "get_single_core_source_state": source_state,
                   "prepare_single_core_source_resume": prepare_resume, "resume_single_core_source": resume_source}
        client = NS(client_count=1, engine_ranks_managed=[0], core_engine=b"0", core_engines=[b"0"],
                    vllm_config=core.vllm_config)
        async def rpc(method, *args):
            return methods[method](core, *args)
        async def inventory(*args, **kwargs):
            return [{"allocation_metadata_digest": "CPU-test-not-hardware"}]
        client.call_utility_async, client.collective_rpc_async = rpc, inventory
        client._spotserve_single_core_add_unfenced = lambda request: asyncio.sleep(0, result=request)
        async def generate(prompt, params, name):
            await fenced_add(client, name)
            tokens = list(prompt["prompt_token_ids"])
            req = NS(all_token_ids=tokens, output_token_ids=[], num_computed_tokens=0,
                     num_output_placeholders=0, spec_token_ids=[], status="RUNNING", sampling_params=params)
            core.scheduler.requests[name] = req
            try:
                for index in range(params.max_tokens):
                    await asyncio.sleep(.002)
                    while frozen(core):
                        await asyncio.sleep(.001)
                    token = 100 + index + int(fault == "mismatch" and name.endswith("paused") and index == 5)
                    req.num_computed_tokens = len(tokens)
                    req.output_token_ids.append(token)
                    tokens.append(token)
                    yield NS(outputs=[NS(token_ids=list(req.output_token_ids))], finished=index + 1 == params.max_tokens)
            finally:
                core.scheduler.requests.pop(name, None)
        engine = NS(engine_core=client, generate=generate)
        return await driver.exercise(engine, lambda count: NS(max_tokens=count, temperature=0), [10, 11],
                                     output_tokens=16, pause_after=2, hold_s=.005, timeout_s=3)

    async def test_full_source_pause_orchestration_keeps_scoped_claims(self):
        row = await self.exercise()
        self.assertTrue(row["exact_output_token_match"])
        self.assertTrue(row["source_KV_block_metadata_stable"])
        self.assertTrue(row["new_admission_blocked"])
        self.assertTrue(row["weight_allocations_unchanged"])
        for name in ("KV_tensor_bytes_compared", "target_owned_kv_ack", "resize_committed", "kv_recovery_verified", "formal_ready"):
            self.assertFalse(row[name])

    async def test_token_mismatch_cannot_pass(self):
        with self.assertRaisesRegex(RuntimeError, "exact_continuation_mismatch"):
            await self.exercise("mismatch")


@unittest.skipUnless(os.getenv("SPOTSERVE_SINGLE_CORE_OVERLAY"), "requires exact generated cached-source overlay")
class NativeOverlayMethods(unittest.IsolatedAsyncioTestCase):
    def method(self, name, filename="core.py", cls="EngineCoreProc", namespace=None):
        path = Path(os.environ["SPOTSERVE_SINGLE_CORE_OVERLAY"]) / "v1/engine" / filename
        tree = ast.parse(path.read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
        method = next(node for node in owner.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                      and node.name == name)
        module = ast.fix_missing_locations(ast.Module(body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[]))
        scope = {} if namespace is None else namespace
        exec(compile(module, str(path), "exec"), scope)
        return scope[name]

    async def test_native_step_does_not_execute_while_frozen(self):
        method = self.method("_process_engine_step")
        core, steps = single_core(), []
        core.step_fn = lambda: steps.append("executed") or ({}, True)
        core.output_queue = queue.Queue()
        core.post_step = lambda executed: None
        freeze_source(core, "tx")
        self.assertFalse(method(core))
        self.assertEqual(steps, [])
        prepare_resume(core, "tx")
        resume_source(core, "tx")
        self.assertTrue(method(core))
        self.assertEqual(steps, ["executed"])

    async def test_DP4_client_path_does_not_reenter_shared_admission_lock(self):
        method = self.method("add_request_async", "core_client.py", "AsyncMPClient")
        client = NS(vllm_config=NS(parallel_config=NS(data_parallel_size=4)))
        client._spotserve_single_core_add_unfenced = lambda request: asyncio.sleep(0, result=request)
        self.assertEqual(await method(client, "unchanged-DP4"), "unchanged-DP4")
        self.assertFalse(hasattr(client, "_spotserve_context_admission"))

    async def test_overlay_changes_only_four_existing_methods(self):
        overlay = Path(os.environ["SPOTSERVE_SINGLE_CORE_OVERLAY"])
        original = overlay.parent / "single-core-fence-base"
        allowed = {"core.py": {"_process_input_queue", "_process_engine_step", "_handle_client_request"},
                   "core_client.py": {"add_request_async"}}
        for filename in allowed:
            def methods(path):
                root = ast.parse(path.read_text())
                return {(cls.name, node.name): ast.dump(node, include_attributes=False)
                        for cls in root.body if isinstance(cls, ast.ClassDef)
                        for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            before = methods(original / "v1/engine" / filename)
            after = methods(overlay / "v1/engine" / filename)
            changed = {key for key in before if before[key] != after.get(key)}
            self.assertEqual(changed, {(('EngineCoreProc' if filename == 'core.py' else 'AsyncMPClient'), name)
                                       for name in allowed[filename]})


if __name__ == "__main__":
    unittest.main()
