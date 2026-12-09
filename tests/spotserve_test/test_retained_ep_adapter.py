"""Control-plane/patch tests; mocks are not GPU or vLLM inference evidence."""

import ast
import asyncio
import os
import re
import subprocess
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from sllm.spot.model_context import (
    ModelContextError, ModelContextPlan, Movement, RequiredShard, ResidentShard,
    Shard, WeightReceipt,
)
from sllm.spot.retained_ep_adapter import RetainedEPStagingAdapter
from sllm.vllm_retained_ep_core import (
    abort_core_weight_stage, begin_core_weight_stage, prepare_core_weight_stage,
    stage_core_weights,
)

ROOT = Path(__file__).resolve().parents[2]
PATCHES = ROOT / "sllm_store/vllm_patch"


def weight_plan():
    owners = [f"owner-{rank}" for rank in range(4)]
    moves = []
    for rank in range(3):
        for mode in ("retain", "local_repack", "peer"):
            spec = Shard("revision", f"{mode}-{rank}", (2,), "torch.float32", "contiguous", 8)
            source_rank = 3 if mode == "peer" else rank
            source = ResidentShard(spec, owners[source_rank], f"GPU-{source_rank}",
                                   f"old-{mode}-{rank}", f"hash-{mode}-{rank}")
            target = RequiredShard(spec, owners[rank], f"GPU-{rank}", source.digest)
            moves.append(Movement(target, mode, source))
    return ModelContextPlan("test-stage", tuple(moves), ()), owners, "weights-test-stage"


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def make_adapter(self, *, failure=None):
        plan, owners, snapshot = weight_plan()
        calls = []
        self.started = asyncio.Event()

        async def call(method, *args, engine):
            calls.append((method, engine))
            if method == "begin_retained_ep_weight_stage":
                return {"status": "admission_deferred", "transaction_id": plan.transaction_id}
            if method == "prepare_retained_ep_weight_stage":
                if failure == "prepare" and engine == 1:
                    raise RuntimeError("injected_prepare_failure")
                return [{"status": "prepared", "owner": owners[engine],
                         "transaction_id": plan.transaction_id}]
            if method == "stage_retained_ep_weight_stage":
                self.started.set()
                if failure in {"timeout", "cancel"}:
                    await asyncio.Event().wait()
                if failure == "malformed" and engine == 1:
                    return None
                local = [m for m in plan.moves if m.target.owner == owners[engine]]
                receipts = [asdict(WeightReceipt(
                    plan.transaction_id, m.target, m.mode, m.source.owner,
                    m.source.allocation, m.source.allocation if m.mode == "retain"
                    else "new-" + m.target.shard.name, m.target.digest, 0, True)) for m in local]
                if failure == "digest" and engine == 1:
                    receipts[0]["digest"] = "corrupt"
                return [{"status": "transport_failed" if failure == "transport" else "staged",
                         "transaction_id": plan.transaction_id,
                         "owner": owners[engine], "local_receipts": receipts,
                         "sent_bytes": 24 if engine == 3 else 0,
                         "received_bytes": 8 if engine < 3 else 0,
                         "local_repack_bytes": 8 if engine < 3 else 0}]
            if method == "abort_retained_ep_weight_stage":
                if failure == "cleanup" and engine == 1:
                    raise RuntimeError("injected_cleanup_failure")
                return {"status": "aborted", "transaction_id": plan.transaction_id}
            raise AssertionError(method)

        async def inventory(*args, **kwargs):
            calls.append(("inventory", None))
            return {"fixture": True}

        async def unpin(*args, **kwargs):
            calls.append(("unpin", None))

        backend = SimpleNamespace(
            engine=SimpleNamespace(engine_core=SimpleNamespace(
                core_engines=[0, 1, 2, 3], _call_utility_async=call)),
            get_model_context_inventory=inventory, unpin_model_context_inventory=unpin)
        adapter = RetainedEPStagingAdapter(
            backend, revision="revision", transaction_id=plan.transaction_id,
            reserve_bytes=1024, timeout_s=.05 if failure == "timeout" else 2)
        return adapter, calls, (plan, owners, snapshot)

    async def execute(self, adapter, fixture):
        with patch("sllm.spot.retained_ep_adapter.build_ep4_to_ep3_weight_plan", return_value=fixture):
            return await adapter.run()

    async def test_success_checks_receipts_then_discards_without_resize_commit(self):
        adapter, calls, fixture = self.make_adapter()
        result = await self.execute(adapter, fixture)
        self.assertEqual(result["status"], "staging_verified_and_discarded")
        self.assertFalse(result["inference_ready_resize"])
        self.assertFalse(result["kv_recovery_verified"])
        labels = [method for method, _ in calls]
        self.assertLess(max(i for i, label in enumerate(labels) if label.startswith("prepare_")),
                        labels.index("stage_retained_ep_weight_stage"))
        self.assertEqual(labels[-1], "unpin")
        with self.assertRaisesRegex(ModelContextError, "cannot_be_replayed"):
            await adapter.run()

    async def test_prepare_failure_aborts_all_without_entering_transfer(self):
        adapter, calls, fixture = self.make_adapter(failure="prepare")
        with self.assertRaisesRegex(ModelContextError, "rpc_failed"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "aborted")
        self.assertNotIn("stage_retained_ep_weight_stage", [label for label, _ in calls])
        self.assertEqual(sum(label.startswith("abort_") for label, _ in calls), 4)

    async def test_invalid_receipt_aborts_without_releasing_original(self):
        adapter, calls, fixture = self.make_adapter(failure="digest")
        with self.assertRaisesRegex(ModelContextError, "receipt_mismatch"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "aborted")
        self.assertEqual(calls[-1], ("unpin", None))

    async def test_transport_failure_keeps_barrier_and_pins_for_reconciliation(self):
        adapter, calls, fixture = self.make_adapter(failure="transport")
        with self.assertRaisesRegex(ModelContextError, "weight_stage_rejected"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "reconciliation_required")
        self.assertFalse(any(label == "unpin" or label.startswith("abort_") for label, _ in calls))

    async def test_malformed_report_does_not_imply_safe_collective_completion(self):
        adapter, calls, fixture = self.make_adapter(failure="malformed")
        with self.assertRaisesRegex(ModelContextError, "reports_malformed"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "reconciliation_required")
        self.assertFalse(any(label.startswith("abort_") for label, _ in calls))

    async def test_stage_timeout_is_ambiguous_and_does_not_reopen(self):
        adapter, calls, fixture = self.make_adapter(failure="timeout")
        with self.assertRaisesRegex(ModelContextError, "rpc_failed"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "reconciliation_required")
        self.assertFalse(any(label.startswith("abort_") for label, _ in calls))

    async def test_stage_cancellation_is_not_claimed_safe_abort(self):
        adapter, calls, fixture = self.make_adapter(failure="cancel")
        task = asyncio.create_task(self.execute(adapter, fixture))
        await asyncio.wait_for(self.started.wait(), timeout=1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(adapter.status, "reconciliation_required")
        self.assertFalse(any(label.startswith("abort_") for label, _ in calls))

    async def test_failed_cleanup_does_not_unpin_or_report_success(self):
        adapter, calls, fixture = self.make_adapter(failure="cleanup")
        with self.assertRaisesRegex(ModelContextError, "cleanup_failed"):
            await self.execute(adapter, fixture)
        self.assertEqual(adapter.status, "cleanup_pending")
        self.assertNotIn(("unpin", None), calls)


class CoreBarrierTests(unittest.TestCase):
    def core(self):
        calls = []

        def rpc(method, *, args):
            calls.append((method, args))
            return [{"status": "aborted", "transaction_id": "tx"}]

        core = SimpleNamespace(
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(
                data_parallel_size=4, tensor_parallel_size=1,
                pipeline_parallel_size=1, enable_eplb=False)),
            async_scheduling=False, batch_queue=None, engines_running=False,
            scheduler=SimpleNamespace(has_requests=lambda: False),
            model_executor=SimpleNamespace(collective_rpc=rpc),
            _handle_client_request=lambda kind, message: calls.append((kind, message)))
        return core, calls

    def test_begin_requires_idle_and_does_not_drain_active_requests(self):
        for field, value in (("engines_running", True), ("async_scheduling", True), ("batch_queue", [])):
            core, calls = self.core()
            setattr(core, field, value)
            with self.assertRaisesRegex(ModelContextError, "requires_idle"):
                begin_core_weight_stage(core, "tx")
            self.assertIsNone(getattr(core, "_spotserve_weight_stage_txn", None))
            self.assertEqual(calls, [])
        core, _ = self.core()
        core.scheduler.has_requests = lambda: True
        with self.assertRaisesRegex(ModelContextError, "requires_idle"):
            begin_core_weight_stage(core, "tx")

    def test_prepare_and_stage_require_matching_single_use_barrier(self):
        core, calls = self.core()
        with self.assertRaises(ModelContextError):
            stage_core_weights(core, "tx")
        begin_core_weight_stage(core, "tx")
        with self.assertRaises(ModelContextError):
            stage_core_weights(core, "tx")
        with self.assertRaises(ModelContextError):
            prepare_core_weight_stage(core, "tx", {"transaction_id": "other"}, [], "s", 0)
        prepare_core_weight_stage(core, "tx", {"transaction_id": "tx"}, [], "s", 0)
        stage_core_weights(core, "tx")
        with self.assertRaises(ModelContextError):
            stage_core_weights(core, "tx")
        self.assertEqual(len(calls), 2)

    def test_abort_replays_deferred_messages_in_order(self):
        core, calls = self.core()
        begin_core_weight_stage(core, "tx")
        core._spotserve_weight_stage_deferred = [("ADD", "request"), ("WAVE", 2)]
        result = abort_core_weight_stage(core, "tx")
        self.assertEqual(result["deferred_messages_replayed"], 2)
        self.assertEqual(calls[1:], [("ADD", "request"), ("WAVE", 2)])
        self.assertIsNone(core._spotserve_weight_stage_txn)
        self.assertEqual(abort_core_weight_stage(core, "tx")["status"], "not_started")

    def test_unsafe_abort_keeps_barrier_and_deferred_messages(self):
        core, calls = self.core()
        begin_core_weight_stage(core, "tx")
        core._spotserve_weight_stage_deferred = [("ADD", "request")]
        core.model_executor.collective_rpc = lambda *args, **kwargs: [{"status": "transport_failed"}]
        with self.assertRaisesRegex(ModelContextError, "keep_barrier_closed"):
            abort_core_weight_stage(core, "tx")
        self.assertEqual(core._spotserve_weight_stage_txn, "tx")
        self.assertEqual(core._spotserve_weight_stage_deferred, [("ADD", "request")])
        self.assertEqual(calls, [])

    def test_cannot_replace_or_abort_another_transaction(self):
        core, _ = self.core()
        begin_core_weight_stage(core, "tx")
        with self.assertRaises(ModelContextError):
            begin_core_weight_stage(core, "other")
        with self.assertRaises(ModelContextError):
            abort_core_weight_stage(core, "other")
        self.assertEqual(core._spotserve_weight_stage_txn, "tx")


class PinnedPatchTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"),
                         "set explicit downloaded vLLM 0.11.2 source fixture directory")
    def test_new_patch_after_existing_stack_applies_compiles_and_reverses(self):
        fixture = Path(os.environ["SPOTSERVE_PINNED_SOURCE_FIXTURE"])
        with tempfile.TemporaryDirectory(prefix="retained-stage-patch-") as tmp:
            paths = {"vllm/v1/worker/worker_base.py": "worker_base.py",
                     "vllm/v1/engine/core.py": "core.py"}
            for target, original in paths.items():
                path = Path(tmp) / target
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((fixture / original).read_bytes())
            script = (PATCHES / "patch.sh").read_text()
            names = re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', script)
            selected = []
            for name in names:
                # Older files use plain unified diffs, newer ones git headers.
                source = "".join(line for line in (PATCHES / name).read_text().splitlines(True)
                                 if not line.startswith("diff --git "))
                blocks = re.split(r"(?=^--- )", source, flags=re.M)
                text = "".join(block for block in blocks
                               if any(f"+++ b/{target}\n" in block for target in paths))
                if text:
                    process = subprocess.run(["patch", "--batch", "--fuzz=0", "-p1"],
                                             input=text, cwd=tmp, capture_output=True, text=True)
                    self.assertEqual(process.returncode, 0, name + process.stdout + process.stderr)
                    selected.append(text)
            for target in paths:
                ast.parse((Path(tmp) / target).read_text())
            tree = ast.parse((Path(tmp) / "vllm/v1/engine/core.py").read_text())
            dp_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                            and node.name == "DPEngineCoreProc")
            dispatch = next(node for node in dp_class.body if isinstance(node, ast.FunctionDef)
                            and node.name == "_handle_client_request")

            class Base:
                def _handle_client_request(self, kind, request):
                    self.delivered.append((kind, request))

            # Execute the actual patched dispatch, without importing vLLM.
            mini_class = ast.ClassDef(name="DPEngineCoreProc", bases=[ast.Name(id="Base", ctx=ast.Load())],
                                      keywords=[], body=[dispatch], decorator_list=[])
            namespace = {"Base": Base, "Any": object,
                         "EngineCoreRequestType": SimpleNamespace(
                             ADD="ADD", ABORT="ABORT", START_DP_WAVE="WAVE")}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[mini_class], type_ignores=[])),
                         "<patched DP dispatch>", "exec"), namespace)
            core = namespace["DPEngineCoreProc"]()
            core.delivered = []
            core._spotserve_weight_stage_txn = "tx"
            core._spotserve_weight_stage_deferred = []
            for kind in ("ADD", "ABORT", "WAVE"):
                core._handle_client_request(kind, "message")
            self.assertEqual(core.delivered, [])
            self.assertEqual(core._spotserve_weight_stage_deferred,
                             [(kind, "message") for kind in ("ADD", "ABORT", "WAVE")])
            core._handle_client_request("UTILITY", "inspect")
            self.assertEqual(core.delivered, [("UTILITY", "inspect")])
            core._spotserve_weight_stage_txn = None
            core._handle_client_request("ADD", "resume")
            self.assertEqual(core.delivered[-1], ("ADD", "resume"))
            for text in reversed(selected):
                process = subprocess.run(["patch", "--batch", "--fuzz=0", "-R", "-p1"],
                                         input=text, cwd=tmp, capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            for target, original in paths.items():
                self.assertEqual((Path(tmp) / target).read_bytes(), (fixture / original).read_bytes())


if __name__ == "__main__":
    unittest.main()
