"""Reproduce source resume crossing a still-owned candidate group lifecycle.

No serving topology is activated here. Factories are local lifecycle doubles;
the source resume and source-snapshot methods are the actual implementation.
"""

import ast
import asyncio
import os
from pathlib import Path
import re
from types import MethodType, SimpleNamespace as NS
import unittest

from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import (
    CandidateCoreControlGroup, ControlGroupSpec, guard_source_resume_with_candidate,
)
from sllm.vllm_context_fence import core_fence_control, core_fence_state, prepare_core_resume
from test_candidate_control_group import frozen_core
import test_context_fence as source_fixture
from test_context_fence import Kind
from sllm.spot.context_fence_adapter import SourceContextFence, admission_fence, fenced_add_request

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "sllm_store/vllm_patch/runtime_candidate_control_resume_guard.patch"


class CandidateResumeBoundaryDiagnosis(unittest.TestCase):
    def test_unintegrated_source_resume_can_strand_an_owned_candidate(self):
        core, digest = frozen_core()
        destroyed = []
        candidate = CandidateCoreControlGroup(
            core, ControlGroupSpec("control-test", 2, "127.0.0.1", 27130), digest,
            create_group=lambda *_: NS(rank=lambda: 0, size=lambda: 2),
            destroy_group=destroyed.append)
        candidate.prepare()
        # The current source-only helper knows about weight staging, but not
        # the new candidate-control ledger. Establish the gap before fixing it.
        self.assertEqual(prepare_core_resume(core, "control-test")["status"], "resume_prepared")
        core_fence_control(core, ("resume", "control-test"))
        self.assertEqual(core_fence_state(core, "control-test")["status"], "resumed")
        with self.assertRaises(ModelContextError):
            candidate.discard()
        self.assertEqual(candidate.status, "reconciliation_required")
        self.assertIsNotNone(candidate.group)
        self.assertEqual(destroyed, [])


class CandidateResumeGuardTests(unittest.TestCase):
    def candidate(self, rank=0, destroy=None):
        core, digest = frozen_core(rank)
        candidate = CandidateCoreControlGroup(
            core, ControlGroupSpec("control-test", 2, "127.0.0.1", 27130), digest,
            create_group=lambda *_: NS(rank=lambda: rank, size=lambda: 2),
            destroy_group=(lambda _: None) if destroy is None else destroy)
        return core, candidate

    def test_all_members_and_standbys_require_discard_before_source_resume(self):
        for rank in range(4):
            core, candidate = self.candidate(rank)
            guard_source_resume_with_candidate(core)
            before = core_fence_state(core, "control-test")
            candidate.prepare()
            with self.assertRaisesRegex(ModelContextError, "discard_on_every_core"):
                guard_source_resume_with_candidate(core)
            self.assertEqual(core_fence_state(core, "control-test"), before)
            candidate.discard()
            guard_source_resume_with_candidate(core)
            self.assertEqual(prepare_core_resume(core, "control-test")["status"], "resume_prepared")

    def test_uncertain_cleanup_or_malformed_ledger_never_authorizes_resume(self):
        def fail(_):
            raise TimeoutError("injected_cleanup_unknown")

        core, candidate = self.candidate(destroy=fail)
        candidate.prepare()
        with self.assertRaises(TimeoutError):
            candidate.discard()
        for ledger in (core._spotserve_candidate_control_groups, {}, [], {"active": object()}):
            core._spotserve_candidate_control_groups = ledger
            with self.assertRaises(ModelContextError):
                guard_source_resume_with_candidate(core)

    def test_foreign_owner_or_changed_transaction_does_not_count_as_discarded(self):
        core, candidate = self.candidate()
        candidate.prepare()
        candidate.discard()
        other, _ = self.candidate()
        other._spotserve_candidate_control_groups = core._spotserve_candidate_control_groups
        with self.assertRaises(ModelContextError):
            guard_source_resume_with_candidate(other)
        core._spotserve_candidate_control_groups["transaction_id"] = "foreign"
        with self.assertRaises(ModelContextError):
            guard_source_resume_with_candidate(core)


class FourCoreResumeOrderingTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_pending_standby_prevents_broadcast_and_admission_reopen(self):
        fixture = source_fixture.ClientFenceTests()
        client, cores, sent, delivered = fixture.client()
        for core in cores:
            config = core.vllm_config.parallel_config
            config.data_parallel_master_ip = "127.0.0.1"
            config.data_parallel_master_port = 27120
            config._data_parallel_master_port_list = []
        original = client._call_utility_async

        async def guarded(method, tx, *, engine):
            if method == "prepare_context_fence_resume":
                guard_source_resume_with_candidate(cores[engine])
            return await original(method, tx, engine=engine)

        client._call_utility_async = guarded
        fence = SourceContextFence(client, "control-test", timeout_s=1)
        await fence.pause()
        standby = cores[3]
        standby.dp_group = NS(rank=lambda: 3, size=lambda: 4)
        digest = core_fence_state(standby, "control-test")["metadata_digest"]
        candidate = CandidateCoreControlGroup(standby, ControlGroupSpec(
            "control-test", 2, "127.0.0.1", 27130), digest,
            create_group=lambda *_: self.fail("standby must not allocate a group"))
        candidate.prepare()
        pending = asyncio.create_task(fenced_add_request(client, "waiting request"))
        self.addAsyncCleanup(self.cancel_pending, pending)
        with self.assertRaisesRegex(ModelContextError, "core_rpc_failed"):
            await fence.resume_source()
        self.assertEqual(len(sent), 1)  # Only freeze; no resume broadcast.
        self.assertFalse(admission_fence(client).gate.is_set())
        self.assertEqual(fence.status, "reconciliation_required")
        self.assertTrue(all(core._spotserve_context_frozen for core in cores))
        self.assertFalse(pending.done())
        self.assertEqual(delivered, [])
        # This is an explicit new action after verified cleanup, not a retry
        # of an unknown transport or automatic source resumption.
        candidate.discard()
        await fence.resume_source()
        await asyncio.wait_for(pending, 1)
        self.assertEqual(len(sent), 2)
        self.assertTrue(admission_fence(client).gate.is_set())
        self.assertTrue(all(not core._spotserve_context_frozen for core in cores))
        self.assertEqual(delivered, ["waiting request"])

    async def cancel_pending(self, task):
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned native source fixture")
class NativeUtilityResumeGuardPatchTests(unittest.TestCase):
    def setUp(self):
        import test_frozen_binding_image as existing
        if not existing.R10.is_file():
            self.skipTest("immutable r10-r2 archive required")
        fixture = existing.BindingImageUpgradeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        existing.image.install(fixture.vllm, fixture.sllm, ROOT, fixture.metadata)
        self.vllm, self.base = fixture.vllm, existing.image.base
        self.core_path = self.vllm / "v1/engine/core.py"

    def patched_dispatch(self):
        result = self.base.patch_command(self.vllm, PATCH.read_text(), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        cls = next(node for node in ast.parse(self.core_path.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == "EngineCoreProc")
        method = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_handle_client_request")
        prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        namespace = {"EngineCoreRequestType": Kind,
                     "UtilityOutput": lambda call_id: NS(call_id=call_id, failure_message=None),
                     "UtilityResult": lambda value: value, "EngineCoreOutputs": lambda **kwargs: NS(**kwargs),
                     "logger": NS(exception=lambda *_: None)}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix, method], type_ignores=[])),
                     str(self.core_path), "exec"), namespace)
        return namespace[method.name]

    def test_actual_patched_utility_dispatch_keeps_requests_and_source_closed(self):
        dispatch = self.patched_dispatch()
        core, digest = frozen_core()
        candidate = CandidateCoreControlGroup(core, ControlGroupSpec(
            "control-test", 2, "127.0.0.1", 27130), digest,
            create_group=lambda *_: NS(rank=lambda: 0, size=lambda: 2), destroy_group=lambda _: None)
        candidate.prepare()
        core.prepare_context_fence_resume = MethodType(prepare_core_resume, core)
        core._convert_msgspec_args = lambda method, args: args
        outputs = []
        core.output_queue = NS(put_nowait=outputs.append)
        before = core_fence_state(core, "control-test")
        request = (0, 17, "prepare_context_fence_resume", ["control-test"])
        dispatch(core, Kind.UTILITY, request)
        reply = outputs[-1][1].utility_output
        self.assertIn("discard_on_every_core", reply.failure_message)
        self.assertEqual(core_fence_state(core, "control-test"), before)
        candidate.discard()
        dispatch(core, Kind.UTILITY, request)
        reply = outputs[-1][1].utility_output
        self.assertIsNone(reply.failure_message)
        self.assertEqual(reply.result["status"], "resume_prepared")

    def test_patch_preserves_existing_core_methods_and_inherited_reverse_checks(self):
        def methods():
            return {(cls.name, method.name): ast.dump(method, include_attributes=False)
                    for cls in ast.parse(self.core_path.read_text()).body if isinstance(cls, ast.ClassDef)
                    for method in cls.body if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))}

        before = methods()
        patch_root = ROOT / "sllm_store/vllm_patch"
        names = ["runtime_context_fence.patch", "runtime_frozen_weight_stage.patch", "runtime_frozen_binding_probe.patch"]
        array = (patch_root / "check_patch.sh").read_text().split("PATCH_FILES=(", 1)[1].split(")", 1)[0]
        names += re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', array)
        patches = {}
        for name in dict.fromkeys(names):
            text = "".join(line for line in (patch_root / name).read_text().splitlines(True)
                           if not line.startswith("diff --git "))
            selected = "".join(block for block in re.split(r"(?=^--- )", text, flags=re.M)
                               if "+++ b/vllm/v1/engine/core.py\n" in block)
            if selected:
                patches[name] = selected
        baseline = {name: self.base.patch_command(self.vllm, text, reverse=True).returncode
                    for name, text in patches.items()}
        self.patched_dispatch()
        after = methods()
        self.assertEqual({key for key in before if before[key] != after[key]},
                         {("EngineCoreProc", "_handle_client_request")})
        for name, text in patches.items():
            self.assertEqual(self.base.patch_command(self.vllm, text, reverse=True).returncode,
                             baseline[name], name)
        self.assertEqual(self.base.patch_command(self.vllm, PATCH.read_text(), reverse=True).returncode, 0)
        self.assertNotEqual(self.base.patch_command(self.vllm, PATCH.read_text()).returncode, 0)


if __name__ == "__main__":
    unittest.main()
