"""Cohort consistency and pinned native pre-mutation guards; no serving commit."""

import ast
import copy
import os
from pathlib import Path
import re
import unittest

from sllm.spot.context_fence_adapter import admission_fence
from sllm.spot.model_context import ModelContextError
from sllm.spot.topology_control import guard_native_resize, validate_prepared_control_groups
from sllm.vllm_candidate_control_group import ControlGroupSpec
from sllm.vllm_context_fence import core_fence_state
from test_candidate_control_group import frozen_core

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "sllm_store/vllm_patch/runtime_context_resize_guard.patch"


def cohort(size=2):
    spec = ControlGroupSpec("control-test", size, "127.0.0.1", 27130)
    cores = [frozen_core(rank)[0] for rank in range(4)]
    snapshots = [core_fence_state(core, "control-test") for core in cores]
    rows = [{"status": "probe_verified", "transaction_id": spec.transaction_id,
             "descriptor_id": spec.identity, "source_metadata_digest": source["metadata_digest"],
             "rank": source["dp_rank"], "candidate_size": size,
             "candidate_member": source["dp_rank"] < size,
             "candidate_group_present": source["dp_rank"] < size,
             "source_control_group_unchanged": True, "source_configuration_unchanged": True,
             "source_request_metadata_unchanged": True, "source_still_frozen": True,
             "serving_topology_activated": False, "kv_recovery_verified": False, "formal_ready": False}
            for source in snapshots]
    return spec, snapshots, rows


class ControlGroupCohortTests(unittest.TestCase):
    def test_two_and_three_candidate_members_still_require_all_four_old_acks(self):
        for size in (2, 3):
            spec, sources, rows = cohort(size)
            before = copy.deepcopy((sources, rows))
            report = validate_prepared_control_groups(spec, sources, rows)
            self.assertEqual(report["candidate_core_ranks"], list(range(size)))
            self.assertEqual(report["acknowledged_old_core_ranks"], list(range(4)))
            for key in ("worker_installation_verified", "target_owned_kv_ack", "frontend_membership_changed",
                        "coordinator_membership_changed", "serving_topology_activated", "formal_ready"):
                self.assertIs(report[key], False)
            self.assertEqual((sources, rows), before)

    def test_partial_or_duplicate_acks_never_authorize_preparation(self):
        for fault in ("three_rows", "duplicate", "boolean_rank", "three_sources"):
            spec, sources, rows = cohort()
            if fault == "three_rows":
                rows.pop()
            elif fault == "duplicate":
                rows[3] = copy.deepcopy(rows[2])
            elif fault == "boolean_rank":
                rows[1]["rank"] = True
            else:
                sources.pop()
            with self.assertRaises(ModelContextError):
                validate_prepared_control_groups(spec, sources, rows)

    def test_wrong_transaction_descriptor_source_or_standby_proof_is_rejected(self):
        for field, value in (("transaction_id", "foreign"), ("descriptor_id", "foreign"),
                             ("source_metadata_digest", "foreign"), ("candidate_size", 3),
                             ("candidate_member", True), ("candidate_group_present", True),
                             ("source_control_group_unchanged", False), ("status", "prepared"),
                             ("source_still_frozen", False), ("serving_topology_activated", True),
                             ("kv_recovery_verified", True), ("formal_ready", True)):
            spec, sources, rows = cohort()
            rows[3][field] = value
            with self.assertRaises(ModelContextError, msg=field):
                validate_prepared_control_groups(spec, sources, rows)

    def test_changed_source_wave_geometry_or_status_is_not_the_original_frozen_cohort(self):
        for field, value in (("wave", 1), ("status", "resumed"), ("transaction_id", "foreign"),
                             ("source_snapshot", {"geometry": [3, 1, 1, 2, False]})):
            spec, sources, rows = cohort()
            sources[2][field] = value
            with self.assertRaises(ModelContextError):
                validate_prepared_control_groups(spec, sources, rows)

    def test_malformed_or_changed_snapshot_never_hides_behind_an_unchanged_digest(self):
        for fault in ("wave_list", "wave_bool", "geometry_bool", "request_tokens", "not_json",
                      "nan", "kv_claim", "resize_claim"):
            spec, sources, rows = cohort()
            source = sources[2]
            if fault == "wave_list":
                source["wave"] = []
            elif fault == "wave_bool":
                source["wave"] = False
            elif fault == "geometry_bool":
                source["source_snapshot"]["geometry"][1] = True
            elif fault == "request_tokens":
                source["source_snapshot"]["requests"][0]["all_token_ids"].append(99)
            elif fault == "not_json":
                source["source_snapshot"]["unexpected"] = object()
            elif fault == "nan":
                source["source_snapshot"]["unexpected"] = float("nan")
            elif fault == "kv_claim":
                source["target_owned_kv_ack"] = True
            else:
                source["resize_committed"] = True
            with self.assertRaises(ModelContextError, msg=fault):
                validate_prepared_control_groups(spec, sources, rows)


class NativeResizeGuardTests(unittest.IsolatedAsyncioTestCase):
    async def test_open_or_completed_source_fence_allows_normal_legacy_path(self):
        from types import SimpleNamespace as NS
        client = NS()
        guard_native_resize(client)
        fence = admission_fence(client)
        guard_native_resize(client)
        fence.phase = "resumed"
        guard_native_resize(client)

    async def test_closed_conflicting_and_uncertain_fences_reject_native_resize(self):
        from types import SimpleNamespace as NS
        for fault in ("transaction", "closed_gate", "uncertain"):
            client = NS()
            fence = admission_fence(client)
            if fault == "transaction":
                fence.transaction = "source"
            elif fault == "closed_gate":
                fence.gate.clear()
            else:
                fence.phase = "reconciliation_required"
            with self.assertRaisesRegex(ModelContextError, "native_resize_forbidden"):
                guard_native_resize(client)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM fixtures")
class NativeResizeGuardPatchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import test_frozen_binding_image as existing
        if not existing.R10.is_file():
            self.skipTest("immutable r10-r2 archive required")
        fixture = existing.BindingImageUpgradeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        existing.image.install(fixture.vllm, fixture.sllm, ROOT, fixture.metadata)
        self.vllm, self.base = fixture.vllm, existing.image.base
        self.client_path = self.vllm / "v1/engine/core_client.py"

    async def test_patched_public_and_private_resize_reject_before_any_state_access(self):
        from types import SimpleNamespace as NS
        result = self.base.patch_command(self.vllm, PATCH.read_text(), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        cls = next(node for node in ast.parse(self.client_path.read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == "DPLBAsyncMPClient")
        for name in ("scale_elastic_ep", "_scale_up_elastic_ep", "_scale_down_elastic_ep"):
            method = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == name)
            prefix = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
            namespace = {}
            exec(compile(ast.fix_missing_locations(ast.Module(body=[prefix, method], type_ignores=[])),
                         str(self.client_path), "exec"), namespace)
            client = NS()  # No core_engines/config fields: guard must run first.
            fence = admission_fence(client)
            fence.transaction = "held"
            fence.phase = "frozen"
            fence.gate.clear()
            with self.assertRaisesRegex(ModelContextError, "native_resize_forbidden", msg=name):
                args = (2,) if name == "scale_elastic_ep" else (4, 2)
                await namespace[name](client, *args)

    async def test_guard_preserves_previous_patch_checks_and_unrelated_client_methods(self):
        def methods():
            cls = next(node for node in ast.parse(self.client_path.read_text()).body
                       if isinstance(node, ast.ClassDef) and node.name == "DPLBAsyncMPClient")
            return {node.name: ast.dump(node, include_attributes=False) for node in cls.body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}

        before = methods()
        patch_root = ROOT / "sllm_store/vllm_patch"
        array = (patch_root / "check_patch.sh").read_text().split("PATCH_FILES=(", 1)[1].split(")", 1)[0]
        patches = {}
        for name in re.findall(r'\$SCRIPT_DIR/([^\"]+\.patch)', array):
            text = "".join(line for line in (patch_root / name).read_text().splitlines(True)
                           if not line.startswith("diff --git "))
            selected = "".join(block for block in re.split(r"(?=^--- )", text, flags=re.M)
                               if "+++ b/vllm/v1/engine/core_client.py\n" in block)
            if selected:
                patches[name] = selected
        baseline = {name: self.base.patch_command(self.vllm, text, reverse=True).returncode
                    for name, text in patches.items()}
        result = self.base.patch_command(self.vllm, PATCH.read_text(), dry_run=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        after = methods()
        changed = {name for name in before if before[name] != after[name]}
        self.assertEqual(changed, {"scale_elastic_ep", "_scale_up_elastic_ep", "_scale_down_elastic_ep"})
        for name, text in patches.items():
            self.assertEqual(self.base.patch_command(self.vllm, text, reverse=True).returncode,
                             baseline[name], name)
        self.assertEqual(self.base.patch_command(self.vllm, PATCH.read_text(), reverse=True).returncode, 0)
        self.assertNotEqual(self.base.patch_command(self.vllm, PATCH.read_text()).returncode, 0)


if __name__ == "__main__":
    unittest.main()
