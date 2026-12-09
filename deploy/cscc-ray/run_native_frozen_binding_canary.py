#!/usr/bin/env python3
"""Tiny native source pause, temporary binding/rollback, same EP4 continuation.

No candidate forward, serving topology switch, departing GPU release or KV
handoff. All code must already be installed in the checked diagnostic image.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_native_frozen_weight_stage_canary as stage

native = stage.native
HELPER = "/app/deploy/cscc-ray/frozen_binding_image.py"


def installed_support():
    process = subprocess.run([sys.executable, HELPER, "--check"],
                             text=True, capture_output=True, timeout=30)
    if process.returncode:
        raise RuntimeError("frozen_binding_image_check_failed: " + (process.stdout + process.stderr)[-6000:])
    report = json.loads(process.stdout)
    if (report.get("status") != "frozen_binding_source_present_runtime_unverified"
            or report.get("all_source_checks_passed") is not True
            or report.get("formal_ready") is not False):
        raise RuntimeError("frozen_binding_image_report_invalid")
    return report


def make_checkpoint(directory):
    checkpoint = stage._BASE_CHECKPOINT(directory)
    revision = hashlib.sha256(json.dumps(checkpoint["files"], sort_keys=True).encode()).hexdigest()
    native.write_json(Path(directory).parent / "frozen-binding-source-manifest.json", {
        "source_support": installed_support(), "checkpoint_revision": revision})
    return checkpoint


def inspect_worker(model, files):
    report = stage._BASE_INSPECT(model, files)
    expected = json.loads((Path(model).parent / "frozen-binding-source-manifest.json").read_text())
    actual = installed_support()
    if actual != expected["source_support"]:
        raise RuntimeError("frozen_binding_worker_source_differs_from_head")
    return {**report, "frozen_binding_support": actual}


class BindingFrontend(stage._BASE_FRONTEND):
    async def start(self, model, ips):
        report = json.loads((Path(model).parent / "frozen-binding-source-manifest.json").read_text())
        if installed_support() != report["source_support"]:
            raise RuntimeError("frozen_binding_frontend_source_differs_from_head")
        self.revision = report["checkpoint_revision"]
        return await super().start(model, ips)

    async def execute(self, timeout_s):
        from sllm.spot.context_fence_adapter import SourceContextFence
        from sllm.spot.frozen_weight_stage_adapter import FrozenSourceWeightStaging
        from vllm.sampling_params import SamplingParams

        frontend, reports = self, []

        class BindWhileFrozen(SourceContextFence):
            async def pause(self):
                frozen = await super().pause()
                frontend.progress("frozen_source_temporary_binding_rollback", {})
                report = await FrozenSourceWeightStaging(
                    self, revision=frontend.revision, reserve_bytes=64 * 1024**2,
                    timeout_s=60, probe_binding=True).run()
                reports.append(report)
                frontend.progress("original_bindings_restored_scratch_discarded", {})
                return frozen

        def params(count):
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True,
                                  detokenize=False, seed=20261112)

        result = await native.exercise(self.engine, params, fence_factory=BindWhileFrozen,
                                       progress=self.progress, timeout_s=timeout_s)
        if (len(reports) != 1 or reports[0].get("source_still_frozen") is not True
                or not isinstance(reports[0].get("binding_probe"), dict)
                or reports[0]["binding_probe"].get("status") != "four_rank_bindings_rolled_back"):
            raise RuntimeError("native_binding_rollback_not_verified_exactly_once")
        return {**result, "frozen_weight_staging": reports[0],
                "scope": "tiny_native_temporary_binding_rollback_same_EP4_source_resume",
                "weight_installation_tested": True,
                "candidate_forward_tested": False, "candidate_worker_groups_activated": False,
                "resize_committed": False, "kv_recovery_verified": False, "formal_ready": False}


def protocol():
    return {**stage._BASE_PROTOCOL(),
            "scope": "tiny_native_temporary_binding_rollback_not_candidate_forward_resize_kv_or_formal",
            "model_config": {**native.MODEL_CONFIG, "num_experts": 12},
            "staged_target_ep_size": 3, "active_engine_ep_size": 4,
            "weight_installation_tested": True, "candidate_forward_tested": False,
            "candidate_worker_groups_activated": False,
            "composition_runner_sha256": native.file_hash(__file__),
            "base_runner_sha256": native.file_hash(native.__file__)}


def main(argv=None):
    overrides = {"MODEL_CONFIG": {**native.MODEL_CONFIG, "num_experts": 12},
                 "checkpoint_tensors": stage.checkpoint_tensors,
                 "make_checkpoint": make_checkpoint, "inspect_worker": inspect_worker,
                 "NativeFrontend": BindingFrontend, "protocol": protocol,
                 "PASS": "passed_tiny_native_binding_rollback_only"}
    original = {key: getattr(native, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(native, key, value)
        return native.main(argv)
    finally:
        for key, value in original.items():
            setattr(native, key, value)


if __name__ == "__main__":
    raise SystemExit(main())
