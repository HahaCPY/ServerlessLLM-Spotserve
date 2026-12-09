#!/usr/bin/env python3
"""Tiny loaded MoE blocks on candidate worker groups, then exact EP4 resume."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_native_frozen_weight_stage_canary as stage

native = stage.native
HELPER = "/app/deploy/cscc-ray/frozen_moe_forward_image.py"


def installed_support():
    process = subprocess.run([sys.executable, HELPER, "--check"],
                             capture_output=True, text=True, timeout=30)
    if process.returncode:
        raise RuntimeError("frozen_moe_forward_image_check_failed:" + (process.stdout + process.stderr)[-6000:])
    report = json.loads(process.stdout)
    if (report.get("status") != "frozen_moe_forward_source_present_runtime_unverified"
            or report.get("all_source_checks_passed") is not True or report.get("formal_ready") is not False):
        raise RuntimeError("frozen_moe_forward_image_report_invalid")
    return report


def make_checkpoint(directory):
    checkpoint = stage._BASE_CHECKPOINT(directory)
    revision = hashlib.sha256(json.dumps(checkpoint["files"], sort_keys=True).encode()).hexdigest()
    native.write_json(Path(directory).parent / "moe-forward-source-manifest.json", {
        "source_support": installed_support(), "checkpoint_revision": revision})
    return checkpoint


def inspect_worker(model, files):
    report = stage._BASE_INSPECT(model, files)
    expected = json.loads((Path(model).parent / "moe-forward-source-manifest.json").read_text())
    support = installed_support()
    if support != expected["source_support"]:
        raise RuntimeError("moe_forward_worker_source_differs_from_head")
    return {**report, "base_context_support": report["support"], "support": support}


class MoeForwardFrontend(stage._BASE_FRONTEND):
    async def start(self, model, ips):
        report = json.loads((Path(model).parent / "moe-forward-source-manifest.json").read_text())
        support = installed_support()
        if support != report["source_support"]:
            raise RuntimeError("moe_forward_frontend_source_differs_from_head")
        self.revision = report["checkpoint_revision"]
        result = await super().start(model, ips)
        return {**result, "base_context_support": result["support"], "support": support}

    async def execute(self, timeout_s):
        from sllm.spot.context_fence_adapter import SourceContextFence
        from sllm.spot.frozen_moe_forward_adapter import FrozenSourceMoeForwardStaging
        from vllm.sampling_params import SamplingParams
        frontend, reports = self, []
        class ProbeWhileFrozen(SourceContextFence):
            async def pause(self):
                frozen = await super().pause()
                frontend.progress("frozen_native_moe_block_forward", {})
                report = await FrozenSourceMoeForwardStaging(self, revision=frontend.revision,
                    reserve_bytes=64 * 1024**2, timeout_s=90).run()
                reports.append(report)
                frontend.progress("moe_forward_verified_original_EP4_restored", {})
                return frozen
        def params(count):
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True,
                                  detokenize=False, seed=20261112)
        result = await native.exercise(self.engine, params, fence_factory=ProbeWhileFrozen,
                                       progress=self.progress, timeout_s=timeout_s)
        if (len(reports) != 1 or reports[0].get("source_still_frozen") is not True
                or reports[0].get("binding_probe", {}).get("status") != "four_rank_moe_forward_rolled_back"):
            raise RuntimeError("moe_forward_not_verified_exactly_once")
        return {**result, "moe_forward_probe": reports[0], "moe_block_forward_tested": True,
                "scope": "tiny_native_loaded_MoE_blocks_then_same_EP4_resume_not_target_engine_decode",
                "candidate_forward_tested": False, "full_model_forward_tested": False,
                "resize_committed": False, "kv_recovery_verified": False, "formal_ready": False}


def protocol():
    return {**stage._BASE_PROTOCOL(), "scope": "tiny_frozen_MoE_blocks_not_full_engine_resize_KV_or_formal",
            "model_config": {**native.MODEL_CONFIG, "num_experts": 12},
            "active_engine_ep_size": 4, "probe_target_size": 3, "moe_block_forward_tested": False,
            "candidate_forward_tested": False, "full_model_forward_tested": False,
            "composition_runner_sha256": native.file_hash(__file__)}


def main(argv=None):
    overrides = {"MODEL_CONFIG": {**native.MODEL_CONFIG, "num_experts": 12},
                 "checkpoint_tensors": stage.checkpoint_tensors, "make_checkpoint": make_checkpoint,
                 "inspect_worker": inspect_worker, "installed_support": installed_support,
                 "NativeFrontend": MoeForwardFrontend, "protocol": protocol,
                 "PASS": "passed_tiny_native_moe_blocks_rollback_only"}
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
