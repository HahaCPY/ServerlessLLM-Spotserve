#!/usr/bin/env python3
"""Tiny native pause -> stage/discard -> same EP4 continuation; NOT resize.

Upload together with run_native_context_fence_canary.py. Uses installed frozen
staging RPCs; never patches packages or changes planner/formal readiness.
"""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_native_context_fence_canary as native

_BASE_PROTOCOL = native.protocol
_BASE_TENSORS = native.checkpoint_tensors
_BASE_CHECKPOINT = native.make_checkpoint
_BASE_INSPECT = native.inspect_worker
_BASE_FRONTEND = native.NativeFrontend
HELPER = "/app/deploy/cscc-ray/frozen_weight_stage_image.py"


def checkpoint_tensors():
    import torch

    tensors = _BASE_TENSORS()
    generator = torch.Generator(device="cpu").manual_seed(20261124)

    def normal(name, *shape):
        tensors[name] = (torch.randn(shape, generator=generator, device="cpu") * .02).to(torch.bfloat16)

    # The current staging diagnostic partitions 12 experts as EP4 -> EP3.
    # Only scratch geometry changes; the actual engine always stays EP4.
    for layer in range(2):
        prefix = f"model.layers.{layer}.mlp."
        normal(prefix + "gate.weight", 12, 256)
        for expert in range(8, 12):
            for projection in ("gate_proj", "up_proj", "down_proj"):
                normal(prefix + f"experts.{expert}.{projection}.weight", 256, 256)
    return tensors


def installed_support():
    process = subprocess.run([sys.executable, HELPER, "--check"],
                             text=True, capture_output=True, timeout=30)
    if process.returncode:
        raise RuntimeError("frozen_stage_image_check_failed: " + (process.stdout + process.stderr)[-6000:])
    row = json.loads(process.stdout)
    if (row.get("status") != "frozen_weight_stage_source_present_runtime_unverified"
            or row.get("all_source_checks_passed") is not True
            or row.get("formal_ready") is not False):
        raise RuntimeError("frozen_stage_image_report_invalid")
    return row


def make_checkpoint(directory):
    checkpoint = _BASE_CHECKPOINT(directory)
    revision = hashlib.sha256(json.dumps(checkpoint["files"], sort_keys=True).encode()).hexdigest()
    native.write_json(Path(directory).parent / "frozen-stage-source-manifest.json", {
        "source_support": installed_support(), "checkpoint_revision": revision,
    })
    return checkpoint


def inspect_worker(model, files):
    report = _BASE_INSPECT(model, files)
    expected = json.loads((Path(model).parent / "frozen-stage-source-manifest.json").read_text())
    actual = installed_support()
    if actual != expected["source_support"]:
        raise RuntimeError("frozen_stage_worker_source_differs_from_head")
    return {**report, "frozen_weight_stage_support": actual}


class FrozenFrontend(_BASE_FRONTEND):
    async def start(self, model, ips):
        report = json.loads((Path(model).parent / "frozen-stage-source-manifest.json").read_text())
        if installed_support() != report["source_support"]:
            raise RuntimeError("frozen_stage_frontend_source_differs_from_head")
        self.revision = report["checkpoint_revision"]
        return await super().start(model, ips)

    async def execute(self, timeout_s):
        from sllm.spot.context_fence_adapter import SourceContextFence
        from sllm.spot.frozen_weight_stage_adapter import FrozenSourceWeightStaging
        from vllm.sampling_params import SamplingParams

        frontend = self
        staged = []

        class StageWhileFrozen(SourceContextFence):
            async def pause(self):
                frozen = await super().pause()
                frontend.progress("frozen_source_weight_staging", {})
                result = await FrozenSourceWeightStaging(
                    self, revision=frontend.revision, reserve_bytes=64 * 1024**2,
                    timeout_s=60,
                ).run()
                staged.append(result)
                frontend.progress("frozen_weights_verified_discarded", {})
                return frozen

        def params(count):
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True,
                                  detokenize=False, seed=20261112)

        result = await native.exercise(self.engine, params, fence_factory=StageWhileFrozen,
                                       progress=self.progress, timeout_s=timeout_s)
        if len(staged) != 1 or staged[0].get("source_still_frozen") is not True:
            raise RuntimeError("frozen_stage_not_executed_exactly_once")
        return {**result, "frozen_weight_staging": staged[0],
                "scope": "tiny_native_source_pause_weight_stage_discard_same_source_resume",
                "weight_installation_tested": False, "resize_committed": False,
                "kv_recovery_verified": False, "formal_ready": False}


def protocol():
    return {**_BASE_PROTOCOL(),
            "scope": "tiny_native_source_pause_weight_stage_discard_not_install_resize_kv_or_formal",
            "model_config": {**native.MODEL_CONFIG, "num_experts": 12},
            "staged_target_ep_size": 3, "active_engine_ep_size": 4,
            "weight_installation_tested": False,
            "composition_runner_sha256": native.file_hash(__file__),
            "base_runner_sha256": native.file_hash(native.__file__)}


def main(argv=None):
    # Configure only this standalone run. Importing the module never changes the
    # already-tested source-only canary or mutates installed runtime packages.
    overrides = {
        "MODEL_CONFIG": {**native.MODEL_CONFIG, "num_experts": 12},
        "checkpoint_tensors": checkpoint_tensors, "make_checkpoint": make_checkpoint,
        "inspect_worker": inspect_worker, "NativeFrontend": FrozenFrontend,
        "protocol": protocol, "PASS": "passed_tiny_native_frozen_weight_staging_only",
    }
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
