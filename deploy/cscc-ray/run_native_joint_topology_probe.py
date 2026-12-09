#!/usr/bin/env python3
"""Tiny four-GPU joined rollback canary; no target serving, KV move or F1/F2."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_native_frozen_weight_stage_canary as stage

native = stage.native
HELPER = "/app/deploy/cscc-ray/joint_topology_probe_image.py"
CONTROL_PORT = 29681


def installed_support():
    result = subprocess.run([sys.executable, HELPER, "--check"],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError("joint_probe_image_check_failed:" + (result.stdout + result.stderr)[-6000:])
    report = json.loads(result.stdout)
    if (report.get("status") != "joint_probe_source_present_runtime_unverified"
            or report.get("all_source_checks_passed") is not True or report.get("formal_ready") is not False):
        raise RuntimeError("joint_probe_image_report_invalid")
    return report


def make_checkpoint(directory):
    checkpoint = stage._BASE_CHECKPOINT(directory)
    revision = hashlib.sha256(json.dumps(checkpoint["files"], sort_keys=True).encode()).hexdigest()
    native.write_json(Path(directory).parent / "joint-probe-source-manifest.json", {
        "source_support": installed_support(), "checkpoint_revision": revision, "control_port": CONTROL_PORT})
    return checkpoint


def inspect_worker(model, files):
    report = stage._BASE_INSPECT(model, files)
    expected = json.loads((Path(model).parent / "joint-probe-source-manifest.json").read_text())
    # A fresh Ray worker imports the base harness with its original checker;
    # driver-side overrides are not process-wide updates to imported modules.
    # Keep that inherited validation, but compare like-for-like joint reports.
    support = installed_support()
    if support != expected["source_support"]:
        raise RuntimeError("joint_probe_worker_source_differs_from_head")
    return {**report, "base_context_support": report["support"], "support": support}


class JointFrontend(stage._BASE_FRONTEND):
    async def start(self, model, ips):
        report = json.loads((Path(model).parent / "joint-probe-source-manifest.json").read_text())
        support = installed_support()
        if support != report["source_support"]:
            raise RuntimeError("joint_probe_frontend_source_differs_from_head")
        self.revision, self.control_port = report["checkpoint_revision"], report["control_port"]
        result = await super().start(model, ips)
        return {**result, "base_context_support": result["support"], "support": support}

    async def execute(self, timeout_s):
        from sllm.spot.context_fence_adapter import SourceContextFence
        from sllm.spot.joint_topology_probe import JointTopologyRollbackProbe
        from sllm.vllm_candidate_control_group import ControlGroupSpec
        from vllm.sampling_params import SamplingParams

        frontend, reports = self, []
        class ProbeWhileFrozen(SourceContextFence):
            async def pause(self):
                source = await super().pause()
                frontend.progress("joint_rollback_probe", {})
                p = self.client.vllm_config.parallel_config
                spec = ControlGroupSpec(self.transaction_id, 3, p.data_parallel_master_ip,
                                        frontend.control_port, 15)
                result = await JointTopologyRollbackProbe(self, spec,
                    revision=frontend.revision, reserve_bytes=64 * 1024**2, timeout_s=60).run()
                reports.append(result)
                frontend.progress("joint_rollback_verified_original_ep4_frozen", {"joint_probe": result})
                return source
        def params(count):
            return SamplingParams(temperature=0, max_tokens=count, ignore_eos=True,
                                  detokenize=False, seed=20261112)
        result = await native.exercise(self.engine, params, fence_factory=ProbeWhileFrozen,
                                       progress=self.progress, timeout_s=timeout_s)
        if (len(reports) != 1 or reports[0].get("status") !=
                "joint_binding_rollback_verified_source_still_frozen"):
            raise RuntimeError("joint_probe_success_not_verified_exactly_once")
        return {**result, "joint_probe": reports[0],
                "scope": "tiny_joined_rollback_same_EP4_continuation_not_serving_resize",
                "candidate_forward_tested": False, "resize_committed": False,
                "kv_recovery_verified": False, "formal_ready": False}


def protocol():
    return {**stage._BASE_PROTOCOL(), "scope": "tiny_native_joined_rollback_not_target_decode_resize_kv_or_formal",
            "model_config": {**native.MODEL_CONFIG, "num_experts": 12},
            "active_engine_ep_size": 4, "probe_target_size": 3, "control_port": CONTROL_PORT,
            "candidate_forward_tested": False, "resize_committed": False,
            "composition_runner_sha256": native.file_hash(__file__)}


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--control-port", type=int, default=29681)
    args, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    if not 0 < args.control_port < 65536:
        parser.error("control port must be 1..65535; no automatic retry or port fallback")
    global CONTROL_PORT
    old_port, CONTROL_PORT = CONTROL_PORT, args.control_port
    overrides = {"MODEL_CONFIG": {**native.MODEL_CONFIG, "num_experts": 12},
                 "checkpoint_tensors": stage.checkpoint_tensors, "make_checkpoint": make_checkpoint,
                 "inspect_worker": inspect_worker, "installed_support": installed_support,
                 "NativeFrontend": JointFrontend, "protocol": protocol,
                 "PASS": "passed_tiny_native_joint_rollback_only"}
    original = {key: getattr(native, key) for key in overrides}
    try:
        for key, value in overrides.items():
            setattr(native, key, value)
        return native.main(remaining)
    finally:
        CONTROL_PORT = old_port
        for key, value in original.items():
            setattr(native, key, value)


if __name__ == "__main__":
    raise SystemExit(main())
