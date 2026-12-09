#!/usr/bin/env python3
"""Build-only r11->joint rollback diagnostic upgrade, or read-only source check."""

import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import frozen_binding_image as previous

base = previous.base
MODULES = {"sllm/" + name: name for name in (
    "vllm_candidate_control_group.py", "vllm_coordinator_idle_tail.py", "vllm_frozen_control_probe.py",
    "spot/topology_control.py", "spot/idle_tail_topology.py", "spot/joint_topology_probe.py",
)}
PATCHES = tuple("sllm_store/vllm_patch/" + name for name in (
    "runtime_context_resize_guard.patch", "runtime_candidate_control_resume_guard.patch",
    "runtime_coordinator_idle_tail_probe.patch",
))
ALL_MODULES = {**base.MODULES, **previous.previous.EXTRA_MODULES, **previous.MODULES, **MODULES}
# Approved predecessor: immutable r11 bundle SHA256
# 65bc8f9bc1507a58c0dfc587164939a91a543b7effbdb203c93a421247a95660.
# Never substitute a permissive 'any installed version' upgrade check.
R11_HASHES = {
    "sllm/spot/model_context.py": "9b04c9991a43857be603e359e39876c06fa94f511e1d2f6bb9adf803e452d807",
    "sllm/vllm_context_fence.py": "9bc8c1edeec35eef8a5ec123d815032b2a249a916637bcb95366b709adcc6f05",
    "sllm/spot/context_fence_adapter.py": "f15cad14331ace68150affb130d08eb7b327886d7a55c13e77ccc27564b48e70",
    "sllm/vllm_model_context.py": "7466bcf7451be26c7cd7ac29d2417da7ce0878c23460471837639c8d9d6f9f45",
    "sllm/vllm_retained_ep.py": "55cae47e3e11bc4ac05500c33e0b9743fa2ed12d6631ea2fd4a9a1f18599b5ed",
    "sllm/vllm_retained_ep_core.py": "9916aba5110f77066611dd9e76853224e8e2ae9dc0fc0368fadd3f5c22553eff",
    "sllm/vllm_frozen_weight_stage.py": "98df18863a655aa0554e21c98f3fd5b3bf738715253e134fc8a7aa1d51297046",
    "sllm/spot/retained_ep_adapter.py": "3151b3948837ffd9878601521319fd96ed469d5281d7ce76d97c7bd382b46a41",
    "sllm/spot/frozen_weight_stage_adapter.py": "08e4157d19fa4f1fab833f1c6bb3c87c58550a2ce8a452e59d3a19bf1537a53c",
    "sllm/vllm_retained_install.py": "f621e08673408117b55dcdb3c711d2dbabf6ec8679d0a1fe8a98a06b1341f4b7",
    "sllm/vllm_frozen_binding.py": "4e3f2d0e26f4702860d2b6b53526cc7f7a01d25c66530d80d25a492b676fe1b5",
}


def manifest(source):
    result = previous.manifest(source)
    for name in (*MODULES, *PATCHES):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("joint_probe_source_missing_or_symlink:" + name)
        if name.endswith(".py"):
            ast.parse(path.read_text(), filename=name)
        result[name] = base.sha256(path)
    return result


def apply_patches(root, source):
    for name in PATCHES:
        text = (source / name).read_text()
        if base.patch_command(root, text).returncode == 0:
            result = base.patch_command(root, text, dry_run=False)
            if result.returncode:
                raise RuntimeError("joint_probe_patch_apply_failed:" + name)
        elif base.patch_command(root, text, reverse=True).returncode:
            raise RuntimeError("joint_probe_patch_incompatible_no_retry:" + name)


def install(vllm, sllm, source, metadata):
    expected = manifest(source)
    # Check the old engine hooks and their original patch metadata even when
    # an explicitly approved old Python helper is about to be upgraded.
    inherited = previous.inspect(vllm, sllm, source, metadata)
    stage = inherited["previous_stage_checks"]
    if (not stage["base_fence_checks"]["all_source_checks_passed"]
            or not all(stage["patches"].values()) or not inherited["binding_patch_reverse_ok"]):
        raise RuntimeError("joint_probe_requires_checked_r11_engine_and_metadata")
    if not metadata.is_dir() or metadata.is_symlink():
        raise RuntimeError("joint_probe_metadata_root_missing_or_symlink")
    for name in PATCHES:
        target = metadata / Path(name).name
        if target.is_symlink() or (target.exists() and (
                not target.is_file() or base.sha256(target) != expected[name])):
            raise RuntimeError("joint_probe_unknown_patch_metadata_no_overwrite:" + name)
    for name, relative in ALL_MODULES.items():
        target = sllm / relative
        if not target.parent.is_dir() or target.is_symlink():
            raise RuntimeError("joint_probe_module_target_missing_or_symlink:" + name)
        if target.exists():
            allowed = {expected[name]}
            if name in R11_HASHES:
                allowed.add(R11_HASHES[name])
            if not target.is_file() or base.sha256(target) not in allowed:
                raise RuntimeError("joint_probe_unknown_module_no_overwrite:" + name)
        elif name not in MODULES:
            raise RuntimeError("joint_probe_predecessor_module_missing:" + name)
    # Full dry-run on disposable copies before modifying installed files.
    targets = (*base.MARKERS, "v1/worker/worker_base.py")
    with tempfile.TemporaryDirectory(prefix="joint-probe-build-preflight-") as tmp:
        candidate = Path(tmp)
        for relative in targets:
            original, target = vllm / relative, candidate / relative
            if not original.is_file() or original.is_symlink():
                raise RuntimeError("joint_probe_engine_target_missing_or_symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        apply_patches(candidate, source)
        for relative in targets:
            ast.parse((candidate / relative).read_text())
        for name in (*previous.previous.PATCHES, base.PATCH, previous.PATCH, *PATCHES):
            if base.patch_command(candidate, (source / name).read_text(), reverse=True).returncode:
                raise RuntimeError("joint_probe_breaks_inherited_reverse_check:" + name)
    apply_patches(vllm, source)
    for name, relative in ALL_MODULES.items():
        shutil.copyfile(source / name, sllm / relative)
    for name in PATCHES:
        shutil.copyfile(source / name, metadata / Path(name).name)


def inspect(vllm, sllm, source, metadata):
    expected = manifest(source)
    inherited = previous.inspect(vllm, sllm, source, metadata)
    modules = {name: (sllm / relative).is_file() and not (sllm / relative).is_symlink()
               and base.sha256(sllm / relative) == expected[name] for name, relative in MODULES.items()}
    patches = {name: (metadata / Path(name).name).is_file()
               and base.sha256(metadata / Path(name).name) == expected[name]
               and base.patch_command(vllm, (source / name).read_text(), reverse=True).returncode == 0
               for name in PATCHES}
    return {"all_source_checks_passed": inherited["all_source_checks_passed"]
            and all(modules.values()) and all(patches.values()),
            "source_sha256": expected, "r11_checks": inherited,
            "joint_modules": modules, "joint_patches": patches}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("apply", "check", "describe"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get(
        "SPOTSERVE_CONTEXT_FENCE_SOURCES", Path(__file__).resolve().parents[2])))
    parser.add_argument("--metadata-root", type=Path, default=Path("/app/vllm_patch"))
    args = parser.parse_args(argv)
    if args.apply and os.getenv("SPOTSERVE_JOINT_PROBE_IMAGE_BUILD") != "1":
        raise RuntimeError("joint_probe_apply_is_for_image_build_only")
    report = {"scope": "joint_rollback_source_support_not_gpu_serving_resize_or_kv_success",
              "formal_ready": False, "resize_committed": False, "kv_recovery_verified": False,
              "source_sha256": manifest(args.source_root)}
    if args.describe:
        report["status"] = "bundle_validated_no_runtime_check"
    else:
        versions = {name: previous.previous.version(name) for name in ("ray", "vllm", "torch")}
        if (versions["ray"] != "2.58.0" or versions["vllm"] != "0.11.2"
                or versions["torch"].split("+")[0] != "2.9.0"):
            raise RuntimeError("requires_ray_2580_vllm_0112_torch_290")
        vllm, sllm = base.package_root("vllm"), base.package_root("sllm")
        if args.apply:
            install(vllm, sllm, args.source_root, args.metadata_root)
        report.update(inspect(vllm, sllm, args.source_root, args.metadata_root), versions=versions)
        if report["all_source_checks_passed"]:
            for name in ALL_MODULES:
                module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
                if base.sha256(Path(module.__file__)) != report["source_sha256"][name]:
                    raise RuntimeError("joint_probe_loaded_module_hash_mismatch:" + name)
            from sllm.spot.model_context import formal_model_context_readiness
            if formal_model_context_readiness()["formal_ready"]:
                raise RuntimeError("joint_probe_must_not_enable_formal_runs")
        report["status"] = ("joint_probe_source_present_runtime_unverified"
                            if report["all_source_checks_passed"] else "missing_source_support")
    print(json.dumps(report, indent=2), flush=True)
    return 2 if report["status"] == "missing_source_support" else 0


if __name__ == "__main__":
    raise SystemExit(main())
