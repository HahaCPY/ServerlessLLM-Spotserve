#!/usr/bin/env python3
"""Exact r12->tiny frozen-MoE forward build upgrade; check mode is read-only."""

import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import joint_topology_probe_image as previous

base = previous.base
MODULES = {
    "sllm/vllm_frozen_moe_forward.py": "vllm_frozen_moe_forward.py",
    "sllm/spot/frozen_moe_forward_adapter.py": "spot/frozen_moe_forward_adapter.py",
}
REPLACED = {"sllm/vllm_frozen_weight_stage.py": "vllm_frozen_weight_stage.py"}
R12_STAGE_SHA256 = "4ac85271e0060393cc62bbb1a557a290dd034c93a389a1c376ed2d307aa1e350"
PATCH = "sllm_store/vllm_patch/runtime_frozen_moe_forward.patch"
PREDECESSOR_ROOT = Path("/opt/spotserve-joint-probe")


def manifest(source):
    report = previous.manifest(source)
    for name in (*MODULES, PATCH):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("moe_forward_source_missing_or_symlink:" + name)
        if name.endswith(".py"):
            ast.parse(path.read_text(), filename=name)
        report[name] = base.sha256(path)
    return report


def inherited_patches():
    return (*previous.previous.previous.PATCHES, base.PATCH,
            previous.previous.PATCH, *previous.PATCHES)


def inspect(vllm, sllm, source, metadata):
    expected = manifest(source)
    old = previous.inspect(vllm, sllm, source, metadata)
    modules = {name: (sllm / relative).is_file() and not (sllm / relative).is_symlink()
               and base.sha256(sllm / relative) == expected[name] for name, relative in MODULES.items()}
    installed = metadata / Path(PATCH).name
    patch = (installed.is_file() and not installed.is_symlink()
             and base.sha256(installed) == expected[PATCH]
             and base.patch_command(vllm, (source / PATCH).read_text(), reverse=True).returncode == 0)
    return {"all_source_checks_passed": old["all_source_checks_passed"] and all(modules.values()) and patch,
            "source_sha256": expected, "r12_checks": old, "moe_forward_modules": modules,
            "moe_forward_patch_reverse_ok": patch}


def install(vllm, sllm, source, metadata, predecessor=PREDECESSOR_ROOT):
    expected = manifest(source)
    if inspect(vllm, sllm, source, metadata)["all_source_checks_passed"]:
        return
    if (base.sha256(predecessor / "sllm/vllm_frozen_weight_stage.py") != R12_STAGE_SHA256
            or not previous.inspect(vllm, sllm, predecessor, metadata)["all_source_checks_passed"]):
        raise RuntimeError("moe_forward_requires_exact_checked_r12_predecessor")
    if not metadata.is_dir() or metadata.is_symlink():
        raise RuntimeError("moe_forward_metadata_root_invalid")
    target = sllm / "vllm_frozen_weight_stage.py"
    if target.is_symlink() or not target.is_file() or base.sha256(target) != R12_STAGE_SHA256:
        raise RuntimeError("moe_forward_unknown_predecessor_module_no_overwrite")
    for name, relative in MODULES.items():
        target = sllm / relative
        if (not target.parent.is_dir() or target.is_symlink()
                or (target.exists() and (not target.is_file() or base.sha256(target) != expected[name]))):
            raise RuntimeError("moe_forward_unknown_new_module_no_overwrite:" + name)
    installed = metadata / Path(PATCH).name
    if installed.is_symlink() or (installed.exists() and (
            not installed.is_file() or base.sha256(installed) != expected[PATCH])):
        raise RuntimeError("moe_forward_unknown_patch_metadata_no_overwrite")
    text = (source / PATCH).read_text()
    # All affected worker syntax and all inherited individual reverse checks
    # are verified on disposable copies before any installed-file write.
    with tempfile.TemporaryDirectory(prefix="moe-forward-build-preflight-") as tmp:
        candidate = Path(tmp)
        for relative in (*base.MARKERS, "v1/worker/worker_base.py"):
            original, target = vllm / relative, candidate / relative
            if not original.is_file() or original.is_symlink():
                raise RuntimeError("moe_forward_engine_target_invalid")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        if base.patch_command(candidate, text).returncode:
            raise RuntimeError("moe_forward_patch_incompatible_no_retry")
        result = base.patch_command(candidate, text, dry_run=False)
        if result.returncode:
            raise RuntimeError("moe_forward_preflight_patch_apply_failed")
        ast.parse((candidate / "v1/worker/worker_base.py").read_text())
        for name in (*inherited_patches(), PATCH):
            if base.patch_command(candidate, (source / name).read_text(), reverse=True).returncode:
                raise RuntimeError("moe_forward_breaks_inherited_reverse_check:" + name)
    if base.patch_command(vllm, text, dry_run=False).returncode:
        raise RuntimeError("moe_forward_patch_apply_failed")
    for name, relative in {**MODULES, **REPLACED}.items():
        shutil.copyfile(source / name, sllm / relative)
    shutil.copyfile(source / PATCH, installed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("apply", "check", "describe"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--source-root", type=Path, default=Path(os.getenv(
        "SPOTSERVE_CONTEXT_FENCE_SOURCES", Path(__file__).resolve().parents[2])))
    parser.add_argument("--metadata-root", type=Path, default=Path("/app/vllm_patch"))
    parser.add_argument("--predecessor-root", type=Path, default=PREDECESSOR_ROOT)
    args = parser.parse_args(argv)
    if args.apply and os.getenv("SPOTSERVE_FROZEN_MOE_FORWARD_IMAGE_BUILD") != "1":
        raise RuntimeError("moe_forward_apply_is_for_image_build_only")
    report = {"scope": "tiny_MoE_forward_source_support_not_full_engine_resize_or_KV_success",
              "source_sha256": manifest(args.source_root), "formal_ready": False,
              "full_model_forward_tested": False, "resize_committed": False, "kv_recovery_verified": False}
    if args.describe:
        report["status"] = "bundle_validated_no_runtime_check"
    else:
        versions = {name: previous.previous.previous.version(name) for name in ("ray", "vllm", "torch")}
        if (versions["ray"] != "2.58.0" or versions["vllm"] != "0.11.2"
                or versions["torch"].split("+")[0] != "2.9.0"):
            raise RuntimeError("requires_ray_2580_vllm_0112_torch_290")
        vllm, sllm = base.package_root("vllm"), base.package_root("sllm")
        if args.apply:
            install(vllm, sllm, args.source_root, args.metadata_root, args.predecessor_root)
        report.update(inspect(vllm, sllm, args.source_root, args.metadata_root), versions=versions)
        if report["all_source_checks_passed"]:
            for name in {**previous.ALL_MODULES, **MODULES}:
                module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
                if base.sha256(Path(module.__file__)) != report["source_sha256"][name]:
                    raise RuntimeError("moe_forward_loaded_module_hash_mismatch:" + name)
            from sllm.spot.model_context import formal_model_context_readiness
            if formal_model_context_readiness()["formal_ready"]:
                raise RuntimeError("moe_forward_cannot_enable_formal_gate")
        report["status"] = ("frozen_moe_forward_source_present_runtime_unverified"
                            if report["all_source_checks_passed"] else "missing_source_support")
    print(json.dumps(report, indent=2), flush=True)
    return 2 if report["status"] == "missing_source_support" else 0


if __name__ == "__main__":
    raise SystemExit(main())
