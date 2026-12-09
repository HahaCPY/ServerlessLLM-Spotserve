#!/usr/bin/env python3
"""Build-only frozen staging support, or read-only installed source checks."""

import argparse
import ast
import importlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import tempfile

import context_fence_image as base

EXTRA_MODULES = {
    "sllm/vllm_model_context.py": "vllm_model_context.py",
    "sllm/vllm_retained_ep.py": "vllm_retained_ep.py",
    "sllm/vllm_retained_ep_core.py": "vllm_retained_ep_core.py",
    "sllm/vllm_frozen_weight_stage.py": "vllm_frozen_weight_stage.py",
    "sllm/spot/retained_ep_adapter.py": "spot/retained_ep_adapter.py",
    "sllm/spot/frozen_weight_stage_adapter.py": "spot/frozen_weight_stage_adapter.py",
}
PATCHES = tuple("sllm_store/vllm_patch/" + name for name in (
    "runtime_model_context_inventory.patch", "runtime_retained_ep_staging.patch",
    "runtime_frozen_weight_stage.patch",
))
TARGETS = ("v1/engine/core.py", "v1/worker/worker_base.py")


def manifest(source):
    result = base.source_manifest(source)
    for name in (*EXTRA_MODULES, *PATCHES):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("frozen_stage_source_missing_or_symlink: " + str(path))
        if name.endswith(".py"):
            ast.parse(path.read_text(), filename=str(path))
        result[name] = base.sha256(path)
    return result


def apply_patches(root, source):
    for name in PATCHES:
        text = (source / name).read_text()
        forward = base.patch_command(root, text)
        if forward.returncode == 0:
            result = base.patch_command(root, text, dry_run=False)
            if result.returncode:
                raise RuntimeError("frozen_stage_apply_failed: " + result.stdout + result.stderr)
        elif base.patch_command(root, text, reverse=True).returncode:
            raise RuntimeError("frozen_stage_incompatible_no_retry: " + forward.stdout + forward.stderr)


def install(vllm_root, sllm_root, source, metadata):
    manifest(source)
    prerequisite = base.inspect_sources(vllm_root, sllm_root, source)
    if (not prerequisite["request_type_enum_valid"] or any(
            not row["syntax_ok"] or not all(row["markers"].values())
            for row in prerequisite["engine_files"].values())
            or not (metadata / "runtime_elastic_ep.patch").is_file()
            or base.sha256(metadata / "runtime_elastic_ep.patch")
            != base.sha256(source / base.ELASTIC_METADATA)):
        raise RuntimeError("frozen_stage_requires_checked_r9_engine_and_elastic_metadata")
    for relative in {**base.MODULES, **EXTRA_MODULES}.values():
        target = sllm_root / relative
        if not target.parent.is_dir() or target.is_symlink():
            raise RuntimeError("frozen_stage_install_target_missing_or_symlink")
    # Validate the ENTIRE ordered patch sequence on copies before touching the
    # installed package. Never patch running sessions or retry with fuzz.
    with tempfile.TemporaryDirectory(prefix="frozen-stage-build-preflight-") as tmp:
        candidate = Path(tmp)
        for relative in TARGETS:
            original, target = vllm_root / relative, candidate / relative
            if not original.is_file() or original.is_symlink():
                raise RuntimeError("frozen_stage_vllm_target_missing_or_symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        apply_patches(candidate, source)
        for relative in TARGETS:
            ast.parse((candidate / relative).read_text())
    apply_patches(vllm_root, source)
    for name, relative in {**base.MODULES, **EXTRA_MODULES}.items():
        shutil.copyfile(source / name, sllm_root / relative)
    for name in PATCHES:
        shutil.copyfile(source / name, metadata / Path(name).name)


def inspect(vllm_root, sllm_root, source, metadata):
    expected = manifest(source)
    result = base.inspect_sources(vllm_root, sllm_root, source)
    modules = {}
    for name, relative in EXTRA_MODULES.items():
        path = sllm_root / relative
        modules[name] = path.is_file() and base.sha256(path) == expected[name]
    patches = {}
    for name in PATCHES:
        installed = metadata / Path(name).name
        patches[name] = (installed.is_file() and base.sha256(installed) == expected[name]
                         and base.patch_command(vllm_root, (source / name).read_text(),
                                                reverse=True).returncode == 0)
    elastic = metadata / "runtime_elastic_ep.patch"
    passed = (result["all_source_checks_passed"] and all(modules.values())
              and all(patches.values()) and elastic.is_file()
              and base.sha256(elastic) == expected[base.ELASTIC_METADATA])
    return {"all_source_checks_passed": passed, "source_sha256": expected,
            "base_fence_checks": result, "extra_modules": modules, "patches": patches}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--describe", action="store_true")
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get(
        "SPOTSERVE_CONTEXT_FENCE_SOURCES", Path(__file__).resolve().parents[2])))
    parser.add_argument("--metadata-root", type=Path, default=Path("/app/vllm_patch"))
    args = parser.parse_args(argv)
    if args.apply and os.getenv("SPOTSERVE_FROZEN_WEIGHT_STAGE_IMAGE_BUILD") != "1":
        raise RuntimeError("frozen_stage_apply_is_for_image_build_only")
    report = {"scope": "frozen_weight_staging_source_support_not_native_gpu_or_resize_success",
              "source_sha256": manifest(args.source_root), "formal_ready": False,
              "kv_recovery_verified": False, "resize_committed": False}
    if args.describe:
        report["status"] = "bundle_validated_no_runtime_check"
    else:
        versions = {name: version(name) for name in ("ray", "vllm", "torch")}
        if (versions["ray"] != "2.58.0" or versions["vllm"] != "0.11.2"
                or versions["torch"].split("+")[0] != "2.9.0"):
            raise RuntimeError("requires_ray_2580_vllm_0112_torch_290")
        vllm_root, sllm_root = base.package_root("vllm"), base.package_root("sllm")
        if args.apply:
            install(vllm_root, sllm_root, args.source_root, args.metadata_root)
        report.update(inspect(vllm_root, sllm_root, args.source_root, args.metadata_root),
                      versions=versions)
        passed = report["all_source_checks_passed"]
        if passed:
            for name in {**base.MODULES, **EXTRA_MODULES}:
                module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
                if base.sha256(Path(module.__file__)) != report["source_sha256"][name]:
                    raise RuntimeError("frozen_stage_loaded_module_hash_mismatch: " + name)
            from sllm.vllm_frozen_weight_stage import FROZEN_WEIGHT_STAGE_ABI
            from sllm.spot.model_context import formal_model_context_readiness
            if FROZEN_WEIGHT_STAGE_ABI != 1 or formal_model_context_readiness()["formal_ready"]:
                raise RuntimeError("frozen_stage_abi_or_formal_gate_mismatch")
        report["status"] = ("frozen_weight_stage_source_present_runtime_unverified" if passed
                            else "missing_source_support")
    print(json.dumps(report, indent=2), flush=True)
    return 2 if report["status"] == "missing_source_support" else 0


if __name__ == "__main__":
    raise SystemExit(main())
