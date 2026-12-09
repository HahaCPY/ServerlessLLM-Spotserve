#!/usr/bin/env python3
"""Build-only temporary binding/rollback hook on the checked r10-r2 image."""

import argparse
import ast
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import frozen_weight_stage_image as previous

base = previous.base
MODULES = {"sllm/vllm_frozen_binding.py": "vllm_frozen_binding.py",
           "sllm/vllm_retained_install.py": "vllm_retained_install.py"}
PATCH = "sllm_store/vllm_patch/runtime_frozen_binding_probe.patch"
# Exact old r10-r2 module hashes; no unknown installed variant is overwritten.
R10_REPLACEMENTS = {
    # Explicit EP1 inventory support changes this source module, not vLLM's
    # installed binary stack. Accept only the immutable r10/r11 predecessor.
    "sllm/vllm_model_context.py": "7466bcf7451be26c7cd7ac29d2417da7ce0878c23460471837639c8d9d6f9f45",
    "sllm/vllm_frozen_weight_stage.py": "51360c4bb4986daafc7d54b82686cbedc94618fdccf74937f60970dafbb0009d",
    "sllm/spot/retained_ep_adapter.py": "e1642989af669a8e28376a0d8b031163f6108833f52a315d51a955cd997ebaec",
    "sllm/spot/frozen_weight_stage_adapter.py": "ac2a61a65e667cbb9a94be89ae566f7b2fe92ec97f57eb863835d09944bf1137",
}


def manifest(source):
    expected = previous.manifest(source)
    for name in (*MODULES, PATCH):
        path = source / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("binding_source_missing_or_symlink: " + str(path))
        if name.endswith(".py"):
            ast.parse(path.read_text())
        expected[name] = base.sha256(path)
    return expected


def apply_patch(root, source):
    text = (source / PATCH).read_text()
    if base.patch_command(root, text).returncode == 0:
        result = base.patch_command(root, text, dry_run=False)
        if result.returncode:
            raise RuntimeError("binding_patch_apply_failed: " + result.stdout + result.stderr)
    elif base.patch_command(root, text, reverse=True).returncode:
        raise RuntimeError("binding_patch_incompatible_no_retry")


def install(vllm_root, sllm_root, source, metadata):
    expected = manifest(source)
    existing = previous.inspect(vllm_root, sllm_root, source, metadata)
    if (not existing["base_fence_checks"]["all_source_checks_passed"]
            or not all(existing["patches"].values())):
        raise RuntimeError("binding_requires_checked_r10_r2_engine_and_metadata")
    for name, relative in {**base.MODULES, **previous.EXTRA_MODULES}.items():
        path = sllm_root / relative
        allowed = {expected[name], R10_REPLACEMENTS.get(name, expected[name])}
        if not path.is_file() or path.is_symlink() or base.sha256(path) not in allowed:
            raise RuntimeError("binding_unknown_installed_module_no_overwrite: " + name)
    for relative in MODULES.values():
        path = sllm_root / relative
        if (not path.parent.is_dir() or path.is_symlink()
                or (path.exists() and base.sha256(path) != expected["sllm/" + relative])):
            raise RuntimeError("binding_unknown_extra_module_no_overwrite")
    targets = (*base.MARKERS, "v1/worker/worker_base.py")
    with tempfile.TemporaryDirectory(prefix="binding-build-preflight-") as tmp:
        candidate = Path(tmp)
        for relative in targets:
            original, target = vllm_root / relative, candidate / relative
            if not original.is_file() or original.is_symlink():
                raise RuntimeError("binding_target_missing_or_symlink")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        apply_patch(candidate, source)
        for relative in targets:
            ast.parse((candidate / relative).read_text())
        for name in (*previous.PATCHES, base.PATCH, PATCH):
            if base.patch_command(candidate, (source / name).read_text(), reverse=True).returncode:
                raise RuntimeError("binding_breaks_previous_patch_reverse_check: " + name)
    apply_patch(vllm_root, source)
    for name, relative in {**previous.EXTRA_MODULES, **MODULES}.items():
        shutil.copyfile(source / name, sllm_root / relative)
    shutil.copyfile(source / PATCH, metadata / Path(PATCH).name)


def inspect(vllm_root, sllm_root, source, metadata):
    expected = manifest(source)
    old = previous.inspect(vllm_root, sllm_root, source, metadata)
    modules = {name: (sllm_root / relative).is_file()
               and base.sha256(sllm_root / relative) == expected[name]
               for name, relative in MODULES.items()}
    installed = metadata / Path(PATCH).name
    reverse_ok = (installed.is_file() and base.sha256(installed) == expected[PATCH]
                  and base.patch_command(vllm_root, (source / PATCH).read_text(), reverse=True).returncode == 0)
    return {"all_source_checks_passed": old["all_source_checks_passed"]
            and all(modules.values()) and reverse_ok, "source_sha256": expected,
            "previous_stage_checks": old, "binding_modules": modules,
            "binding_patch_reverse_ok": reverse_ok}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("apply", "check", "describe"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get(
        "SPOTSERVE_CONTEXT_FENCE_SOURCES", Path(__file__).resolve().parents[2])))
    parser.add_argument("--metadata-root", type=Path, default=Path("/app/vllm_patch"))
    args = parser.parse_args(argv)
    if args.apply and os.getenv("SPOTSERVE_FROZEN_BINDING_IMAGE_BUILD") != "1":
        raise RuntimeError("frozen_binding_apply_is_for_image_build_only")
    report = {"scope": "temporary_weight_binding_rollback_source_support_not_gpu_resize_or_kv",
              "source_sha256": manifest(args.source_root), "formal_ready": False,
              "resize_committed": False, "kv_recovery_verified": False}
    if args.describe:
        report["status"] = "bundle_validated_no_runtime_check"
    else:
        versions = {name: previous.version(name) for name in ("ray", "vllm", "torch")}
        if (versions["ray"] != "2.58.0" or versions["vllm"] != "0.11.2"
                or versions["torch"].split("+")[0] != "2.9.0"):
            raise RuntimeError("requires_ray_2580_vllm_0112_torch_290")
        vllm_root, sllm_root = base.package_root("vllm"), base.package_root("sllm")
        if args.apply:
            install(vllm_root, sllm_root, args.source_root, args.metadata_root)
        report.update(inspect(vllm_root, sllm_root, args.source_root, args.metadata_root), versions=versions)
        if report["all_source_checks_passed"]:
            for name in {**base.MODULES, **previous.EXTRA_MODULES, **MODULES}:
                module = importlib.import_module(name.removesuffix(".py").replace("/", "."))
                if base.sha256(Path(module.__file__)) != report["source_sha256"][name]:
                    raise RuntimeError("binding_loaded_module_hash_mismatch: " + name)
            from sllm.vllm_frozen_binding import FROZEN_BINDING_PROBE_ABI
            from sllm.spot.model_context import formal_model_context_readiness
            if FROZEN_BINDING_PROBE_ABI != 1 or formal_model_context_readiness()["formal_ready"]:
                raise RuntimeError("binding_abi_or_formal_gate_mismatch")
        report["status"] = ("frozen_binding_source_present_runtime_unverified"
                            if report["all_source_checks_passed"] else "missing_source_support")
    print(json.dumps(report, indent=2), flush=True)
    return 2 if report["status"] == "missing_source_support" else 0


if __name__ == "__main__":
    raise SystemExit(main())
