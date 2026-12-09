#!/usr/bin/env python3
"""Install source-only pause hooks during IMAGE BUILD, or inspect without GPUs.

No serving process, Ray actor, model, GPU allocation or KV tensor is created.
A successful source check is NOT an EngineCore pause/resume correctness pass.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

MODULES = {
    "sllm/spot/model_context.py": "spot/model_context.py",
    "sllm/vllm_context_fence.py": "vllm_context_fence.py",
    "sllm/spot/context_fence_adapter.py": "spot/context_fence_adapter.py",
}
PATCH = "sllm_store/vllm_patch/runtime_context_fence.patch"
ELASTIC_METADATA = "sllm_store/vllm_patch/runtime_elastic_ep.patch"
MARKERS = {
    "v1/engine/__init__.py": ("SPOTSERVE_CONTEXT_CONTROL",),
    "v1/engine/core.py": (
        "def prepare_context_fence(", "def prepare_context_fence_resume(",
        "def _spotserve_dispatch_client_request(", "guard_core_utility(self, method_name)",
    ),
    "v1/engine/coordinator.py": ("CoordinatorContextFence", "context_resume=True"),
    "v1/engine/core_client.py": (
        "def _spotserve_add_request_unfenced_async(", "_spotserve_context_capabilities",
    ),
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_manifest(root):
    files = {}
    for name in (*MODULES, PATCH, ELASTIC_METADATA):
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise RuntimeError("source_file_missing_or_symlink: " + str(path))
        if name.endswith(".py"):
            ast.parse(path.read_text(), filename=str(path))
        files[name] = sha256(path)
    patch_text = (root / PATCH).read_text()
    expected = {"vllm/" + path for path in MARKERS}
    for prefix in ("--- a/", "+++ b/"):
        targets = re.findall("^" + re.escape(prefix) + r"([^\n]+)$", patch_text, flags=re.M)
        if len(targets) != 4 or set(targets) != expected:
            raise RuntimeError("context_patch_must_target_exactly_four_engine_files")
    return files


def executable_patch_lines(path):
    return [line for line in path.read_text().splitlines()
            if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]


def request_type_values(path):
    tree = ast.parse(path.read_text())
    request_types = next((node for node in tree.body if isinstance(node, ast.ClassDef)
                          and node.name == "EngineCoreRequestType"), None)
    values = {}
    if request_types is not None:
        for node in request_types.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        values[target.id] = node.value.value
    return values


def patch_command(root, patch_text, *, reverse=False, dry_run=True):
    command = ["patch", "--batch", "--force", "--fuzz=0", "--no-backup-if-mismatch", "-p2",
               "-d", str(root)]
    if reverse:
        command.append("-R")
    if dry_run:
        command.append("--dry-run")
    return subprocess.run(command, input=patch_text, text=True, capture_output=True, timeout=30)


def install_sources(vllm_root, sllm_root, source_root):
    """Only called by the CLI after the explicit image-build guard/version check."""
    manifest = source_manifest(source_root)
    for name in MARKERS:
        target = vllm_root / name
        if not target.is_file() or target.is_symlink():
            raise RuntimeError("vllm_target_missing_or_symlink: " + str(target))
        ast.parse(target.read_text(), filename=str(target))
    for relative in MODULES.values():
        target = sllm_root / relative
        if not target.parent.is_dir() or target.is_symlink():
            raise RuntimeError("sllm_target_package_missing_or_symlink: " + str(target))
    types = request_type_values(vllm_root / "v1/engine/__init__.py")
    if not types or any(value == b"\x05" and name != "SPOTSERVE_CONTEXT_CONTROL"
                        for name, value in types.items()):
        raise RuntimeError("request_type_05_conflict_or_enum_missing_before_patch")
    text = (source_root / PATCH).read_text()
    forward = patch_command(vllm_root, text)
    if forward.returncode == 0:
        result = patch_command(vllm_root, text, dry_run=False)
        if result.returncode:
            raise RuntimeError("context_patch_apply_failed: " + result.stdout + result.stderr)
        action = "applied"
    else:
        reverse = patch_command(vllm_root, text, reverse=True)
        if reverse.returncode:
            raise RuntimeError("context_patch_incompatible_no_retry: " + forward.stdout + forward.stderr)
        action = "already_applied"
    for source, relative in MODULES.items():
        shutil.copyfile(source_root / source, sllm_root / relative)
    checked = inspect_sources(vllm_root, sllm_root, source_root)
    if not checked["all_source_checks_passed"]:
        raise RuntimeError("context_patch_post_install_source_check_failed")
    return {"patch_action": action, "source_sha256": manifest, **checked}


def inspect_sources(vllm_root, sllm_root, source_root):
    manifest = source_manifest(source_root)
    rows = {}
    for name, markers in MARKERS.items():
        path = vllm_root / name
        source = path.read_text() if path.is_file() else ""
        syntax_ok = False
        try:
            if source:
                ast.parse(source, filename=str(path))
                syntax_ok = True
        except SyntaxError:
            pass
        rows[str(path)] = {"exists": path.is_file(), "syntax_ok": syntax_ok,
                           "markers": {marker: marker in source for marker in markers},
                           "sha256": sha256(path) if path.is_file() else None}
    modules = {}
    for source, relative in MODULES.items():
        path = sllm_root / relative
        actual = sha256(path) if path.is_file() else None
        modules[str(path)] = {"exists": path.is_file(), "sha256": actual,
                              "matches_bundle": actual == manifest[source]}
    request_types_ok = False
    enum_path = vllm_root / "v1/engine/__init__.py"
    if rows[str(enum_path)]["syntax_ok"]:
        values = request_type_values(enum_path)
        request_types_ok = (values.get("SPOTSERVE_CONTEXT_CONTROL") == b"\x05"
                            and len(values.values()) == len(set(values.values())))
    passed = (request_types_ok and all(row["exists"] and row["syntax_ok"]
              and all(row["markers"].values()) for row in rows.values())
              and all(row["matches_bundle"] for row in modules.values()))
    return {"all_source_checks_passed": passed, "engine_files": rows,
            "sllm_modules": modules, "request_type_enum_valid": request_types_ok}


def package_root(name):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError("required_package_missing: " + name)
    return Path(spec.origin).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--apply", action="store_true", help="IMAGE BUILD ONLY")
    mode.add_argument("--check", action="store_true", help="read installed sources; no GPU work")
    mode.add_argument("--describe", action="store_true", help="check bundle without Ray/vLLM installed")
    parser.add_argument("--source-root", type=Path, default=Path(os.environ.get(
        "SPOTSERVE_CONTEXT_FENCE_SOURCES", Path(__file__).resolve().parents[2])))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-root", type=Path, default=Path("/app/vllm_patch"))
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        raise FileExistsError("refusing_to_replace_existing_report: " + str(args.output))
    if args.apply and os.getenv("SPOTSERVE_CONTEXT_FENCE_IMAGE_BUILD") != "1":
        raise RuntimeError("apply_is_for_image_build_only_not_running_ray_pods")
    manifest = source_manifest(args.source_root)
    report = {"scope": "context_fence_source_support_not_engine_or_kv_correctness",
              "source_sha256": manifest, "engine_pause_resume_verified": False,
              "kv_recovery_verified": False, "formal_ready": False}
    if args.describe:
        report["status"] = "bundle_validated_no_runtime_check"
    else:
        versions = {name: version(name) for name in ("ray", "vllm", "torch")}
        if (versions["ray"] != "2.58.0" or versions["vllm"] != "0.11.2"
                or versions["torch"].split("+")[0] != "2.9.0"):
            raise RuntimeError("requires_ray_2580_vllm_0112_torch_290")
        vllm_root, sllm_root = package_root("vllm"), package_root("sllm")
        metadata_path = args.metadata_root / "runtime_elastic_ep.patch"
        if args.apply and (not metadata_path.is_file() or
                executable_patch_lines(metadata_path) !=
                executable_patch_lines(args.source_root / ELASTIC_METADATA)):
            raise RuntimeError("base_elastic_patch_executable_changes_differ_no_update")
        result = (install_sources(vllm_root, sllm_root, args.source_root) if args.apply
                  else inspect_sources(vllm_root, sllm_root, args.source_root))
        if args.apply:
            # Only hunk positions/trailing context differ. Keep r8's existing
            # reverse checks valid after the new client hook is inserted.
            shutil.copyfile(args.source_root / ELASTIC_METADATA, metadata_path)
        result["elastic_patch_metadata_matches_bundle"] = (
            metadata_path.is_file() and sha256(metadata_path) == manifest[ELASTIC_METADATA])
        result["all_source_checks_passed"] &= result["elastic_patch_metadata_matches_bundle"]
        report.update(result, versions=versions)
        if result["all_source_checks_passed"]:
            loaded = {}
            for source in MODULES:
                name = source.removesuffix(".py").replace("/", ".")
                module = importlib.import_module(name)
                loaded[source] = sha256(Path(module.__file__))
                if loaded[source] != manifest[source]:
                    raise RuntimeError("loaded_sllm_source_does_not_match_bundle: " + name)
            report["loaded_sllm_sha256"] = loaded
            fence = importlib.import_module("sllm.vllm_context_fence")
            adapter = importlib.import_module("sllm.spot.context_fence_adapter")
            contracts = importlib.import_module("sllm.spot.model_context")
            if (fence.FENCE_ABI != 1 or not hasattr(adapter, "SourceContextFence")
                    or contracts.formal_model_context_readiness()["formal_ready"] is not False):
                raise RuntimeError("context_module_abi_or_formal_gate_mismatch")
        report["status"] = ("source_support_present_runtime_unverified"
                            if result["all_source_checks_passed"] else "missing_source_support")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as stream:
            json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 2 if report["status"] == "missing_source_support" else 0


if __name__ == "__main__":
    raise SystemExit(main())
