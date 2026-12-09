#!/usr/bin/env python3
"""Read installed source/metadata only; never import vLLM, torch, Ray or NIXL.

Run in an existing Ray image terminal, not the torch-free Workspace IDE, to
compare its loader files. Matching source is NOT active-engine/kernel evidence.
"""

import argparse
import ast
import hashlib
from importlib import metadata
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import socket
import sys

PINNED_COMMIT = "275de34170654274616082721348b7edd9741d32"
EXPECTED = {
    "model_executor/models/qwen2_moe.py":
        "b406d02ecf56e5dc009e56acb4fa5c0447959db4174a7a3986932019f91ef48d",
    "model_executor/layers/fused_moe/layer.py":
        "325702cc8728990de2871bb423deaa9a8fe0bcc1b7c1e37ba9fb86af154b8d25",
    "model_executor/layers/fused_moe/unquantized_fused_moe_method.py":
        "1f139ca99d26e022e8b0101fb103d1ddca3fccd6c2a5f83f09bd789d5d2ec701",
}
UPSTREAM_PROFILE = "upstream_vllm_0_11_2"
PATCHED_PROFILE = "spotserve_loader_elastic_ep_moe_metadata_v1"
SOURCE_PROFILES = {
    UPSTREAM_PROFILE: EXPECTED,
    PATCHED_PROFILE: {
        "model_executor/models/qwen2_moe.py":
            "a84e2a651a9805d8db36a4fe80541cb46a5da3d789a1b1079fcb71b998bb5157",
        "model_executor/layers/fused_moe/layer.py": EXPECTED[
            "model_executor/layers/fused_moe/layer.py"],
        "model_executor/layers/fused_moe/unquantized_fused_moe_method.py":
            "1417865a33ecb3897c594f5488d19a395bbf4413f9bb95c02c58c7b8e538de81",
    },
}
# These patch bytes reconstruct the two observed Head files exactly. This is
# provenance for THREE loader files, not an audit of the entire image/runtime.
PATCH_PROVENANCE = {
    "runtime_elastic_ep.patch":
        "3ace76a70ed875cb41b1ba5d16d9fc82d64483832617cc0ee6d11af4cc3b9b32",
    "runtime_moe_metadata.patch":
        "507dfe33300109bd0d8422545e12e5ea1ddc55f1697bd6c6f0e7f900e1b71609",
}
SLLM_FILES = (
    "vllm_model_context.py", "vllm_retained_ep.py", "vllm_retained_install.py",
    "vllm_context_fence.py", "vllm_qwen8_weight_stage.py",
    "vllm_frozen_moe_forward.py",
)


def package_root(name):
    try:
        candidate = Path(metadata.distribution(name).locate_file(name))
        if candidate.is_dir():
            return candidate
    except metadata.PackageNotFoundError:
        pass
    # Find only the top-level package; do not execute its __init__ or imports.
    spec = PathFinder.find_spec(name, sys.path)
    locations = list(spec.submodule_search_locations or ()) if spec else []
    return Path(locations[0]) if len(locations) == 1 else None


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def installed_profile_matches(report, profile):
    """Validate a complete installed-source report; offline roots are not proof."""
    if (not isinstance(profile, str) or profile not in SOURCE_PROFILES or not isinstance(report, dict)
            or report.get("status") != "passed_pinned_loader_source_only"
            or report.get("matched_source_profile") != profile
            or report.get("source_origin") != "installed_distribution_files"
            or not isinstance(report.get("versions"), dict)
            or report["versions"].get("vllm") != "0.11.2"):
        return False
    rows = report.get("loader_sources", {})
    return isinstance(rows, dict) and set(rows) == set(EXPECTED) and all(
        isinstance(rows[name], dict)
        and rows[name].get("sha256") == checksum
        and rows[name].get("expected_sha256") == checksum
        and rows[name].get("pinned_source_match") is True
        for name, checksum in SOURCE_PROFILES[profile].items())


def inspect(vllm_root=None, sllm_root=None, *, allowed_profiles=None):
    # Default remains upstream-only for existing non-layout callers. A caller
    # may select named reviewed profiles, never supply replacement hashes.
    allowed = (UPSTREAM_PROFILE,) if allowed_profiles is None else allowed_profiles
    if (not isinstance(allowed, (tuple, list)) or not allowed
            or any(not isinstance(p, str) or p not in SOURCE_PROFILES for p in allowed)
            or len(set(allowed)) != len(allowed)):
        raise ValueError("nonempty_distinct_reviewed_source_profiles_required")
    explicit = vllm_root is not None
    vllm_root = Path(vllm_root) if explicit else package_root("vllm")
    sllm_root = Path(sllm_root) if sllm_root is not None else package_root("sllm")
    rows = {}
    for name, expected in EXPECTED.items():
        path = vllm_root / name if vllm_root is not None else None
        try:
            raw = path.read_bytes() if path is not None else b""
            actual = hashlib.sha256(raw).hexdigest()
            ast.parse(raw.decode("utf-8"))
            rows[name] = dict(path=str(path), sha256=actual, expected_sha256=expected,
                              pinned_source_match=path is not None and actual == expected,
                              upstream_source_match=path is not None and actual == expected)
        except (OSError, UnicodeError, SyntaxError) as exc:
            rows[name] = dict(path=str(path), pinned_source_match=False,
                              error=type(exc).__name__)
    modules = {}
    for name in SLLM_FILES:
        path = sllm_root / name if sllm_root is not None else None
        try:
            raw = path.read_bytes() if path is not None else None
            modules[name] = dict(present=raw is not None,
                sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None)
        except OSError as exc:
            modules[name] = dict(present=False, error=type(exc).__name__)
    # Match the complete tuple. Per-file membership would accept unreviewed
    # upstream/patched hybrids and is intentionally not sufficient.
    matched = next((profile for profile in allowed if all(
        rows[name].get("sha256") == checksum and "error" not in rows[name]
        for name, checksum in SOURCE_PROFILES[profile].items())), None)
    if matched is not None:
        for name, checksum in SOURCE_PROFILES[matched].items():
            rows[name].update(expected_sha256=checksum, pinned_source_match=True)
    versions = {name: version(name) for name in ("vllm", "torch", "ray", "nixl")}
    passed = matched is not None and (explicit or versions["vllm"] == "0.11.2")
    return dict(status="passed_pinned_loader_source_only" if passed else "blocked_source_or_version",
        scope="read_only_source_and_distribution_metadata_not_active_engine_layout",
        hostname=socket.gethostname(), pinned_vllm_commit=PINNED_COMMIT,
        source_origin="explicit_offline_root" if explicit else "installed_distribution_files",
        allowed_source_profiles=list(allowed), matched_source_profile=matched,
        source_profile_scope="exact_three_loader_files_not_entire_image_or_active_backend",
        reviewed_patch_sha256=dict(PATCH_PROVENANCE) if matched == PATCHED_PROFILE else {},
        versions=versions, loader_sources=rows, sllm_module_files=modules,
        relevant_environment={key: os.environ.get(key) for key in (
            "VLLM_USE_FLASHINFER_MOE_FP16", "VLLM_ROCM_MOE_PADDING",
            "VLLM_CPU_SGL_KERNEL")},
        environment_is_not_active_kernel_proof=True,
        active_model_layout_verified=False, runtime_rebinding_verified=False,
        GPU_requests_added=False, formal_ready=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path,
                        help="Explicit offline source fixture; not installed-runtime evidence")
    parser.add_argument("--sllm-root", type=Path)
    parser.add_argument("--source-profile", action="append", choices=tuple(SOURCE_PROFILES),
                        help="Allow a named complete SHA tuple; default is upstream-only")
    args = parser.parse_args(argv)
    report = inspect(args.vllm_root, args.sllm_root, allowed_profiles=args.source_profile)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed_pinned_loader_source_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
