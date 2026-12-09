#!/usr/bin/env python3
"""r5 exact three-file kernel profiles; source evidence is NOT CUDA proof.

Default runtime policy is the observed/reconstructed r12 sparse-config tuple.
The old upstream-only inspector/r4 artifact remain unchanged. No GPU imports.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from inspect_qwen_runtime_contract import package_root, version

PIN = "275de34170654274616082721348b7edd9741d32"
KERNEL_FILE = "model_executor/layers/fused_moe/fused_moe.py"
CONFIG_FILE = "model_executor/layers/fused_moe/config.py"
ALIGN_FILE = "model_executor/layers/fused_moe/moe_align_block_size.py"
UPSTREAM_PROFILE = "upstream_vllm_0_11_2_kernel_tuple"
PATCHED_PROFILE = "spotserve_r12_sparse_config_kernel_tuple_v1"
SOURCE_PROFILES = {
    UPSTREAM_PROFILE: {
        KERNEL_FILE: "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829",
        CONFIG_FILE: "b799674d7f4dcc1d98771e4f8f2bf807cff97d86c9d68c9c972c2243333c104c",
        ALIGN_FILE: "4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6",
    },
    PATCHED_PROFILE: {
        KERNEL_FILE: "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829",
        CONFIG_FILE: "742f8ead74fa2fb9a90b8222e6d50fa595a63fb0eb3d86a321de1da4b4fbbd89",
        ALIGN_FILE: "4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6",
    },
}
EXPECTED = SOURCE_PROFILES[PATCHED_PROFILE]
PATCH_PROVENANCE = {
    "runtime_sparse_a2a.patch": "0b0cae049aa236ea943de0e7ec88af4e838a5a3932ed37fb268e3ee30a95dd1b",
}
PARAMETERS = ("hidden_states", "w1", "w2", "topk_weights", "topk_ids", "inplace",
    "activation", "apply_router_weight_on_input", "global_num_experts", "expert_map",
    "quant_config", "allow_deep_gemm", "allow_cutlass_block_scaled_grouped_gemm")


def _allowed(profiles):
    result = (PATCHED_PROFILE,) if profiles is None else profiles
    if (not isinstance(result, (list, tuple)) or not result
            or any(not isinstance(p, str) or p not in SOURCE_PROFILES for p in result)
            or len(set(result)) != len(result)):
        raise ValueError("distinct_named_reviewed_kernel_profiles_required")
    return tuple(result)


def inspect(vllm_root=None, *, allowed_profiles=None):
    allowed = _allowed(allowed_profiles)
    explicit = vllm_root is not None
    root = Path(vllm_root) if explicit else package_root("vllm")
    report = dict(status="blocked_kernel_sources", source_origin=("explicit_offline_fixture"
        if explicit else "installed_distribution_files"), vllm_version=version("vllm"),
        pinned_commit=PIN, sources={}, GPU_requests_added=False, formal_ready=False,
        allowed_source_profiles=list(allowed), matched_source_profile=None,
        reviewed_patch_sha256={}, source_errors=[],
        scope="complete_three_kernel_files_not_whole_Image_or_native_execution")
    try:
        if root is None:
            raise RuntimeError("installed_vllm_source_required")
        root = root.resolve()
        for name in EXPECTED:
            path = root / name
            row = report["sources"][name] = dict(path=str(path))
            try:
                if path.is_symlink() or path.resolve() != path or not path.is_file():
                    raise RuntimeError("regular_kernel_source_required:" + name)
                raw = path.read_bytes()
                row["sha256"] = hashlib.sha256(raw).hexdigest()
                tree = ast.parse(raw)
                if name == KERNEL_FILE:
                    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                              and n.name == "fused_experts")
                    if (tuple(a.arg for a in fn.args.args) != PARAMETERS or fn.decorator_list
                            or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg):
                        raise RuntimeError("unreviewed_fused_experts_API")
            except Exception as exc:
                row["error"] = repr(exc)
                report["source_errors"].append(name)
        if report["source_errors"]:
            raise RuntimeError("complete_regular_kernel_sources_required")
        matched = next((p for p in allowed if all(report["sources"][name]["sha256"] == sha
                        for name, sha in SOURCE_PROFILES[p].items())), None)
        if matched is None:
            raise RuntimeError("unreviewed_complete_kernel_source_tuple")
        report.update(matched_source_profile=matched,
                      reviewed_patch_sha256=(dict(PATCH_PROVENANCE) if matched == PATCHED_PROFILE else {}))
        if not explicit and report["vllm_version"] != "0.11.2":
            raise RuntimeError("installed_vllm_0_11_2_required")
        report["status"] = "passed_pinned_kernel_source_only"
    except Exception as exc:
        report["error"] = repr(exc)
    return report


def require_installed(report):
    """Runtime r5 accepts ONLY the complete reviewed sparse-config profile."""
    if (not isinstance(report, dict) or report.get("status") != "passed_pinned_kernel_source_only"
            or report.get("source_origin") != "installed_distribution_files"
            or report.get("vllm_version") != "0.11.2" or report.get("pinned_commit") != PIN
            or report.get("allowed_source_profiles") != [PATCHED_PROFILE]
            or report.get("matched_source_profile") != PATCHED_PROFILE
            or report.get("reviewed_patch_sha256") != PATCH_PROVENANCE
            or report.get("source_errors") != [] or "error" in report
            or report.get("GPU_requests_added") is not False or report.get("formal_ready") is not False
            or not isinstance(report.get("sources"), dict)
            or set(report["sources"]) != set(EXPECTED)
            or any(not isinstance(report["sources"][n], dict)
                   or report["sources"][n].get("sha256") != s
                   or "error" in report["sources"][n] for n, s in EXPECTED.items())):
        raise RuntimeError("installed_reviewed_complete_kernel_profile_required_before_GPU_probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, help="Offline fixture, NEVER CUDA authorization")
    parser.add_argument("--profile", choices=tuple(SOURCE_PROFILES), default=PATCHED_PROFILE)
    args = parser.parse_args()
    result = inspect(args.vllm_root, allowed_profiles=(args.profile,))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed_pinned_kernel_source_only" else 2)
