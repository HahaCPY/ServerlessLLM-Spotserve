#!/usr/bin/env python3
"""Read-only bounded vLLM kernel-source gate, no runtime/GPU imports."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

from inspect_qwen_runtime_contract import package_root, version

PIN = "275de34170654274616082721348b7edd9741d32"
KERNEL_FILE = "model_executor/layers/fused_moe/fused_moe.py"
EXPECTED = {
    KERNEL_FILE: "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829",
    "model_executor/layers/fused_moe/config.py":
        "b799674d7f4dcc1d98771e4f8f2bf807cff97d86c9d68c9c972c2243333c104c",
    "model_executor/layers/fused_moe/moe_align_block_size.py":
        "4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6",
}
PARAMETERS = ("hidden_states", "w1", "w2", "topk_weights", "topk_ids", "inplace",
    "activation", "apply_router_weight_on_input", "global_num_experts", "expert_map",
    "quant_config", "allow_deep_gemm", "allow_cutlass_block_scaled_grouped_gemm")


def inspect(vllm_root=None):
    explicit = vllm_root is not None
    root = Path(vllm_root) if explicit else package_root("vllm")
    report = dict(status="blocked_kernel_sources", source_origin=("explicit_offline_fixture"
        if explicit else "installed_distribution_files"), vllm_version=version("vllm"),
        pinned_commit=PIN, sources={}, GPU_requests_added=False, formal_ready=False,
        scope="three_kernel_source_files_not_whole_Image_or_native_execution")
    try:
        if root is None or (not explicit and report["vllm_version"] != "0.11.2"):
            raise RuntimeError("installed_vllm_0_11_2_required")
        root = root.resolve()
        for name, sha in EXPECTED.items():
            path = root / name
            if path.is_symlink() or path.resolve() != path or not path.is_file():
                raise RuntimeError("regular_kernel_source_required:" + name)
            raw = path.read_bytes()
            observed = hashlib.sha256(raw).hexdigest()
            report["sources"][name] = dict(path=str(path), sha256=observed)
            if observed != sha:
                raise RuntimeError("unreviewed_kernel_source:" + name)
            tree = ast.parse(raw)
            if name == KERNEL_FILE:
                fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                          and n.name == "fused_experts")
                if (tuple(a.arg for a in fn.args.args) != PARAMETERS or fn.decorator_list
                        or fn.args.posonlyargs or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg):
                    raise RuntimeError("unreviewed_fused_experts_API")
        report["status"] = "passed_pinned_kernel_source_only"
    except Exception as exc:
        report["error"] = repr(exc)
    return report


def require_installed(report):
    if (report.get("status") != "passed_pinned_kernel_source_only"
            or report.get("source_origin") != "installed_distribution_files"
            or report.get("vllm_version") != "0.11.2"
            or set(report.get("sources", {})) != set(EXPECTED)
            or any(report["sources"][n].get("sha256") != s for n, s in EXPECTED.items())):
        raise RuntimeError("installed_kernel_source_gate_required_before_GPU_probe")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-root", type=Path, help="Offline CPU source fixture, not installed-runtime proof")
    result = inspect(parser.parse_args().vllm_root)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "passed_pinned_kernel_source_only" else 2)
