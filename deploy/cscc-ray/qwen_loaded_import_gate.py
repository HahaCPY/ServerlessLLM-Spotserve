"""Read-only, stdlib-only resolution gate for the isolated r2 payload.

This checks source identity, not CUDA execution or model readiness. Never falls
back to an unreviewed Image package and never imports torch/Ray/vLLM/NIXL.
"""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

PACKAGE_REVISION = "qwen_model_source_candidate_r2_pinned_runtime_dependency"
MODULE = "sllm.vllm_expert_remap"
MEMBER = "sllm/vllm_expert_remap.py"
EXPECTED_SHA256 = "1d91da53d1df5ccb18169404f4bc14ec8d843b53adae123bbe22483b30e8aaa0"
REQUIRED_APIS = (
    "record_all_to_all_collective", "get_all_to_all_counters",
    "aggregate_dp_engine_hook_results", "aggregate_dp_engine_moe_metadata",
    "prepare_expert_remap", "remap_expert_weights", "last_remap_status",
)


def inspect(root=None, on_report=None):
    root = Path(root or Path(__file__).resolve().parent).resolve()
    report = dict(status="blocked_runtime_dependency", module=MODULE,
                  scope="source_resolution_hash_and_API_definitions_only_not_GPU_execution",
                  formal_ready=False, GPU_requests_added=False)
    try:
        manifest = json.loads((root / "payload-manifest.json").read_text())
        if manifest.get("package_revision") != PACKAGE_REVISION:
            raise RuntimeError("wrong_runtime_dependency_package_revision")
        if manifest.get("sha256", {}).get(MEMBER) != EXPECTED_SHA256:
            raise RuntimeError("runtime_dependency_manifest_pin_missing_or_mismatch")
        path = root / MEMBER
        if path.is_symlink() or not path.is_file() or path.resolve() != path:
            raise RuntimeError("runtime_dependency_regular_payload_file_required")
        spec = importlib.util.find_spec(MODULE)
        report["resolved_origin"] = None if spec is None else spec.origin
        if spec is None or spec.origin is None or Path(spec.origin).resolve() != path:
            raise RuntimeError("runtime_dependency_not_resolved_from_verified_payload")
        raw = path.read_bytes()
        report["sha256"] = hashlib.sha256(raw).hexdigest()
        if report["sha256"] != EXPECTED_SHA256:
            raise RuntimeError("runtime_dependency_hash_mismatch")
        definitions = {n.name for n in ast.parse(raw).body
                       if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        report["required_API_definitions"] = {n: n in definitions for n in REQUIRED_APIS}
        if not all(report["required_API_definitions"].values()):
            raise RuntimeError("runtime_dependency_required_API_missing")
        parent = importlib.util.find_spec("sllm")
        report["package_origin"] = parent.origin
        report["package_search_locations"] = list(parent.submodule_search_locations or ())
        report["status"] = "passed_pinned_runtime_dependency_source_only"
        return report
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        if on_report is not None:
            on_report(report)
