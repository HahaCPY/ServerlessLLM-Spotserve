"""Payload and pinned installed-core checks before any GPU reservation."""

import hashlib
import importlib.util
import json
from pathlib import Path

import qwen_kv_core_overlay as overlay
import qwen_loaded_import_gate_r5 as reviewed

REVISION = "qwen_EP2_to_EP4_native_KV_handoff_smoke_20261208_r2_split_preparation"
ENTRYPOINT = "run_qwen_kv_handoff_smoke.py"


def payload(root=None):
    root = Path(root or Path(__file__).parent).resolve()
    manifest = json.loads((root / "payload-manifest.json").read_text())
    if manifest.get("package_revision") != REVISION or manifest.get("entrypoint") != ENTRYPOINT:
        raise RuntimeError("qwen_KV_smoke_wrong_payload")
    for name, expected in manifest["sha256"].items():
        path = root / name
        if (Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink()
                or not path.resolve().is_relative_to(root)
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
            raise RuntimeError("qwen_KV_smoke_payload_integrity_failed:" + name)
    contract = reviewed.load_contract(root)
    for name, row in contract["modules"].items():
        spec = importlib.util.find_spec(name)
        if (manifest["sha256"].get(row["path"]) != row["sha256"] or spec is None
                or Path(spec.origin).resolve() != root / row["path"]):
            raise RuntimeError("qwen_KV_smoke_reviewed_dependency_changed:" + name)
    return manifest, contract


def inspect():
    manifest, contract = payload()
    root = reviewed.package_root("vllm")
    if root is None:
        raise RuntimeError("installed_vllm_required")
    audit = reviewed.installed_audit(root, contract)
    raw = (root / "v1/engine/core.py").read_bytes()
    patched = overlay.transform(raw)
    connector = root / "distributed/kv_transfer/kv_connector/v1/nixl_connector.py"
    if hashlib.sha256(connector.read_bytes()).hexdigest() != manifest["KV_connector_source_sha256"]:
        raise RuntimeError("qwen_KV_smoke_unreviewed_native_connector")
    from sllm.vllm_qwen_peer_loader import require_runtime_sources
    require_runtime_sources()
    # The executable transform, rather than a file-existence assertion, must
    # match the build-time pinned Qwen hooks before resource demand is created.
    return dict(status="passed_pinned_core_KV_overlay_before_GPU_demand",
        installed_startup_sources=audit, original_core_sha256=overlay.EXPECTED,
        executed_core_sha256=hashlib.sha256(patched).hexdigest(),
        package_revision=manifest["package_revision"],
        installed_files_modified=False, native_KV_verified=False, formal_ready=False)
