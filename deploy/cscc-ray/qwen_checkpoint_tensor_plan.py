"""Bounded real-checkpoint expert selection, stdlib only, never Ray/GPU work."""

import hashlib
import json
import math
from pathlib import Path
import struct

from inspect_qwen_numerics_model import bounded_json, inspect_model, signature, unique_object

REVISION = "qwen_real_expert_tensor_smoke_r1"
MAX_BYTES = 64 * 1024**2
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def plan_digest(plan):
    return signature({k: v for k, v in plan.items() if k != "plan_digest"})


def validate_plan(plan):
    if plan.get("revision") != REVISION or plan.get("plan_digest") != plan_digest(plan):
        raise ValueError("checkpoint_tensor_plan_identity_mismatch")
    rows = plan.get("tensors", [])
    prefix = f"model.layers.{plan['layer']}.mlp.experts.{plan['expert']}."
    expected = {prefix + p + ".weight" for p in PROJECTIONS}
    if len(rows) != 3 or {r["name"] for r in rows} != expected:
        raise ValueError("exact_one_expert_three_projection_coverage_required")
    h, m = plan["hidden_size"], plan["moe_intermediate_size"]
    if any(type(x) is not int or x <= 0 for x in (h, m)):
        raise ValueError("positive_expert_geometry_required")
    for row in rows:
        shape = [h, m] if row["name"].endswith("down_proj.weight") else [m, h]
        if (row["dtype"] != "torch.bfloat16" or row["shape"] != shape
                or row["nbytes"] != math.prod(shape) * 2
                or type(row["offset"]) is not int or row["offset"] < 8
                or Path(row["file"]).name != row["file"]
                or not row["file"].endswith(".safetensors")):
            raise ValueError("selected_checkpoint_shape_dtype_or_offset_mismatch")
    total = sum(r["nbytes"] for r in rows)
    if total != plan["selected_bytes"] or not 0 < total <= MAX_BYTES:
        raise ValueError("selected_checkpoint_byte_budget_exceeded")
    return plan


def make_plan(model_dir, metadata_report, layer=0, expert=0):
    """Inspect headers only; refuse guessed names/shapes/fused-runtime mappings."""
    metadata = inspect_model(model_dir)
    _, saved = bounded_json(metadata_report)
    if (saved.get("status") != "metadata_preflight_only"
            or Path(saved["model_dir"]).resolve() != Path(model_dir).resolve()
            or saved.get("metadata_signature") != metadata["metadata_signature"]
            or signature(saved["checkpoint_metadata_identity"]) != saved["metadata_signature"]
            or metadata["configured_torch_dtype"] != "bfloat16"):
        raise ValueError("saved_checkpoint_metadata_differs_from_current_headers")
    g = metadata["geometry"]
    if (type(layer) is not int or not 0 <= layer < g["num_hidden_layers"]
            or type(expert) is not int or not 0 <= expert < g["num_experts"]):
        raise ValueError("layer_or_global_expert_out_of_range")
    root = Path(model_dir).resolve()
    _, index = bounded_json(root / "model.safetensors.index.json")
    files = {r["name"]: r for r in metadata["checkpoint_metadata_identity"]["files"]}
    rows = []
    for projection in PROJECTIONS:
        name = f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
        filename = index["weight_map"].get(name)
        if filename is None:
            raise ValueError("checkpoint_expert_projection_missing:" + name)
        with (root / filename).open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            raw = stream.read(size)
        if hashlib.sha256(raw).hexdigest() != files[filename]["header_sha256"]:
            raise ValueError("checkpoint_header_changed_during_selection")
        row = json.loads(raw, object_pairs_hook=unique_object)[name]
        if row["dtype"] != "BF16":
            raise ValueError("selected_checkpoint_tensor_must_be_BF16")
        start, end = row["data_offsets"]
        rows.append(dict(name=name, file=filename, shape=row["shape"],
                         dtype="torch.bfloat16", offset=8 + size + start, nbytes=end - start))
    plan = dict(revision=REVISION, model_dir=str(root),
        metadata_report=str(Path(metadata_report).resolve()),
        metadata_signature=metadata["metadata_signature"], layer=layer, expert=expert,
        hidden_size=g["hidden_size"], moe_intermediate_size=g["moe_intermediate_size"],
        tensor_layout="checkpoint_row_major_not_vllm_fused_expert_layout",
        tensors=rows, selected_bytes=sum(r["nbytes"] for r in rows),
        full_model_payload_read=False, tensor_contents_verified=False,
        checkpoint_publisher_authenticity_verified=False, formal_ready=False)
    plan["plan_digest"] = plan_digest(plan)
    return validate_plan(plan)


def read_selected_payloads(plan):
    """Source-only: read exactly selected byte ranges, never all shards/model."""
    validate_plan(plan)
    if make_plan(plan["model_dir"], plan["metadata_report"], plan["layer"], plan["expert"]) != plan:
        raise ValueError("checkpoint_plan_changed_before_payload_read")
    root = Path(plan["model_dir"])
    paths = {(root / row["file"]).resolve() for row in plan["tensors"]}
    if any(p.parent != root for p in paths):
        raise ValueError("selected_tensor_file_outside_checkpoint")
    def stat(path):
        s = path.stat()
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns
    before = {p: stat(p) for p in paths}
    result = {}
    for row in plan["tensors"]:
        with (root / row["file"]).open("rb") as stream:
            stream.seek(row["offset"])
            raw = stream.read(row["nbytes"])
        if len(raw) != row["nbytes"]:
            raise ValueError("selected_checkpoint_payload_truncated")
        result[row["name"]] = raw
    if any(stat(p) != before[p] for p in paths):
        raise ValueError("checkpoint_changed_during_selected_payload_read")
    return result
