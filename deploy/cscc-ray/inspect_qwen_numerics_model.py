#!/usr/bin/env python3
"""Read-only Qwen metadata/header preflight, no Ray init or GPU requests.

Never hashes/loads full tensor payloads or downloads models. A metadata signature
does not authenticate tensor contents. Use this before choosing numerical probes.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import signal
import socket
import struct
import traceback

MAX_JSON = 16 * 1024**2


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate_JSON_key:" + key)
        result[key] = value
    return result


def bounded_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    if len(raw) > MAX_JSON:
        raise ValueError("metadata_file_too_large:" + Path(path).name)
    value = json.loads(raw, object_pairs_hook=unique_object)
    if not isinstance(value, dict):
        raise ValueError("metadata_object_required:" + Path(path).name)
    return raw, value


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inspect_model(model_dir):
    root = Path(model_dir).resolve(strict=True)
    before = {}
    raw_config, config = bounded_json(root / "config.json")
    raw_index, index = bounded_json(root / "model.safetensors.index.json")
    if (config.get("model_type") != "qwen2_moe"
            or config.get("architectures") != ["Qwen2MoeForCausalLM"]):
        raise ValueError("expected_Qwen1_5_MoE_Qwen2MoeForCausalLM_checkpoint")
    keys = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
            "num_key_value_heads", "num_experts", "num_experts_per_tok",
            "moe_intermediate_size", "shared_expert_intermediate_size")
    geometry = {key: config.get(key) for key in keys}
    if any(type(value) is not int or value <= 0 for value in geometry.values()):
        raise ValueError("positive_Qwen_geometry_required")
    if (geometry["hidden_size"] % geometry["num_attention_heads"]
            or geometry["num_attention_heads"] % geometry["num_key_value_heads"]
            or geometry["num_experts_per_tok"] > geometry["num_experts"]
            or geometry["vocab_size"] > 262144):
        raise ValueError("invalid_or_unsupported_Qwen_geometry")
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping or not all(isinstance(key, str) for key in mapping):
        raise ValueError("nonempty_weight_index_required")
    for name in mapping.values():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("unsafe_weight_index_filename")
    names = sorted(set(mapping.values()))
    if len(names) > 256 or len(mapping) > 100000:
        raise ValueError("unbounded_checkpoint_metadata")
    files, tensor_bytes, header_bytes = [], 0, 0
    categories = {key: 0 for key in ("routed_experts", "shared_experts", "attention", "other")}
    for name in names:
        path = (root / name).resolve(strict=True)
        if path.parent != root or not path.is_file():
            raise ValueError("checkpoint_file_outside_model_directory")
        stat = path.stat()
        before[name] = stat.st_size, stat.st_mtime_ns, stat.st_ino
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("truncated_safetensors_length:" + name)
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= MAX_JSON or length + 8 > stat.st_size:
                raise ValueError("invalid_safetensors_header_length:" + name)
            if header_bytes + length + 8 > 64 * 1024**2:
                raise ValueError("aggregate_safetensors_header_budget_exceeded")
            raw = stream.read(length)
        header_bytes += len(raw) + 8
        header = json.loads(raw, object_pairs_hook=unique_object)
        if not isinstance(header, dict):
            raise ValueError("safetensors_header_object_required")
        tensors = {key: value for key, value in header.items() if key != "__metadata__"}
        if set(tensors) != {key for key, value in mapping.items() if value == name}:
            raise ValueError("index_header_tensor_coverage_mismatch:" + name)
        intervals, dtypes = [], set()
        for key, row in tensors.items():
            if not isinstance(row, dict):
                raise ValueError("invalid_tensor_header:" + key)
            offsets, shape, dtype = row.get("data_offsets"), row.get("shape"), row.get("dtype")
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(x) is not int for x in offsets)
                    or not 0 <= offsets[0] <= offsets[1]
                    or not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape)
                    or dtype not in ("BF16", "F16", "F32", "F64", "I64", "I32", "I16", "I8", "U8", "BOOL")):
                raise ValueError("invalid_tensor_shape_offsets_or_dtype:" + key)
            widths = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8,
                      "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}
            count = 1
            for value in shape:
                count *= value
            if offsets[1] - offsets[0] != count * widths[dtype]:
                raise ValueError("tensor_shape_size_mismatch:" + key)
            intervals.append(tuple(offsets))
            dtypes.add(dtype)
            category = ("routed_experts" if ".mlp.experts." in key else
                        "shared_experts" if ".mlp.shared_expert" in key else
                        "attention" if ".self_attn." in key else "other")
            categories[category] += 1
        cursor = 0
        for start, end in sorted(intervals):
            if start != cursor:
                raise ValueError("tensor_payload_gap_or_overlap:" + name)
            cursor = end
        if cursor + 8 + len(raw) != stat.st_size:
            raise ValueError("tensor_payload_length_mismatch:" + name)
        tensor_bytes += cursor
        files.append({"name": name, "file_bytes": stat.st_size, "tensor_count": len(tensors),
                      "tensor_bytes": cursor, "header_sha256": hashlib.sha256(raw).hexdigest(),
                      "header_bytes": len(raw), "dtypes": sorted(dtypes)})
        after = path.stat()
        if before[name] != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ValueError("checkpoint_changed_during_header_inspection:" + name)
    if (not all(categories[key] > 0 for key in ("routed_experts", "shared_experts", "attention"))
            or type(index.get("metadata", {}).get("total_size")) is not int
            or index["metadata"]["total_size"] != tensor_bytes):
        raise ValueError("incomplete_Qwen_weight_categories_or_index_total")
    identity = {"config_sha256": hashlib.sha256(raw_config).hexdigest(),
                "index_sha256": hashlib.sha256(raw_index).hexdigest(), "files": files}
    return {"status": "metadata_preflight_only", "model_dir": str(root),
            "scope": "read_only_config_index_safetensors_headers_not_tensor_content_or_inference",
            "geometry": geometry, "configured_torch_dtype": config.get("torch_dtype", config.get("dtype")),
            "supported_even_EP_candidates_from_expert_count_only": [
                ep for ep in (2, 4) if geometry["num_experts"] % ep == 0],
            "weight_categories": categories, "tensor_bytes": tensor_bytes,
            "metadata_bytes_read": len(raw_config) + len(raw_index) + header_bytes,
            "checkpoint_metadata_identity": identity, "metadata_signature": signature(identity),
            "full_tensor_payload_read": False, "tensor_contents_verified": False,
            "GPU_requests_added": False, "native_inference_verified": False,
            "historical_KV_verified": False, "formal_ready": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-s", type=int, default=90)
    args = parser.parse_args(argv)
    if not 1 <= args.timeout_s <= 180:
        parser.error("timeout must be 1..180 seconds; no automatic retry")
    # Exclusive result directory: never replace historical evidence.
    args.output.parent.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "GPU_requests_added": False, "formal_ready": False,
              "hostname": socket.gethostname(), "started_at": datetime.now(timezone.utc).isoformat(),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with args.output.open("x") as stream:
        def timed_out(signum, frame):
            raise TimeoutError("metadata_deadline_exceeded_no_retry")
        previous = signal.signal(signal.SIGALRM, timed_out)
        signal.alarm(args.timeout_s)
        try:
            report.update(inspect_model(args.model_dir))
            report["versions"] = {}
            for name in ("ray", "vllm", "torch"):
                try:
                    report["versions"][name] = version(name)
                except PackageNotFoundError:
                    report["versions"][name] = None
        except Exception as exc:
            report.update(status="blocked", error=repr(exc), traceback=traceback.format_exc())
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
        report["completed_at"] = datetime.now(timezone.utc).isoformat()
        json.dump(report, stream, indent=2, allow_nan=False)
    print("QWEN_NUMERICS_MODEL_REPORT_BEGIN", flush=True)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    print("QWEN_NUMERICS_MODEL_REPORT_END", flush=True)
    print("RESULT_FILE:", args.output, flush=True)
    return 0 if report["status"] == "metadata_preflight_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
