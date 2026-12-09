#!/usr/bin/env python3
"""CPU-only Granite BF16 checkpoint structure/fingerprint preflight.

No model import, GPU access, network request or formal gate override. The
content hash fingerprints local bytes; it does not authenticate a publisher.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


class CheckpointError(ValueError):
    pass


def _pairs(items):
    value = {}
    for key, item in items:
        if key in value:
            raise CheckpointError("duplicate_json_key:" + key)
        value[key] = item
    return value


def _json(raw):
    return json.loads(raw, object_pairs_hook=_pairs)


def expected_shapes(config):
    if (config.get("model_type") != "granitemoe"
            or config.get("architectures") != ["GraniteMoeForCausalLM"]
            or config.get("tie_word_embeddings") is not True):
        raise CheckpointError("requires_tied_embedding_GraniteMoe_BF16_geometry")
    names = ("hidden_size", "num_hidden_layers", "num_local_experts", "intermediate_size",
             "num_attention_heads", "num_key_value_heads", "vocab_size", "num_experts_per_tok")
    if any(type(config.get(key)) is not int or config[key] < 1 for key in names):
        raise CheckpointError("invalid_granite_geometry")
    h, layers, experts, intermediate, heads, kv_heads, vocab, topk = (config[key] for key in names)
    if h % heads or heads % kv_heads or topk > experts:
        raise CheckpointError("invalid_attention_or_routing_geometry")
    kv_width = kv_heads * (h // heads)
    result = {"model.embed_tokens.weight": [vocab, h], "model.norm.weight": [h]}
    for layer in range(layers):
        prefix = f"model.layers.{layer}."
        result.update({prefix + key: shape for key, shape in {
            "block_sparse_moe.input_linear.weight": [experts, 2 * intermediate, h],
            "block_sparse_moe.output_linear.weight": [experts, h, intermediate],
            "block_sparse_moe.router.layer.weight": [experts, h],
            "input_layernorm.weight": [h], "post_attention_layernorm.weight": [h],
            "self_attn.q_proj.weight": [h, h], "self_attn.o_proj.weight": [h, h],
            "self_attn.k_proj.weight": [kv_width, h], "self_attn.v_proj.weight": [kv_width, h],
        }.items()})
    return result


def inspect_checkpoint(model_dir, *, hash_weights=False, progress=None):
    root = Path(model_dir).resolve(strict=True)
    config_bytes = (root / "config.json").read_bytes()
    index_bytes = (root / "model.safetensors.index.json").read_bytes()
    config, index = _json(config_bytes), _json(index_bytes)
    if not isinstance(config, dict) or not isinstance(index, dict):
        raise CheckpointError("config_and_index_must_be_json_objects")
    expected = expected_shapes(config)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or set(mapping) != set(expected):
        raise CheckpointError("index_tensor_coverage_mismatch")
    if any(not isinstance(name, str) or Path(name).name != name
           or not name.endswith(".safetensors") for name in mapping.values()):
        raise CheckpointError("unsafe_checkpoint_filename")
    filenames = set(mapping.values())
    total = 0
    files = []
    for name in sorted(filenames):
        path = (root / name).resolve(strict=True)
        if path.parent != root or not path.is_file():
            raise CheckpointError("checkpoint_file_outside_model_directory")
        before = path.stat()
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise CheckpointError("truncated_safetensors_prefix:" + name)
            length = struct.unpack("<Q", prefix)[0]
            if not 2 <= length <= 16 * 1024**2 or 8 + length > before.st_size:
                raise CheckpointError("invalid_safetensors_header_length:" + name)
            header = _json(stream.read(length))
            if not isinstance(header, dict):
                raise CheckpointError("invalid_safetensors_header:" + name)
            tensors = {key: value for key, value in header.items() if key != "__metadata__"}
            if set(tensors) != {key for key, value in mapping.items() if value == name}:
                raise CheckpointError("file_tensor_coverage_mismatch:" + name)
            offsets = []
            for key, tensor in tensors.items():
                if not isinstance(tensor, dict) or tensor.get("dtype") != "BF16":
                    raise CheckpointError("requires_BF16_tensor:" + key)
                shape = tensor.get("shape")
                interval = tensor.get("data_offsets")
                if (not isinstance(shape, list) or any(type(n) is not int for n in shape)
                        or shape != expected[key] or not isinstance(interval, list) or len(interval) != 2
                        or any(type(n) is not int or n < 0 for n in interval)
                        or interval[1] - interval[0] != 2 * math.prod(shape)):
                    raise CheckpointError("tensor_shape_or_offsets_mismatch:" + key)
                offsets.append(tuple(interval))
            cursor = 0
            for start, end in sorted(offsets):
                if start != cursor:
                    raise CheckpointError("tensor_data_gap_or_overlap:" + name)
                cursor = end
            if 8 + length + cursor != before.st_size:
                raise CheckpointError("truncated_or_trailing_tensor_data:" + name)
            total += cursor
            digest = None
            if hash_weights:
                if progress:
                    progress(name)
                stream.seek(0)
                hasher = hashlib.sha256()
                for block in iter(lambda: stream.read(8 * 1024**2), b""):
                    hasher.update(block)
                digest = hasher.hexdigest()
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
            raise CheckpointError("checkpoint_changed_during_read:" + name)
        files.append({"name": name, "file_bytes": before.st_size, "tensor_bytes": cursor, "sha256": digest})
    metadata = index.get("metadata")
    declared = metadata.get("total_size") if isinstance(metadata, dict) else None
    if type(declared) is not int or declared != total:
        raise CheckpointError("index_total_size_mismatch")
    experts, h, width, layers = (config[key] for key in
                                ("num_local_experts", "hidden_size", "intermediate_size", "num_hidden_layers"))
    routed = 3 * layers * experts * h * width * 2
    identity = {"config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "index_sha256": hashlib.sha256(index_bytes).hexdigest(), "files": files}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = root / name
        if not path.is_file():
            raise CheckpointError("tokenizer_file_missing:" + name)
        identity[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"status": "checkpoint_structure_and_local_fingerprint_verified" if hash_weights else "checkpoint_structure_verified_metadata_only",
            "scope": "CPU_checkpoint_preflight_not_inference_resize_KV_or_formal_evidence",
            "model_dir": str(root), "architecture": config["architectures"][0],
            "tensor_count": len(expected), "tensor_bytes": total, "routed_weight_bytes": routed,
            "expert_count": experts, "experts_per_token": config["num_experts_per_tok"],
            "even_partition_sizes": [size for size in (1, 2, 3, 4) if experts % size == 0],
            "static_EP_weight_GiB_per_rank": {str(size): (total - routed + routed / size) / 1024**3
                                              for size in (1, 2, 4)},
            "identity": identity, "fingerprint": fingerprint, "content_fingerprinted": hash_weights,
            "upstream_content_hash_authenticated": False, "GPU_inference_verified": False,
            "runtime_transition_verified": False, "kv_recovery_verified": False, "formal_ready": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--hash-weights", action="store_true")
    args = parser.parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("refusing_to_overwrite_preflight:" + str(output))
    report = inspect_checkpoint(args.model_dir, hash_weights=args.hash_weights,
                                progress=lambda name: print("HASHING_LOCAL_WEIGHT_FILE:", name, flush=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    print("PREFLIGHT_REPORT:", output, flush=True)
    print("PREFLIGHT_STATUS:", report["status"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
