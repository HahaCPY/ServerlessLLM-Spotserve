"""Small real safetensors-format fixtures; no model/GPU/library import."""

import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("granite_checkpoint_preflight", ROOT / "scripts/preflight_granite_checkpoint.py")
PREFLIGHT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREFLIGHT)


def checkpoint(root):
    config = {"model_type": "granitemoe", "architectures": ["GraniteMoeForCausalLM"],
              "tie_word_embeddings": True, "hidden_size": 4, "num_hidden_layers": 2,
              "num_local_experts": 4, "intermediate_size": 2, "num_attention_heads": 2,
              "num_key_value_heads": 1, "vocab_size": 8, "num_experts_per_tok": 2}
    shapes = PREFLIGHT.expected_shapes(config)
    index = {"metadata": {"total_size": sum(2 * math.prod(shape) for shape in shapes.values())}, "weight_map": {}}
    keys = sorted(shapes)
    for group, name in enumerate(("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")):
        header, cursor = {}, 0
        for key in keys[group::2]:
            size = 2 * math.prod(shapes[key])
            header[key] = {"dtype": "BF16", "shape": shapes[key], "data_offsets": [cursor, cursor + size]}
            cursor += size
            index["weight_map"][key] = name
        raw = json.dumps(header, separators=(",", ":")).encode()
        (root / name).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * cursor)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "tokenizer.json").write_text("{}")
    (root / "tokenizer_config.json").write_text("{}")
    return config, index


class GraniteCheckpointPreflightTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="granite-checkpoint-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config, self.index = checkpoint(self.root)

    def test_structure_and_actual_file_hashes_without_mutating_the_checkpoint(self):
        before = {path.name: path.read_bytes() for path in self.root.iterdir()}
        result = PREFLIGHT.inspect_checkpoint(self.root, hash_weights=True)
        self.assertEqual(result["tensor_count"], 20)
        self.assertTrue(result["content_fingerprinted"])
        for row in result["identity"]["files"]:
            self.assertEqual(row["sha256"], hashlib.sha256(before[row["name"]]).hexdigest())
        self.assertFalse(result["upstream_content_hash_authenticated"])
        self.assertFalse(result["GPU_inference_verified"])
        self.assertFalse(result["formal_ready"])
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.root.iterdir()})

    def test_metadata_only_is_not_reported_as_content_fingerprinted(self):
        result = PREFLIGHT.inspect_checkpoint(self.root)
        self.assertFalse(result["content_fingerprinted"])
        self.assertTrue(all(row["sha256"] is None for row in result["identity"]["files"]))

    def test_missing_index_tensor_is_rejected(self):
        self.index["weight_map"].pop(next(iter(self.index["weight_map"])))
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index))
        with self.assertRaisesRegex(PREFLIGHT.CheckpointError, "index_tensor_coverage"):
            PREFLIGHT.inspect_checkpoint(self.root)

    def test_truncated_data_is_rejected_before_hashing(self):
        path = self.root / next(iter(self.index["weight_map"].values()))
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(PREFLIGHT.CheckpointError, "truncated_or_trailing"):
            PREFLIGHT.inspect_checkpoint(self.root)

    def test_wrong_dtype_shape_and_overlapping_offsets_are_rejected(self):
        for fault in ("dtype", "shape", "overlap"):
            checkpoint(self.root)
            path = self.root / "model-00001-of-00002.safetensors"
            raw = path.read_bytes()
            length = struct.unpack("<Q", raw[:8])[0]
            header = json.loads(raw[8:8 + length])
            first, second = list(header)[:2]
            if fault == "dtype":
                header[first]["dtype"] = "F32"
            elif fault == "shape":
                header[first]["shape"][0] += 1
            else:
                size = header[second]["data_offsets"][1] - header[second]["data_offsets"][0]
                header[second]["data_offsets"] = [0, size]
            body = json.dumps(header).encode()
            path.write_bytes(struct.pack("<Q", len(body)) + body + raw[8 + length:])
            with self.assertRaises(PREFLIGHT.CheckpointError, msg=fault):
                PREFLIGHT.inspect_checkpoint(self.root)

    def test_unsafe_or_malformed_index_filename_is_rejected(self):
        for name in ("../weights.safetensors", "/weights.safetensors", ["bad"]):
            _, index = checkpoint(self.root)
            key = next(iter(index["weight_map"]))
            index["weight_map"][key] = name
            (self.root / "model.safetensors.index.json").write_text(json.dumps(index))
            with self.assertRaisesRegex(PREFLIGHT.CheckpointError, "unsafe_checkpoint_filename"):
                PREFLIGHT.inspect_checkpoint(self.root)

    def test_total_size_and_architecture_are_not_guessed(self):
        self.index["metadata"]["total_size"] += 2
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index))
        with self.assertRaisesRegex(PREFLIGHT.CheckpointError, "index_total_size"):
            PREFLIGHT.inspect_checkpoint(self.root)
        self.config["architectures"] = ["UnknownMoeForCausalLM"]
        (self.root / "config.json").write_text(json.dumps(self.config))
        with self.assertRaisesRegex(PREFLIGHT.CheckpointError, "requires_tied_embedding"):
            PREFLIGHT.inspect_checkpoint(self.root)

    def test_existing_output_is_preserved_before_reading_or_hashing_model(self):
        path = self.root / "user-report.json"
        path.write_text("user-data")
        with self.assertRaises(FileExistsError):
            PREFLIGHT.main(["--model-dir", "/missing/model", "--output", str(path), "--hash-weights"])
        self.assertEqual(path.read_text(), "user-data")


if __name__ == "__main__":
    unittest.main()
