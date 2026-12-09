"""CPU-only metadata and raw-logit protocol tests, never GPU evidence."""

import copy
import importlib.util
import json
from pathlib import Path
import struct
import tempfile
import tarfile
from types import SimpleNamespace as NS
import unittest

from scripts.fixed_history_logits import capture_next_token, compare, token_digest
from scripts.package_qwen_numerics_preflight import package

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("qwen_numerics_metadata",
    ROOT / "deploy/cscc-ray/inspect_qwen_numerics_model.py")
metadata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(metadata)


class MetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "model"
        self.root.mkdir()
        self.config = {"model_type": "qwen2_moe", "architectures": ["Qwen2MoeForCausalLM"],
            "vocab_size": 512, "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_experts": 8, "num_experts_per_tok": 2,
            "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256, "torch_dtype": "bfloat16"}
        self.names = ["model.layers.0.mlp.experts.0.up_proj.weight",
                      "model.layers.0.mlp.shared_expert.up_proj.weight",
                      "model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight"]
        self.header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [i * 2, i * 2 + 2]}
                       for i, name in enumerate(self.names)}
        self.index = {"metadata": {"total_size": 8},
                      "weight_map": {name: "model-00001.safetensors" for name in self.names}}
        self.write_fixture()

    def write_fixture(self, body=b"\x00" * 8):
        raw = json.dumps(self.header).encode()
        (self.root / "model-00001.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + body)
        (self.root / "config.json").write_text(json.dumps(self.config))
        (self.root / "model.safetensors.index.json").write_text(json.dumps(self.index))

    def test_header_only_metadata_cannot_claim_tensor_or_runtime_correctness(self):
        row = metadata.inspect_model(self.root)
        self.assertEqual(row["tensor_bytes"], 8)
        self.assertEqual(row["supported_even_EP_candidates_from_expert_count_only"], [2, 4])
        for key in ("tensor_contents_verified", "full_tensor_payload_read", "GPU_requests_added",
                    "native_inference_verified", "historical_KV_verified", "formal_ready"):
            self.assertFalse(row[key])

    def test_payload_mutation_does_not_change_metadata_signature_and_is_not_authenticated(self):
        before = metadata.inspect_model(self.root)
        self.write_fixture(body=b"different")
        with self.assertRaisesRegex(ValueError, "payload_length"):
            metadata.inspect_model(self.root)
        self.write_fixture(body=b"12345678")
        after = metadata.inspect_model(self.root)
        self.assertEqual(before["metadata_signature"], after["metadata_signature"])
        self.assertFalse(after["tensor_contents_verified"])

    def test_other_architecture_is_not_accepted_as_Qwen(self):
        self.config["architectures"] = ["GraniteMoeForCausalLM"]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "expected_Qwen"):
            metadata.inspect_model(self.root)

    def test_invalid_geometry_or_bool_is_rejected(self):
        for value in (True, 0, -1, "8"):
            self.config["num_experts"] = value
            self.write_fixture()
            with self.assertRaisesRegex(ValueError, "positive_Qwen"):
                metadata.inspect_model(self.root)

    def test_index_path_escape_rejected(self):
        self.index["weight_map"][self.names[0]] = "../foreign.safetensors"
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "unsafe_weight"):
            metadata.inspect_model(self.root)

    def test_index_header_coverage_rejected(self):
        del self.index["weight_map"][self.names[0]]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "coverage"):
            metadata.inspect_model(self.root)

    def test_header_or_payload_geometry_rejected(self):
        self.header[self.names[0]]["shape"] = [2]
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "shape_size"):
            metadata.inspect_model(self.root)

    def test_missing_shared_expert_is_not_silently_skipped(self):
        self.names[1] = "some_other_weight"
        self.header = {name: {"dtype": "BF16", "shape": [1], "data_offsets": [i * 2, i * 2 + 2]}
                       for i, name in enumerate(self.names)}
        self.index["weight_map"] = {name: "model-00001.safetensors" for name in self.names}
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "incomplete_Qwen"):
            metadata.inspect_model(self.root)

    def test_duplicate_json_keys_rejected(self):
        (self.root / "config.json").write_text('{"vocab_size": 512, "vocab_size": 513}')
        with self.assertRaisesRegex(ValueError, "duplicate_JSON"):
            metadata.inspect_model(self.root)

    def test_output_is_exclusive_and_failure_is_persisted(self):
        output = Path(self.tmp.name) / "results" / "report.json"
        self.assertEqual(metadata.main(["--model-dir", str(self.root / "absent"), "--output", str(output)]), 2)
        self.assertEqual(json.loads(output.read_text())["status"], "blocked")
        with self.assertRaises(FileExistsError):
            metadata.main(["--model-dir", str(self.root), "--output", str(output)])


class LogitProtocolTests(unittest.IsolatedAsyncioTestCase):
    def setup_engine(self):
        model = NS(logprobs_mode="raw_logits", max_logprobs=4, hf_config=NS(vocab_size=4))
        parallel = NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                      data_parallel_size=2, enable_expert_parallel=True)
        self.vector, self.chosen, self.calls = [0.0, 2.0, 1.9, -1.0], 1, []
        self.output_fault = None
        async def generate(prompt, params, request_id, **kwargs):
            self.calls.append((prompt, params, kwargs))
            raw = {i: NS(logprob=x) for i, x in enumerate(self.vector)}
            if self.output_fault == "top_k":
                del raw[0]
            yield NS(finished=self.output_fault != "unfinished", prompt_token_ids=prompt["prompt_token_ids"],
                     outputs=[NS(token_ids=[self.chosen], finish_reason="length", logprobs=[raw])])
        return NS(vllm_config=NS(model_config=model, parallel_config=parallel,
                  cache_config=NS(enable_prefix_caching=False),
                  kv_transfer_config=None, speculative_config=None), generate=generate)

    async def capture(self, engine):
        return await capture_next_token(engine, [0, 1], case_id="fixed", repeat=0,
            model_metadata_signature="a" * 64, params_factory=lambda **kwargs: NS(**kwargs))

    async def test_only_one_token_raw_logits_no_KV_restore_or_native_gate(self):
        row = await self.capture(self.setup_engine())
        prompt, params, kwargs = self.calls[0]
        self.assertEqual(prompt, {"prompt_token_ids": [0, 1]})
        self.assertEqual(kwargs, {"data_parallel_rank": 0})
        self.assertEqual(params.max_tokens, 1)
        self.assertEqual(params.logprobs, 4)
        self.assertEqual(row["logits"], self.vector)
        self.assertFalse(row["historical_KV_verified"])
        self.assertFalse(row["formal_ready"])

    async def test_normalized_logprobs_mode_cannot_be_mislabelled_raw_logits(self):
        engine = self.setup_engine()
        engine.vllm_config.model_config.logprobs_mode = "raw_logprobs"
        with self.assertRaisesRegex(ValueError, "native_raw_logits"):
            await self.capture(engine)
        self.assertEqual(self.calls, [])

    async def test_cached_prefix_remote_KV_or_speculation_not_silently_recomputed(self):
        for fault in ("prefix_cache", "remote_KV", "speculation"):
            engine = self.setup_engine()
            if fault == "prefix_cache":
                engine.vllm_config.cache_config.enable_prefix_caching = True
            elif fault == "remote_KV":
                engine.vllm_config.kv_transfer_config = object()
            else:
                engine.vllm_config.speculative_config = object()
            with self.assertRaisesRegex(ValueError, "native_raw_logits"):
                await self.capture(engine)
            self.assertEqual(self.calls, [])

    async def test_truncated_vocabulary_or_unfinished_request_not_a_measurement(self):
        for fault in ("top_k", "unfinished"):
            engine = self.setup_engine()
            self.output_fault = fault
            with self.assertRaises(ValueError):
                await self.capture(engine)

    async def test_nonfinite_or_wrong_greedy_token_rejected(self):
        for bad in ("nan", "token"):
            engine = self.setup_engine()
            if bad == "nan":
                self.vector[0] = float("nan")
            else:
                self.chosen = 0
            with self.assertRaisesRegex(ValueError, "finite_raw_logits"):
                await self.capture(engine)

    async def test_top1_flip_is_measured_not_given_an_acceptable_tolerance(self):
        engine = self.setup_engine()
        left = await self.capture(engine)
        right = copy.deepcopy(left)
        right.update(ep_size=4, logits=[0.0, 1.9, 2.0, -1.0], chosen_token=2)
        row = compare(left, right)
        self.assertFalse(row["chosen_tokens_equal"])
        self.assertAlmostEqual(row["max_absolute_delta"], .1)
        self.assertFalse(row["root_cause_proven"])
        self.assertFalse(row["formal_ready"])
        self.assertNotIn("passed", row)

    async def test_different_prefix_model_or_historical_KV_label_rejected(self):
        left = await self.capture(self.setup_engine())
        for key, value in (("prefix_digest", "b" * 64), ("model_metadata_signature", "b" * 64),
                           ("history_kind", "same_historical_KV"), ("logprobs_mode", "raw_logprobs"),
                           ("historical_KV_verified", True), ("formal_ready", True)):
            right = {**left, key: value}
            with self.assertRaises(ValueError):
                compare(left, right)

    async def test_same_shape_repeats_can_be_compared_without_claiming_resize(self):
        left = await self.capture(self.setup_engine())
        row = compare(left, {**left, "repeat": 1})
        self.assertEqual(row["max_absolute_delta"], 0)
        self.assertTrue(row["chosen_tokens_equal"])
        self.assertFalse(row["historical_KV_verified"])

    def test_bool_tokens_are_not_token_ids(self):
        with self.assertRaises(ValueError):
            token_digest([True])


class PackageTests(unittest.TestCase):
    def test_three_regular_files_no_models_markdown_or_image_and_exclusive_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "payload.tar.gz"
            report = package(output)
            self.assertFalse(report["job_submitted"])
            self.assertFalse(report["image_build_required"])
            with tarfile.open(output, "r:gz") as archive:
                rows = archive.getmembers()
                self.assertEqual({x.name for x in rows}, {
                    "inspect_qwen_numerics_model.py", "fixed_history_logits.py", "payload-manifest.json"})
                self.assertTrue(all(x.isfile() and Path(x.name).name == x.name for x in rows))
                manifest = json.load(archive.extractfile("payload-manifest.json"))
                for name, checksum in report["source_sha256"].items():
                    import hashlib
                    self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(), checksum)
                self.assertEqual(manifest["sha256"], report["source_sha256"])
            with self.assertRaises(FileExistsError):
                package(output)


if __name__ == "__main__":
    unittest.main()
