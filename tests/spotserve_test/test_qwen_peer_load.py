"""Full model coverage and native-loader lifecycle contracts; NO GPU evidence."""

import ast
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from dataclasses import asdict
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch

import torch

from sllm.spot.model_context import ModelContextError, Shard
import sllm.spot.qwen_peer_load as contract
import sllm.vllm_qwen_peer_loader as runtime
from sllm.vllm_model_context import WorkerModelContext
from sllm.vllm_nixl_handoff import digest
from test_qwen8_weight_stage import Transport

FINGERPRINT = "a" * 64
CONFIG_SHA = "b" * 64


class Expert(torch.nn.Module):
    def __init__(self, layer, rank, size):
        super().__init__()
        self.local_num_experts = 4 // size
        self.enable_eplb = False
        self.w13_weight = torch.nn.Parameter(torch.empty(self.local_num_experts, 6, 4,
            dtype=torch.bfloat16), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.empty(self.local_num_experts, 4, 3,
            dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("expert_map", torch.full((4,), -1, dtype=torch.int32))
        for slot in range(self.local_num_experts):
            expert = rank * self.local_num_experts + slot
            self.expert_map[expert] = slot
            self.w13_weight[slot].fill_(layer * 8 + expert + 1)
            self.w2_weight[slot].fill_(layer * 8 + expert + 11)


def model(rank, size):
    root = torch.nn.Module()
    root.model = torch.nn.Module()
    root.model.layers = torch.nn.ModuleList()
    root.model.embed = torch.nn.Module()
    root.model.embed.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16),
                                                 requires_grad=False)
    for layer in range(2):
        module = torch.nn.Module()
        module.mlp = torch.nn.Module()
        module.mlp.experts = Expert(layer, rank, size)
        module.mlp.shared_expert = torch.nn.Module()
        module.mlp.shared_expert.weight = torch.nn.Parameter(
            torch.full((4, 4), layer + 2, dtype=torch.bfloat16), requires_grad=False)
        module.attention = torch.nn.Module()
        module.attention.weight = torch.nn.Parameter(
            torch.full((4, 4), layer + 3, dtype=torch.bfloat16), requires_grad=False)
        root.model.layers.append(module)
    return root


def reseal(manifest):
    manifest.pop("manifest_digest", None)
    manifest["manifest_digest"] = digest(manifest)


class QwenPeerLoadTests(unittest.TestCase):
    def setUp(self):
        # Explicit tiny CPU geometry, not an alternate production model profile.
        for key, value in dict(LAYERS=2, EXPERTS=4, HIDDEN=4, INTERMEDIATE=3).items():
            p = patch.object(contract, key, value)
            p.start()
            self.addCleanup(p.stop)
        self.transport, self.manifests, self.source_models = Transport(), [], []
        self.source_owners = []
        for rank in range(2):
            source = model(rank, 2)
            owner = WorkerModelContext("source-GPU-" + str(rank))
            inv = owner.inventory(source, FINGERPRINT, include_digests=True,
                                  pin=True, snapshot_id="txn-pin")
            inv.update(data_parallel_size=2, data_parallel_rank=rank)
            tensors = owner.pins["txn-pin"]
            agent = self.transport.agent()
            manifest = dict(transaction_id="txn", model_fingerprint=FINGERPRINT,
                config_sha256=CONFIG_SHA, scope=contract.SCOPE, inventory=inv,
                agent_name=agent.name, agent_metadata_b64=__import__("base64").b64encode(
                    agent.get_agent_metadata()).decode(), views={n: dict(address=t.data_ptr(),
                    nbytes=t.numel() * t.element_size(), nixl_device=0) for n, t in tensors.items()})
            reseal(manifest)
            self.manifests.append(manifest)
            self.source_models.append(source)
            self.source_owners.append(owner)

    def target(self, rank):
        target = model(rank, 4)
        for value in target.parameters():
            value.zero_()
        owner = WorkerModelContext("target-GPU-" + str(rank))
        inv = owner.inventory(target, FINGERPRINT)
        inv.update(data_parallel_rank=rank, data_parallel_size=4)
        plan = self.plan(inv)
        return target, inv, plan

    def plan(self, inv):
        return contract.joining_qwen_ep4_plan(self.manifests, inv, transaction="txn",
            fingerprint=FINGERPRINT, config_sha256=CONFIG_SHA)

    def receive(self, target, plan, **kwargs):
        return runtime.receive_model_weights(target, plan, self.manifests,
            timeout_s=kwargs.pop("timeout_s", 1), agent_factory=self.transport.agent,
            synchronize=kwargs.pop("synchronize", lambda: None), **kwargs)

    def receipt(self, target, inv, plan):
        return runtime.post_load_receipt(target, plan, self.manifests, inv,
            fingerprint=FINGERPRINT, config_sha256=CONFIG_SHA)

    def test_four_targets_cover_full_model_without_checkpoint_or_Source_changes(self):
        all_experts, reports = set(), []
        before = [m["inventory"]["shards"] for m in self.manifests]
        for rank in range(4):
            target, inv, plan = self.target(rank)
            ledger = self.receive(target, plan)
            self.assertTrue(all(m.mode == "peer" for m in plan.moves))
            self.assertEqual(plan.checkpoint_bytes, 0)
            report = self.receipt(target, inv, plan)
            self.assertFalse(report["native_NIXL_DONE"])
            self.assertEqual(report["status"], "verified_CPU_or_injected_peer_load_contract_only")
            self.assertTrue(ledger["cleanup_confirmed"])
            reports.append(report)
            all_experts.update(m.target.shard.name for m in plan.moves if contract.EXPERT.fullmatch(m.target.shard.name))
        self.assertEqual(all_experts, contract._expert_names(0, 1))
        for index, (source, owner) in enumerate(zip(self.source_models, self.source_owners)):
            self.assertEqual(owner.inventory(source, FINGERPRINT, include_digests=True)["shards"], before[index])
            self.assertIn("txn-pin", owner.pins)
        with self.assertRaisesRegex(ModelContextError, "post_load_weight_receipt_required"):
            contract.verify_ep4_receipts(self.manifests, reports, transaction="txn",
                fingerprint=FINGERPRINT, config_sha256=CONFIG_SHA)

    def test_coverage_and_stale_identity_fail_before_any_READ(self):
        _, inv, _ = self.target(0)
        mutations = [
            lambda m: m.update(transaction_id="stale"),
            lambda m: m.update(model_fingerprint="c" * 64),
            lambda m: m.update(config_sha256="c" * 64),
            lambda m: m["inventory"].update(pinned=False),
            lambda m: m["inventory"].update(data_parallel_rank=1),
            lambda m: m["inventory"]["shards"].pop(),
            lambda m: m["views"].pop(next(iter(m["views"]))),
            lambda m: m["views"][next(iter(m["views"]))].update(address=0),
        ]
        original = copy.deepcopy(self.manifests)
        for change in mutations:
            with self.subTest(change=change):
                self.manifests = copy.deepcopy(original)
                change(self.manifests[0])
                reseal(self.manifests[0])
                with self.assertRaises((ModelContextError, ValueError)):
                    self.plan(inv)
        self.assertFalse(any(e[1] == "READ" for e in self.transport.events))

    def test_missing_shared_attention_or_expert_weights_cannot_form_partial_target(self):
        _, inv, _ = self.target(0)
        for name in ("model.embed.weight", "model.layers.0.attention.weight",
                     "model.layers.0.mlp.shared_expert.weight",
                     "model.layers.0.mlp.experts.w13_weight/logical-expert:0"):
            target = copy.deepcopy(inv)
            target["shards"] = [r for r in target["shards"] if r["shard"]["name"] != name]
            target["shard_count"] -= 1
            with self.subTest(name=name), self.assertRaises(ModelContextError):
                self.plan(target)

    def test_replicated_dense_weights_must_agree_on_both_sources(self):
        _, inv, _ = self.target(0)
        dense = next(r for r in self.manifests[1]["inventory"]["shards"]
                     if r["shard"]["name"] == "model.embed.weight")
        dense["digest"] = "d" * 64
        reseal(self.manifests[1])
        with self.assertRaisesRegex(ModelContextError, "replicated_nonrouted"):
            self.plan(inv)

    def test_modified_manifest_without_reseal_is_rejected(self):
        _, inv, _ = self.target(0)
        self.manifests[0]["agent_name"] = "wrong"
        with self.assertRaisesRegex(ModelContextError, "manifest_digest"):
            self.plan(inv)

    def test_target_cannot_share_source_GPU_or_omit_other_layer(self):
        _, inv, _ = self.target(0)
        for kind in ("source-GPU", "layer"):
            bad = copy.deepcopy(inv)
            if kind == "source-GPU":
                bad["device"] = self.manifests[0]["inventory"]["device"]
            else:
                bad["shards"] = [r for r in bad["shards"] if not r["shard"]["name"].startswith("model.layers.1.")]
                bad["shard_count"] = len(bad["shards"])
            with self.subTest(kind=kind), self.assertRaises(ModelContextError):
                self.plan(bad)

    def test_timeout_retains_target_tensors_and_native_resources_no_release_retry(self):
        target, _, plan = self.target(0)
        self.transport.pending = True
        now = [0.0]
        with self.assertRaises(ModelContextError):
            self.receive(target, plan, clock=lambda: now[0], pause=lambda dt: now.__setitem__(0, now[0] + dt), timeout_s=.025)
        ledger = target._spotserve_qwen_peer_ledger
        self.assertTrue(ledger["READ_may_be_active"])
        self.assertFalse(ledger["cleanup_confirmed"])
        self.assertTrue(ledger["handles"] and ledger["registrations"] and ledger["tensors"])
        self.assertFalse(any(e[1] in ("release_handle", "deregister") for e in self.transport.events))
        with self.assertRaisesRegex(ModelContextError, "uncertain_READ"):
            runtime.agent_cleanup(ledger)
        with self.assertRaisesRegex(ModelContextError, "cannot_be_retried"):
            self.receive(target, plan)

    def test_SIGTERM_style_exception_and_sync_failure_preserve_uncertain_READ(self):
        for failure in (KeyboardInterrupt(), SystemExit(143), RuntimeError("sync failure")):
            target, _, plan = self.target(0)
            def fail():
                raise failure
            with self.subTest(failure=type(failure)), self.assertRaises(type(failure)):
                self.receive(target, plan, synchronize=fail)
            self.assertTrue(target._spotserve_qwen_peer_ledger["READ_may_be_active"])

    def test_corrupt_transfer_and_native_postprocessing_are_caught_by_digest(self):
        for kind in ("READ", "postprocess"):
            target, inv, plan = self.target(0)
            self.transport.corrupt = kind == "READ"
            self.receive(target, plan)
            if kind == "postprocess":
                target.model.embed.weight.fill_(7)
            with self.subTest(kind=kind), self.assertRaisesRegex(ModelContextError, "digest_mismatch"):
                self.receipt(target, inv, plan)
            self.assertFalse(hasattr(target, "_spotserve_qwen_peer_receipt"))

    def test_wrong_remote_agent_never_starts_READ(self):
        target, _, plan = self.target(0)
        self.transport.wrong_remote = True
        with self.assertRaises(ModelContextError):
            self.receive(target, plan)
        self.assertFalse(target._spotserve_qwen_peer_ledger["READ_may_be_active"])
        self.assertFalse(any(e[1] == "READ" for e in self.transport.events))

    def test_cleanup_failure_is_not_ignored_or_automatically_retried(self):
        target, _, plan = self.target(0)
        self.transport.cleanup_failure = True
        with self.assertRaises(OSError):
            self.receive(target, plan)
        ledger = target._spotserve_qwen_peer_ledger
        self.assertFalse(ledger["cleanup_confirmed"])
        self.assertTrue(ledger["cleanup_attempted"])
        self.assertFalse(ledger["READ_may_be_active"])
        self.assertTrue(ledger["handles"] and ledger["registrations"])

    def test_native_postprocessing_cannot_replace_model_parameter_storage(self):
        target, inv, plan = self.target(0)
        self.receive(target, plan)
        target.model.embed.weight = torch.nn.Parameter(target.model.embed.weight.clone(), requires_grad=False)
        with self.assertRaisesRegex(ModelContextError, "allocation"):
            self.receipt(target, inv, plan)

    def test_full_receipt_aggregation_rejects_missing_rank_duplicate_or_corrupt_receipt(self):
        # These are explicitly fabricated wire fixtures for validator tests,
        # not reports returned by CPU transfer or saved as native GPU evidence.
        reports = []
        for rank in range(4):
            target, inv, plan = self.target(rank)
            self.receive(target, plan)
            row = self.receipt(target, inv, plan)
            row.update(status="verified_full_Qwen_peer_model_weights", native_NIXL_DONE=True)
            reports.append(row)
        kwargs = dict(transaction="txn", fingerprint=FINGERPRINT, config_sha256=CONFIG_SHA)
        result = contract.verify_ep4_receipts(self.manifests, reports, **kwargs)
        self.assertTrue(result["weight_coverage_verified"])
        self.assertFalse(result["source_release_authorized"] or result["formal_ready"])
        for kind in ("missing", "duplicate", "digest", "bytes", "postload", "transaction"):
            bad = copy.deepcopy(reports)
            if kind == "missing":
                bad.pop()
            elif kind == "duplicate":
                bad[3] = bad[0]
            elif kind == "digest":
                bad[0]["receipts"][0]["digest"] = "f" * 64
            elif kind == "bytes":
                bad[0]["logical_peer_bytes"] += 2
            elif kind == "postload":
                bad[0]["post_load_verified"] = False
            else:
                bad[0]["transaction_id"] = "old"
            with self.subTest(kind=kind), self.assertRaises((ModelContextError, ValueError)):
                contract.verify_ep4_receipts(self.manifests, bad, **kwargs)

    def test_import_and_registration_are_opt_in_no_vllm_ray_or_CUDA_initialization(self):
        code = "import sys; import sllm.vllm_qwen_peer_loader; assert 'torch' not in sys.modules; assert 'vllm' not in sys.modules; assert 'ray' not in sys.modules"
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for name in ("qwen_peer_load.py", "../vllm_qwen_peer_loader.py"):
            path = Path(contract.__file__).parent / name
            ast.parse(path.read_text(), feature_version=(3, 11))

    def test_real_24_layer_60_expert_shapes_are_planned_without_allocating_weights(self):
        # Full production-shaped metadata only; no real checkpoint/GPU content.
        with patch.multiple(contract, LAYERS=24, EXPERTS=60, HIDDEN=2048, INTERMEDIATE=1408):
            manifests = copy.deepcopy(self.manifests)
            for rank, manifest in enumerate(manifests):
                inv = manifest["inventory"]
                dense = [r for r in inv["shards"] if not contract.EXPERT.fullmatch(r["shard"]["name"])]
                rows = list(dense)
                for name in sorted(contract._expert_names(rank, 2)):
                    shape = (2816, 2048) if ".w13_weight/" in name else (2048, 1408)
                    spec = Shard(FINGERPRINT, name, shape, "torch.bfloat16", "contiguous",
                                 shape[0] * shape[1] * 2)
                    rows.append(dict(shard=asdict(spec), owner=inv["owner"], device=inv["device"],
                                     allocation=name, digest="c" * 64))
                inv.update(shards=rows, shard_count=len(rows))
                manifest["views"] = {r["shard"]["name"]: dict(address=1,
                    nbytes=r["shard"]["nbytes"], nixl_device=0) for r in rows}
                reseal(manifest)
            for rank in range(4):
                wanted = contract._expert_names(rank, 4)
                rows = [dict(copy.deepcopy(row), owner="target", device="target-GPU", digest=None)
                        for m in manifests for row in m["inventory"]["shards"]
                        if row["shard"]["name"] in wanted]
                rows += [dict(copy.deepcopy(row), owner="target", device="target-GPU", digest=None)
                         for row in manifests[0]["inventory"]["shards"]
                         if not contract.EXPERT.fullmatch(row["shard"]["name"])]
                target = dict(owner="target", device="target-GPU", data_parallel_size=4,
                              data_parallel_rank=rank, shards=rows, shard_count=len(rows))
                plan = contract.joining_qwen_ep4_plan(manifests, target, transaction="txn",
                    fingerprint=FINGERPRINT, config_sha256=CONFIG_SHA)
                self.assertEqual(len(wanted), 24 * 15 * 2)
                self.assertEqual(plan.checkpoint_bytes, 0)
            self.assertFalse(any(e[1] == "READ" for e in self.transport.events))

    def test_native_geometry_is_rejected_before_model_allocations_without_initializing_CUDA(self):
        hf = NS(model_type="qwen2_moe", num_hidden_layers=24, num_experts=60,
                hidden_size=2048, moe_intermediate_size=1408)
        config = NS(parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=4, data_parallel_rank=0, enable_expert_parallel=True,
            enable_eplb=False), quant_config=None, lora_config=None, speculative_config=None,
            model_config=NS(enforce_eager=True, dtype=torch.bfloat16, hf_config=hf))
        before = torch.cuda.is_initialized()
        runtime._config_geometry(config, 4)
        for field, value in (("hidden_size", 8192), ("num_hidden_layers", 80), ("num_experts", 64)):
            wrong = copy.deepcopy(config)
            setattr(wrong.model_config.hf_config, field, value)
            with self.subTest(field=field), self.assertRaises(ModelContextError):
                runtime._config_geometry(wrong, 4)
        self.assertEqual(torch.cuda.is_initialized(), before)

    def test_native_loader_runs_postprocessing_before_receipt_and_never_checkpoint_load(self):
        # Stub only native model construction; same load_weights and verify hooks
        # must run once around it. This does not execute a vLLM/GPU runtime.
        events, registry = [], {}
        target = object()
        class Base:
            def __init__(self, config):
                self.load_config = config
            def load_model(self, vllm_config, model_config):
                events.append("construct_fresh_native_model")
                self.load_weights(target, model_config)
                events.append("native_postprocessing")
                return target
        loader_module, base_module = ModuleType("vllm.model_executor.model_loader"), ModuleType("vllm.model_executor.model_loader.base_loader")
        def register(name):
            def save(cls):
                registry[name] = cls
                return cls
            return save
        loader_module.register_model_loader = register
        loader_module._LOAD_FORMAT_TO_MODEL_LOADER = registry
        base_module.BaseModelLoader = Base
        with patch.dict(sys.modules, {loader_module.__name__: loader_module,
                                     base_module.__name__: base_module}), patch.object(runtime, "_LOADER", None), patch.object(runtime, "require_runtime_sources"), patch.object(runtime, "_plain_qwen"), patch.object(runtime, "_config_geometry"):
            cls = runtime.register_qwen_ep4_peer_loader()
            self.assertIs(cls, runtime.register_qwen_ep4_peer_loader())
            import importlib
            sys.modules.pop("sllm.vllm_qwen_peer_install", None)
            entrypoint = importlib.import_module("sllm.vllm_qwen_peer_install")
            self.assertIs(entrypoint.QwenPeerWorkerExtension, runtime.QwenPeerWorkerExtension)
            self.assertIs(registry[runtime.LOAD_FORMAT], cls)
            sys.modules.pop("sllm.vllm_qwen_peer_install", None)
            loader = cls(NS())
            def weights(m, config):
                events.append("peer_LOAD")
            def verify(m):
                events.append("post_load_digest_verification")
            loader.load_weights, loader._verify = weights, verify
            self.assertIs(loader.load_model(NS(), NS()), target)
            self.assertEqual(events, ["construct_fresh_native_model", "peer_LOAD", "native_postprocessing", "post_load_digest_verification"])
            with self.assertRaisesRegex(ModelContextError, "checkpoint_fallback"):
                loader.download_model(NS())
            with self.assertRaisesRegex(ModelContextError, "replayed"):
                loader.load_model(NS(), NS())


if __name__ == "__main__":
    unittest.main()
