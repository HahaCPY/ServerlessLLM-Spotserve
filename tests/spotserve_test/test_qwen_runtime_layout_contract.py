"""Pinned loader bodies on CPU, not installed-image or live-model validation.

Only selected AST definitions execute. Platform/kernel selection and the
postprocessing superclass are explicit stubs; no vLLM/CUDA engine is imported.
"""

import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Literal, get_args
import unittest
from unittest.mock import patch

from sllm.vllm_model_context import WorkerModelContext, tensor_digest

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import inspect_qwen_runtime_contract as probe

PIN = "275de34170654274616082721348b7edd9741d32"
LAYER = "vllm/model_executor/layers/fused_moe/layer.py"
METHOD = "vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py"
MODEL = "vllm/model_executor/models/qwen2_moe.py"
EPLB = "vllm/distributed/eplb/eplb_state.py"
SOURCE_HASHES = {
    LAYER: "325702cc8728990de2871bb423deaa9a8fe0bcc1b7c1e37ba9fb86af154b8d25",
    METHOD: "1f139ca99d26e022e8b0101fb103d1ddca3fccd6c2a5f83f09bd789d5d2ec701",
    MODEL: "b406d02ecf56e5dc009e56acb4fa5c0447959db4174a7a3986932019f91ef48d",
}


def selected_class(tree, name, methods, bases=()):
    cls = copy.deepcopy(next(n for n in tree.body
                             if isinstance(n, ast.ClassDef) and n.name == name))
    cls.bases = [ast.Name(id=b, ctx=ast.Load()) for b in bases]
    cls.decorator_list = []
    cls.body = [n for n in cls.body
                if isinstance(n, ast.FunctionDef) and n.name in methods
                and not any(isinstance(d, ast.Name) and d.id == "overload"
                            for d in n.decorator_list)]
    if {n.name for n in cls.body} != set(methods):
        raise AssertionError("pinned method coverage changed")
    return cls


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class QwenRuntimeLayoutContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = ROOT.parent / "vllm"
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "v0.11.2^{commit}"], text=True).strip()
        if commit != PIN:
            raise AssertionError("wrong pinned vLLM source")
        cls.sources = {p: subprocess.check_output(
            ["git", "-C", str(repo), "show", PIN + ":" + p], text=True)
            for p in (LAYER, METHOD, MODEL, EPLB)}
        for path, expected in SOURCE_HASHES.items():
            if hashlib.sha256(cls.sources[path].encode()).hexdigest() != expected:
                raise AssertionError("pinned source bytes changed: " + path)
        trees = {p: ast.parse(src) for p, src in cls.sources.items()}
        nodes = [ast.ImportFrom(module="__future__",
                 names=[ast.alias(name="annotations")], level=0)]
        nodes += [copy.deepcopy(n) for n in trees[LAYER].body
                  if isinstance(n, ast.FunctionDef) and n.name == "determine_expert_map"]
        nodes += [selected_class(trees[EPLB], "EplbState", {
            "build_initial_global_physical_to_logical_map"})]
        nodes += [selected_class(trees[LAYER], "FusedMoE", {
            "make_expert_params_mapping", "weight_loader", "_load_w13", "_load_w2",
            "_load_model_weight_or_group_weight_scale",
            "_map_global_expert_id_to_local_expert_id"})]
        nodes += [selected_class(trees[MODEL], "Qwen2MoeModel", {"get_expert_mapping"})]
        nodes += [selected_class(trees[METHOD], "UnquantizedFusedMoEMethod", {
            "create_weights", "_maybe_pad_weight", "process_weights_after_loading"},
            bases=("PostprocessBaseStub",))]

        class PostprocessBaseStub:
            def process_weights_after_loading(self, layer):
                pass  # Explicitly NOT the real modular-kernel setup.

        def set_attrs(parameter, attrs):
            for key, value in attrs.items():
                setattr(parameter, key, value)

        cls.ns = dict(torch=torch, get_args=get_args,
            ExpertPlacementStrategy=Literal["linear", "round_robin"],
            set_weight_attrs=set_attrs, PostprocessBaseStub=PostprocessBaseStub,
            current_platform=SimpleNamespace(is_rocm=lambda: False,
                is_xpu=lambda: False, is_cpu=lambda: False),
            envs=SimpleNamespace(VLLM_ROCM_MOE_PADDING=False))
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                     "pinned-vllm-0.11.2-CPU-loader-definitions", "exec"), cls.ns)

    def mapping(self, ep_size, rank, strategy="linear"):
        return self.ns["determine_expert_map"](ep_size, rank, 60, strategy)

    def layer(self, ep_size=2, rank=0, hidden=4, intermediate=3):
        count, mapping, mask = self.mapping(ep_size, rank)
        layer = torch.nn.Module()
        layer.global_num_experts = 60
        layer.local_num_experts = count
        layer.enable_eplb = False
        layer.register_buffer("expert_map", mapping)
        layer.register_buffer("expert_mask", mask)
        method = self.ns["UnquantizedFusedMoEMethod"]()
        method.moe = SimpleNamespace(is_act_and_mul=True, has_bias=False)
        method.rocm_aiter_moe_enabled = method.flashinfer_cutlass_moe_enabled = False
        method.create_weights(layer, count, hidden, intermediate, torch.bfloat16,
                              weight_loader="preserved-loader-marker")
        loader = self.ns["FusedMoE"]()
        loader.quant_config = None
        loader.quant_method = method
        loader.expert_map = mapping
        loader.tp_rank, loader.tp_size = 0, 1
        loader.moe_config = method.moe
        return layer, loader, method

    def checkpoint(self, hidden=4, intermediate=3):
        return dict(
            gate_proj=torch.arange(intermediate * hidden).reshape(intermediate, hidden).to(torch.bfloat16),
            up_proj=(torch.arange(intermediate * hidden) + 20).reshape(intermediate, hidden).to(torch.bfloat16),
            down_proj=(torch.arange(hidden * intermediate) - 5).reshape(hidden, intermediate).to(torch.bfloat16))

    def load(self, layer, loader, values, expert=0):
        results = []
        for projection, shard, parameter in (
                ("gate_proj", "w1", "w13_weight"),
                ("up_proj", "w3", "w13_weight"),
                ("down_proj", "w2", "w2_weight")):
            results.append(loader.weight_loader(getattr(layer, parameter), values[projection],
                "model.layers.0.mlp.experts." + parameter,
                shard_id=shard, expert_id=expert, return_success=True))
        return results

    def test_actual_Qwen_global_expert_projection_mapping(self):
        model = self.ns["Qwen2MoeModel"]()
        model.config = SimpleNamespace(num_experts=60)
        self.ns["SharedFusedMoE"] = self.ns["FusedMoE"]
        rows = model.get_expert_mapping()
        self.assertEqual(len(rows), 180)
        for expert in range(60):
            for suffix, shard, parameter in (("gate_proj", "w1", "w13_"),
                    ("up_proj", "w3", "w13_"), ("down_proj", "w2", "w2_")):
                self.assertIn(("experts." + parameter,
                    f"experts.{expert}.{suffix}.", expert, shard), rows)

    def test_EP2_and_EP4_linear_mapping_full_coverage(self):
        for size in (2, 4):
            owners = {}
            for rank in range(size):
                count, mapping, mask = self.mapping(size, rank)
                self.assertEqual(count, 60 // size)
                self.assertIsNone(mask)
                self.assertEqual(mapping.dtype, torch.int32)
                for expert in range(60):
                    slot = int(mapping[expert])
                    if slot >= 0:
                        self.assertNotIn(expert, owners)
                        owners[expert] = rank
                        self.assertEqual(slot, expert % count)
            self.assertEqual(owners, {e: e // (60 // size) for e in range(60)})

    def test_EP1_explicit_identity_map_is_not_distributed_mapping(self):
        self.assertEqual(self.mapping(1, 0), (60, None, None))

    def test_round_robin_cannot_be_assumed_linear(self):
        _, mapping, _ = self.mapping(4, 1, "round_robin")
        self.assertEqual([e for e in range(60) if mapping[e] >= 0], list(range(1, 60, 4)))
        self.assertFalse(torch.equal(mapping, self.mapping(4, 1)[1]))

    def test_actual_loader_gate_first_up_second_no_down_transpose(self):
        layer, loader, _ = self.layer()
        values = self.checkpoint()
        self.assertEqual(self.load(layer, loader, values), [True] * 3)
        self.assertTrue(torch.equal(layer.w13_weight[0],
                                  torch.cat([values["gate_proj"], values["up_proj"]])))
        self.assertTrue(torch.equal(layer.w2_weight[0], values["down_proj"]))
        self.assertEqual(layer.w13_weight.shape, (30, 6, 4))
        self.assertEqual(layer.w2_weight.shape, (30, 4, 3))
        self.assertTrue(layer.w13_weight.is_contiguous())
        self.assertEqual(layer.w13_weight.dtype, torch.bfloat16)

    def test_nonlocal_expert_is_not_loaded(self):
        layer, loader, _ = self.layer(ep_size=2, rank=1)
        layer.w13_weight.data.fill_(7)
        layer.w2_weight.data.fill_(9)
        before = tensor_digest(layer.w13_weight), tensor_digest(layer.w2_weight)
        self.assertEqual(self.load(layer, loader, self.checkpoint(), expert=0), [False] * 3)
        self.assertEqual(before, (tensor_digest(layer.w13_weight), tensor_digest(layer.w2_weight)))

    def test_global_expert_30_maps_to_local_slot_zero_on_EP2_rank1(self):
        layer, loader, _ = self.layer(rank=1)
        values = self.checkpoint()
        self.assertEqual(self.load(layer, loader, values, expert=30), [True] * 3)
        self.assertTrue(torch.equal(layer.w2_weight[0], values["down_proj"]))

    def test_loader_does_not_mutate_checkpoint_inputs(self):
        layer, loader, _ = self.layer()
        values = self.checkpoint()
        before = {k: (v.data_ptr(), tensor_digest(v)) for k, v in values.items()}
        self.load(layer, loader, values)
        self.assertEqual(before, {k: (v.data_ptr(), tensor_digest(v)) for k, v in values.items()})

    def test_wrong_down_orientation_is_rejected(self):
        layer, loader, _ = self.layer()
        values = self.checkpoint()
        values["down_proj"] = values["down_proj"].T.contiguous()
        with self.assertRaises(RuntimeError):
            self.load(layer, loader, values)

    def test_plain_postprocess_branch_keeps_bytes_and_storage(self):
        layer, loader, method = self.layer()
        self.load(layer, loader, self.checkpoint())
        before = [(p.data_ptr(), tensor_digest(p)) for p in layer.parameters()]
        method.process_weights_after_loading(layer)
        self.assertEqual(before, [(p.data_ptr(), tensor_digest(p)) for p in layer.parameters()])

    def test_cutlass_postprocess_branch_swaps_gate_up_even_when_shapes_match(self):
        layer, loader, method = self.layer()
        values = self.checkpoint()
        self.load(layer, loader, values)
        original_shape = layer.w13_weight.shape
        method.flashinfer_cutlass_moe_enabled = True  # CPU branch test, no kernel.
        method.process_weights_after_loading(layer)
        self.assertEqual(layer.w13_weight.shape, original_shape)
        self.assertTrue(torch.equal(layer.w13_weight[0],
                                  torch.cat([values["up_proj"], values["gate_proj"]])))
        self.assertFalse(torch.equal(layer.w13_weight[0],
                                   torch.cat([values["gate_proj"], values["up_proj"]])))

    def test_real_Qwen_single_expert_geometry_and_byte_budget(self):
        # Request exactly one expert; do not allocate the full 60-expert layer.
        # Small tests cover full-map loader addressing independently.
        method = self.ns["UnquantizedFusedMoEMethod"]()
        method.moe = SimpleNamespace(is_act_and_mul=True, has_bias=False)
        single = torch.nn.Module()
        method.create_weights(single, 1, 2048, 1408, torch.bfloat16)
        self.assertEqual(tuple(single.w13_weight.shape), (1, 2816, 2048))
        self.assertEqual(tuple(single.w2_weight.shape), (1, 2048, 1408))
        self.assertEqual(sum(p.numel() * p.element_size() for p in single.parameters()), 17301504)

    def test_pins_refer_to_old_storage_after_parameter_data_swap_and_restore(self):
        layer, loader, _ = self.layer()
        self.load(layer, loader, self.checkpoint())
        model = torch.nn.Module()
        model.add_module("experts", layer)
        owner = WorkerModelContext("explicit-CPU-fixture-not-real-GPU")
        report = owner.inventory(model, "CPU-layout-fixture", include_digests=True,
                                 pin=True, snapshot_id="old")
        key = "experts.w13_weight/logical-expert:0"
        pinned = owner.pins["old"][key]
        pointer, checksum = pinned.data_ptr(), tensor_digest(pinned)
        old = layer.w13_weight.detach()
        parameter = layer.w13_weight
        layer.w13_weight.data = torch.zeros_like(old)
        self.assertIs(layer.w13_weight, parameter)
        self.assertEqual(layer.w13_weight.weight_loader, "preserved-loader-marker")
        self.assertEqual((pinned.data_ptr(), tensor_digest(pinned)), (pointer, checksum))
        self.assertNotEqual(layer.w13_weight.data_ptr(), pointer)
        layer.w13_weight.data = old
        self.assertEqual((layer.w13_weight.data_ptr(), tensor_digest(layer.w13_weight[0])),
                         (pointer, checksum))
        self.assertEqual(report["owner_lifetime"], "worker_process")

    def test_CPU_formula_agrees_with_checkpoint_projection_order(self):
        layer, loader, _ = self.layer()
        values = self.checkpoint()
        self.load(layer, loader, values)
        x = torch.tensor([[.01, -.02, .03, -.04]], dtype=torch.float32)
        linear = torch.nn.functional.linear
        gate = linear(x, values["gate_proj"].float())
        up = linear(x, values["up_proj"].float())
        reference = linear(torch.nn.functional.silu(gate) * up, values["down_proj"].float())
        fused_gate, fused_up = linear(x, layer.w13_weight[0].float()).chunk(2, dim=-1)
        actual = linear(torch.nn.functional.silu(fused_gate) * fused_up, layer.w2_weight[0].float())
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


class SourceInspectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="qwen-layout-source-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in probe.EXPECTED:
            raw = subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
                                           "show", PIN + ":vllm/" + name])
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)

    def test_exact_source_does_not_claim_active_model_or_GPU_validation(self):
        result = probe.inspect(self.root, self.root / "no-sllm")
        self.assertEqual(result["status"], "passed_pinned_loader_source_only")
        self.assertEqual(result["source_origin"], "explicit_offline_root")
        for flag in ("active_model_layout_verified", "runtime_rebinding_verified",
                     "GPU_requests_added", "formal_ready"):
            self.assertIs(result[flag], False)
        self.assertTrue(result["environment_is_not_active_kernel_proof"])

    def test_changed_source_is_blocked_without_permissive_fallback(self):
        path = self.root / next(iter(probe.EXPECTED))
        path.write_bytes(path.read_bytes() + b"\n# different installed source\n")
        self.assertEqual(probe.inspect(self.root)["status"], "blocked_source_or_version")

    def test_missing_and_invalid_source_are_blocked(self):
        path = self.root / next(iter(probe.EXPECTED))
        path.unlink()
        self.assertEqual(probe.inspect(self.root)["status"], "blocked_source_or_version")
        path.write_text("def invalid(\n")
        row = probe.inspect(self.root)["loader_sources"][next(iter(probe.EXPECTED))]
        self.assertEqual(row["error"], "SyntaxError")

    def test_missing_installation_and_wrong_installed_version_fail_closed(self):
        with patch.object(probe, "package_root", return_value=None), \
                patch.object(probe, "version", return_value=None):
            self.assertEqual(probe.inspect()["status"], "blocked_source_or_version")
        with patch.object(probe, "package_root", return_value=self.root), \
                patch.object(probe, "version", return_value="different-version"):
            self.assertEqual(probe.inspect()["status"], "blocked_source_or_version")

    def test_no_site_packages_needed_and_no_GPU_modules_imported(self):
        script = ROOT / "deploy/cscc-ray/inspect_qwen_runtime_contract.py"
        command = (
            "import builtins,runpy,sys; "
            "old=builtins.__import__; "
            "blocked={'torch','vllm','ray','nixl'}; "
            "builtins.__import__=lambda name,*a,**k: "
            "(_ for _ in ()).throw(AssertionError(name)) "
            "if name.split('.')[0] in blocked else old(name,*a,**k); "
            "sys.argv=[sys.argv[1],'--vllm-root',sys.argv[2]]; "
            "runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        result = subprocess.run([sys.executable, "-S", "-c", command,
            str(script), str(self.root)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        row = json.loads(result.stdout)
        self.assertFalse(row["GPU_requests_added"])
        self.assertTrue(all(v is None for v in row["versions"].values()))


if __name__ == "__main__":
    unittest.main()
