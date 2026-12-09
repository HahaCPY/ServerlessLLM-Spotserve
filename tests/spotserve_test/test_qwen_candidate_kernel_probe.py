"""Explicit CPU/Fake NIXL/kernel tests; never native CUDA success evidence."""

import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tarfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "deploy/cscc-ray"))
import inspect_qwen_candidate_kernel as gate
import qwen_candidate_kernel_probe as probe
import qwen_checkpoint_tensor_core as transport
import qwen_ep2_layout_rpc as layout
import test_qwen_loaded_tensor_candidate as loaded_tests
import test_qwen_checkpoint_tensor_smoke as tensor_tests

try:
    import torch
except ImportError:
    torch = None


def source(path):
    return subprocess.check_output(["git", "-C", str(ROOT.parent / "vllm"),
        "show", gate.PIN + ":vllm/" + path])


class SourceGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="detached-kernel-source-fixture-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name, sha in gate.EXPECTED.items():
            raw = source(name)
            self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)

    def test_exact_pinned_sources_offline_not_authorization_for_GPU(self):
        result = gate.inspect(self.root)
        self.assertEqual(result["status"], "passed_pinned_kernel_source_only")
        self.assertEqual(len(result["sources"]), 3)
        with self.assertRaisesRegex(RuntimeError, "installed_kernel_source"):
            gate.require_installed(result)

    def test_installed_distribution_origin_and_version_required(self):
        with patch.object(gate, "package_root", return_value=self.root), \
                patch.object(gate, "version", return_value="0.11.2"):
            result = gate.inspect()
        gate.require_installed(result)
        for field, value in (("vllm_version", "0.11.3"), ("source_origin", "explicit_offline_fixture"),
                             ("sources", {}), ("status", "blocked")):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                gate.require_installed({**result, field: value})
        with patch.object(gate, "package_root", return_value=self.root), \
                patch.object(gate, "version", return_value="0.11.3"):
            self.assertEqual(gate.inspect()["status"], "blocked_kernel_sources")

    def test_missing_changed_and_symlinked_sources_fail_closed(self):
        path = self.root / gate.KERNEL_FILE
        raw = path.read_bytes()
        for kind in ("missing", "tampered", "symlink"):
            path.unlink(missing_ok=True)
            if kind == "tampered": path.write_bytes(raw + b"\n# unknown\n")
            elif kind == "symlink": path.symlink_to(ROOT.parent / "vllm/vllm" / gate.KERNEL_FILE)
            with self.subTest(kind=kind):
                self.assertEqual(gate.inspect(self.root)["status"], "blocked_kernel_sources")
        path.unlink(missing_ok=True)
        path.write_bytes(raw)

    def test_source_gate_subprocess_without_site_or_runtime_imports(self):
        code = f'''import sys
sys.path.insert(0, {str(ROOT / 'deploy/cscc-ray')!r})
import inspect_qwen_candidate_kernel as gate
assert gate.inspect({str(self.root)!r})['status'] == 'passed_pinned_kernel_source_only'
assert not any(n in sys.modules for n in ('torch','ray','vllm','nixl'))
'''
        result = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_imported_kernel_callable_origin_is_checked_after_source_gate(self):
        from types import ModuleType
        report = gate.inspect(self.root)
        report.update(source_origin="installed_distribution_files", vllm_version="0.11.2")
        name = "vllm.model_executor.layers.fused_moe.fused_moe"
        fake = ModuleType(name)
        fake.fused_experts = lambda **kw: None  # Wrong source and API, must not execute.
        with patch.dict(sys.modules, {name: fake}):
            with self.assertRaisesRegex(RuntimeError, "callable_origin_or_signature"):
                probe._native_kernel(report)

    def test_low_level_pinned_API_has_no_group_or_model_layer_call(self):
        tree = ast.parse(source(gate.KERNEL_FILE))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fused_experts")
        self.assertEqual(tuple(a.arg for a in fn.args.args), gate.PARAMETERS)
        calls = [ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n, ast.Call)]
        self.assertFalse(any("get_ep_group" in c or "all_reduce" in c or "layer." in c for c in calls))

    def test_audit_artifact_hashes_exclusive_output_and_no_site_inspection(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        from package_qwen_candidate_kernel_audit import package
        archive = self.root / "source-audit-only.tar.gz"
        info = package(archive)
        self.assertEqual(info["member_count"], 4)
        with self.assertRaises(FileExistsError):
            package(archive)
        extracted = self.root / "audit-only"
        extracted.mkdir()
        with tarfile.open(archive) as tf:
            self.assertTrue(all(m.isfile() and Path(m.name).name == m.name for m in tf.getmembers()))
            tf.extractall(extracted, filter="data")
        manifest = json.loads((extracted / "payload-manifest.json").read_text())
        self.assertEqual(len(manifest["sha256"]), 3)
        self.assertFalse(manifest["GPU_requests_added"] or manifest["job_submitted"] or manifest["formal_ready"])
        self.assertFalse((extracted / "qwen_candidate_kernel_probe.py").exists())
        for name, sha in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((extracted / name).read_bytes()).hexdigest(), sha)
        result = subprocess.run([sys.executable, "-S", str(extracted / "inspect_qwen_candidate_kernel.py"),
            "--vllm-root", str(self.root)], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(json.loads(result.stdout)["source_origin"], "explicit_offline_fixture")


@unittest.skipIf(torch is None, "requires CPU PyTorch and explicit fake transport")
class DetachedKernelContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="detached-kernel-CPU-")
        self.addCleanup(self.temp.cleanup)
        self.h = loaded_tests.Harness(Path(self.temp.name))
        for guard in (
                patch.object(torch.cuda, "_lazy_init", side_effect=AssertionError("no CUDA")),
                patch.object(torch.distributed, "init_process_group", side_effect=AssertionError("no groups")),
                patch.object(torch.distributed, "new_group", side_effect=AssertionError("no groups")),
                patch.object(layout, "_backend", return_value={"CPU_test_only": True}),
                patch.object(transport, "new_agent", side_effect=lambda: tensor_tests.Agent(self.h.world)),
                patch.object(transport, "synchronize", side_effect=lambda d: None)):
            guard.start()
            self.addCleanup(guard.stop)
        p, expected = self.h.payload["plans"][0], self.h.payload["expected"][0]
        manifest = self.h.source.publish_loaded(p, expected, "tx", "epoch",
                                               self.h.target.identity("epoch", 1))
        self.h.target.receive_loaded(p, manifest, expected, "epoch")
        self.endpoint = self.h.target
        self.endpoint.bound_payload = copy.deepcopy(self.h.payload)
        self.endpoint.bound_request = dict(transaction="tx", source=manifest["source"], target=manifest["target"])
        self.calls = []
        self.sync_calls = []

    def kernel(self, **kw):
        self.calls.append(kw)
        self.assertFalse(kw["inplace"])
        self.assertFalse(kw["allow_deep_gemm"] or kw["allow_cutlass_block_scaled_grouped_gemm"])
        self.assertIsNone(kw["quant_config"])
        self.assertEqual(kw["global_num_experts"], 60)
        self.assertEqual(kw["topk_ids"].tolist(), [[0]] * kw["hidden_states"].shape[0])
        self.assertEqual(kw["expert_map"].tolist(), [0] + [-1] * 59)
        self.assertTrue(torch.equal(kw["topk_weights"], torch.ones_like(kw["topk_weights"])))
        m = self.endpoint.plan["moe_intermediate_size"]
        return probe._reference(dict(gate_proj=kw["w1"][0, :m], up_proj=kw["w1"][0, m:],
            down_proj=kw["w2"][0]), kw["hidden_states"]).to(torch.bfloat16)

    def synchronize(self):
        self.sync_calls.append(1)

    def make(self, kernel=None, synchronize=None, budget=32 * 1024**2):
        return probe._Probe(self.endpoint, kernel or self.kernel,
                            synchronize or self.synchronize, budget)

    def test_received_bytes_packing_two_cases_and_models_remain_unchanged(self):
        before = {n: probe._fingerprint(t) for n, t in self.endpoint.tensors.items()}
        model = tuple(probe._fingerprint(getattr(self.h.module, n))
                      for n in ("w13_weight", "w2_weight", "expert_map"))
        with patch.object(self.endpoint.worker, "get_model", side_effect=AssertionError("no model access")):
            p = self.make()
            result = p.run()
        self.assertEqual(result["status"], "passed_detached_kernel_contract_only")
        self.assertEqual([r["tokens"] for r in result["cases"]], [1, 4])
        self.assertEqual(result["kernel_call_count"], 2)
        self.assertTrue(result["receipt_contract_verified"])
        self.assertTrue(result["received_candidate_unchanged"] and result["packed_buffers_unchanged"])
        self.assertTrue(all(r["max_absolute_delta"] == 0 for r in result["cases"]))
        self.assertEqual(before, {n: probe._fingerprint(t) for n, t in self.endpoint.tensors.items()})
        self.assertEqual(model, tuple(probe._fingerprint(getattr(self.h.module, n))
            for n in ("w13_weight", "w2_weight", "expert_map")))
        self.assertEqual(self.h.world.events.count("READ"), 3)  # No second READ.
        self.assertFalse(self.h.source.agent.deregistered)
        json.dumps(result, allow_nan=False)  # Evidence is JSON-only, no Tensor handles.

    def test_CPU_mocks_never_claim_GPU_NIXL_runtime_or_formal_success(self):
        result = self.make().run()
        self.assertEqual(result["execution_scope"], "injected_CPU_contract_only")
        for key in ("native_kernel_verified", "native_NIXL_executed_by_probe", "active_model_rebound",
                    "process_groups_changed", "expert_ownership_changed", "full_model_forward_verified",
                    "gpu_transition_verified", "formal_ready"):
            self.assertIs(result[key], False)
        self.assertTrue(result["cleanup_unconfirmed"])  # Scratch refs not discarded yet.

    def test_reference_factory_does_not_follow_a_worker_default_device(self):
        # vLLM worker defaults must not silently move the CPU reference to CUDA.
        with torch.device("meta"):
            result = self.make().run()
        self.assertEqual(result["status"], "passed_detached_kernel_contract_only")
        self.assertFalse(result["native_kernel_verified"])

    def test_public_GPU_entry_rejects_CPU_before_source_or_kernel_import(self):
        with patch.object(gate, "inspect", side_effect=AssertionError("no kernel import")):
            with self.assertRaisesRegex(RuntimeError, "no_CPU_fallback"):
                probe.probe_received_candidate(self.endpoint)

    def test_wrong_receipt_or_allocated_tensor_rejected_without_kernel(self):
        for kind in ("receipt", "allocation", "contents", "epoch", "transaction", "identity", "pending"):
            with self.subTest(kind=kind):
                original = copy.deepcopy(self.endpoint.receipts)
                tensor_name = next(iter(self.endpoint.tensors))
                tensor = self.endpoint.tensors[tensor_name]
                epoch, bound = self.endpoint.epoch, copy.deepcopy(self.endpoint.bound_request)
                if kind == "receipt": self.endpoint.receipts[0]["weight_receipt"]["digest"] = "0" * 64
                elif kind == "allocation": self.endpoint.tensors[tensor_name] = tensor.clone()
                elif kind == "contents": tensor.zero_()
                elif kind == "epoch": self.endpoint.bound_payload["epoch"] = "foreign"
                elif kind == "transaction": self.endpoint.bound_request["transaction"] = "foreign"
                elif kind == "identity": self.endpoint.bound_request["target"]["actor_id"] = "foreign"
                else: self.endpoint.handles.append("uncertain-READ")
                p = self.make()
                with self.assertRaises((RuntimeError, ValueError)):
                    p.run()
                self.assertFalse(self.calls)
                # This subtest's fixture is intentionally invalidated. Start a
                # fresh independent CPU world, not a retry of the same endpoint.
                delattr(self.endpoint, probe.ATTRIBUTE)
                self.endpoint.receipts = original
                self.endpoint.tensors[tensor_name] = tensor
                self.endpoint.epoch = epoch
                self.endpoint.bound_request = bound
                self.endpoint.bound_payload["epoch"] = "epoch"
                self.endpoint.handles.clear()
                if kind == "contents":
                    # Restore exact source bytes only in this CPU test fixture.
                    tensor.copy_(self.h.source.tensors[tensor_name])

    def test_tiny_budget_blocks_before_allocating_packed_weights(self):
        p = self.make(budget=1)
        with patch.object(torch, "empty", side_effect=AssertionError("no allocation")):
            with self.assertRaisesRegex(RuntimeError, "budget_exceeded"):
                p.run()
        self.assertFalse(p.buffers or self.calls)

    def test_single_use_no_automatic_new_probe_or_kernel_retry(self):
        p = self.make()
        p.run()
        for action in (p.run, self.make):
            with self.assertRaisesRegex(RuntimeError, "single_attempt"):
                action()
        self.assertEqual(len(self.calls), 2)

    def test_bad_kernel_results_fail_not_just_API_return_success(self):
        for kind in ("wrong", "nan", "dtype", "shape", "alias", "input_mutation", "packed_mutation"):
            with self.subTest(kind=kind):
                def bad(**kw):
                    out = self.kernel(**kw)
                    if kind == "wrong": return out + 100
                    if kind == "nan": return torch.full_like(out, float("nan"))
                    if kind == "dtype": return out.float()
                    if kind == "shape": return out.flatten()
                    if kind == "alias": return kw["hidden_states"]
                    if kind == "input_mutation": kw["hidden_states"].add_(1)
                    if kind == "packed_mutation": kw["w1"].zero_()
                    return out
                p = self.make(kernel=bad)
                with self.assertRaises((RuntimeError, AssertionError)):
                    p.run()
                self.assertFalse(p.report["native_kernel_verified"])
                self.assertEqual(p.report["kernel_call_count"], 1)
                self.assertFalse(p.report["kernel_may_be_active"])
                probe.discard_detached_buffers(self.endpoint)
                delattr(self.endpoint, probe.ATTRIBUTE)  # Independent fake-kernel case.
                self.calls.clear()

    def test_unknown_kernel_completion_blocks_ordinary_discard_and_keeps_owners(self):
        def sync():
            self.sync_calls.append(1)
            if len(self.sync_calls) > 1:
                raise TimeoutError("injected_unconfirmed_device_completion")
        p = self.make(synchronize=sync)
        with self.assertRaisesRegex(TimeoutError, "unconfirmed_device"):
            p.run()
        self.assertTrue(p.report["kernel_may_be_active"] and p.report["cleanup_unconfirmed"])
        self.assertEqual(p.report["status"], "kernel_completion_unconfirmed_keep_buffers")
        self.assertEqual(p.report["kernel_call_count"], 1)
        self.assertTrue(p.buffers and p.original)
        with self.assertRaisesRegex(RuntimeError, "no_discard"):
            probe.discard_detached_buffers(self.endpoint)
        with self.assertRaisesRegex(RuntimeError, "completed_owned_target"):
            self.endpoint.discard(self.endpoint.receipts)
        self.assertFalse(self.h.source.agent.deregistered)

    def test_failed_pack_and_unconfirmed_barrier_also_keep_partial_buffers(self):
        p = self.make(synchronize=lambda: (_ for _ in ()).throw(TimeoutError("no sync")))
        prepare = p._prepare
        def failed():
            prepare()
            raise RuntimeError("injected_partial_pack")
        with patch.object(p, "_prepare", failed):
            with self.assertRaisesRegex(RuntimeError, "partial_pack"):
                p.run()
        self.assertTrue(p.buffers and p.report["kernel_may_be_active"])
        self.assertEqual(p.report["kernel_call_count"], 0)
        with self.assertRaises(RuntimeError):
            probe.discard_detached_buffers(self.endpoint)

    def test_keyboard_interrupt_and_kernel_error_synchronize_without_relaunch(self):
        for error in (KeyboardInterrupt(), RuntimeError("kernel_error")):
            def fail(**kw):
                self.calls.append(kw)
                raise error
            p = self.make(kernel=fail)
            with self.assertRaises(type(error)):
                p.run()
            self.assertEqual(p.report["kernel_call_count"], 1)
            self.assertFalse(p.report["kernel_may_be_active"])
            self.assertTrue(p.report["safe_to_discard_candidate"])
            probe.discard_detached_buffers(self.endpoint)
            delattr(self.endpoint, probe.ATTRIBUTE)
            self.calls.clear()

    def test_local_discard_then_original_ACK_and_discard_remain_separate(self):
        p = self.make()
        p.run()
        external = p.buffers["w13"]
        checksum = transport.tensor_digest(external)
        result = probe.discard_detached_buffers(self.endpoint)
        self.assertFalse(result["original_received_candidate_discarded"])
        self.assertFalse(result["external_aliases_or_VRAM_release_verified"])
        self.assertFalse(p.report["cleanup_unconfirmed"])
        self.assertTrue(self.endpoint.tensors)
        self.assertFalse(self.endpoint.agent.deregistered)
        self.assertFalse(p.original)  # No helper alias prolongs normal receiver discard.
        self.assertEqual(transport.tensor_digest(external), checksum)
        self.h.source.close_after_receipts(self.endpoint.receipts)
        self.endpoint.discard(self.endpoint.receipts)
        self.assertEqual(self.endpoint.phase, "discarded")

    def test_epoch_drift_during_kernel_is_not_accepted_as_same_transaction(self):
        def changed(**kw):
            out = self.kernel(**kw)
            self.endpoint.epoch = "foreign-epoch"
            return out
        p = self.make(kernel=changed)
        with self.assertRaisesRegex(RuntimeError, "endpoint_identity_changed"):
            p.run()
        self.assertEqual(p.report["kernel_call_count"], 1)
        self.assertFalse(p.report["native_kernel_verified"])

    def test_foreign_phase_is_not_overwritten_after_completion(self):
        def changed(**kw):
            out = self.kernel(**kw)
            self.endpoint.phase = "foreign-phase"
            return out
        p = self.make(kernel=changed)
        with self.assertRaisesRegex(RuntimeError, "phase_changed"):
            p.run()
        self.assertEqual(self.endpoint.phase, "foreign-phase")
        self.assertFalse(p.report["safe_to_discard_candidate"])
        self.assertTrue(p.buffers)
        with self.assertRaisesRegex(RuntimeError, "no_discard"):
            probe.discard_detached_buffers(self.endpoint)

    def test_actual_pinned_fused_wrapper_body_dispatches_only_outplace_unquantized(self):
        tree = ast.parse(source(gate.KERNEL_FILE))
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name in ("fused_experts", "dispatch_fused_experts_func")]
        config = NS(use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
            use_int4_w4a16=False, ocp_mx_scheme=None, per_act_token_quant=False,
            w1_scale=None, w2_scale=None, w1_zp=None, w2_zp=None,
            a1_scale=None, a2_scale=None, block_shape=None, w1_bias=None, w2_bias=None)
        dispatches = []
        def outplace(**kw):
            dispatches.append(kw)
            self.assertFalse(any(kw[k] for k in ("use_fp8_w8a8", "use_int8_w8a8",
                "use_int8_w8a16", "use_int4_w4a16", "per_channel_quant")))
            wrapped = {k: kw[k] for k in ("hidden_states", "w1", "w2", "topk_weights", "topk_ids",
                "activation", "apply_router_weight_on_input", "global_num_experts", "expert_map")}
            return self.kernel(**wrapped, inplace=False, quant_config=None, allow_deep_gemm=False,
                               allow_cutlass_block_scaled_grouped_gemm=False)
        ns = dict(FUSED_MOE_UNQUANTIZED_CONFIG=config,
            torch_vllm_outplace_fused_experts=outplace,
            torch_vllm_inplace_fused_experts=lambda **kw: self.fail("inplace must not run"))
        module = ast.Module(body=[ast.ImportFrom(module="__future__",
            names=[ast.alias(name="annotations")], level=0), *selected], type_ignores=[])
        exec(compile(ast.fix_missing_locations(module), "pinned_CPU_AST_only", "exec"), ns)
        result = self.make(kernel=ns["fused_experts"]).run()
        self.assertEqual(len(dispatches), 2)
        self.assertFalse(result["native_kernel_verified"])

    def test_reference_rounding_and_gate_up_order_against_independent_CPU_formula(self):
        x = torch.tensor([[.1234, -.521, .817, .142]], dtype=torch.bfloat16)
        gate = torch.tensor([[.7, .2, -.5, .1], [-.2, .6, .3, .7]], dtype=torch.bfloat16)
        up = torch.tensor([[.1, -.8, .4, .2], [.5, .1, -.7, .8]], dtype=torch.bfloat16)
        down = torch.arange(8).reshape(4, 2).to(torch.bfloat16) / 8
        a = (x.float() @ gate.float().T).bfloat16().float()
        b = (x.float() @ up.float().T).bfloat16().float()
        product = (a / (1 + torch.exp(-a)) * b).bfloat16().float()
        expected = (product @ down.float().T).bfloat16().float()
        actual = probe._reference(dict(gate_proj=gate, up_proj=up, down_proj=down), x)
        self.assertTrue(torch.equal(actual, expected))
        swapped = probe._reference(dict(gate_proj=up, up_proj=gate, down_proj=down), x)
        self.assertFalse(torch.equal(actual, swapped))


class ScopeTests(unittest.TestCase):
    def test_no_submission_binding_or_group_construction_and_Python311_grammar(self):
        for module in (probe, gate):
            tree = ast.parse(Path(module.__file__).read_bytes(), feature_version=(3, 11))
            calls = [ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)]
            self.assertFalse(any(c in ("ray.init", "ray.remote", "dist.new_group", "torch.distributed.new_group")
                                 or c.endswith("register_parameter") for c in calls))
        self.assertEqual(probe.RTOL, .02)
        self.assertEqual(probe.ATOL, .002)
        self.assertEqual(probe.CASES, (1, 4))


if __name__ == "__main__":
    unittest.main()
