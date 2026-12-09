"""Opt-in detached single-Expert kernel probe on a RECEIVED r3 endpoint.

NOT integrated into r3 RPC/Runner; no submission, model binding or groups.
Public GPU entry has no injected backend or CPU fallback. Private _Probe is
exercised with explicit CPU mocks in tests, which NEVER report GPU success.
Unknown kernel completion keeps endpoint phase in doubt and owns all buffers.
A future driver must reconcile exact receiver death, not blindly discard.
"""

import copy
import inspect as python_inspect
from pathlib import Path

import inspect_qwen_candidate_kernel as source_gate
import qwen_checkpoint_tensor_core as transport
from qwen_loaded_tensor_core import LoadedTensorEndpoint, validate_manifest

REVISION = "qwen_detached_received_Expert_kernel_contract_r1"
RTOL, ATOL = .02, .002  # Fixed before any GPU run, not user-adjustable.
CASES = (1, 4)
ATTRIBUTE = "_spotserve_detached_candidate_kernel_probe"


def _fingerprint(tensor):
    return (id(tensor), tensor.untyped_storage().data_ptr(), tensor.untyped_storage().nbytes(),
            tensor.data_ptr(), tensor.storage_offset(), tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.dtype), str(tensor.device), tensor.requires_grad, transport.tensor_digest(tensor))


def _reference(projections, hidden):
    """CPU FP32 accumulation with explicit BF16 intermediate rounding.

    Mimics unquantized fused_experts caches, not Qwen routing or full logits.
    Weights/hidden arrive as BF16. CPU reference is independent of packed w13.
    """
    import torch
    gate, up, down = (projections[p].float() for p in ("gate_proj", "up_proj", "down_proj"))
    linear = torch.nn.functional.linear
    a = linear(hidden.float(), gate).to(torch.bfloat16).float()
    b = linear(hidden.float(), up).to(torch.bfloat16).float()
    activated = (torch.nn.functional.silu(a) * b).to(torch.bfloat16).float()
    return linear(activated, down).to(torch.bfloat16).float()


def _native_kernel(report):
    # Require actual installed metadata/source; offline fixtures never authorize CUDA.
    source_gate.require_installed(report)
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
    expected = Path(report["sources"][source_gate.KERNEL_FILE]["path"]).resolve()
    if (not python_inspect.isfunction(fused_experts)
            or Path(python_inspect.getfile(fused_experts)).resolve() != expected
            or fused_experts.__name__ != "fused_experts"
            or tuple(python_inspect.signature(fused_experts).parameters) != source_gate.PARAMETERS):
        raise RuntimeError("kernel_callable_origin_or_signature_mismatch")
    return fused_experts


def probe_received_candidate(endpoint, *, extra_buffer_budget_bytes=32 * 1024**2):
    """CUDA-only future-worker entry, never called automatically by r3.

    Reuses three completed receipts. Does NOT perform a new NIXL READ, touch
    active Parameters or prove active backend/group/serving readiness.
    Allocated-buffer budget excludes native kernel/JIT workspace; future driver
    must check real memory headroom and enforce a bounded RPC/owned cleanup.
    """
    import torch
    if (type(endpoint) is not LoadedTensorEndpoint or endpoint.device.type != "cuda"
            or torch.version.hip is not None or not torch.version.cuda
            or not torch.cuda.is_available() or torch.cuda.device_count() != 1
            or endpoint.device.index != torch.cuda.current_device()):
        raise RuntimeError("real_owned_one_CUDA_target_required_no_CPU_fallback")
    if hasattr(endpoint, ATTRIBUTE):
        raise RuntimeError("detached_kernel_probe_single_attempt_no_retry")
    source = source_gate.inspect()
    endpoint._spotserve_detached_kernel_source_report = source
    kernel = _native_kernel(source)
    probe = _Probe(endpoint, kernel, lambda: torch.cuda.synchronize(endpoint.device),
                   extra_buffer_budget_bytes)
    result = probe.run()
    result.update(execution_scope="native_CUDA_low_level_fused_experts_only",
                  native_kernel_verified=True, kernel_source_report=source)
    probe.report.update(result)
    return result


class _Probe:
    """Device-neutral contract body; CPU use is private explicit test injection."""
    def __init__(self, endpoint, kernel, synchronize, budget):
        if hasattr(endpoint, ATTRIBUTE):
            raise RuntimeError("detached_kernel_probe_single_attempt_no_retry")
        self.endpoint, self.kernel, self.synchronize = endpoint, kernel, synchronize
        self.budget, self.buffers = budget, {}
        self.report = dict(revision=REVISION, status="preflight", kernel_may_be_active=False,
            safe_to_discard_candidate=True, kernel_call_count=0, cases=[], rtol=RTOL, atol=ATOL,
            execution_scope=("injected_CPU_contract_only" if endpoint.device.type == "cpu"
                             else "CUDA_contract_pending_verification"), native_kernel_verified=False,
            receipt_contract_verified=False, native_NIXL_executed_by_probe=False,
            active_model_rebound=False, process_groups_changed=False,
            expert_ownership_changed=False, full_model_forward_verified=False,
            gpu_transition_verified=False, formal_ready=False, cleanup_unconfirmed=True)
        setattr(endpoint, ATTRIBUTE, self)  # Retain before allocating any new buffer.

    def _preflight(self):
        import torch
        e = self.endpoint
        if (type(e) is not LoadedTensorEndpoint or e.role != "target" or e.phase != "received"
                or e.handles or type(self.budget) is not int or not 0 < self.budget <= 64 * 1024**2):
            raise RuntimeError("received_target_no_active_READ_and_explicit_budget_required")
        p, manifest = e.plan, e.manifest
        identity = e.identity(e.epoch, 1)
        if (p != e.bound_payload["plans"][0] or e.bound_payload["epoch"] != e.epoch
                or manifest["transaction_id"] != e.bound_request["transaction"]
                or manifest["source"] != e.bound_request["source"]
                or identity != e.bound_request["target"] or manifest["topology_epoch"] != e.epoch
                or type(p["expert"]) is not int or not 0 <= p["expert"] < 60
                or type(p["layer"]) is not int or p["layer"] < 0):
            raise RuntimeError("detached_kernel_endpoint_epoch_plan_or_identity_changed")
        validate_manifest(p, manifest, e.bound_payload["expected"][0], manifest["source"], identity)
        self.report["receipt_checks"] = transport.validate_receipts(
            p, manifest, e.receipts, manifest["source"], identity)
        names = {r["name"] for r in p["tensors"]}
        if set(e.tensors) != names:
            raise RuntimeError("exact_three_received_candidate_tensors_required")
        receipts = {r["weight_receipt"]["target"]["shard"]["name"]: r["weight_receipt"]
                    for r in e.receipts}
        self.original = {name: e.tensors[name] for name in names}
        self.original_snapshot = {n: _fingerprint(t) for n, t in self.original.items()}
        self.epoch, self.device = e.epoch, e.device
        self.control = copy.deepcopy((e.plan, e.manifest, e.receipts, e.bound_payload, e.bound_request))
        pointers = set()
        for spec in p["tensors"]:
            t, r = e.tensors[spec["name"]], receipts[spec["name"]]
            if (t.device != e.device or t.dtype != torch.bfloat16 or t.requires_grad
                    or not t.is_contiguous() or list(t.shape) != spec["shape"]
                    or t.storage_offset() != 0 or t.untyped_storage().nbytes() != spec["nbytes"]
                    or transport.allocation(identity["actor_id"], t) != r["target_allocation"]
                    or transport.tensor_digest(t) != r["digest"]):
                raise RuntimeError("received_candidate_allocation_or_bytes_differ_from_receipt")
            pointers.add(t.untyped_storage().data_ptr())
        if len(pointers) != 3:
            raise RuntimeError("independent_received_CUDA_allocations_required")
        h = p["hidden_size"]
        # Owned explicit buffers; does not include native/JIT workspace.
        self.needed = p["selected_bytes"] + 60 * 4 + sum(CASES) * (h * 4 + 8)
        if self.needed > self.budget:
            raise RuntimeError("detached_kernel_extra_buffer_budget_exceeded_before_allocation")
        self.report.update(receipt_contract_verified=True, selected_bytes=p["selected_bytes"],
            explicit_extra_buffer_bytes=self.needed, global_expert=p["expert"], layer=p["layer"],
            source=copy.deepcopy(manifest["source"]), target=identity,
            plan_digest=p["plan_digest"], transaction_id=manifest["transaction_id"])

    def _verify_original(self):
        e = self.endpoint
        if (e.epoch != self.epoch or e.device != self.device or e.role != "target" or e.handles
                or e.phase not in ("received", "detached_kernel_in_doubt")
                or set(e.tensors) != set(self.original)
                or any(e.tensors[n] is not t or _fingerprint(t) != self.original_snapshot[n]
                       for n, t in self.original.items())
                or (e.plan, e.manifest, e.receipts, e.bound_payload, e.bound_request) != self.control
                or e.identity(e.epoch, 1) != self.report["target"]):
            raise RuntimeError("received_candidate_or_endpoint_identity_changed_keep_owners")

    def _prepare(self):
        import torch
        e, p = self.endpoint, self.endpoint.plan
        h, m = p["hidden_size"], p["moe_intermediate_size"]
        prefix = f"model.layers.{p['layer']}.mlp.experts.{p['expert']}."
        self.projections = {part: self.original[prefix + part + ".weight"].detach().cpu().clone()
                            for part in ("gate_proj", "up_proj", "down_proj")}
        self.buffers["w13"] = torch.empty((1, 2*m, h), dtype=torch.bfloat16, device=e.device)
        self.buffers["w2"] = torch.empty((1, h, m), dtype=torch.bfloat16, device=e.device)
        self.buffers["map"] = torch.full((60,), -1, dtype=torch.int32, device=e.device)
        self.buffers["w13"][0, :m].copy_(self.original[prefix + "gate_proj.weight"])
        self.buffers["w13"][0, m:].copy_(self.original[prefix + "up_proj.weight"])
        self.buffers["w2"][0].copy_(self.original[prefix + "down_proj.weight"])
        self.buffers["map"][p["expert"]] = 0
        expected = e.bound_payload["expected"][0]
        for part, view in zip(("gate_proj", "up_proj", "down_proj"), (
                self.buffers["w13"][0, :m], self.buffers["w13"][0, m:], self.buffers["w2"][0])):
            if transport.tensor_digest(view) != expected[prefix + part + ".weight"]:
                raise RuntimeError("detached_packed_projection_digest_mismatch")
        if ({t.untyped_storage().data_ptr() for t in self.original.values()}
                & {t.untyped_storage().data_ptr() for t in self.buffers.values()}):
            raise RuntimeError("detached_buffers_must_not_alias_received_candidates")
        self.packed_snapshot = {n: _fingerprint(t) for n, t in self.buffers.items()}
        self._verify_original()

    def _verify_packed(self):
        if {n: _fingerprint(self.buffers[n]) for n in self.packed_snapshot} != self.packed_snapshot:
            raise RuntimeError("detached_kernel_modified_packed_weights_or_map")

    def _known_completion(self):
        self.synchronize()
        self.report["kernel_may_be_active"] = False
        if self.endpoint.phase != "detached_kernel_in_doubt":
            self.report["safe_to_discard_candidate"] = False
            raise RuntimeError("endpoint_phase_changed_during_detached_probe_keep_owners")
        self.report["safe_to_discard_candidate"] = True
        self.endpoint.phase = "received"

    def run(self):
        import torch
        if self.report["status"] != "preflight":
            raise RuntimeError("detached_kernel_probe_single_attempt_no_retry")
        e = self.endpoint
        try:
            self._preflight()
            # Copy/pack operations can also enqueue GPU work. A failed pack
            # needs the same completion barrier as a failed Expert launch.
            self.report.update(status="packing", kernel_may_be_active=True,
                               safe_to_discard_candidate=False)
            e.phase = "detached_kernel_in_doubt"
            self._prepare()
            self._known_completion()
            p, device = e.plan, e.device
            for count in CASES:
                case = "tokens_" + str(count)
                cpu_x = (.25 * torch.sin(torch.arange(count * p["hidden_size"],
                    dtype=torch.float32, device="cpu").reshape(count, p["hidden_size"]) * .013 + .2)).to(torch.bfloat16)
                expected = _reference(self.projections, cpu_x)
                if not torch.isfinite(expected).all():
                    raise RuntimeError("nonfinite_detached_CPU_reference_before_kernel")
                x = self.buffers[case + "/input"] = cpu_x.to(device).clone()
                ids = self.buffers[case + "/ids"] = torch.full((count, 1), p["expert"],
                    dtype=torch.int32, device=device)
                weights = self.buffers[case + "/routing"] = torch.ones((count, 1),
                    dtype=torch.float32, device=device)
                snapshots = tuple(_fingerprint(t) for t in (x, ids, weights))
                self._verify_packed()
                self._verify_original()
                self.report.update(status="kernel_entered", kernel_may_be_active=True,
                    safe_to_discard_candidate=False,
                    kernel_call_count=self.report["kernel_call_count"] + 1)
                e.phase = "detached_kernel_in_doubt"
                with torch.inference_mode():
                    actual = self.kernel(hidden_states=x, w1=self.buffers["w13"], w2=self.buffers["w2"],
                        topk_weights=weights, topk_ids=ids, inplace=False, activation="silu",
                        apply_router_weight_on_input=False, global_num_experts=60,
                        expert_map=self.buffers["map"], quant_config=None,
                        allow_deep_gemm=False, allow_cutlass_block_scaled_grouped_gemm=False)
                if isinstance(actual, torch.Tensor):
                    self.buffers[case + "/output"] = actual
                self._known_completion()  # Completion and phase ownership before discard.
                if (not isinstance(actual, torch.Tensor) or actual.dtype != torch.bfloat16
                        or actual.device != device or tuple(actual.shape) != tuple(cpu_x.shape)
                        or not actual.is_contiguous() or actual.requires_grad
                        or actual.storage_offset() != 0
                        or actual.untyped_storage().nbytes() != actual.numel() * actual.element_size()
                        or actual.untyped_storage().data_ptr() in {
                            t.untyped_storage().data_ptr() for key, t in self.buffers.items()
                            if key != case + "/output"} | {
                                t.untyped_storage().data_ptr() for t in self.original.values()}):
                    raise RuntimeError("outplace_detached_kernel_output_contract_mismatch")
                self._verify_original()
                self._verify_packed()
                if tuple(_fingerprint(t) for t in (x, ids, weights)) != snapshots:
                    raise RuntimeError("outplace_kernel_modified_hidden_or_routing")
                measured = actual.detach().float().cpu()
                if not torch.isfinite(measured).all():
                    raise RuntimeError("nonfinite_detached_kernel_output")
                torch.testing.assert_close(measured, expected, rtol=RTOL, atol=ATOL)
                self.report["cases"].append(dict(case=case, tokens=count,
                    input_sha256=transport.tensor_digest(cpu_x), output_sha256=transport.tensor_digest(actual),
                    reference_sha256=transport.tensor_digest(expected), compared_elements=measured.numel(),
                    max_absolute_delta=float((measured - expected).abs().max()),
                    mean_absolute_delta=float((measured - expected).abs().mean()),
                    rms_delta=float((measured - expected).square().mean().sqrt()),
                    output_dtype=str(actual.dtype), reference_dtype=str(expected.dtype), all_finite=True))
            self.report.update(status="passed_detached_kernel_contract_only",
                device_completion_confirmed=True, probe_buffers_retained=True,
                received_candidate_unchanged=True, packed_buffers_unchanged=True)
        except BaseException as exc:
            self.report.update(status="blocked_detached_kernel_probe", error=repr(exc))
            if self.report["kernel_may_be_active"]:
                try:
                    self._known_completion()  # Barrier, NOT a second kernel attempt.
                except BaseException as sync_error:
                    self.report.update(status="kernel_completion_unconfirmed_keep_buffers",
                        synchronization_error=repr(sync_error), cleanup_unconfirmed=True)
            raise
        return copy.deepcopy(self.report)


def discard_detached_buffers(endpoint):
    """Drop only this probe's refs after known completion; no NIXL deregistration.

    Does not prove allocator/VRAM release or free external aliases. Original
    received Candidate remains owned by endpoint until its ordinary discard.
    """
    probe = getattr(endpoint, ATTRIBUTE, None)
    if (type(probe) is not _Probe or probe.endpoint is not endpoint
            or probe.report["kernel_may_be_active"] or not probe.report["safe_to_discard_candidate"]
            or endpoint.phase != "received"):
        raise RuntimeError("kernel_completion_unconfirmed_no_discard_keep_owners")
    probe.buffers.clear()
    if hasattr(probe, "projections"):
        probe.projections.clear()
    if hasattr(probe, "original"):
        probe.original.clear()  # Endpoint still owns these; do not prolong later discard.
    probe.report["detached_probe_refs_discarded"] = True
    probe.report.update(cleanup_unconfirmed=False, probe_buffers_retained=False)
    return dict(detached_probe_refs_discarded=True, original_received_candidate_discarded=False,
                external_aliases_or_VRAM_release_verified=False)
