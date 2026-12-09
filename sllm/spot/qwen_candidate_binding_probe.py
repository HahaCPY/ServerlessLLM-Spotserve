"""CPU-only reversible packed-candidate binding probe, NOT a runtime adapter.

The existing packer supplies verified independent BF16 buffers. This probe
exercises storage rebinding and exact rollback on a marked, bare nn.Module
fixture. It never accepts CUDA, partial ownership or an EP ownership change.
No serving hook imports this module. No commit/install API is exposed. CPU
fingerprints are sampled invariants, not concurrent-engine quiescence or pins.
"""

from sllm.spot.model_context import ModelContextError
from sllm.spot.qwen_expert_packing import PackedCPUExpertCandidate
from sllm.spot.qwen_loaded_expert_candidate import NAMES, _identity, _source
from sllm.vllm_model_context import tensor_digest


def _snapshot(tensors):
    return tuple((_identity(t), tensor_digest(t)) for t in tensors)


def _metadata(module):
    return (
        module.global_num_experts, module.local_num_experts, module.enable_eplb,
        module.training, id(module.kernel_metadata),
        tuple((n, id(t)) for n, t in module._parameters.items()),
        tuple((n, id(t)) for n, t in module._buffers.items()),
        tuple((n, tuple(sorted((k, id(v)) for k, v in t.__dict__.items())))
              for n, t in module._parameters.items()),
        tuple(sorted(module._non_persistent_buffers_set)),
        module.CPU_checkpoint_revision, module.CPU_layer, module.CPU_layout,
    )


def _set_data(parameter, data):
    parameter.data = data


def _formula(w13, w2, slot, hidden, intermediate):
    import torch

    # Independent projections, FP32 CPU reference; NOT a vLLM fused GPU kernel.
    linear = torch.nn.functional.linear
    gate = linear(hidden, w13[slot, :intermediate].float())
    up = linear(hidden, w13[slot, intermediate:].float())
    return linear(torch.nn.functional.silu(gate) * up, w2[slot].float())


class CPUCandidateBindingProbe:
    """One attempt, always rollback; old owners retained even on failure.

    This does not consume NIXL receipts or authorize a live installation. The
    input candidate is the existing CPU reference with independent digest pins.
    Same global ownership may use a different explicit packed slot order.
    Full backing storage and source/candidate caps remain the existing 64 MiB
    limits; they are not a combined process-memory or CUDA budget.
    """

    def __init__(self, module, candidate):
        import torch

        if (type(module) is not torch.nn.Module or module._modules
                or getattr(module, "CPU_test_fixture_only", None) is not True
                or module.training or not hasattr(module, "kernel_metadata")
                or set(module._parameters) != set(NAMES[:2])
                or set(module._buffers) != {"expert_map"}
                or module._forward_hooks or module._forward_pre_hooks
                or module._backward_hooks):
            raise ModelContextError("bare_eval_CPU_binding_fixture_required")
        if type(candidate) is not PackedCPUExpertCandidate:
            raise ModelContextError("verified_packed_CPU_candidate_required")
        c = candidate.contract
        if (getattr(module, "CPU_checkpoint_revision", None) != c.metadata_signature
                or type(getattr(module, "CPU_layer", None)) is not int
                or module.CPU_layer != c.layer or getattr(module, "CPU_layout", None) != c.layout):
            raise ModelContextError("explicit_CPU_target_revision_layer_and_layout_required")
        candidate.verify()
        tensors, mapping = _source(module, candidate.contract)
        if ({e for e, slot in enumerate(mapping) if slot >= 0}
                != set(candidate.contract.local_expert_ids)):
            raise ModelContextError("complete_unchanged_expert_ownership_required_no_EP_resize")
        if any(type(t) is not torch.nn.Parameter for t in tensors[:2]):
            raise ModelContextError("CPU_fixture_Parameter_owners_required")
        candidate_tensors = (candidate.w13_weight, candidate.w2_weight, candidate.expert_map)
        if {t.untyped_storage().data_ptr() for t in tensors} & {
                t.untyped_storage().data_ptr() for t in candidate_tensors}:
            raise ModelContextError("candidate_must_not_alias_original_target_storage")
        self.module, self.candidate = module, candidate
        self._owners = tensors
        self._old_data = tuple(t.detach() for t in tensors[:2])
        self._old_snapshot = _snapshot(tensors)
        self._old_views_snapshot = _snapshot((*self._old_data, tensors[2]))
        self._metadata = _metadata(module)
        self._mapping = mapping
        self._candidate_tensors = candidate_tensors
        self._candidate_snapshot = _snapshot(candidate_tensors)
        self._contract_digest = candidate.contract.digest
        self.status = "prepared_CPU_probe"
        self.report = dict(status=self.status, scope="CPU_fixture_binding_reference_only",
            CPU_reference_forward_verified=False, exact_original_binding_restored=False,
            cleanup_unconfirmed=True, active_model_rebound=False,
            runtime_rebinding_verified=False, gpu_transition_verified=False,
            native_NIXL_verified=False, native_inference_verified=False,
            live_runtime_quiescence_verified=False, formal_ready=False)

    def _verify_original(self):
        tensors, mapping = _source(self.module, self.candidate.contract)
        if (any(t is not old for t, old in zip(tensors, self._owners))
                or _snapshot(tensors) != self._old_snapshot or mapping != self._mapping
                or _metadata(self.module) != self._metadata):
            raise ModelContextError("original_CPU_binding_or_contents_changed")

    def _verify_pinned_old_storage(self):
        if _snapshot((*self._old_data, self._owners[2])) != self._old_views_snapshot:
            raise ModelContextError("old_CPU_storage_changed_keep_owners")

    def _verify_candidate(self):
        self.candidate.verify()
        values = (self.candidate.w13_weight, self.candidate.w2_weight, self.candidate.expert_map)
        if (self.candidate.contract.digest != self._contract_digest
                or any(t is not old for t, old in zip(values, self._candidate_tensors))
                or _snapshot(values) != self._candidate_snapshot):
            raise ModelContextError("CPU_binding_candidate_changed")

    def _install(self):
        _set_data(self.module.w13_weight, self._candidate_tensors[0])
        _set_data(self.module.w2_weight, self._candidate_tensors[1])
        self.module.register_buffer("expert_map", self._candidate_tensors[2],
            persistent="expert_map" not in self._metadata[8])

    def _verify_bound(self):
        self._verify_candidate()
        self._verify_pinned_old_storage()
        if (any(getattr(self.module, name) is not old
                for name, old in zip(NAMES[:2], self._owners[:2]))
                or self.module.expert_map is not self._candidate_tensors[2]
                or any(_identity(getattr(self.module, name))[1:] != _identity(value)[1:]
                       for name, value in zip(NAMES, self._candidate_tensors))):
            raise ModelContextError("CPU_candidate_not_bound_to_expected_owners")
        # The one intentional metadata change is the map's buffer reference.
        current = list(_metadata(self.module))
        current[6] = self._metadata[6]
        if tuple(current) != self._metadata:
            raise ModelContextError("CPU_binding_kernel_or_Parameter_metadata_changed")

    def _rollback(self):
        # Never overwrite a new Parameter owner or third-party data allocation.
        for i, name in enumerate(NAMES[:2]):
            tensor = getattr(self.module, name)
            if (tensor is not self._owners[i] or _identity(tensor)[1:] not in (
                    _identity(self._old_data[i])[1:], _identity(self._candidate_tensors[i])[1:])):
                raise ModelContextError("foreign_CPU_binding_owner_keep_references")
        if self.module.expert_map is not self._owners[2] and (
                self.module.expert_map is not self._candidate_tensors[2]):
            raise ModelContextError("foreign_CPU_map_owner_keep_references")
        _set_data(self._owners[0], self._old_data[0])
        _set_data(self._owners[1], self._old_data[1])
        self.module.register_buffer("expert_map", self._owners[2],
            persistent="expert_map" not in self._metadata[8])
        self._verify_original()
        self._verify_pinned_old_storage()

    def run(self, hidden):
        """Compare selected Expert CPU formula, rollback, then return evidence.

        Synchronous private fixture only; not a multi-rank transaction. Does
        not free candidates/sources or expose a bound model to serving callers.
        Rollback failure is sticky and retains every owner for reconciliation.
        """
        import torch

        if self.status != "prepared_CPU_probe":
            raise ModelContextError("CPU_binding_probe_is_single_attempt_no_retry")
        c = self.candidate.contract
        if (not isinstance(hidden, torch.Tensor) or hidden.device.type != "cpu"
                or hidden.dtype != torch.float32 or hidden.requires_grad
                or hidden.ndim != 2 or hidden.shape[1] != c.hidden_size
                or not 1 <= hidden.shape[0] <= 8 or not torch.isfinite(hidden).all()):
            raise ModelContextError("bounded_finite_FP32_CPU_probe_input_required")
        self.status = "preflight_CPU_probe"
        try:
            self._verify_original()
            self._verify_candidate()
            expected, baseline = {}, {}
            linear = torch.nn.functional.linear
            for e in c.local_expert_ids:
                prefix = f"model.layers.{c.layer}.mlp.experts.{e}."
                inputs = self.candidate._sources
                gate, up, down = (inputs[prefix + p + ".weight"].float()
                                  for p in ("gate_proj", "up_proj", "down_proj"))
                expected[e] = linear(torch.nn.functional.silu(linear(hidden, gate))
                                     * linear(hidden, up), down)
                baseline[e] = _formula(self.module.w13_weight, self.module.w2_weight,
                                      self._mapping[e], hidden, c.intermediate_size)
                if not torch.isfinite(expected[e]).all() or not torch.isfinite(baseline[e]).all():
                    raise ModelContextError("finite_CPU_reference_outputs_required_before_binding")
            self._verify_original()
            self._verify_candidate()
        except BaseException as exc:
            self.status = "preflight_rejected_CPU_probe"
            self.report.update(status=self.status, error=repr(exc))
            raise
        error = None
        self.status = "binding_CPU_probe"
        try:
            self._install()
            self._verify_bound()
            for e in c.local_expert_ids:
                result = _formula(self.module.w13_weight, self.module.w2_weight,
                    self.module.expert_map[e].item(), hidden, c.intermediate_size)
                if not torch.isfinite(result).all() or not torch.equal(result, expected[e]):
                    raise ModelContextError("CPU_bound_Expert_formula_mismatch")
            self._verify_bound()
            self.report["CPU_reference_forward_verified"] = True
        except BaseException as exc:
            error = exc
        self.status = "restoring_CPU_probe"
        try:
            self._rollback()
            for e in c.local_expert_ids:
                restored = _formula(self.module.w13_weight, self.module.w2_weight,
                                    self._mapping[e], hidden, c.intermediate_size)
                if not torch.isfinite(restored).all() or not torch.equal(restored, baseline[e]):
                    raise ModelContextError("CPU_original_Expert_output_not_restored")
        except BaseException as exc:
            self.status = "rollback_unconfirmed_keep_CPU_owners"
            self.report.update(status=self.status, error=repr(error) if error else None,
                               rollback_error=repr(exc), cleanup_unconfirmed=True)
            raise ModelContextError("CPU_binding_rollback_unconfirmed_no_retry_keep_owners") from exc
        self.status = "aborted_CPU_probe_rolled_back" if error else "passed_CPU_binding_rollback_only"
        self.report.update(status=self.status, exact_original_binding_restored=True,
            cleanup_unconfirmed=False, old_CPU_storage_owners_retained=True,
            selected_experts=list(c.local_expert_ids), candidate_bytes=c.candidate_bytes)
        if error is not None:
            self.report["error"] = repr(error)
            raise error
        return dict(self.report)
