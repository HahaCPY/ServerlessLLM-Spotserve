"""Disposable eager-mode activation trace, never installed on serving workers."""

from sllm.vllm_resident_peer import ResidentPeerWorker
from sllm.vllm_nixl_handoff import NixlHandoffWorker


class BoundaryTraceWorker(ResidentPeerWorker):
    def boundary_trace_install(self, role):
        if role not in ("source", "target") or getattr(self, "_boundary_trace", None) is not None:
            raise RuntimeError("explicit_single_install_boundary_trace_required")
        if not self.vllm_config.model_config.enforce_eager:
            raise RuntimeError("boundary_trace_requires_eager_not_compiled_model")
        self._boundary_trace = {"role": role, "armed": role == "target", "rows": {}, "pending": {}, "handles": []}
        expected = "boundary-source" if role == "source" else "boundary-native-EP2-oracle"

        def before_hook(name):
            def record(module, args, kwargs):
                trace = self._boundary_trace
                ids = self.model_runner.input_batch.req_ids
                if (not trace["armed"] or not any(expected in str(value) for value in ids)
                        or len(trace["rows"].get(name, [])) >= 2):
                    return
                hidden = kwargs.get("hidden_states", args[-1] if args else None)
                # Exactly one real decode token, no prefill or padded batch.
                if hidden is None or hidden.ndim != 2 or hidden.shape != (1, 1536):
                    raise RuntimeError("boundary_trace_requires_one_Granite_decode_token")
                # Snapshot BEFORE forward: native fused MoE may overwrite its
                # input in place. A post-hook input would not be comparable.
                trace["pending"][name] = {"input": hidden.detach().float().cpu().flatten().tolist()}
                if "positions" in kwargs:
                    trace["pending"][name]["positions"] = kwargs["positions"].detach().cpu().flatten().tolist()
            return record

        def after_hook(name):
            def record(module, args, kwargs, output):
                trace = self._boundary_trace
                row = trace["pending"].pop(name, None)
                if row is None:
                    return
                if output.shape != (1, 1536):
                    raise RuntimeError("boundary_trace_component_shape_mismatch")
                row["output"] = output.detach().float().cpu().flatten().tolist()
                trace["rows"].setdefault(name, []).append(row)
            return record

        model = self.model_runner.model
        for index, layer in enumerate(model.model.layers):
            for component in ("self_attn", "block_sparse_moe"):
                trace_name = f"{index:02d}.{component}"
                module = getattr(layer, component)
                self._boundary_trace["handles"].append(module.register_forward_pre_hook(
                    before_hook(trace_name), with_kwargs=True))
                self._boundary_trace["handles"].append(module.register_forward_hook(
                    after_hook(trace_name), with_kwargs=True))
        return {"status": "diagnostic_hooks_installed", "role": role, "components": 64}

    def nixl_handoff_unpin_source(self, transaction_id, request_id):
        result = NixlHandoffWorker.nixl_handoff_unpin_source(self, transaction_id, request_id)
        trace = getattr(self, "_boundary_trace", None)
        if trace is not None and trace["role"] == "source":
            trace["armed"] = True
        return result

    def boundary_trace_fetch(self):
        trace = getattr(self, "_boundary_trace", None)
        if trace is None:
            raise RuntimeError("boundary_trace_not_installed")
        for handle in trace["handles"]:
            handle.remove()
        trace["handles"] = []
        return {"role": trace["role"], "rows": trace["rows"],
                "scope": "explicit_diagnostic_CPU_activation_copies_not_recovery_latency"}
