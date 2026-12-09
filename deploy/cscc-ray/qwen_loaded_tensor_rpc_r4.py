"""Independent r4 JSON-only NIXL + detached kernel; never binds active model."""

import copy
import json
from pathlib import Path

import qwen_ep2_layout_rpc as layout
import qwen_candidate_kernel_probe as kernel
from qwen_loaded_tensor_protocol_r4 import RPC_REVISION, KERNEL_UTILITY_TIMEOUT_S
from qwen_ep2_topology_rpc import _all_workers
from qwen_loaded_tensor_core import LoadedTensorEndpoint, REVISION
from run_qwen_fixed_history_logits import write_json

METHOD = "spotserve_EP2_model_owned_tensor_candidate_r4"
EXTENSION = "qwen_loaded_tensor_rpc_r4.LoadedTensorWorkerExtension"
ACTIONS = ("bind", "publish", "receive", "kernel_probe", "kernel_discard", "close", "discard", "audit")
EXTRA_BUFFER_BUDGET_BYTES = 32 * 1024**2
MINIMUM_FREE_GPU_BYTES = 512 * 1024**2


def run_kernel(endpoint):
    import torch
    if endpoint.device.type != "cuda":
        raise RuntimeError("native_kernel_requires_CUDA_no_CPU_fallback")
    free, total = torch.cuda.mem_get_info(endpoint.device)
    endpoint._spotserve_kernel_memory_gate = dict(free_GPU_bytes=free, total_GPU_bytes=total,
        minimum_free_GPU_bytes=MINIMUM_FREE_GPU_BYTES,
        explicit_buffer_budget_bytes=EXTRA_BUFFER_BUDGET_BYTES,
        native_workspace_or_JIT_peak_guaranteed=False)
    if free < MINIMUM_FREE_GPU_BYTES:
        raise RuntimeError("insufficient_detached_kernel_GPU_headroom_before_launch")
    result = kernel.probe_received_candidate(endpoint, extra_buffer_budget_bytes=EXTRA_BUFFER_BUDGET_BYTES)
    return dict(result, memory_gate=endpoint._spotserve_kernel_memory_gate)


class LoadedTensorWorkerExtension(layout.LayoutWorkerExtension):
    def spotserve_EP2_model_owned_tensor_candidate_r4(self, request):
        if (not isinstance(request, dict) or request.get("revision") != REVISION
                or request.get("protocol_revision") != RPC_REVISION
                or request.get("action") not in ACTIONS
                or len(json.dumps(request, allow_nan=False).encode()) > 131072):
            raise ValueError("bounded_model_owned_candidate_RPC_required")
        action, payload = request["action"], request["layout_payload"]
        rank = self.vllm_config.parallel_config.data_parallel_rank
        if type(rank) is not int or rank not in (0, 1):
            raise RuntimeError("two_model_owned_EP2_endpoints_required")
        output = Path(payload["output_dir"]).resolve()
        if not output.is_relative_to(layout.PERSONAL_RESULTS.resolve()) or not output.is_dir():
            raise RuntimeError("existing_personal_candidate_results_required")
        record = dict(rank=rank, action=action, revision=REVISION,
                      protocol_revision=RPC_REVISION, error=None)
        try:
            if action == "bind":
                if hasattr(self, "_spotserve_loaded_endpoint"):
                    raise RuntimeError("model_owned_endpoint_bind_single_use")
                # Execute the full r3 source/backend/actual-buffer checks again.
                row = self.spotserve_ep2_loaded_expert_layout(payload)
                endpoint = LoadedTensorEndpoint(self, rank, payload["epoch"])
                identity = endpoint.identity(payload["epoch"], rank)
                if identity != request["source" if rank == 0 else "target"]:
                    raise RuntimeError("fresh_bind_GPU_actor_identity_mismatch")
                self._spotserve_loaded_endpoint = endpoint
                endpoint.bound_payload = copy.deepcopy(payload)
                endpoint.bound_request = {k: copy.deepcopy(request[k]) for k in (
                    "transaction", "source", "target")}
                endpoint.next_action = 1
                record["result"] = dict(bound=True, identity=identity,
                                         projection_digests=row["projection_digests"])
            else:
                endpoint = self._spotserve_loaded_endpoint
                if (payload != endpoint.bound_payload or endpoint.next_action != ACTIONS.index(action)
                        or any(request.get(k) != v for k, v in endpoint.bound_request.items())
                        or endpoint.identity(payload["epoch"], rank) != request["source" if rank == 0 else "target"]):
                    raise RuntimeError("model_owned_candidate_phase_identity_or_order_changed")
                # Advance BEFORE calling anything: errors never authorize retry.
                endpoint.next_action += 1
                result = dict(idle=True)
                if action == "publish" and rank == 0:
                    result = endpoint.publish_loaded(payload["plans"][0], payload["expected"][0],
                        request["transaction"], payload["epoch"], request["target"])
                elif action == "receive" and rank == 1:
                    result = endpoint.receive_loaded(payload["plans"][0], request["manifest"],
                        payload["expected"][0], payload["epoch"])
                elif action == "kernel_probe" and rank == 1:
                    result = run_kernel(endpoint)
                elif action == "kernel_discard" and rank == 1:
                    result = kernel.discard_detached_buffers(endpoint)
                elif action == "close" and rank == 0:
                    result = endpoint.close_after_receipts(request["receipts"])
                elif action == "discard" and rank == 1:
                    result = endpoint.discard(request["receipts"])
                elif action == "audit" and rank == 0:
                    result = dict(endpoint.audit_source(), source_publication_closed=endpoint.phase == "closed_pins_held")
                record["result"] = result
            return record
        except BaseException as exc:
            record["error"] = repr(exc)
            raise
        finally:
            endpoint = getattr(self, "_spotserve_loaded_endpoint", None)
            probe = getattr(endpoint, kernel.ATTRIBUTE, None)
            if probe is not None:
                record["detached_kernel_state"] = copy.deepcopy(probe.report)
            if hasattr(endpoint, "_spotserve_kernel_memory_gate"):
                record["kernel_memory_gate"] = endpoint._spotserve_kernel_memory_gate
            if hasattr(endpoint, "_spotserve_detached_kernel_source_report"):
                record["kernel_source_report"] = endpoint._spotserve_detached_kernel_source_report
            write_json(output / f"loaded-candidate-{action}-worker-{rank}.json", record)


async def engine_action(client, request):
    if len(json.dumps(request, allow_nan=False).encode()) > 131072:
        raise ValueError("bounded_candidate_RPC_required")
    return await _all_workers(client, METHOD, request,
        KERNEL_UTILITY_TIMEOUT_S if request.get("action") == "kernel_probe" else 120)
