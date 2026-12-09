"""Opt-in, process-local vLLM 0.11.2 diagnostic NumPy export compatibility.

Never loaded by formal serving. Model/sampler tensors stay untouched: only a
temporary CPU BF16 score copy is widened to FP32 before native NumPy export.
This preserves existing BF16 values, not pre-rounding FP32 model precision.
"""

import functools

MARKER = "_spotserve_ep2_bf16_export_guard"
REVISION = "vllm_0_11_2_cpu_BF16_numpy_export_v1"


class ExportGuard:
    def __init__(self, tensor_type, original, torch):
        self.tensor_type, self.original, self.torch = tensor_type, original, torch
        self.calls = self.bf16_conversion_calls = self.bf16_elements = 0
        self.input_dtypes = {}
        self.wrapper = None

    def export(self, tensors, cu_num_generated_tokens=None):
        dtype = str(tensors.logprobs.dtype)
        current = tensors
        if tensors.logprobs.dtype == self.torch.bfloat16:
            # Do NOT alter tensors.logprobs, model weights, sampling, or ranking.
            current = tensors._replace(logprobs=tensors.logprobs.cpu().float())
        result = self.original(current, cu_num_generated_tokens)
        self.calls += 1
        self.input_dtypes[dtype] = self.input_dtypes.get(dtype, 0) + 1
        if current is not tensors:
            self.bf16_conversion_calls += 1
            self.bf16_elements += tensors.logprobs.numel()
        return result

    def evidence(self):
        return dict(installed=True, revision=REVISION, vllm_version="0.11.2",
            scope="this_baseline_GPU_worker_process_only_no_image_file_patch",
            model_dtype_changed=False, score_values_recomputed=False,
            bf16_export_dtype="float32", successful_exports=self.calls,
            bf16_conversion_calls=self.bf16_conversion_calls,
            bf16_elements=self.bf16_elements, input_dtypes=dict(self.input_dtypes))


def configure(outputs, torch, vllm_version, *, install):
    """Validate the pinned API; install once, or read counters without wrapping."""
    if vllm_version != "0.11.2":
        raise RuntimeError("BF16_export_compat_requires_vllm_0_11_2")
    tensor_type = outputs.LogprobsTensors
    if tensor_type._fields != ("logprob_token_ids", "logprobs", "selected_token_ranks"):
        raise RuntimeError("unexpected_LogprobsTensors_API")
    current = tensor_type.tolists
    guard = getattr(current, MARKER, None)
    if guard is not None:
        if not isinstance(guard, ExportGuard) or guard.tensor_type is not tensor_type or guard.wrapper is not current:
            raise RuntimeError("BF16_export_guard_identity_mismatch")
        return guard.evidence()
    if not install:
        raise RuntimeError("BF16_export_guard_not_installed")
    if getattr(current, "__module__", None) != "vllm.v1.outputs":
        raise RuntimeError("unexpected_existing_LogprobsTensors_wrapper")
    guard = ExportGuard(tensor_type, current, torch)

    @functools.wraps(current)
    def tolists(tensors, cu_num_generated_tokens=None):
        return guard.export(tensors, cu_num_generated_tokens)

    guard.wrapper = tolists
    setattr(tolists, MARKER, guard)
    tensor_type.tolists = tolists
    return guard.evidence()
