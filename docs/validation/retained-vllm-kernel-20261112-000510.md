# User-returned r2 native-kernel failure

## Confirmed evidence

The user submitted `retained-vllm-kernel-4gpu-20261112-000510` from WSL using
the immutable r2 archive. The dry-run source hashes match that archive. The
returned durable state is `blocked`, phase
`vllm_fused_layer_transfer_install_rollback`, with `cleanup_errors: []`.
Its numerical assertion reports 10/3,072 mismatched elements, maximum failing
absolute difference 0.004912614822387695 (absolute tolerance 0.002) and maximum
failing relative difference 2.2285335063934326 (relative tolerance 0.02).
These are returned error values, not newly measured here.

Logs show initial EP4 with 3 local / 12 global experts. The default-tuning-file
warning is not an EP3 configuration error. The broad phase name and caught
exception do not identify the failing rank or exact forward call. There is no
evidence yet that EP3 construction or transport caused this failure. This is
not a vLLM kernel, resize, Qwen, KV, or formal F1/F2 pass.

## Source review and CPU-only hypothesis check

The r2 reference rounds initial inputs and weights to BF16, but then performs
all intermediate expert arithmetic in FP32. Pinned upstream vLLM 0.11.2 stores
the first GEMM, fused SiLU/multiply and weighted second GEMM intermediates in
BF16 for this input dtype. The routing weight is applied before the second
GEMM's BF16 store. Primary source:
[v0.11.2 fused_moe.py](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/fused_moe/fused_moe.py).
The upstream test reference also retains input-dtype intermediates, although
its final routing-weight order is not identical to the fused implementation:
[v0.11.2 kernel test utilities](https://github.com/vllm-project/vllm/blob/v0.11.2/tests/kernels/utils.py).

A CPU-only rounding model using the same synthetic inputs/weights, and the
unchanged 0.02/0.002 relative/absolute thresholds, produces 16, 9, 8 and 8
mismatches for ranks 0 through 3 against the original FP32 reference. This
contains no vLLM CUDA call, tensor transport or resize. It demonstrates that
the precision mismatch alone can fail this fixture; it does **not** establish
the cause of all errors on CSCC or justify increasing tolerances.

## One next experiment, not a repair claim

The r3 handoff adds explicit `--numerics-only`: same initial native EP4 layer,
one forward, unchanged inputs/backend/tolerances, but no staging, EP3 candidate,
rollback, checkpoint or request. It checks actual resident weights, preserves
per-rank execution stages and full tracebacks, saves input/output/reference
tensors and their hashes, and reports both FP32 and BF16-intermediate
comparisons. The original complete-canary acceptance predicate is unchanged.

`measured_ep4_numerics_only` means measurement completed, **not** correctness
validated. The BF16 model remains a diagnostic reference, not a substitute
kernel implementation or new acceptance threshold. If it disagrees, inspect
the saved tensors before any additional GPU job. If it agrees while FP32 does
not, refine and independently validate the precision-aware oracle before
resuming the complete canary. Do not attribute the failure to non-power-of-two
EP or switch backend/precision at the same time.

The ordinary-PyTorch r1 pass remains valid only within its original scope. All
formal readiness gates remain closed. This environment did not access CSCC or
submit a job; a user-returned r3 result is still required.

## Handoff validation

The immutable r3 archive is
`/work/containers/s112060021/retained-vllm-ep4-numerics-20261112-r3.tar.gz`,
28,113 bytes, SHA-256
`0c6e3e4f4fa2d037d4cf98ccd4cc98efd0d76c44526ce43b746ddc363880e4f3`.
Gzip integrity, eight regular entries, extracted-source dry-run and the four
unchanged shared-source hashes have been verified. Fifteen preparation and
numerical-diagnostic CPU tests pass, together with three separate formal-gate
tests. Those tests explicitly retain the original full-canary rejection and
the closed formal entrypoints. The r2 archive hash is unchanged. No GPU run of
r3 has been performed or claimed here.
