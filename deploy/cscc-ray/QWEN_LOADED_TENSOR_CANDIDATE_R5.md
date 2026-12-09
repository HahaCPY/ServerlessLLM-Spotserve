# Model-source r5: NIXL Candidate + Detached Expert Kernel

This is an independent TWO-GPU diagnostic, NOT an F1/F2 or EP resize runner.
The already GPU-verified Model-source r3 and blocked r4 archives are unchanged.

r5 changes ONLY source-profile policy, package identity and documentation.
The Runner, RPC/wire protocol, transfer, detached compute, tolerances, deadlines
and cleanup use byte-identical r4 implementations. Payload module filenames may
still contain _r4 for this explicit reuse; package_revision is r5, NOT r4.

The sole allowed runtime kernel profile is
spotserve_r12_sparse_config_kernel_tuple_v1: upstream fused_moe.py and
moe_align_block_size.py plus config.py reconstructed exactly using the reviewed
runtime_sparse_a2a.patch. All other config AST is unchanged; only
FusedMoEParallelConfig.use_spotserve_sparse_kernels is added. The patch SHA is
0b0cae049aa236ea943de0e7ec88af4e838a5a3932ed37fb268e3ee30a95dd1b.
The complete three-file tuple, profile identity, provenance and vLLM 0.11.2
must match. Unknown edits, missing files, wrong profile/version or incomplete
reports remain blocked. The default r4/upstream-only inspector is untouched.

This profile was read on ray-session-head-79sfx after failed Job
qwen-model-kernel-r4-20261201T093837Z-29840. This is installed SOURCE evidence,
NOT proof of Worker sources, native CUDA execution or numeric correctness.

## Scope

One fresh idle real Qwen EP2 engine (TP1/PP1), rank0's layer0/global Expert0
model-owned BF16 gate/up/down weights, and rank1's independent receiver buffers.
The original rank1 Expert30, model Parameters, expert map and process groups
must remain unchanged. There are no user inference requests or active-model
rebinding. Three completed NIXL receipts are required before the kernel stage.

Head and both initial GPU probes enforce the existing 21-module startup closure
plus three separately pinned vLLM 0.11.2 kernel source files before model load.
The native helper rechecks callable origin/signature and one-CUDA-device ownership.

The detached kernel packs NEW w13/w2/map buffers, explicitly maps only Expert0,
uses out-of-place SiLU/unquantized low-level fused_experts with DeepGEMM and
CUTLASS alternatives disabled, and runs deterministic 1-token and 4-token cases.
An independent CPU FP32 reference with explicit BF16 intermediate rounding must
pass fixed rtol=0.02, atol=0.002. This is NOT whole-Qwen logits equivalence,
top-4 router correctness or active Expert backend/group readiness.

Explicit extra buffers have a 32 MiB budget. At least 512 MiB free GPU memory
is required immediately before kernel launch. These guards do NOT guarantee
native/JIT workspace peaks, eliminate OOM, or prove allocator VRAM release.

## Waiting and cleanup

Worker registration defaults to no fixed cap (optional explicit
--worker-registration-max-wait-s); the existing PG deadline remains 600s.
Engine startup defaults to 1800s. Kernel utility timeout is 150s; its monitored
driver RPC deadline is 180s, monotonic, with durable diagnostic polling every 10s.
Timeout or cancellation NEVER resubmits an RPC.

Before dispatching the sole kernel action, the driver persists
kernel_may_be_active=true. Only complete verified native-CUDA evidence clears
it. An error/timeout/malformed reply retains uncertainty, even if the worker
might actually have finished. In that case the driver must first observe the
EXACT receiver GPU Actor ID as DEAD. Missing Actor/API failure is not death.
No explicit source/Frontend teardown is permitted before that acknowledgement.
If it cannot be confirmed, cleanup_unconfirmed remains true; platform/owner
cascading termination cannot be controlled or guaranteed by this application.
SIGKILL/platform abrupt loss can prevent final save/cleanup; inspect persisted
last snapshots and actual owned resources, not just CLI exit status.

On success: discard detached helper refs (not original receiver buffers),
ACK/close source publication with source model owners pinned, discard original
receiver candidate, re-audit source and both active model expert layouts, then
verify owned Actor deaths and PG removal. No Session GPU deallocation claim.

## Entrypoint (only after separate GPU authorization)

python -u run_qwen_loaded_tensor_candidate.py \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/UNIQUE_APPROVED_RUN \
  --expected-head-node-id VERIFIED_CURRENT_HEAD_NODE_ID \
  --gpu-wait-timeout-s 600

Use only the approved CSCC HTTPS Jobs endpoint with two-GPU/Gang/Image headers.
External CSCC GET can create a Session; it is NOT a guaranteed read-only probe.
This archive is not itself submission authorization. Do not reuse r3/r4 submit
tools/guard records for r5. Do not retry ambiguous submissions automatically.

Results: qwen-loaded-candidate-state.json; ep2/loaded-candidate-*-worker-*.json;
original diagnostics, receipts, model-layout and exact Actor cleanup evidence.
Success is passed_model_owned_NIXL_and_detached_Expert_kernel_only, with
formal_ready, weight_migration_verified, active_model_rebound and
gpu_transition_verified remaining false. Cross-physical-host proof is blocked
without trusted physical host mapping.

CPU/FakeRay/FakeNIXL/kernel fixtures validate orchestration and failure guards;
they are not native CUDA/NIXL or actual Image source verification.
