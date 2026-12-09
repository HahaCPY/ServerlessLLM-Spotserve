# Two-GPU selected real Qwen expert tensor smoke r1

This independent diagnostic bridges r6's synthetic native NIXL transport and
r3's real Qwen EP2 inference baseline. It does **not** migrate a running model,
resize EP2 to EP4, rebind a target engine, import historical KV or certify F1/F2.
`formal_ready`, `weight_migration_verified`, `active_model_rebound` and
`gpu_transition_verified` remain false even when this limited smoke test passes.

## Scope and bounded data

Select exactly one checkpoint expert (default layer 0, global expert 0), its
`gate_proj.weight`, `up_proj.weight`, `down_proj.weight`. Inspect actual names,
shapes, offsets and BF16 dtype; never infer a vLLM fused `w13/w2` layout. With the
already verified geometry hidden=2048, intermediate=1408, the selection should
be **17,301,504 bytes (16.5 MiB)**, not the full 28.6GB checkpoint. Actual headers
must confirm this; the hard selected-payload budget is 64 MiB. No model engine,
tokenizer, weight download or runtime installation is performed.

Driver CPU hashes only the selected bytes; Source independently reads those
selected ranges, loads them to CUDA, and matches CPU/checkpoint/CUDA SHA-256.
Target allocates only three candidate BF16 tensors and never opens checkpoint
files. It performs native NIXL UCX READ, checks DONE, synchronizes CUDA and hashes
received bytes. Existing `WeightReceipt` / `validate_weight_receipt` and
`plan_model_context` enforce three distinct exact peer moves and zero Target
checkpoint bytes. SHA-256 matches show data consistency, not authentication of
the upstream model publisher or complete-model correctness.

## CPU-only real-checkpoint selection BEFORE creating a Session

Run the extracted payload inside the CSCC Workspace, which needs only Python's
standard library for this stage (no ray/torch/nixl imports or GPU request):

```bash
python3 run_qwen_checkpoint_tensor_smoke.py \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/UNIQUE_CPU_SELECTION_ID \
  --inspect-only
```

Output: `checkpoint-tensor-state.json` and `checkpoint-selection.json`. This is
an exclusive new result directory. Inspect-only reports
`passed_CPU_checkpoint_selection_only`, never GPU success. Missing/changed
metadata, names, dtype, size or access permissions stop before any Ray request.
`--dry-run` additionally skips all checkpoint/result access.

## Later GPU candidate (not automatically submitted)

First verify an approved Running two-GPU Session, no other active Jobs/PG/GPU
allocations, correct 2/Gang/image/queue/auth/CA headers, and its Head ID. The
CSCC HTTPS proxy itself can create a Session; do not query it when none exists.
Then submit ONCE using the new payload and a fresh persistent output directory:

```bash
python -u run_qwen_checkpoint_tensor_smoke.py \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/UNIQUE_GPU_JOB_ID \
  --expected-head-node-id APPROVED_HEAD_ID --gpu-wait-timeout-s 600
```

Existing `ray.init(address="auto")` only. Exactly one two-bundle CPU1/GPU1
STRICT_SPREAD PG supplies autoscaler demand. Worker registration defaults to
unbounded observation every 10s; optional `--worker-registration-max-wait-s`
is explicit. First two eligible ALIVE one-GPU workers start the independent
600s PG-ready deadline. One Source + one Target actor, no restarts/task retry,
no second PG or model engine. Fresh node/bundle/UUID evidence is checked before
actors, publication and transfer completion. Actors write nonce markers that
the Driver must read on personal persistent storage before publication.

NIXL READ budget is 30s total for three tensors; bounded actor RPCs continue
10s diagnostics. No automatic fallback/retry. Complete receipts must precede
Source memory deregistration. Source content and allocation addresses are
rechecked and pins retained; Target candidates are explicitly discarded only
after exact successful receipts. Then cleanup observes Target actor death
BEFORE killing Source, and confirms PG REMOVED only after actor deaths.
If receiver death cannot be confirmed, do not explicitly release Source/PG;
mark cleanup_unconfirmed and require manual reconciliation. Ray/platform death
can still destroy actors; source lifetime/cleanup cannot be guaranteed then.

SIGTERM/SIGINT save cancellation and attempt owned cleanup; SIGKILL/platform
termination may prevent it. Unbounded registration can occupy Session GPUs
indefinitely; manually stop on confirmed pull failure/unhealthy Session or no
progress after checking Events. Cleanup is not Session GPU quota deallocation.
All Ray Jobs CLI commands must use the CSCC HTTPS Jobs API, never GCS :6379.

Pass: `passed_selected_real_checkpoint_tensor_NIXL_only` plus confirmed cleanup.
Cross-host stays blocked without trusted physical host mapping. A different
Ray node/GPU UUID/Pod hostname is not physical-host evidence. This test does
not reuse or modify r3/r6 experiment semantics. Actual GPU/NIXL integration is
pending; CPU Fake Ray/Fake NIXL coverage is not hardware validation.
