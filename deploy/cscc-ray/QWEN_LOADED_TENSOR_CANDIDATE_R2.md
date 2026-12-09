# Model-owned Expert NIXL Candidate r2 — dependency packaging fix

This is the TWO-GPU selected loaded-model-expert Candidate smoke, NOT full model
migration, rebinding, EP resize, historical KV, inference or F1/F2 validation.
The r1 transfer protocol is unchanged; the manifest/state `package_revision`
explicitly identifies `qwen_model_source_candidate_r2_pinned_runtime_dependency`.

The actual r1 Job failed during vLLM warmup/profile dispatch before NIXL:
its isolated `sllm` package omitted `sllm.vllm_expert_remap`, which patched vLLM
imports even with A2A tracing disabled. r2 includes the entire existing module,
byte-identical and pinned by SHA-256, not a stub and not an Image fallback.
No Image patch, Expert Placement, model remap or serving change is performed.

Before model load the Head and both GPU Probe processes verify module resolution
from this payload, SHA and all seven API definitions used by the reviewed patch.
Failures are recorded in `head_loader_source_report.runtime_import_gate` or
`worker-source-<rank>.json`; this source gate is NOT a CUDA execution test.
Existing installed loader/profile and actual loaded-model backend gates remain.

## Unchanged limits and lifetimes

One fresh private EP2 engine load, TP1/PP1/DP2/EP2, at most two GPUs. The initial
two-bundle STRICT_SPREAD PG waits without a default Worker Registration cap;
the distinct PG Ready deadline remains 600 seconds. Probe Actor death and initial
PG removal are acknowledged before native per-rank engine PG allocation. Native
per-rank PGs are intentionally NOT described as a single PG for the full run.
No extra transport GPU Actor, PG or demand is created. No automatic retry.

Rank 0 publishes model-owned layer-0 Expert-0 gate/up/down views. Rank 1 keeps
its OWN loaded EP2 model and receives three independent CUDA Candidate tensors
(17,301,504 bytes). Both native shards cold-load checkpoint data; publisher and
Candidate transport have no checkpoint fallback. Candidate tensors are never
bound to the active model. Source model/module/Parameter owners remain held.

Three native CUDA/UCX DONE receipts must match independent checkpoint hashes
before ACK/deregistration. Selected source identity, bytes and allocations and
the target's selected original expert are audited. This is not a full-model hash
or a live serving fence. Unknown READ cleanup confirms target GPU Actor death
before explicit source teardown; unknown death/API loss is cleanup_unconfirmed.
Normal cleanup requires the captured GPU Actors DEAD 2/2 and owned PG removal;
it does not establish Session GPU quota release. Startup failure before topology
capture cannot claim per-GPU-worker death evidence.

## Operation (no submission performed by packaging)

Entrypoint and CLI parameters remain `run_qwen_loaded_tensor_candidate.py`:

```bash
python3 run_qwen_loaded_tensor_candidate.py --dry-run \
  --metadata-report /unused --output-dir /unused
```

For a future separately approved single attempt use the same reviewed Image,
two GPUs/Gang, freshly verified Session and Head, no active competing Job/PG,
personal persistent results and `--gpu-wait-timeout-s 600`. Registration may
wait indefinitely and hold quota until cancellation/platform expiry; inspect
image-pull/Worker progress rather than automatically resubmit.

Use CSCC HTTPS Jobs API for status/logs/stop, not GCS :6379. Do not use the r1
submission helper: it pins the old archive SHA. Do not remove its submission
guard. Session creation/replacement and a new GPU attempt require confirmation.
SIGTERM/SIGINT save diagnostics and attempt bounded cleanup; hard kill may
prevent saving/cleanup. Keep `cleanup_unconfirmed` on unacknowledged cleanup.

Outputs under `/home/ps2026004/ServerlessLLM-Spotserve/results/NEW_JOB_ID/`:
`qwen-loaded-candidate-state.json`, readiness/RPC diagnostics and
`ep2/loaded-candidate-*.json`. No trusted physical-host mapping is available:
cross-host stays blocked; formal_ready, active_model_rebound and
gpu_transition_verified stay false. CPU mocks are not GPU validation.
