# Model-owned Expert Candidate r3: reviewed startup closure

Scope remains a private TWO-GPU EP2 loaded-model selected-expert transfer to
three independent Candidate CUDA buffers, NOT runtime rebinding, EP2→EP4,
historical KV, cross-physical-host proof, serving commit or formal F1/F2.
CPU dependency tests do not establish actual GPU/NIXL success.

## Confirmed r2 failure and independent r3 identity

Actual r2 Job qwen-model-source-r2-20261129T143818Z-30902 loaded/warmed both
GPU shards, but its Coordinator child exited with missing
`sllm.vllm_context_fence`. Engine Cores then waited for READY until the unchanged
1800s startup RPC deadline. The isolated r2 package shadowed Image sllm modules;
its expert-remap-only gate did not cover Coordinator initialization imports.

r3 keeps the unchanged r1 wire protocol but explicitly uses package_revision
`qwen_model_source_candidate_r3_reviewed_startup_closure`. Old artifacts, gates,
submission guards and source snapshots are not overwritten.

## Pre-model dependency validation

- Pin sixteen local base/r12 Image patch files and their sllm import requirements.
- Package the 21-module recursive sllm closure in full and unchanged, covering
  Image module roots, transport modules, absolute AND relative imports.
- Before model loading, Head and both GPU Probes verify module resolution,
  source SHA, static exports, closure edges, and all sllm references found in
  all source targets listed in the pinned contract. Unknown modules/APIs fail closed.
- Require reviewed Coordinator initializer and EngineState AST identities.
- Run an isolated `-I -S` CPU child against the actual installed constructor AST
  and real bundled ContextFence/IdleTailFence classes. Only ZMQ Context and
  process-title side effects are substituted: no sockets or real Coordinator
  network loop is started. Child environment excludes auth/CSCC variables.
- Missing source, origin mismatch, hash/AST mismatch, child error or 20s child
  timeout block before loading Qwen. No namespace/Image fallback or hook stub.

This is bounded dependency/source coverage, NOT proof of the entire installed
Image, all dynamic imports, network routing, CUDA ABI or actual Coordinator
READY exchange. Actual Image source may differ and will then block safely;
inspect the gate report instead of weakening it or retrying GPU blindly.
The complete Image source could not be reconstructed strictly from the pinned
upstream commit plus local base/r12 patches (some metadata hunks do not match).
No relaxed/fuzzed full-Image reconstruction is accepted as proof. Only the
Coordinator initializer is exactly reconstructed for the constructor test;
other installed sources are scanned at runtime before model loading.

## Unchanged execution and limits

One cold EP2 load, TP1/PP1/DP2/EP2, at most two GPUs. One initial two-bundle
STRICT_SPREAD reservation, unbounded default Worker Registration wait with an
optional explicit cap, separate PG Ready deadline 600s. Probe death and initial
PG removal precede native per-rank engine PG creation. No extra transport GPU
Actor or PG/demand, no automatic retry, no user inference.

Rank 0 publishes actual model-owned layer-0 Expert-0 gate/up/down CUDA views;
rank 1 keeps its own loaded model and receives 17,301,504 bytes into independent
Candidate tensors. Three native CUDA/UCX DONE receipts must match independent
checkpoint hashes before ACK/source deregistration. No publisher reconstruction
or target checkpoint fallback for these Candidate bytes; both native model
shards still cold-load checkpoints. Candidate tensors are never active Parameters.
All source owner/pin/content audits, receipt checks and Candidate discard remain.

READ uncertainty cleanup requires exact receiver GPU Actor death before explicit
source teardown. Unknown death/API loss is cleanup_unconfirmed. Normal cleanup
requires captured GPU Actor death 2/2 and owned PG removal; pre-topology startup
failure has no per-GPU-worker death proof. None proves Session quota release.

## Results / no automatic submission

Main state: personal persistent results/NEW_JOB_ID/qwen-loaded-candidate-state.json.
Head source report and worker-source-<rank>.json contain runtime_import_gate;
startup diagnostics and later RPC waits remain periodically saved. SIGTERM/
SIGINT record a reason and attempt cleanup; hard kill may prevent the final save.
Unbounded Worker wait can hold Session quota; monitor progress/manual cancellation.

Dry-run, no runtime/model/GPU import:

```bash
python3 run_qwen_loaded_tensor_candidate.py --dry-run \
  --metadata-report /unused --output-dir /unused
```

Any future GPU attempt needs separate approval, fresh Session/Head checks and
an r3-aware SHA-pinned guarded submit client. Do not use r1/r2 submission tools
or remove old guard records. External Jobs CLI uses CSCC HTTPS Jobs API, never
GCS :6379. The platform proxy can create Sessions on GET and has no demonstrated
atomic Session pin; client checks cannot eliminate every platform-side race.
formal_ready, active_model_rebound and gpu_transition_verified remain false.
