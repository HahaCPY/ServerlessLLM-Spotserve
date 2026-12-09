# Qwen loaded-source candidate bridge — CPU reference, 2026-11-29

## New GPU evidence supplied by the user, not rerun by this agent

Job `qwen-ep2-layout-r3-20261128T160647Z-27470` completed with
`passed_selected_loaded_EP2_expert_layout_only`. The r3 subsection of the pasted
results (which also includes older r2 failure records) reports:

- One real EP2 model load, 100.59323051501997 seconds.
- Layer 0 Expert 0 on rank 0 and Expert 30 on rank 1, both local slot 0.
- Six projection hashes matching the independently audited checkpoint, totaling
  34,603,008 selected bytes; allocation/map and checkpoint stability checks pass.
- Both typed backend guards: CUDA 12.8, not ROCm, AITER flag and callable
  explicitly present as None, FlashInfer CUTLASS false, TP1/EP2/DP2, AG/RS;
  every predicate passes. This supports the r2 nullable-AITER diagnosis.
- Cleanup confirmed with no errors, frontend 1/1 and keepers 2/2 observed dead,
  initial PG removal acknowledged, named native cores and both native PGs
  absent from their registries. Native cleanup reports zero owned actor handles;
  this is NOT direct per-GPU-worker 2/2 death evidence or Session GPU deallocation.
- Runtime rebinding and formal readiness remain false. This was read-only
  layout/content verification, not a new inference or NIXL transfer test.

## Supported gap and minimal implementation

Existing `PackedCPUExpertCandidate` packs separate checkpoint-shaped projections
into independent CPU buffers. It does not resolve the model-owned fused
w13/w2/expert_map into those projections or watch module Parameter replacement.
Old views can remain valid after a module Parameter is replaced, even while the
old view's pointer and hash remain unchanged. The new test explicitly reproduces
that distinction: the existing candidate verifier still passes but the bridge
rejects the changed module owner.

`sllm/spot/qwen_loaded_expert_candidate.py` adds a separate opt-in CPU fixture
bridge, reusing the existing packer without modifying it or a serving hook:

- Requires an explicitly marked CPU-only nn.Module, plain contiguous BF16
  weights, int32 expert map, no gradients or EPLB, explicit geometry and a
  complete one-to-one source slot map. Candidate order is explicit, never guessed
  from sorted IDs; selected IDs must actually belong to the source.
- Uses source fused views for gate/up/down, independent expected projection
  hashes, and the existing bounded copy/verification implementation.
- Retains source owner references and verifies module object identity, source
  allocation metadata, full source contents (including unselected expert slots),
  map and contract before/after candidate verification. Identity/content checks
  are sampled invariants, NOT a concurrency lock or quiescence protocol.
- Separate 64 MiB caps on source backing storage and candidate storage; these are
  not a combined process memory or CUDA VRAM budget. A full EP2 layer exceeds
  this bounded CPU reference cap; no implicit enlargement/fallback is allowed.
- Invalid candidates are discarded when verification fails. Partial copy errors
  never modify source tensors. Discard drops owned candidate references only;
  external aliases/exception tracebacks may retain memory. Source references
  remain held, not forcibly freed. No install, publish, commit or rollback API.

This is intentionally NOT a live vLLM/CUDA adapter. It cannot be imported by a
serving hook implicitly, does not prove service availability or CUDA pin lifetime,
does not transfer weights, and cannot authorize an EP resize or formal run.

## CPU verification

`tests/spotserve_test/test_qwen_loaded_expert_candidate.py` adds 18 CPU tests:
explicit global/slot order, non-aliasing, independent checkpoint digest failure,
source Parameter/allocation/map changes, unselected source corruption, partial
copy failure, source replacement during packing, candidate corruption and
idempotent discard, strict CPU/dtype/layout/ownership/budget guards. CUDA lazy
initialization is forbidden in this suite. The selected 2048 x 1408 BF16 geometry
test uses synthetic values, NOT the remote real checkpoint: 17,301,504 projection
bytes plus a 240-byte map = 17,301,744 candidate bytes.

Combined regression: 422 tests run, 421 passed, 0 failed, 1 skipped (optional
`test_sixty_expert_maps_match_actual_pinned_vLLM_linear_layout` requires
`SPOTSERVE_PINNED_SOURCE_FIXTURE`). Includes layout/guard/packaging/submission
mocks, packing, pinned-loader AST, NIXL staging CPU fakes, baseline, tensor smoke,
readiness/cleanup, and rollback-failure/source-retention coverage. The skip is
not a pass or GPU evidence. The existing pinned-loader AST tests independently
verify their source commit and hashes. No GPU, Ray Runtime or HTTP was used.

The frozen r3 archive remains byte-identical:
`48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b`.
No new GPU payload is produced for this CPU-only bridge. Serving, F1/F2,
formal_ready, Expert Placement, NIXL core and old payloads are unchanged.

## Next smallest integration experiment (not executed)

Build a separate two-GPU canary that holds a validated actual model-owned CUDA
expert source, sends selected projections through NIXL into an independent
candidate, compares independent checkpoint hashes and verifies source owners,
content/publication/pin lifetime and candidate discard. It must additionally
establish runtime quiescence and safe GPU buffer lifetimes; the CPU fixture
bridge must not be relabeled or silently enabled on CUDA. First run its lifecycle
and failure paths under CPU mocks, then inspect/approve resource use for one GPU
attempt. Do not repeat the successful read-only layout, synthetic 8-GPU or
checkpoint-only source transfer tests. Runtime binding/fencing/rollback and
post-bind inference still require later explicit validation before EP2 -> EP4,
physical cross-host proof or F1/F2.
