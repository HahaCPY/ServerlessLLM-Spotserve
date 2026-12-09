# Qwen model-owned NIXL candidate r1 — implementation, not GPU proof

Date: 2026-11-29 Asia/Taipei. No CSCC HTTP request, Session creation, GPU
allocation, Job submission, Image rebuild or benchmark was performed by the
development agent in this change.

## Why this experiment is materially different

The user-provided successful layout r3 result proved selected loaded EP2 Expert
0/30 projection bytes match independent checkpoint hashes, correct CUDA/backend
flags, unchanged sampled allocation/map, one model load and confirmed cleanup
within its recorded audit scope. Earlier checkpoint tensor smoke proved native
CUDA/UCX transport only from checkpoint-reconstructed standalone source tensors.
Neither proved NIXL publication directly from real model-owned CUDA views.

New hypothesis: the reviewed plain unquantized TP1/EP2 layout can publish its
contiguous selected projection views without reconstruction/rebinding and retain
model/module/Parameter/storage ownership through independently verified receiver
ACK, deregistration and Candidate discard. Only a fresh private idle diagnostic
engine is supported; this is NOT a live-serving source fence or availability test.

## Implementation

- `deploy/cscc-ray/qwen_loaded_tensor_core.py`: standalone plain objects inside
  existing GPU workers. Subclass the exercised checkpoint transport/receipt core
  without modifying it; override checkpoint publication with direct model views.
  Fresh backend/layout/hash/owner checks; unique backing-storage registration;
  independent expected hashes and explicit origin; source owners held after
  receiver ACK and candidate discard. Base checkpoint reconstruction is forbidden.
- `qwen_loaded_tensor_rpc.py`: opt-in worker extension, bounded named JSON RPC,
  exact identity and single-use ordered bind/publish/receive/close/discard/audit.
  Every attempted worker phase persists a result/error under personal Storage.
- `qwen_loaded_tensor_protocol.py`: validate both workers, source manifest and
  all three actual receipts against checkpoint-derived expected hashes, persist
  READ uncertainty before dispatch, and never ACK corrupted/ambiguous receipts.
  Uses public Ray 2.58.0 `get_actor` against ONLY the current internal Dashboard.
  Missing State API/records or named core/PG absence are not GPU death proof.
  Before model load the probe Actor State API is checked to avoid an unnecessary
  expensive load if this required diagnostic path is unavailable.
- `run_qwen_loaded_tensor_candidate.py`: separate entrypoint preserving the
  already exercised layout-probe startup and resource handoff, Head/source/
  topology/checkpoint/backend gates and persistent monitored waits. Registration
  defaults to no fixed cap, optional explicit cap; separate PG deadline 600s.
  One native load, user inference forbidden, no transfer-specific GPU Actor or PG.
  After transfer, recheck BOTH selected model experts and checkpoint stability.
  Normal cleanup additionally requires exact GPU Actor deaths, not just absence
  of named native cores. SIGTERM/SIGINT store reasons without retry.
- `scripts/package_qwen_loaded_tensor_candidate.py` and
  `deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE.md`: isolated payload/usage/scope.
- `tests/spotserve_test/test_qwen_loaded_tensor_candidate.py`: 30 CPU tests with
  explicitly synthetic model buffers, fake NIXL, fake Ray and mocked CUDA facts.

Existing r3, Serving, F1/F2, NIXL core, Expert Placement, KV and formal_ready were
not modified. This separate canary reuses startup dependencies, not old r3's
immutable payload manifest or submission helper.

## Exact intended GPU configuration and evidence limits

Two EP2 GPU workers cold-load the real model once. Rank 0's actual layer-0
Expert-0 gate/up/down views are source; rank 1 retains its OWN original EP2 model
and allocates three independent raw projection Candidate tensors, 17,301,504
bytes BF16 for the approved geometry. No extra GPU Actor/demand. Model-owned
w13/w2 backing storages are larger than the selected transfer; shared gate/up
storage is registered only once, and registered storage byte size is recorded.

Zero `candidate_checkpoint_fallback_bytes` or source publication checkpoint
bytes applies ONLY to transport Candidate/publication, not native model cold-
load I/O. The target DID cold-load its own native model. The Candidate is NOT a
packed/installed target model and has no runtime binding or full Expert Map.
This is not equivalent to the original eight-GPU EP2 -> EP4 canary.

On uncertain READ, only owned receiver core/PG teardown is attempted first.
Explicit source/Frontend teardown is gated on the exact receiver GPU Actor DEAD.
If unconfirmed, persist cleanup_unconfirmed and do not explicitly deregister
source/pins or remove its PG. Native/platform cascading teardown, Job owner death
and SIGKILL can still destroy resources outside this application's ordering;
neither continued service nor successful cleanup can be guaranteed in that case.
Cleanup scope is owned resources, not Session GPU quota deallocation.

## Test evidence

30 new CPU tests pass, including direct view addresses/shared registration,
independent digest/receipt failures, same-content Parameter replacement hidden
by stale views, no publication checkpoint read, uncertain READ ownership,
single-use phase order and persisted worker errors, actual driver lifecycle,
no overlapping initial/native GPU reservation, one load, no extra transport
Actor, source/State API/lost-worker failures, SIGTERM/SIGINT during READ,
receiver-before-source explicit teardown, unknown GPU death, and cleanup review.
Packaging tests verify every SHA, prior revision rejection, old r3 archive SHA,
tampered payload refusal and extracted `python -S` dry-run.

Early lifecycle mocks initially failed to write the Source Gate callback report,
then an overbroad backend mock suppressed the real typed guard output. Those
test setup faults were diagnosed and corrected by invoking the callback and
limiting the CPU-only backend mock to its source fixture. No production guard
was weakened. The complete success and failure branches then executed.

Combined regression: **452 run, 451 passed, 0 failed, 1 skipped**, 7.589 seconds.
The optional skip requires `SPOTSERVE_PINNED_SOURCE_FIXTURE`; it is not GPU
evidence. Existing pinned-loader AST tests separately verify commit/SHA tuples.
Expected negative metadata-path fixtures print a blocked report; the suite is OK.
Source contents are synthetic in CPU tests, not the remote real checkpoint.

## Release

Archive: `/work/containers/s112060021/qwen-real-model-source-nixl-candidate-20261129-r1.tar.gz`

SHA-256: `50dc99c17db205332406297b5b8ebd0cc926c09f33b1e9c36baafb9e727ffcc5`

25 regular archive members, 24 file hashes. The actual deliverable was extracted
independently; all SHA/AST checks and no-site dry-run passed with imports of
Ray/torch/vLLM/NIXL explicitly forbidden. Its result remained dry-run/zero runtime
work, GPU demand cap two and formal readiness false. Old r3 archive remains
`48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b`.

## Next action (not executed)

Download/verify this new archive, then check the actual current approved two-GPU
Session, conflict Jobs/PGs, credentials/CA/Image/queue, persistent model/metadata
access and fresh Head. No old layout submit helper, stale Head, auto retry or
automatic Session recreation. If there is no Session, obtain approval before
creation. Only then consider one model-source GPU attempt. Successful transport
would still NOT prove live-serving quiescence, active rebinding/rollback,
post-bind inference, EP2 -> EP4, historical KV, cross-physical-host or F1/F2 readiness.

Primary Ray API contracts checked in the versioned 2.58.0 source:
[get_actor](https://github.com/ray-project/ray/blob/ray-2.58.0/python/ray/util/state/api.py)
and [ActorState](https://github.com/ray-project/ray/blob/ray-2.58.0/python/ray/util/state/common.py).
No CSCC API was contacted while checking these public source contracts.

## Approved WSL preparation and single-submit handoff

After download/SHA verification the user reported no Session, then explicitly
approved one new GPU2/Gang preparation and at most one model-source r1 Job.
`scripts/submit_qwen_model_source_candidate_r1.py` is a separate standalone WSL
helper, not a modification to the GPU payload or the old r3 submission helper.
It pins release SHA `50dc99c17db205332406297b5b8ebd0cc926c09f33b1e9c36baafb9e727ffcc5`,
25 regular safe archive members, all 24 file hashes and the model-source r1
entrypoint/manifest policy. Nested isolated sllm dependencies are extracted too.

Default mode is local-only. Explicit `--create-or-connect-and-submit` checks
existing Headers/CA/Ray 2.58.0, discovers the current Session/Head, rejects
conflicting Jobs/PGs and partial observations, rechecks Session identity, then
invokes the HTTPS Jobs CLI exactly once. Zero ready workers are allowed; the
runner handles registration without a default cap and a separate 600s PG wait.
An exclusive durable guard/reserved ID precedes the FIRST potentially Session-
creating HTTP request. Local configuration failures do not consume it; HTTP
preparation failures, identity changes, conflicts and ambiguous/nonzero submit
outcomes keep it. No auto retry, key reset, guard deletion or Session rebuild.
The reserved ID is NOT evidence of an actual Job. Driver still verifies fresh
Head identity before resource allocation; platform-side proxy races cannot be
eliminated by this client. This is one client workflow, not an atomic guarantee
that the auto-provisioning proxy cannot replace a Session between requests.

Helper SHA:
`5cd8e38486ed5fcd151d9f24da8cc67e1db9abe45c1a9950341883a769d1974b`.
`tests/spotserve_test/test_qwen_model_source_submit.py`: 13 fake-HTTP/CLI tests
pass, including correct new entrypoint and nested extraction, actual frozen
release validation, rejection of old r3, missing CA, guard-before-HTTP,
identity/conflict checks, delayed workers and ambiguous outcomes. Combined
regression: **465 run, 464 passed, 0 failed, 1 skipped**, 8.907 seconds. No real
HTTP, CSCC Session preparation or GPU Job submission was performed by the agent.
Actual GPU release SHA and old r3 helper/payload remain unchanged.
