# Real checkpoint Expert Tensor smoke r1 — selected real tensor GPU transfer verified

## Evidence boundary and decision

Previously verified, do not rerun: r6 tiny synthetic native CUDA NIXL transport;
r3 real Qwen EP2 cold load and fixed-prefix repeatability. Neither establishes
real model-owned tensor transfer, target model rebinding or EP2->EP4 resizing.
At implementation time the user reported no Session. No HTTP request, Session
allocation, GPU Actor, GPU Job or actual NIXL transfer was performed by the local
development tools. The later user-operated GPU run and saved-result audit are
recorded below; they are separate from the local CPU/mock tests.

The eight-worker `Qwen8WeightEndpoint` / `Qwen8RuntimeTransitionPlan` contract
must not be silently reduced to two workers. This isolated diagnostic instead
uses the project's existing WeightReceipt/plan validators and the already used
NIXL UCX READ API pattern, SHA-256 helper and two-worker readiness/cleanup helpers.
It explicitly labels the source as checkpoint-selected tensors, not a live model.

## Implementation

- `deploy/cscc-ray/qwen_checkpoint_tensor_plan.py`: bounded, stdlib-only header
  selection, exact global expert/projection names, expected shapes/BF16 dtype,
  immutable plan digest, saved metadata comparison, 64MiB cap and exact selected
  file-range reads. Metadata signature does not authenticate payload contents.
- `deploy/cscc-ray/qwen_checkpoint_tensor_core.py`: one Source/one Target actor,
  actual CUDA identity/ownership, checkpoint CPU->CUDA byte hashing, per-peer
  manifest binding, native UCX READ, exact three WeightReceipts, Source address/
  digest preservation through ACK/deregistration, held source pins and target
  candidate discard. No production CPU fallback; uncertain READ handles and
  allocations remain owned until receiver termination.
- `deploy/cscc-ray/run_qwen_checkpoint_tensor_smoke.py`: isolated entrypoint,
  `--inspect-only` without ray/torch/nixl, no-contact `--dry-run`, persistent
  exclusive results, required approved Head for GPU mode, one STRICT_SPREAD PG,
  unbounded Worker registration (optional explicit cap), independent 600s PG
  deadline, every-10s observations, fresh topology/storage nonce checks,
  cancellation and receiver-before-source cleanup with PG removal ACK.
- `scripts/package_qwen_checkpoint_tensor_smoke.py`: exclusive archive creation,
  pinned payload manifest, all required helpers/contracts and generated minimal
  package initializers; does not build images or submit anything.
- `deploy/cscc-ray/QWEN_CHECKPOINT_TENSOR_SMOKE.md`: limited semantics, CPU
  selection instructions, future GPU prerequisites and stopping risks.
- `tests/spotserve_test/test_qwen_checkpoint_tensor_smoke.py`: CPU fixture,
  actual CPU BF16 tensor bytes with explicitly Fake NIXL, Fake Ray lifecycle,
  adversarial receipt/identity/content tests and packaging/no-site dry run.

Default selection: layer 0/global expert 0, gate/up/down projections. For the
previously supplied hidden=2048/intermediate=1408 checkpoint, expected shapes are
`[1408,2048]`, `[1408,2048]`, `[2048,1408]` and selected transfer bytes 17,301,504
(16.5 MiB). The later remote CPU selection and GPU receipts confirmed these
shapes and bytes. Local fixtures use tiny geometry and are not the user's real
checkpoint.

Driver hashes the selected CPU bytes, Source independently rereads exactly those
bytes and validates its CUDA copy, Target reads only from NIXL and must reproduce
the digests. Source checkpoint bytes and Driver read bytes are distinct from
`WeightReceipt.checkpoint_bytes=0`, which refers to no Target checkpoint fallback.
No upstream publisher authenticity or complete checkpoint numerical correctness
is claimed. There is no fused vLLM packing, active model, KV, serving or commit.

## Tests actually executed

`CUDA_VISIBLE_DEVICES=''`, existing local Python 3.12 environment with torch
2.11.0+cu130 and NumPy; all created tensors use CPU. Native NIXL/cluster calls
are explicitly replaced by test objects. This is not image torch 2.9.0 or CUDA
integration evidence.

33 new tests cover exact selection, missing/foreign tensors and shapes/dtypes,
payload mutation, byte caps, three byte-equal receipts, duplicate/foreign ACKs,
zero target checkpoint fallback, Source pointer/digest preservation, remote agent
identity, unknown NIXL handles/deadline, no replay, production CPU rejection,
delayed registration beyond 1200s and independent PG timeout, shared storage,
actor creation failure, cancellation, Session loss, confirmed/unconfirmed actor
cleanup, PG removal failure, no extra PG and packaged no-site dry run.

Initial failure-path assertions mistakenly expected ValueError where the existing
project correctly raised ModelContextError. Only the test expectation was fixed;
production receipt/agent validation was not weakened.

Combined regression command (CPU only):

```bash
PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts CUDA_VISIBLE_DEVICES='' \
  ../vllm/.venv/bin/python -m unittest \
  test_qwen_checkpoint_tensor_smoke test_qwen_ep2_baseline \
  test_qwen_ep2_topology_rpc test_qwen_ep2_bf16_export \
  test_qwen_fixed_history_runner test_qwen_numerics_preflight \
  test_dynamic_topology test_qwen8_weight_node_canary \
  test_weight_node_diagnostics test_qwen4_weight_smoke \
  test_model_context test_resident_peer_plan
```

Result: **250 passed, 0 failed, 0 skipped**. The old CPU-only r6 test that was
previously skipped without torch also runs with mocked identity/transport here;
it is not an extra GPU test. Existing r3/r6 archives remain byte-identical. No
existing serving/F1/F2/formal_ready or transport-core implementation was edited.

## Packaged artifact

Archive: `/work/containers/s112060021/qwen-real-expert-tensor-smoke-20261128-r1.tar.gz`.
SHA-256: `ec19789fc0ec7d207682912c877cd8851639ef2616f7597e0ee54d5cbce90969`.
All 15 archive members are regular safe-path files; payload hashes, source
equality, Python syntax and the actual extracted no-site dry run were checked.
r3/r6 runner and diagnostic sources also match their preserved archives.

## Remote real-file CPU selection — passed

Evidence provenance: user-supplied saved-state output from the CSCC Workspace;
the remote filesystem is not mounted in the local development environment.

Result: `/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-real-tensor-select-20261128T054650Z-29945/checkpoint-tensor-state.json`.
Status `passed_CPU_checkpoint_selection_only`, no error, no GPU request or Actor.
Each projection is BF16, 5,767,168 bytes; selected total is 17,301,504 bytes.

| Layer 0 / expert 0 projection | Shape | Selected payload SHA-256 |
| --- | --- | --- |
| gate_proj.weight | [1408, 2048] | 9557461fdd1850dc1f5091858ea60792d10c832624625f01cbb78b5bc6e840bb |
| up_proj.weight | [1408, 2048] | 51c0196f032390ea30b41959a113eda70b5b76b9f812db9492a87c41d43b90dd |
| down_proj.weight | [2048, 1408] | 27c5cd24bd5b9be9e9cad4c3246275fc88338706563f3c8a1d26f7fb542b23ef |

## Remote two-GPU integration — passed within selected-tensor scope

Evidence provenance: user-operated submission after explicit approval, followed
by pasted Ray status/logs and a stdlib audit of the persisted state/receipts.
No second GPU submission was requested or performed to reproduce this result.

- Job: `qwen-real-tensor-r1-20261128T063418Z-27599` (Ray status SUCCEEDED).
- Session: `session_2026-11-27_22-15-25_677088_1`, Ray 2.58.0.
- Approved Head: `c4340ed0304af589af9faf6accf22a7810787a07f1a7ef49054e21f8`.
- Preflight: two eligible registered GPU workers, total GPU 2, no active Job/PG.
- State: `/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-real-tensor-r1-20261128T063418Z-27599/checkpoint-tensor-state.json`.
- Status `passed_selected_real_checkpoint_tensor_NIXL_only`, phase completed,
  error null; exactly two GPU Actors.
- All three receipts report DONE / CUDA_NIXL_UCX, mode peer, Target checkpoint
  bytes zero. The persisted audit independently matched each Target digest to
  the preceding CPU selection record, with exact coverage and no duplicates.
- Verified peer bytes: **17,301,504**. Driver-measured transfer-stage elapsed
  time: **1.6085856559220701 s**. This includes actor RPC/stage overhead and
  content verification; it is not an isolated UCX bandwidth measurement.
- Source content and allocation addresses preserved, publication closed after
  receiver ACK, Source pins held through that point. Target candidate buffers
  explicitly discarded; they were not installed into a running model.
- Cleanup confirmed: two owned Actors observed dead, PG removal acknowledged,
  cleanup_unconfirmed false and cleanup_errors empty.

| Cleanup role | Actor ID | Ray Node ID | Death observed |
| --- | --- | --- | --- |
| Target (rank 1, terminated first) | 88c1053f116dd9912430168d02000000 | 13489c516a73a0809ddfdc1630466f61a15dcd1aaec170588082113a | true |
| Source (rank 0) | 0a4652e20a31327ead20f1c602000000 | 0c892a28632f239d5c5e0da261c7b6725ae112504027342fd5bc53d2 | true |

Cleanup concerns only owned Actors/PG, not Session GPU quota deallocation.
Distinct Ray Nodes do not establish distinct physical hosts. Cross-host status
remains blocked: `trusted_physical_host_mapping_not_provided`.

## Remaining boundary and next gate

The selected real checkpoint tensor transfer gate is closed; do not rerun it or
the successful EP2 baseline merely to reconfirm. This does not establish live
model-owned tensor migration, complete checkpoint correctness/authenticity,
preserved live service/KV state, target rebinding/inference, EP2->EP4 resizing,
physical-host transfer or F1/F2 readiness. `weight_migration_verified`,
`active_model_rebound`, `gpu_transition_verified` and `formal_ready` remain false.

The next minimal step is CPU-only inspection/testing of the actual patched
vLLM expert layout and loader/rebinding contract: global-to-local expert IDs,
gate/up fusion and orientation, dtype/strides, ownership/pins, quiescence and
rollback. Do not treat these checkpoint row-major buffers as already compatible
with the runtime. Determine the supported contract before implementing a small
isolated runtime adapter; then require a separately justified GPU integration
test with inference comparison. Do not automatically submit another GPU Job or
enter EP2->EP4/F1/F2.
