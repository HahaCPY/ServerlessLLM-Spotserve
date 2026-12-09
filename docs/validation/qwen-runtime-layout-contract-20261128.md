# Qwen checkpoint -> runtime layout contract: CPU gate, not runtime migration

## A. Existing GPU evidence (do not rerun)

- r6 synthetic eight-GPU native NIXL: seven checks and owned-resource cleanup
  passed; physical-host evidence remains blocked.
- r3 real Qwen EP2 cold load/fixed-prefix repeatability: passed; no migration.
- `qwen-real-tensor-r1-20261128T063418Z-27599`: user-provided saved-state audit
  confirms three selected real BF16 checkpoint tensors (17,301,504 bytes), native
  UCX READ, exact CPU/Target hashes, no Target checkpoint fallback, Source
  preservation, Target candidate discard and 2/2 Actor deaths plus PG removal.
  This is not live-model-owned storage or a runtime rebind.

## B. Supported source layout and the missing evidence

Read the exact local git object `v0.11.2`, commit
`275de34170654274616082721348b7edd9741d32`; did not assume the current sibling
vLLM checkout HEAD is the deployed version. No vLLM source files were modified.

The Qwen loader calls `SharedFusedMoE.make_expert_params_mapping`. Its
unquantized TP1 mapping/allocator/load bodies establish the following *pre-
postprocessing* contract:

| Checkpoint projection | Loader shard | Logical per-expert destination |
| --- | --- | --- |
| gate_proj.weight [1408,2048] | w1 | w13_weight[slot,0:1408,:] |
| up_proj.weight [1408,2048] | w3 | w13_weight[slot,1408:2816,:] |
| down_proj.weight [2048,1408] | w2 | w2_weight[slot,:,:], no transpose |

Single-expert packed shapes are [2816,2048] and [2048,1408], together
17,301,504 BF16 bytes. A linear EP2 rank owns 30 experts; EP4 owns 15. The native
expert_map maps *global* expert IDs to local slots and marks foreign experts -1.
For example global expert 30 is EP2/rank1/slot0, not slot30. Round-robin differs
and must not be silently interpreted as linear. These are CPU source-contract
facts, not a modified placement policy or a completed EP2->EP4 transition.

**Matching shapes alone is insufficient.** The pinned
`UnquantizedFusedMoEMethod.process_weights_after_loading` can pad/shuffle on ROCm,
swap w13 halves to [up;gate] for its FlashInfer CUTLASS branch, or prepack CPU
weights. Its superclass may also establish kernel metadata/caches. In the
pinned constructor CUTLASS eligibility includes DP size 1, but an active worker's
actual config/method/backend must still be observed; importing flashinfer or
seeing it in a warmup log is not backend proof. The two selected-tensor Actors
had no model, kernel metadata or engine to inspect.

## C. Existing binding code must not be misrepresented

- `sllm/vllm_model_context.py::WorkerModelContext.inventory`: inventories actual
  loaded packed expert slices under global IDs and pins views. Old storage can
  remain alive across Parameter.data replacement through these references, only
  for the lifetime of the owning worker. This is not remote durability.
- `sllm/vllm_qwen8_weight_stage.py`: native staging and exact peer receipts, but
  explicitly no model installation/communicator/KV commit. Its receiver packs
  already-runtime-layout w13/w2 expert slices, not raw checkpoint projections.
- `sllm/vllm_retained_install.py::RetainedExpertBinding`: preserves Parameter
  objects, loader attributes and old storage/metadata references, validates
  installed receipts and has rollback paths. It is explicitly coupled to the
  existing old-four-rank -> three-rank candidate diagnostic, with hard-coded
  size/rank and collective scope. Do not route a new EP2->EP4 NIXL experiment
  through it or remove those guards to make it fit.
- `sllm/vllm_frozen_moe_forward.py::_blocks`: restricted to a tiny model with
  hidden size 256, two layers, 12 experts/top2. The real checkpoint has hidden
  size 2048, 24 layers, 60 experts/top4. This helper cannot authorize real Qwen
  inference merely because the model architecture name matches.

No replacement of these production hooks or changes to formal_ready/F1/F2 were
made. A safe real-Qwen adapter still needs a supported actual kernel-layout
contract, quiescence/ownership proof, candidate isolation and explicit rollback.
EP-size changes additionally require coherent groups, worker/kernel metadata,
EngineCore/frontend control, request/KV state and a verified cutover protocol.

## D. CPU verification actually executed

New `tests/spotserve_test/test_qwen_runtime_layout_contract.py`: **19 passed**.
Fourteen tests execute selected actual pinned AST loader/map/allocator/
postprocessing definitions on CPU tensors. Qwen/EPLB projection maps, global
expert IDs, plain [gate;up] layout, nonlocal-expert rejection, wrong orientation,
unchanged input bytes, real single-expert geometry/byte budget, pinned storage
survival across data swap/restore and small FP32 formula equivalence are covered.
One branch explicitly injects a CUTLASS flag on CPU to show that halves can swap
without a shape change. It does NOT execute a CUTLASS/GPU kernel. The
postprocessing superclass and platform selection are explicit test stubs; this
does not exercise actual modular-kernel cache initialization or live inference.

Five tests cover the stdlib-only source inspector: exact/changed/missing/invalid
source, missing/wrong installed version and an actual `python -S` subprocess
whose imports explicitly reject torch/vllm/ray/nixl. A pinned-source match never
sets active_model_layout_verified/runtime_rebinding_verified/formal_ready true.

Combined command:

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
  ../vllm/.venv/bin/python -m unittest \
  test_qwen_runtime_layout_contract test_qwen_checkpoint_tensor_smoke \
  test_qwen_ep2_baseline test_qwen_ep2_topology_rpc test_qwen_ep2_bf16_export \
  test_qwen_fixed_history_runner test_qwen_numerics_preflight \
  test_dynamic_topology test_qwen8_weight_node_canary \
  test_weight_node_diagnostics test_qwen4_weight_smoke \
  test_model_context test_resident_peer_plan \
  test_retained_ep_installation.InstallationTests.test_rollback_failure_is_acknowledged_and_does_not_free_sources
```

**270 passed, 0 failed, 0 skipped** in that command. This includes a previously
existing injected rollback-failure acknowledgement test, not a new GPU rebind.
The successful checkpoint smoke archive remains SHA-256
`ec19789fc0ec7d207682912c877cd8851639ef2616f7597e0ee54d5cbce90969`.

One *additional*, separately invoked existing four-process CPU/Gloo test,
`test_real_ep3_group_binding_routed_output_and_all_rank_rollback`, errored during
`dist.init_process_group`: `Cannot resolve 127.0.0.1 to a (local) address`.
It did not reach binding/rollback. This is recorded as environment-blocked,
not passed, skipped or proof of a binding defect. No retry, network change,
source relaxation or expensive GPU experiment was made to conceal it.

## E. Smallest next experiment (no Job/Session creation)

Use `deploy/cscc-ray/inspect_qwen_runtime_contract.py` **inside an already
Running Ray Head image terminal**, only if that Session still exists. It reads
distribution metadata and the three pinned loader files, reports exact source
hash comparisons, relevant environment flags and installed sllm helper file
hashes. It never imports torch/vllm/ray/nixl or creates a runtime/Actor/PG. Do not
run a Jobs API endpoint just to execute this probe if the Session is gone.

Run without --vllm-root for image evidence; explicit roots are offline fixtures
and are labeled as such. Even a successful installed-source comparison is only
source provenance, NOT observed loaded model layout or a runtime-ready gate.
Environment values are likewise not active kernel proof.

If files differ, stop and inspect that exact diff before implementing a packing
or rebinding adapter. If source matches, design the next bounded real-worker
probe to observe actual map/shape/stride/backend plus model-owned views under a
quiescent fence; do not automatically load another model or submit a GPU Job.
Keep active-model-rebound, full migration, physical cross-host and formal
readiness false until their separate actual correctness gates pass.

## F. Follow-up while the Head/Session is absent: bounded CPU candidate

The user reported the Head Pod no longer exists. The image-source inspector was
uploaded and SHA-verified but **never executed inside that image**; this gate
remains pending. No Session was recreated and no GPU request/Job was submitted.

New isolated reference module: `sllm/spot/qwen_expert_packing.py`.

- `ExpertPackingContract`: binds metadata signature, layer, positive geometry,
  unique explicit global expert IDs in caller-specified candidate slot order,
  and exactly one named plain TP1 CPU reference layout. Unknown/auto/CUTLASS/
  ROCm/quantized layouts are rejected rather than inferred. The map represents
  the selected candidate subset, not a complete observed EP worker assignment.
- `PackedCPUExpertCandidate`: checks exact names/shapes/contiguous BF16 CPU
  inputs/digests before allocation; independently owns [gate;up], down and int32
  candidate map buffers. Rechecks source storage identities/digests and candidate
  projection digests/map/allocation invariants. Rejects source/candidate mutation
  or replacement; discard is explicit and does not modify the original inputs.
- Candidate tensor/map budget is caller-explicit and capped at 64MiB. This is
  not a complete CPU peak-memory limit: existing source tensors, digest scratch
  space and Python objects are additional. One real-geometry expert requires
  17,301,504 candidate weight bytes plus 240 map bytes (60 global experts).
- CUDA/non-CPU input is intentionally rejected; there is no production CPU
  fallback and no install/commit API. No serving hook imports this module. The
  report always leaves runtime layout/rebinding/GPU-transition/formal flags false.

`tests/spotserve_test/test_qwen_expert_packing.py`: **21 new CPU tests passed**.
They cover contract identity/coverage, declared expert order, source and candidate
hash/allocation preservation, no source aliasing, wrong dtype/orientation/stride/
autograd/device, byte budget including the map, no reuse after discard, independent
candidates and comparison with the actual pinned loader's selected AST bodies.
The real Qwen shape/byte-budget test uses generated CPU fixture values, NOT the
remote checkpoint or previously transferred real weights.

A binding context exists **only in that test file**, restricted to an explicitly
marked CPU fixture. It demonstrates Parameter identity/loader-attribute retention,
old storage pins surviving a data swap, candidate projection formula equivalence,
and exact restoration of weights, map, count, metadata references and original
CPU output. Injected failure after w13, w2, map or metadata changes and a failed
candidate verification all restore that fixture. It does not initialize real
kernel metadata, communicators, CUDA streams, a serving fence, KV or vLLM inference.
It is not an implemented real-runtime rollback transaction.

The section D combined regression command, with `test_qwen_expert_packing` added,
completed **291 passed, 0 failed, 0 skipped** in 3.256 seconds. The separately
environment-blocked Gloo test recorded above was not retried or counted as a pass.
`git diff --check` passed. The successful GPU smoke archive and uploaded stdlib
inspector retain their original SHA-256 values; no repackaging or GPU rerun is
needed for these CPU-only additions.

Remaining prerequisite: obtain trustworthy deployed Image source/active-backend
evidence before a CUDA/model-owned adapter. An offline copy of the three source
files can close source provenance without GPU allocation, but cannot establish
active model layout. When a separately approved GPU environment becomes available,
inspect the Image first, then collect actual loaded worker map/shape/stride/
backend evidence. A new bounded real-model probe must state its new hypothesis
and obtain appropriate resource approval; do not rerun the successful baseline
or transport merely to keep a Session alive.
