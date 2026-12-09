# SpotServe paper parity and MoE runtime review

Date: 2026-11-11. Scope: the current local checkout, including its uncommitted
experiment changes. This is a diagnosis and correction plan, **not a completed
implementation of persistent model-context migration**. No GPU job was submitted
and no runtime, experiment configuration, image, or historical result was changed
as part of this review. The deployed CSCC checkout/image must be audited separately
before relying on a later implementation.

Subsequent implementation work is tracked in
[model-context-implementation-status.md](model-context-implementation-status.md).
That increment adds inventory/transaction contracts and blocks unsupported formal
execution; it does not close the GPU-runtime gaps recorded below.

## Required interpretation of SpotServe

Primary reference: [SpotServe, arXiv:2311.15566](https://arxiv.org/pdf/2311.15566),
Sections 3.1, 3.3, 3.4, 4, and 5.

Reconfiguration should preserve usable model context on surviving GPUs and move
the required context to its new owners. Rebuilding communication groups or
restarting a compute process is not inherently a violation: discarding reusable
GPU allocations and unconditionally loading a replacement model from its
checkpoint is the problem. An equivalent implementation need not use the original
FasterTransformer runtime or an identically named daemon, but must demonstrate
the same ownership/lifetime and transfer guarantees. Checkpoint loading remains
necessary for cold starts and for weights for which no surviving copy exists.

For this project, model context includes routed experts, shared experts,
attention projections, embeddings, normalization parameters, and output weights,
not only the routed-expert tensors. KV context is a separate lifecycle.

## Confirmed implementation gaps

| Priority | Finding | Current path | Required correction |
| --- | --- | --- | --- |
| P0 | EP-size-changing formal transitions recreate a loaded engine | `sllm/spot/vllm_deployment_adapter.py:create_workers` calls a new actor's `init_backend`; `sllm/backends/vllm_backend.py:init_backend` calls `AsyncLLMEngine.from_engine_args` | A persistent owner or equivalent retained-worker lifecycle must supply resident weights to the target configuration before checkpoint fallback is considered. |
| P0 | KV recovery does not implement model-context reuse | `roundrobin_router.py:_prepare_reparallelization_requests`, `vllm_backend.py:restore_inference_state`; generated treatment audit explicitly has `persistent_context_daemon=False` | Separate model-context and KV contracts, transfer receipts, and failure handling. Native KV success alone is not full SpotServe parity. |
| P0 | Device placement is not the paper's context-overlap-aware device mapping | `reparallelization.py:select_target_nodes` selects ready/free nodes by GPU capacity and node ID | Build a mapping over actual resident model/KV shards and target topology positions. A request-to-target assignment is not a substitute for GPU-to-topology mapping. The exact solver may differ if the objective and constraints are preserved. |
| P0 | Existing elastic resize and custom fixed-EP remap cannot simply be enabled together | Backend elastic mode requires `enable_eplb=True`; `vllm_expert_remap.py:_layers_for_plan` rejects modules with `enable_eplb=True` | Establish one authoritative expert-ownership map and coordinate resize with custom placement. Do not solve this by enabling both flags or removing safety checks. |
| P1 | Formal MoE movement penalties do not enter the selected policy's sort | `formal_deploy_config` selects `spotserve_algorithm1`; `_score_parallel_candidates_for_workload` returns through `_select_profiled_candidates` before weighted movement scoring | Preserve the original Algorithm-1 baseline and define a separately named, calibrated MoE extension. Distinguish recurring service/communication cost from one-time transition cost and specify the amortization horizon. |
| P1 | The migration locality score measures expert-set coverage, not source-rank locality | `context_migration.py:estimate_expert_dispatch_cost` tests expert keys against target placement keys and explicitly returns `rank_locality_available=False` | Keep this metric labeled coverage. A rank-locality optimization needs source-rank-conditioned observations and the target request-to-rank assignment; unknown observations must not be reported as measured zero traffic. |
| P1 | Formal placement does not automatically evaluate hotness/locality strategies | Base deployment uses `linear`; formal setup does not install placement-specific profiles or explicitly select `hotness_balanced` / `hotness_locality` | Explicitly wire independently collected profiles/histograms to the online planner after correctness gates pass. Presence of a planner helper is not evidence that F1/F2 uses it. |
| P1 | The formal collective backend does not justify a sparse-traffic claim | Base deployment defaults to `allgather_reducescatter`; `spotserve_sparse` is a separate opt-in backend | Retain all-gather as a neutral/control condition. Do not claim rank-locality-dependent byte reduction there without measurements. Validate sparse dispatch separately before using it in matched comparisons. |
| P1 | Target-creation failure preserves the source object but does not roll back its admission state in the executor | With `migrate_before_create=True`, `drain` precedes `create_workers`; failure handling records the error without a source-admission rollback | Specify transactional prepare/commit/abort behavior, including already interrupted requests, KV leases, target cleanup, and restored admission. Merely marking a handle READY is not a complete rollback. |
| P1 | Source lifetime is conservatively tied to completed-request receipts | `_wait_for_reparallelization_requests` and `audit_native_kv_receipts` use completed native request receipts, not an early connector transfer acknowledgement | Add an actual target-owned transfer acknowledgement before treating source release as independent of remaining decode time. Do not rename current receipts as early ACKs. |
| P2 | Model inventory itself reads all checkpoint bytes on every GPU node | `run_k8s_moe_f1_f2.py:_manifest_for_model`, `probe_cluster` | Account for hashing separately and control/document the induced cache state. Do not confuse inventory reads with rank loading, or weaken integrity checks silently. |

The fixed GPU pool, TP=PP=1 restriction, and restricted candidate set can be
legitimate experimental scope limits if disclosed. They are not, by themselves,
proof of an incorrect implementation. Mandatory spare-GPU overlap is a current
recreate/KV-lease constraint, however, not a general requirement of original
SpotServe. It must not be removed until an alternative transition is safe.

## Useful implementation that should be retained

- Fixed-EP expert remapping has a real weight-transfer path through
  `rearrange_expert_weights_inplace`, before/after expert-weight digests, expert
  coverage checks, and a subsequent expert-map update. It is not merely changing
  a JSON placement map. Its current contract explicitly rejects EP-size changes,
  uneven partitions, unsupported quantization, and uncoordinated DP engines.
- The patch coordinates placement hooks across DP EngineCores and performs
  preflight checks. CPU checks of these contracts do not establish deadlock-free
  behavior on the actual distributed deployment.
- `moe_placement.py` already contains separate hotness-balanced and source-rank
  locality planners, with observation-semantics checks. These must be connected
  to measured inputs and the real placement executor, not assumed active.
- Native-KV evidence gates reject replay being counted as KV recovery and check
  source-release ordering. `core_validation.py` already explicitly reports
  `full_spotserve_verified=False` and lists unverified mechanisms.
- Communication counters distinguish observed collective tensor payload from
  sparse-transfer payload. Neither is a direct measurement of network wire
  bytes. Summing sends and receives is endpoint accounting and may count the
  same inter-rank transfer at both endpoints.

## CPU evidence obtained in this review

These are synthetic/configuration checks, not additional GPU experiment results.

1. Generating the eight formal treatment configurations confirmed `load_format`
   is `auto`, elastic EP is disabled, and the persistent-context-daemon audit
   field is false in all eight.
2. A mocked executor transition confirmed the stateful callback sequence:
   drain/export source; create target; target ready; switch traffic; wait for
   receipts; stop source. Keeping the source alive is not weight reuse by the
   newly constructed engine.
3. Injecting target-creation failure in the executor left the same source object
   alive but in the mock's drained state. This establishes the missing executor
   rollback, not the behavior of every possible outer recovery mechanism.
4. For two equally profiled synthetic placement candidates, one with movement
   cost 1,000,000 and one with cost zero, changing the movement-penalty weight
   from zero to 1,000,000 did not change Algorithm-1 ordering. Placement-specific
   measured latency profiles can still affect that policy when explicitly
   supplied; this test does not say that all placement information is ignored.
5. Swapping the owning ranks of the same two experts left migration coverage
   locality at one and its cost at zero. The function itself correctly labels
   rank locality and physical dispatch traffic unavailable.
6. Direct invocation of all dependency-free test functions in
   `test_moe_placement.py`, `test_reparallelization_planner.py`, and
   `test_context_migration_planner.py` passed: 23 + 19 + 14 = 56. This was not a
   full pytest run and did not import or execute the GPU/vLLM runtime.

## Proposed correction sequence and acceptance gates

### A. Agree on the supported runtime scope

Recommended initial scope: retain vLLM 0.11.2, Qwen1.5-MoE, BF16, TP=PP=1,
EP2/EP3/EP4, and the existing two-instance initial deployment. Implement graceful
preemption and worker addition/removal within this scope first. Do not claim
general TP/PP re-sharding or arbitrary crash recovery from that result.

This requires changing weight ownership/lifetime, rather than only changing
experiment parameters. The precise ownership mechanism (retained workers versus
a separate model-context owner) needs a runtime design decision and a feasibility
check against the pinned vLLM implementation before an architectural patch.

### B. Model-context ownership and transfer

Define a resident-shard inventory keyed by model revision, tensor/expert identity,
partition, dtype/layout, physical owner, and generation. For each transition,
classify every required shard as retained locally, available from a live peer,
or unavailable and requiring checkpoint recovery. Include non-routed weights.

Prepare the target ownership/communication layout without freeing source-owned
allocations prematurely. Bound peak memory and transfer buffers. Only commit the
new ownership map after coverage, tensor correctness, and receiver ownership are
verified. Preserve or explicitly recover requests and their KV independently.

Required evidence: survivor allocation identities where retention is promised;
tensor coverage and before/after digest evidence; live peer-transfer bytes;
checkpoint-open/read accounting; and output agreement with uninterrupted
inference under a stated numerical criterion. A case with all required weights
surviving must show no checkpoint weight reads during the transition, not merely
a faster second load from page cache. A missing-shard case must record fallback.

### C. Paper-aligned mapping, recovery, and transaction failures

Use resident model/KV overlap to map GPUs to the target topology. Verify both
graceful worker removal and joining workers. Handle source expiry, failed target
initialization, partial transfer, and retry without silently treating replay or
fresh checkpoint loading as successful model-context migration. Never reuse a
broken collective on a live engine.

Restore safe admission and interrupted-request ownership on abort, or explicitly
report unrecoverable failure if the source has expired. An early KV ACK must
mean target-owned usable blocks; it must not be a renamed completed request.

### D. Add MoE optimizations on the same corrected baseline

First validate fixed-EP remapping, then EP-size changes with the same ownership
authority. Introduce hotness/load balance and source-rank locality separately.
Profiles must match placement, workload, model revision, runtime, and backend;
training/calibration must be separate from measured evaluation requests.

For locality, use per-source-rank expert assignments and the actual target rank
mapping. Count remote token destinations rather than equating top-k expert
assignments with transmitted tensor rows: one token may visit multiple experts
on a destination but need only one hidden-state dispatch there.

Maintain neutral/uniform and adverse conditions. Use the same collective backend
and instrumentation for baseline and optimized comparisons. Treat all-gather and
routing-aware sparse dispatch as separate factors; changing both placement and
backend in only the optimized system confounds attribution.

### E. Small GPU correctness gate, then split formal runs

Only after CPU contracts and failure injection pass, reserve one four-GPU session
for the smallest supported transition: one EP4 instance gracefully loses a worker
and becomes EP3 while preserving surviving context. Verify a decode request,
model/KV transfer receipts, checkpoint-read accounting, peak memory, and cleanup.
Then test the reverse EP3-to-EP4 transition as a separate case if needed.

This is a proposed diagnostic, not a command ready for the current runner: its
present recreate path does not meet the preceding gates. Do not rerun the old
startup/loading test as evidence that this new transition works.

After both the original-policy and MoE-policy systems pass identical correctness
gates, regenerate affected profiles and schedule F1 and F2 independently. Earlier
startup, storage, and profile artifacts remain diagnostic evidence; do not
rewrite them or reinterpret them as successful persistent-context transitions.

## Unresolved initial-loading diagnosis

The observed shared-storage waits are real diagnostic evidence, but the sampled
first-pass throughput does not establish the complete cause of the earlier
roughly ten-second versus greater-than-twenty-minute rank discrepancy. Neither
engine recreation nor the newly identified planner gaps explain an initial load
that occurred before reconfiguration. Keep this uncertainty separate from the
paper-parity correction.
