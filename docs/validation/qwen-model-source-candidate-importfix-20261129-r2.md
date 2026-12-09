# Qwen model-owned selected-expert Candidate: r1 diagnosis / r2 dependency fix

Date: 2026-11-29 (Asia/Taipei). No HTTP request, Session creation, GPU Job
submission, Image build or GPU execution was performed for this correction.

## Actual r1 evidence (user-supplied)

Job `qwen-model-source-r1-20261128T173606Z-3752`; persistent state:
`/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-model-source-r1-20261128T173606Z-3752/qwen-loaded-candidate-state.json`.
The submitted excerpt is not a substitute for inspection of live platform state;
current Session existence and resource availability are unknown.

| Stage | Evidence | Conclusion / limit |
| --- | --- | --- |
| Fresh EP2 initialization | failure_phase = single_fresh_EP2_model_load_no_user_requests | engine readiness not acknowledged; checkpoint loading may already have occurred |
| Failure origin | profile_run → _dummy_run → model forward → EP dispatch → cuda_communicator.py:336 | ModuleNotFoundError: sllm.vllm_expert_remap |
| Model-owned publication / transfer | SOURCE_MANIFEST_PRESENT=false; RECEIPT_COUNT=0; candidate_action=null | NIXL did not start; not a transfer failure |
| READ uncertainty | READ_may_be_active=false | no issued Candidate READ in this protocol |
| Probe / Frontend cleanup | death observed 2/2 and 1/1 | confirmed for those exact Actors |
| PG / named Core cleanup | initial PG and both native PG removals acknowledged; both named Cores absent | owned resource reconciliation confirmed, not Session quota deallocation |
| Native GPU Worker death | GPU_worker_cleanup=null | no captured per-GPU-worker death proof; native owned_actor_count=0 is registry absence, not death proof |
| Overall recorded cleanup | cleanup_confirmed=true; cleanup_errors=[] | preserve actual reported scope; do not infer all Session resources released |

## Supported cause, reproduction and changed hypothesis

The frozen r1 archive generates a regular isolated `sllm/__init__.py`, but does
not contain `sllm/vllm_expert_remap.py`. This shadows another installed `sllm`
package; it is not an extending namespace package. A stdlib-only extracted-r1
test reproduces `ModuleNotFoundError` even with an external directory containing
the missing module on sys.path. No actual Image filesystem access is claimed.

The reviewed runtime_moe_metadata.patch unconditionally imports the collective
hook in both dispatch and combine. Turning tracing off does not eliminate the
import dependency. Previous package/hash/dry-run tests did not execute this
patched-runtime boundary; that coverage gap is now explicitly tested.

This correction tests a materially different hypothesis: a byte-pinned complete
dependency in the isolated payload resolves the observed import failure without
changing the model, vLLM patch, transport or verification logic. It does not
claim that later GPU stages will necessarily pass.

## Minimal isolated changes

- `deploy/cscc-ray/qwen_loaded_import_gate.py`: stdlib-only source-resolution,
  package revision, SHA and seven required API-definition checks, with diagnostic
  callback on success AND failure. No unreviewed Image fallback or import stub.
- `deploy/cscc-ray/run_qwen_loaded_tensor_candidate_r2.py`: independent r2 runner
  snapshot. Changes limited to explicit package_revision, manifest revision gate
  and dependency check in the existing Head/Probe source gates. All other
  function/class ASTs (including main, placement, actors, transfer and cleanup)
  are identical to r1. The archive entrypoint name remains unchanged.
- `scripts/package_qwen_loaded_tensor_candidate_r2.py`: exclusive new output,
  explicit r2 package_revision, complete unchanged existing dependency and hashes.
- `deploy/cscc-ray/QWEN_LOADED_TENSOR_CANDIDATE_R2.md`: scope and operation limits.
- `tests/spotserve_test/test_qwen_loaded_import_fix.py`: 21 new CPU tests,
  including seven inherited lifecycle tests against the r2 runner.

Transfer wire revision remains `qwen_EP2_model_owned_expert_NIXL_candidate_r1`;
the distinct package identifier is
`qwen_model_source_candidate_r2_pinned_runtime_dependency`.
This is intentional protocol compatibility, not an old r1 archive submission.

`sllm/vllm_expert_remap.py` is packaged in full, not modified. SHA-256:
`1d91da53d1df5ccb18169404f4bc14ec8d843b53adae123bbe22483b30e8aaa0`.
Its seven APIs match all `sllm` imports added by the reviewed metadata patch.
No remap function is enabled/called by this fix.

No NIXL, Expert Placement, KV, formal_ready, serving or F1/F2 code was changed.
Pre-existing unrelated worktree changes remain untouched. Old r1 runner,
packager, submission helper, frozen r1/r3 archives and guard are preserved.

## Actual CPU validation

New focused suite: 21 passed, 0 failed, 3.116 seconds.
Final combined regression: **486 run, 485 passed, 0 failed, 1 skipped**,
11.863 seconds, `CUDA_VISIBLE_DEVICES=`. The skip is the existing optional
SPOTSERVE_PINNED_SOURCE_FIXTURE test, not a GPU pass.

Coverage includes:

- r1 missing-module reproduction with an external package present;
- every payload checksum, immutable output and unchanged r1 members;
- unexpected module origin, missing dependency, hash tamper, missing API,
  wrong package revision/missing pin fail closed;
- Head failure saved before metadata/model/Ray, and Probe failure saved before
  loader inspection; the existing loader profile gate remains mandatory;
- actual complete module import using CPU torch; callable APIs;
- pinned vLLM v0.11.2 commit
  `275de34170654274616082721348b7edd9741d32` plus hash-verified reviewed patch:
  dispatch/combine function bodies executed with CPU tensors and fake all2all
  manager, importing the REAL packaged hook. Trace off: zero counters; trace on:
  two calls and 28 input / 28 output tensor payload bytes. These are CPU
  boundary-test counters, NOT GPU/network throughput or actual EP collectives;
- FakeRay/NIXL success, bad Head/conflicts, worker/API failures, corrupt receipt,
  unknown receiver death, unknown GPU death, SIGTERM/SIGINT during READ and
  receiver-before-source cleanup ordering;
- original r1 transfer, EP2 layout/baseline, checkpoint tensor, r4/r5/r6
  readiness/diagnostics, endpoint/transition, context and resident regressions.

Run from repository (existing CPU torch environment, no local Ray runtime):

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -m unittest \
 test_qwen_loaded_import_fix test_qwen_model_source_submit \
 test_qwen_loaded_tensor_candidate test_qwen_loaded_expert_candidate \
 test_qwen_layout_prepare_submit test_qwen_layout_backend_guard \
 test_qwen_layout_existing_submit test_qwen_layout_source_profiles \
 test_qwen_ep2_layout_probe test_qwen_expert_packing \
 test_qwen_runtime_layout_contract test_qwen_checkpoint_tensor_smoke \
 test_qwen_ep2_baseline test_qwen_ep2_topology_rpc test_qwen_ep2_bf16_export \
 test_qwen_fixed_history_runner test_qwen_numerics_preflight \
 test_dynamic_topology test_qwen8_weight_node_canary test_weight_node_diagnostics \
 test_qwen4_weight_smoke test_model_context test_resident_peer_plan \
 test_retained_ep_installation.InstallationTests.test_rollback_failure_is_acknowledged_and_does_not_free_sources \
 test_qwen8_weight_stage test_qwen8_weight_endpoint test_qwen8_transition_plan
```

Final archive separately extracted and audited with `python3 -S`: all 26 file
hashes and seven API definitions passed, module resolved inside the extracted
payload, and torch/Ray/vLLM/NIXL were NOT imported by the gate/verification.
`git diff --check` passed. CPU module execution used the local torch environment,
not the CSCC Image's Python 3.11 / torch 2.9 runtime; actual Image GPU execution
remains unverified.

## Artifact / unchanged baselines

New artifact (27 regular members / 26 hashed files):
`/work/containers/s112060021/qwen-real-model-source-nixl-candidate-importfix-20261129-r2.tar.gz`

SHA-256:
`0d60261c74fa6c73bef3afef81560f8f548ad00db2e6943d313a9102ce5c3042`

Preserved frozen r1 SHA:
`50dc99c17db205332406297b5b8ebd0cc926c09f33b1e9c36baafb9e727ffcc5`.
Preserved successful layout r3 SHA:
`48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b`.

## Next smallest experiment (not performed)

After separate approval and fresh Session/Head/conflict verification, run ONE
two-GPU r2 Candidate attempt with the reviewed Image. Do not re-run r1, layout,
checkpoint smoke, eight-GPU Canary or F1/F2. Do not use the r1 submission helper:
it pins the old hash. Do not remove its guard or auto-retry a failed/ambiguous
submission. CSCC `/api/version` can create a Session, so it is not an unapproved
read-only probe. Current Session state has not been queried here.

First evidence to inspect: Head and both Probe runtime_import_gate reports,
then engine readiness, loaded layout, source publication, three native receipts
and content hashes, unchanged source, candidate discard and captured exact GPU
Actor deaths 2/2 / PG removal. Retain blocked cross-host without trusted mapping.
Even success validates only selected model-owned weights to independent buffers;
packed target installation, runtime rebinding, post-switch inference, EP2→EP4,
historical KV and formal F1/F2 readiness remain unverified/unfinished.
