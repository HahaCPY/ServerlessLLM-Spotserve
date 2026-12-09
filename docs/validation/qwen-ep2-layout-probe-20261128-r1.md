# EP2 selected loaded-expert layout probe r1 — implementation/CPU verification

## Why this is the next different experiment

Already passed and not repeated: r3 EP2 cold load/fixed-prefix repeatability,
r6 synthetic native transport/cleanup and the selected-real-tensor NIXL smoke
`qwen-real-tensor-r1-20261128T063418Z-27599`. The latter's Source allocated its
own checkpoint-row-major tensors, not a loaded model's postprocessed buffers.
CPU packing/fixture rollback cannot establish installed-image/active-kernel
compatibility. The user reports no Head/Session; no API call, Session creation,
GPU job, CUDA model or NIXL operation was performed for this new implementation.

New hypothesis to test in a future single approved GPU run: the actual fresh
EP2 workers' model-owned expert buffers use the observed plain TP1 BF16 layout,
map the selected global expert IDs correctly, and contain bytes matching the
checkpoint projection digests after native loading/postprocessing. A model load
is necessary to observe that state, not to reconfirm the prior inference result.

## Implemented, not GPU verified

- `deploy/cscc-ray/run_qwen_ep2_layout_probe.py`: independent entrypoint, strict
  payload/source/checkpoint/approved Head gates, two-worker reservation and
  native-engine handoff, exactly one engine load, read-only selected layout RPC,
  fresh topology before/after, checkpoint revalidation and existing owned-resource
  cleanup helpers. No generation, BF16 output guard installation, NIXL, packing
  into model parameters or serving hooks. Native model initialization can warm up.
- `deploy/cscc-ray/qwen_ep2_layout_rpc.py`: bounded JSON and a named utility RPC
  routed to both distinct EP2 cores. Captures actual map, storage addresses,
  shape/stride/dtype/device, method type/backend flags, and three projection
  hashes for one selected expert per rank. Requires plain unquantized AG/RS;
  rejects unknown/reordered/quantized/EPLB layouts. Persisted partial raw records
  retain evidence when source/backend/content validation blocks.
- `scripts/package_qwen_ep2_layout_probe.py`: exclusive archive creation with
  per-file manifest and no submission/image build behavior.
- `deploy/cscc-ray/QWEN_EP2_LAYOUT_PROBE.md`: invocation, resource/lifetime risks,
  narrow success criteria and interpretation boundaries.
- `tests/spotserve_test/test_qwen_ep2_layout_probe.py`: CPU-only tests below.

Default selection is layer0, global expert0 on rank0 and global expert30 on rank1,
each with gate/up/down. Per-rank selected bytes 17,301,504, total 34,603,008. The
full model must still cold-load during GPU mode: selected hash bytes are NOT a
claim about total model-loading I/O or memory. Only six projection values are
audited; whole-checkpoint correctness/authenticity and other layers are unproven.

Before a future GPU run, `--inspect-only` works in the torch-free Workspace:
verify payload/config/headers and hash both selections without touching Image
packages or importing Ray/torch/vLLM/NIXL. It produces
`passed_CPU_EP2_expert_selection_only`, with zero GPU/engine limits and false
loaded-layout flags. It does not replace the actual Image gate.

GPU-mode registration waits unbounded by default (explicit optional cap), with
durable 10-second observations and a separate 600-second PG deadline. The initial
STRICT_SPREAD two-bundle reservation is removed only after probe Actor deaths
are confirmed. The native vLLM per-rank PGs start afterwards; no overlapping
reservation/engine demand. Peak GPU demand is two, NOT a single-PG engine claim.
Zero-GPU keepers protect selected raylets during handoff. Startup has a separate
finite 1800-second default and no automatic retry/reload.

## CPU evidence actually executed

25 new tests passed. Coverage:

- Real CPU BF16 byte hashing of small fixture buffers/projections, map/shape/
  stride/byte mismatch, swapped halves, nonlocal expert and non-CUDA rejection.
- Strict typed identity/map/backend/allocation/content evaluation, no broader
  readiness claims. Backend class/platform evidence is explicitly mocked where
  required; no installed kernel is executed.
- Two named JSON RPC routes and bounded/non-JSON argument rejection.
- Fake Ray source gates before any engine load, Head/conflict/storage checks,
  nonoverlapping reservation handoff, exactly one fresh load, no generate/export,
  read-only capture, startup/RPC/content/checkpoint/worker-loss failure, signals
  and confirmed/unconfirmed owned cleanup. Failure observations are persisted.
- Archive hashes/safe regular members, exclusive creation and an actual extracted
  `python -S` dry-run. A separate no-site subprocess inspects generated real-
  geometry CPU checkpoint fixtures while imports explicitly reject torch/Ray/
  vLLM/NIXL; it hashes both experts and reports zero resource demand. These are
  generated fixture values, not the real remote checkpoint.

Combined regression:

```bash
env CUDA_VISIBLE_DEVICES= PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
  ../vllm/.venv/bin/python -m unittest \
  test_qwen_ep2_layout_probe test_qwen_expert_packing \
  test_qwen_runtime_layout_contract test_qwen_checkpoint_tensor_smoke \
  test_qwen_ep2_baseline test_qwen_ep2_topology_rpc test_qwen_ep2_bf16_export \
  test_qwen_fixed_history_runner test_qwen_numerics_preflight \
  test_dynamic_topology test_qwen8_weight_node_canary \
  test_weight_node_diagnostics test_qwen4_weight_smoke \
  test_model_context test_resident_peer_plan \
  test_retained_ep_installation.InstallationTests.test_rollback_failure_is_acknowledged_and_does_not_free_sources
```

**316 passed, 0 failed, 0 skipped**, 3.976 seconds. The previously environment-
blocked four-process Gloo test was not retried or counted as passed. No failure
was hidden by relaxing a production gate. `git diff --check` passed.

## Artifact and preservation

Archive: `/work/containers/s112060021/qwen-real-ep2-layout-probe-20261128-r1.tar.gz`.

SHA-256: `d58c3387199f74b19fc6a76622cfd36b2be0adc5bf8b1186bd09938900cd2445`.

16 safe regular members. Actual archive manifest/source syntax/no-site dry-run
verified independently after creation. Includes complete required baseline
helpers, metadata selector, source inspector, named topology/RPC and diagnostics;
no checkpoint weights, token, CA or sllm package-initializer overlay is included.
The reused r3 runner/readiness/topology/export helper bytes equal the original
successful r3 archive. Preserved r3, r6 and real-tensor-smoke archive SHA values
remain unchanged. No Serving/F1/F2/formal-ready/transport-core files were edited.

## Remote real-checkpoint CPU selection — passed

Evidence: user-pasted output of the new archive SHA check and Workspace
`--inspect-only` run; not a local mount or GPU run by the development agent.
Saved state:
`/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-layout-selection-20261128T091730Z-916/qwen-ep2-layout-state.json`.

Status `passed_CPU_EP2_expert_selection_only`, error None, GPU_requests_added
false, maximum_GPU_demand 0, actual_engine_loads 0. Native model load, selected
loaded layout and formal-ready flags remain false. Expert0 and expert30 each
select 17,301,504 bytes; six projections total **34,603,008 bytes (33 MiB)**.

Expert0 digests equal the earlier CPU selection and real-tensor NIXL audit:

| Global expert | Projection | SHA-256 |
| --- | --- | --- |
| 0 | gate | 9557461fdd1850dc1f5091858ea60792d10c832624625f01cbb78b5bc6e840bb |
| 0 | up | 51c0196f032390ea30b41959a113eda70b5b76b9f812db9492a87c41d43b90dd |
| 0 | down | 27c5cd24bd5b9be9e9cad4c3246275fc88338706563f3c8a1d26f7fb542b23ef |
| 30 | gate | 96fe425f3c474c44cfe414d6a24bb6961ff0b8f1290cac8cc32eda317537cf16 |
| 30 | up | 0056c5bc814fba53238782c1b750176af57a6f615e1a412fb8c31967863443f2 |
| 30 | down | e9a9158a51d11102e6549aebc7e41ce23d4a83a9830b03b46605e5b92b4b4286 |

This closes the real-file CPU selection gate; do not rerun it merely to reconfirm.
It does not close the actual installed Image or post-load model-buffer gate.

## Remaining gate and next action (historical r1 preparation)

GPU integration of this new probe is pending; do not create a Session or submit
on the basis of CPU test count alone. The last reported Session/Head was gone.
Obtain confirmation for any new resource preparation and one new GPU experiment.

If separately approved later, prepare only two GPUs, obtain a fresh Head ID,
check resource conflicts and submit once. Source mismatch blocks before model
load; unsupported active layout blocks with raw evidence. Successful native
layout status is `passed_selected_loaded_EP2_expert_layout_only`, never model
migration/rebinding, inference correctness, EP2->EP4, KV, physical cross-host or
formal readiness. The sampled idle-engine checks are not a durable serving
quiescence/commit protocol. Real runtime installation requires subsequent bounded
design/rollback/inference evidence before any formal F1/F2 run.

## r1 actual failure and r2 correction — 2026-11-28

User supplied the complete persistent report for
`qwen-ep2-layout-r1-20261128T111702Z-9741`. The payload passed integrity and
stopped at `installed_Head_source_gate`, before Ray initialization, owned PGs,
Actors or model loading. Cleanup was confirmed with no errors; this is not
Session GPU deallocation. The installed vLLM version was 0.11.2. The layer.py
hash matched upstream; qwen2_moe.py and the unquantized method did not.

Supported cause, not a GPU/model failure: r1 allowed only pristine upstream
sources, while the deployed Image contained known project patches. Reconstructing
upstream plus runtime_elastic_ep.patch / runtime_moe_metadata.patch yielded the
EXACT two Head hashes (a84e2a65... and 1417865a...). Seven selected methods have
unchanged ASTs, but this alone cannot establish active backend or model layout.
Missing auxiliary sllm files in the report were not this source-gate cause.

r2 accepts only named complete upstream or reviewed patched SHA tuples. Defaults
for unrelated inspector callers remain upstream-only. A matching Head profile
is carried through the bounded payload; initial and loaded workers must match
the SAME complete installed-source profile. Unknown bytes, partial mixtures,
offline roots, wrong versions or a forged status/name alone are not accepted.
The actual backend/content/topology/cleanup gates remain unchanged.

Changed only the source inspector, independent layout runner/RPC, layout
packager, two layout test files and these diagnostic docs. Existing baseline,
r6, selected-real-tensor smoke, NIXL, formal readiness and Serving/F1/F2 are not
modified. r1 archive is preserved. New archive:
`/work/containers/s112060021/qwen-real-ep2-layout-probe-20261128-r2.tar.gz`.

Actually executed CPU-only regression: previous 316 tests plus 17 new tests,
**333 passed, 0 failed, 0 skipped**, 4.806 seconds. Negative fixture tests print
an expected metadata `blocked` result; the unittest result is OK. No new GPU
run, network/API request, Session creation or Image build was performed. r2
loaded-model layout still requires actual GPU evidence; do not count this as
NIXL migration, runtime rebinding, EP resize, KV, cross-host or F1/F2 readiness.

r2 release SHA-256:
`d2b19b3f1d6336ebeea48509b6c1f5b9cc6c14b3ce5e6bf63b066d701fd5a3ef`.
Independent post-build verification checked all 16 safe regular archive members,
all 15 per-file SHA/AST entries, actual extracted payload integrity and a no-site
dry-run that prohibited torch/vLLM/Ray/NIXL imports. Only the inspector, layout
runner/RPC, README and manifest differ from r1; all other packaged helpers are
byte-identical. r1/r3/r6/real-tensor-smoke archive hashes remain unchanged.

## Guarded WSL handoff helper (not part of the immutable r2 payload)

After the user reported Session disappearance, a stale expected Session blocked
submission again; no r2 Job had been submitted. New web evidence showed an
existing two-GPU Session JOB261128003648. The smallest workflow change is
`scripts/submit_qwen_ep2_layout_r2_existing.py`: discover current identity,
check Jobs/nodes/PGs, recheck the SAME Session, and invoke the existing r2 CLI
submit once without an intervening manual handoff. The driver still receives
and validates the freshly observed Head ID. This is not removal of identity
checks or any model/serving change. The web JOB ID is manual observation only,
not falsely presented as an authoritative platform-to-Ray mapping.

Default mode performs only local SHA/manifest/env/CA/CLI-version checks. HTTP and
submission require the explicit existing-session flag and observed web JOB ID.
An exclusive persistent guard precedes the sole submit invocation. Success,
nonzero exit, interruption and ambiguous outcomes retain the Job ID/record and
block automatic retry BEFORE further HTTP. No key is printed or persisted.
CSCC's proxy may create a Session when a GET finds none; this platform-side race
cannot be eliminated by this client. Do not run if the web Session is gone.

Helper SHA-256:
`c493b528daa70714cd743f6db83750431de0fe71dd54eb79f19a44f10b2b32f2`.
Nine additional fake-HTTP/CLI tests cover default no-HTTP mode, fresh identity,
guarded single invocation, identity change, conflicts/truncation, delayed workers,
connection loss, malformed local inputs and ambiguous/nonzero submission. Combined
regression **342 passed, 0 failed, 0 skipped**, 5.168 seconds. No real CSCC request,
Session creation or GPU submission was performed by the development agent.
The r2 archive SHA remains d2b19b3f...; no re-download of that payload is needed.

## r2 actual backend failure and r3 correction — 2026-11-28

The user supplied logs and partial state plus BOTH complete worker raw reports
for `qwen-ep2-layout-r2-20261128T151045Z-13237`. Source profiles passed, exactly
one EP2 engine became ready in 102.4677 seconds, and both native GPU worker
buffer shapes/strides and linear expert maps matched the expected metadata.
Both stopped at backend validation BEFORE selected projection hashing. The
visible cleanup subrecords confirmed probe/frontend/keeper cleanup and native
registry absence, not Session GPU deallocation. The pasted main state begins
mid-document; do not invent its missing top-level fields or assert a new
per-native-worker death audit from the zero-owned native cleanup count.

Confirmed cause: both workers had rocm_aiter_moe_enabled=null, FlashInfer=false,
AG/RS, and the exact UnquantizedFusedMoEMethod. The upstream AITER decorator
returns None outside ROCm. CPU reproduction executed that pinned decorator AST
and showed that the r2 identity comparison `is not False` alone rejects this
actual flag even with other fields set valid. Prior mocks forced bool False and
missed this case. Other remote predicate values were not all captured by r2 and
cannot be declared valid from those old reports.

r3 recognizes only a PRESENT None under explicit native CUDA/non-ROCm facts,
torch CUDA build/no HIP, CUDA buffer device and a PRESENT None AITER callable.
Raw null is retained, never blindly converted to False. Missing/unknown/0/empty
flags, ROCm/CPU/unknown platform, active AITER callable and non-False FlashInfer
remain blocked. Every predicate now records expected value, raw value/type,
presence, checks, failed checks and platform errors before raising; the worker
finally block persists this even on rejection. Driver recomputes all predicates
from typed raw evidence and rejects forged success/normalization markers.

Only the backend guard/report and revision in qwen_ep2_layout_rpc.py changed in
the executable payload; loader/source/readiness/lifecycle helpers are identical
to r2. inspect_buffers/digest/allocation/engine_layout ASTs are unchanged. Tests,
packager revision/manifest and README were updated without modifying vLLM,
Image, NIXL, Serving, F1/F2 or formal readiness. The old r2 WSL helper remains
byte-identical and deliberately cannot submit r3; do not delete its guard or
reuse it for a new version.

Actual CPU regression: **355 passed, 0 failed, 0 skipped**, 5.391 seconds.
Includes 13 new tests for nullable flags, the pinned decorator, missing/typed
fields, platform/callable constraints, multiple failure diagnostics, persisted
real guard rejection under fake CUDA facts, and driver re-evaluation. CUDA
facts and model objects in these tests are explicit mocks, not GPU evidence.

r3 archive:
`/work/containers/s112060021/qwen-real-ep2-layout-probe-20261128-r3.tar.gz`.
SHA-256: `48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b`.
16 safe regular members; all 15 payload SHA/AST entries passed. Actual extracted
release integrity, no-site dry-run (GPU imports prohibited), and positive/negative
typed guard checks passed independently. Only README, RPC and manifest differ
from r2. Five old artifact SHA values and the r2 helper SHA were preserved.

No HTTP request, Session creation, Image build or GPU Job was performed for r3.
It fixes the supported false rejection, not unobserved fields or actual GPU
layout/content proof. A future separately approved single r3 GPU run must still
pass all backend, projection digest, topology/checkpoint stability and cleanup
gates; not a repeat of prior successful NIXL/inference benchmarks. Migration,
rebinding, EP resize, KV, physical cross-host and formal readiness stay unverified.

## Approved r3 WSL preparation/submit handoff

After downloading r3, the user reported no Session and explicitly approved one
new GPU2/Gang preparation followed by at most one r3 Job. A separate standalone
`scripts/submit_qwen_ep2_layout_r3.py` was added; r2 helper and payload are frozen.
Default mode remains local-only. The explicit `--create-or-connect-and-submit`
flag permits the approved potentially Session-creating version request, followed
by conflict/node checks, same-Session verification and the sole CLI submit.
It does not use an old Head/Session ID. Worker registration may start at zero.

Unlike the existing-session r2 helper, r3 writes an exclusive durable guard and
reserved (NOT submitted) Job ID BEFORE the first HTTP request. Preparation
failures, identity changes, conflicts, timeout, cancellation, nonzero CLI and
ambiguous submission all retain the record and forbid automatic retry/rebuild.
Failure before CLI is explicitly separated from possibly submitted Job outcomes.
No key/headers are printed or saved. Platform-side Session replacement during
proxy requests remains a race the client cannot eliminate; the driver still
checks the observed Head before PG/model load. Readiness/PG/model deadlines and
GPU demand are unchanged. This helper is not embedded in the r3 GPU payload.

Helper SHA-256:
`4b71461bf0a00cd9466eb9227622fe1ced233a45ad50bf877fb1863a2536056f`.
Ten new fake-HTTP/CLI tests include guard-before-first-request, zero-worker
startup, explicit consent dispatch, default no-HTTP mode and retained guards on
all failure/ambiguous paths. Combined CPU regression **365 passed, 0 failed,
0 skipped**, 6.140 seconds. No real CSCC request, Session creation, GPU submit
or Image build was performed by the development agent. r3 archive SHA remains
`48c7935212f42daa79a6aee092fe6550432e69e7f06ddc2de5f63ddfd0c6167b`.
