# Model-context correction: implementation status

Updated 2026-11-15. **Partial implementation; not ready for GPU reconfiguration or
formal F1/F2.** The original-paper gap analysis is in
[spotserve-paper-parity-review.md](spotserve-paper-parity-review.md).

## Qwen numerical preflight and per-job measured profiles (2026-11-15)

**Dynamic topology validation is implemented in diagnostic/test code only.**
`topology_evidence.py` separates requested-topology, physical-host and GPU-isolation
verification, retaining unknown metadata as null. Host proof requires runtime
Downward API Pod UID/name/node and an explicit trusted physical-host attestation;
hostname or boot ID alone is never enough. The GPU runner keeps STRICT_SPREAD,
the shared 600-second deadline and acknowledged cleanup. It saves pre-reservation
inventory, actual PG bundle allocation, and fresh native GPU-worker identities
queried across every DP core before/after measurement. These are matched to owned
native PG GPU bundles and the prepared device plan, never substituted from the
old probe. EP2/EP4 receive separate configuration epochs; participant identity or
capacity changes fail validation. The current unique-IP/one-GPU-per-Ray-node
launcher reports unsupported multi-GPU layouts without a PACK fallback.

`--topology-only` uses four simultaneous owned GPU probe actors and no tokenizer,
checkpoint, engine or token requests; it explicitly does not certify native
engine ranks. The lease canary selects a verified different-host pair among
existing non-head GPU workers, uses hard node affinity and before/after identity
checks. Unknown/single-host layouts block without waiting for more hosts. The old
one-worker GPU provisioning option is rejected before cluster contact.

CPU verification: 119 unit tests run, 118 passed, one skipped; existing
formal/profile pytest suite 95 passed (three overlap, do not add as unique tests).
Eight-file AST/compile/whitespace and git diff checks passed. Ruff could not run
because the offline tool cache was read-only and no local binary was available;
no tool download was attempted. Both exclusive uploaded payloads passed extracted
stdlib-only dry-runs. No CSCC contact, GPU demand, real Qwen load or formal-serving
mutation occurred. Four-GPU topology-only canary is prepared, not executed;
physical-host attestations and actual native GPU RPC behavior remain unverified.
See [dynamic-topology-20261115.json](validation/dynamic-topology-20261115.json).

**First Qwen GPU submission did not reach inference.** User-returned state for
`qwen-fixed-logits-4gpu-20261115-153539-16276` confirms `GetTimeoutError` at
`ray.get(reservation.ready(), timeout=600)`. The r1 runner hash matches the
preserved delivered archive. This reservation is a STRICT_SPREAD placement group
with four CPU1/GPU1 bundles, not an actor. Worker probes, Keeper/Frontend actors,
node affinity, model loading and logit collection were not reached. Autoscaler
"Adding 4"/"Resized" messages do not prove successful Ray registration or capacity.
No same-session historical node/Pod/PG snapshots were returned. The underlying
Kubernetes/registration/resource/scheduler cause remains unknown. An old local
July Ray 2.48 monitor log was excluded as unrelated.

Only diagnostic observability/owned-reservation cleanup was changed locally:
registration and PG-ready phases share the original 600-second deadline, keep
the PG demand before the registration wait, and record node totals, global free
resources, PG state, available cached autoscaler demands, timings and pre-cleanup
failure evidence. Removal is now acknowledged rather than equating an accepted
asynchronous removal request with completion. No serving/image or timeout change.
The separate stdlib-only `inspect_cscc_reservation_readonly.py` uses guarded GETs
for existing-session logs/state and optional namespaced kubectl GETs. It does
not initialize Ray or submit tasks/jobs; session/head mismatch stops collection.
It must not be used to bootstrap a replacement session. Current absence after
cleanup is not historical proof. CPU tests: 76 run, 75 passed, one skipped. No
external job has been resubmitted and no live CSCC evidence collected here.
See [qwen-reservation-failure-20261115.json](validation/qwen-reservation-failure-20261115.json).

**Environment follow-up and next diagnostic:** the user found no client-requested
image and an upper limit of one GPU, with no active jobs. After the user switched
sessions/settings, `inspect-experiment-runtime-20261115-151855-31197` succeeded on
`ray-session-head-w2s9j`: Python 3.11 site-packages, Ray 2.58.0, Torch 2.9.0+cu128,
vLLM 0.11.2 module specs/distribution metadata, and the context checker file present.
This restores the head prerequisites, not image-digest/worker/native correctness.

`run_qwen_fixed_history_logits.py` is now packaged as a five-file uploaded job;
no new image build is required. It uses the existing diagnostic resource-owner
tracker, inspects four reserved workers, then releases the reservation before
sequential EP2 and EP4 cold starts. Keepers prevent unused workers from idling out.
It captures full-vocabulary next-token raw logits twice for a fixed prompt and
that prompt plus the **same** 16 reference EP2 token IDs. EP4 does not generate its
own replacement history. Prefix cache is disabled; these are recomputed-token-prefix
controls, not imported historical KV. Cleanup failures stop the second load.
Records preserve top-one flips and numeric deltas without a tolerance-pass claim.
The combined CPU suite ran 53 tests: 52 passed, one optional test skipped. The 13
new runner tests all passed, including failure cleanup and no second load after
uncertain cleanup. Isolated extracted-payload dry-run passed without Torch/Ray.
No Qwen GPU measurement has yet been returned. The user must submit this one
diagnostic before any supported conclusion about cross-configuration numerics.
See [qwen-fixed-history-runner-20261115.json](validation/qwen-fixed-history-runner-20261115.json).

**User-returned metadata result:** job `qwen-model-metadata-20261115-143145-2262`
succeeded with `metadata_preflight_only`. Its runner hash matches the delivered
archive. Recomputing the metadata signature and file/category totals passed:
4,659 tensors, 28,631,568,384 tensor bytes (26.665 GiB), 993,932 metadata bytes read,
BF16, 24 layers, 60 routed experts, top-4 routing, vocab 151,936. EP2/EP4 divide
60 evenly; this is not a native-runtime capability or inference pass.
The reporting interpreter found Ray 2.58.0 but no Torch/vLLM distribution metadata.
The deliberately stdlib-only metadata job did not require those packages. This
does not prove missing worker packages or identify a wrong image. Before a GPU
runner, distinguish the job interpreter, alternate interpreter locations and
client-requested image from the current session's actual runtime. No image
change, installation, session termination or GPU retry has been performed.
See [qwen-model-metadata-20261115-143145.json](validation/qwen-model-metadata-20261115-143145.json).

The user confirmed that CSCC contains **Qwen1.5-MoE-A2.7B-Chat**, not the local
Granite checkpoint, and that Qwen is the intended eight-GPU F1/F2 model. Do not
require a new Granite upload or imply its unresolved failure was fixed by changing
models. Numerical/handoff correctness must be established for the actual Qwen
runtime. The three-attempt Granite failure remains recorded and unresolved.

Reinspection of the saved third Granite report also confirms the exact indexing:
86 output tokens were frozen and the first differing token is at zero-based
output index 87. Thus its first resumed token agrees; the next differs. The second
report froze 87 tokens and diverged at its first resumed token, also index 87.
These existing artifacts provide no saved raw logits or reusable KV tensor dump;
token-prefix reconstruction is not reconstruction of historical KV.

The new standard-library-only `inspect_qwen_numerics_model.py` prepares the next
user-submitted Ray job. It reads config/index and bounded safetensors headers,
checks Qwen geometry and index/header coverage, includes routed/shared/attention
categories and records runtime package versions. It never calls `ray.init`,
requests GPUs, reads full tensor payloads, downloads a checkpoint or patches an
image. Its metadata signature explicitly does **not** verify weight contents.
The packaged helper `scripts/fixed_history_logits.py` prepares later one-token
raw-logit measurements. It requires native raw-logit mode and full vocabulary,
disables prefix-cache/remote-KV/speculative confusion, and rejects incomparable
model/prefix records. It reports top-one margins and vector errors without adding
a tolerance pass or claiming historical-KV correctness. There is no GPU runner
in this payload; actual Qwen metadata is needed before preparing that submission.

The user also requires the planner-reference profiles to be measured in each
formal job. The existing wrapper already runs smoke/profile/core-probe/formal/report,
but previously could reuse matching artifacts across submissions. The wrapper now
defaults to `--profile-policy measure_this_job`: a new invocation requires a fresh
output directory and assigns one collection ID shared by all phases. That ID is
part of each profile input hash and saved artifact, so measurements are reused
within that job, not silently imported from a different job. F1/F2 remain separate
jobs/directories and receive independent collection IDs. Explicit `matching_cache`
preserves the old resume workflow without pretending it remeasured profiles. A
new profile ID is not proof of GPU work; the ordinary benchmark, request counts,
token lengths and native EP readback must still pass. Missing/failed profiles stop
the formal flow. Cold startup cost and the existing TCP migration proxy retain
their original, non-resident-transfer labels. Formal readiness remains false.

Validation: 20 new CPU metadata/logit/package tests and the affected profile,
formal-wrapper, split-batch and gate regressions pass as a combined **115-test**
pytest run. Separate wrapper dry-runs for F1 and F2 pass and have distinct
collection IDs; no GPU measurements occurred. The immutable handoff archive is
`/work/containers/s112060021/qwen-numerics-preflight-20261115-r1.tar.gz`, SHA-256
`543cba7e618ea3a54d0fe33a152c95591a80f6828e8266c069e46f5abd24d5a8`.
Extracted hashes, syntax, gzip and `python -I -S ... --help` pass. No instruction
Markdown, model checkpoint or image is included. Nothing was submitted remotely,
and wrapper/source changes have not been copied into the CSCC shared checkout.
Evidence: [qwen-numerics-and-profiles-20261115.json](validation/qwen-numerics-and-profiles-20261115.json).

## Target topology and multi-instance acceptance boundary (2026-11-15)

The agreed target is concurrently serving instances over at most eight GPU
workers. Workers in one serving instance may be on the same or different physical
hosts. This is not a same-host-only deployment. Here a serving instance means
an inference pipeline, not the paper's cloud spot VM, and vLLM EP/DP rank count
is not the number of independently routed serving instances. The paper permits
reconfiguration of multiple pipelines together; keeping B untouched is required
when B is outside the affected set, not for every global configuration change.
See [SpotServe sections 2.2 and 3](https://arxiv.org/html/2311.15566v1).

Read-only runtime review and a minimal CPU diagnostic confirmed two **implementation
limits**, not merely missing hardware evidence. The opt-in resident transaction
accepts only one EP1 source and one separately prepared EP2 target. It rejects
both a two-source deployment and a source-only subset while another instance
is in the route pool. The underlying router switch replaces the whole route pool
and its global backend/resource/scaler configuration; adapter snapshots describe
all active instances using one global shape. Removing only the single-source or
pool-equality guard would therefore be unsafe. This increment does not do so.

Two regression cases now preserve these fail-closed boundaries: unsupported
subset rejection leaves both instances, admission capacity, global configuration,
route epoch and adapter templates unchanged; an unsupported two-source migration
stops before native operations. Handle admission in a CPU fixture is **not** an
end-to-end inference or multi-instance GPU result. No production runtime, image,
immutable archive or readiness flag changed. The 34 router/formal-gate/planner
unittests and 124 router/backend pytest regressions passed. The latter use local
Ray 2.56.0 imports and fake transport, not a CSCC Ray 2.58.0 cluster.

Remaining acceptance is ordered by correctness dependencies:

1. Diagnose cross-shape numerics using fixed-history next-token logits, not another
   combined handoff or F1/F2 rerun. The subsequent Qwen-model clarification above
   determines the active model-specific acceptance path; Granite's three-attempt
   failure is not declared resolved. Cross-host lease validation remains a separate
   prerequisite, not a numerical fix.
2. Complete one supported full-model transition with resident weights, target-owned
   KV, target inference and independently acknowledged actor/reservation retirement.
   Source rollback success is not target transition success. The peer loader is
   still Granite-specific; Qwen support must be implemented and validated explicitly.
3. Integrate that transition with the planner over its complete affected instance
   set and resource ownership. If publication is scoped, preserve the other instances
   and represent their actual configurations; do not relabel a mixed pool with the
   target's single global shape. It is acceptable to serialize transactions while
   unrelated instances continue serving. Peak source, target, staging and KV use
   must fit the actual eight-worker budget, without borrowing a ninth GPU.
4. Validate simultaneous instances and supported reconfiguration on same-host and
   cross-host mappings, then Qwen and matched baseline/MoE correctness before separate
   F1 and F2 runs. Baseline and MoE variants must share resident-context semantics;
   changing output thresholds, silently replaying requests or dropping reuse gates
   is not an acceptable way to finish the matrix.

External evidence update: the user-returned r2 job
`cross-host-lease-worker1-20261114-233433-19415` timed out after 180 seconds in
`waiting_for_one_gpu_worker`, with one initial head and no lease checks executed.
Autoscaler output announced one requested worker. This is not evidence of a lease
failure or proof of the worker startup root cause. The later user report that GPU
capacity became available allowed a controlled provisioning retry, but no result
of that newer retry has been received here. Older pending-status entries below
remain historical. Evidence: [multi-instance-scope-20261115.json](validation/multi-instance-scope-20261115.json).

## CSCC duration canary: worker-demand gap and opt-in one-worker mode (2026-11-14)

The user submitted r1 on Ray 2.58.0. It connected successfully but stopped at
`existing_node_identity` before running any duration checks. A later State API
snapshot showed one ALIVE head and no GPU workers. Its head IP differed from
the failed job's head IP, so that later snapshot is not treated as a reconstruction
of the failed session. The original r1 report omitted its actual node count.

Inspection confirmed the diagnostic never creates resource demand: all its
actors request CPU=0/GPU=0. The platform's current public Ray guide states that
non-gang workers start on demand, while `X-CSCC-GPUs` is a maximum, not a running
worker count. Consequently r1 cannot start workers in a head-only session. This
is a diagnostic setup gap, not evidence of a failed native lease or KV transfer.
See the [platform guide](https://nthu-cscc.github.io/CSCC_AI_Platform_Documentation/user-guide/ray/).

R2 adds **opt-in** `--request-one-worker` with a bounded wait (180 seconds by
default, at most 300). Only when fewer than two nodes are alive does it create
one CPU=0/GPU=1 reservation actor. That actor keeps one worker available during
the CPU control checks, does not import CUDA/Torch, and is included in owned
cleanup even if provisioning times out. This mode really reserves a GPU; it
must not be described as GPU-resource-free. It does not change session headers,
request a second worker, or end the session. Sending `ray.kill` is not claimed
as proof of completed Kubernetes worker teardown or quota release.

One logical GPU request does not cap the platform's actual worker count: a gang
session can start its entire configured group. Before user submission, confirm
the current platform session's actual GPU cap (preferably one for this smallest
probe). Local headers are not proof of the existing session's creation settings;
the platform ignores header changes on an already-running session. No current
session has been ended or resized by this work.

Head plus worker may still share one kernel. Distinct boot-ID verification
remains mandatory; same-kernel placement blocks the test without requesting
more GPUs. Actual initial/probe node counts and logical reservation identity
are now reported. A CPU test exposed the new reservation actor being included
in the probe identity list; separating owned-cleanup and probe lists corrected
the issue without weakening the identity check.

Final CPU regression: 122 unittest cases passed, including 18 packaging/canary
cases. No real Ray cluster or GPU was started locally. R2 is packaged for user
submission but has not run on CSCC. R1 and the production lease helper remain
byte-identical to their previous hashes. No image build, native handoff claim
or formal-readiness override was made. Evidence:
[resident-lease-worker-demand-20261114.json](validation/resident-lease-worker-demand-20261114.json).

## Source-owned duration protocol; cross-host Ray diagnostic pending (2026-11-14)

The ABI 1 absolute-monotonic comparison diagnosed below has now been replaced
in the opt-in resident handoff path by ABI 2, `source_owned_duration_v2`. Only a
bounded duration (at most 30 seconds), not a source absolute clock timestamp,
crosses the wire. The source alone checks its own pin/release lease. The target
checks its own receive/commit timeout. The controller starts charging the budget
**before** its freeze RPC and clamps it to the original notice deadline; a late
reply cannot restart that budget. Polling and duplicate admission do not renew
leases. Expiry keeps uncertain source/target state held for reconciliation; it
does not automatically free weights, KV or actor resources. Existing receipt,
identity, transaction, target-owned ACK and commit checks remain mandatory.

Source and all target cores must advertise ABI 2 and the duration protocol before
source freeze. Legacy or mixed absolute-deadline descriptors are rejected. The
old same-clock-domain guard is no longer the ABI 2 gate. The independent legacy
`scripts/check_granite_nixl_handoff.py` remains ABI 1-only and deliberately rejects
ABI 2 at capability preflight; it is not a supported runner for this increment.
No existing image or immutable build archive was modified.

CPU coverage now includes independently shifted source/target clocks, delayed
export replies, receive and commit expiry, invalid durations before source pin,
no polling renewal and preserved state after slow-export expiry. A new standalone
Ray canary packages the production duration helper byte-for-byte. It only uses
already-live nodes, hard node-affinity, and its own CPU=0/GPU=0 actors. It refuses
to claim cross-host coverage without distinct kernel boot IDs, does not infer
Kubernetes node names, and does not provision GPUs or load a model. Its control
records are **not** native KV/weight transport or Ray actor-retirement evidence.
Missing/corrupt payload manifests are recorded as blocked before cluster contact.
The canary has only been tested with local transport doubles so far; the user
will submit it on CSCC Ray. Local multi-process tests are not cross-host proof.

F1/F2 remain blocked by actual source actor/reservation retirement, native
Qwen peer transport, combined native KV/numerical/preemption correctness and
automatic planner integration. A passing duration canary alone does not resolve
those blockers. Build handoff remains deferred. Evidence and final regression
counts: [resident-duration-lease-20261114.json](validation/resident-duration-lease-20261114.json).

## Actor-local backend RPC and rank admission boundary (2026-11-14)

Read-only inspection confirmed that `VllmBackend` had no native resident handoff
control/admission RPC, and its ordinary `generate()` never forwarded a selected
DP rank. New opt-in actor-local endpoints now bind a transaction to the actual
actor/node/PID, engine/Core objects, native GPU owners, model fingerprint and
weight manifest. Only serializable bindings cross the proxy boundary; no native
engine/socket objects are shipped to the router. Stale or foreign bindings,
unowned ranks, wrong roles and generic native RPC forwarding are rejected.

The ordinary `generate()` path is unchanged unless the actor's exact session
object owns the admission. Its private native kwargs then forward the chosen
`data_parallel_rank`. Actual backend method bodies were exercised over
pickle-round-tripped actor doubles for both rank 0 and rank 1. They reconstruct
the full token response through the existing backend logic and return it to the
original router coroutine. This is **not** a real Ray cluster or CUDA proof.

A CPU fault test confirmed that accepting a client-supplied commit ACK alone in
the new source endpoint would allow premature native shutdown. The corrected
endpoint now independently reads the commit state from its bound target actor,
checks that target's current native identity, and matches the same receipt before
revalidating source authorization and invoking strict native shutdown. It returns
`source_engine_released` with `ray_actor_retired=false`, deliberately incompatible
with the router's full `source_released` ACK. Real actor retirement and scheduler
reservation release are still missing; the production proxy does not synthesize
either acknowledgement or call the legacy silent cleanup as a fallback.

The integration also exposed an independent distributed-time limitation: native
ABI 1 compares a source absolute `monotonic` deadline in target and controller
processes. Different host boot-relative clocks can falsely expire or extend that
lease. A two-clock CPU diagnostic reproduced both cases. At that increment,
capabilities reported their Linux boot/time-namespace clock domain and the binder
rejected unproven/different domains **before source freeze**. That conservative
ABI 1 guard was **not a cross-host deadline fix**; it has since been superseded
by the ABI 2 implementation above. Native cross-host CSCC handoff still requires
validation. No existing image or immutable build archive was changed.

Final validation: 123 pytest cases (18 new binding/backend cases plus the 105
prior request/router/core-evidence cases) and 92 transaction/planner unittests
passed. GPU devices were hidden, no Ray cluster was started, all native Core,
process and actor-retirement behavior remained explicit doubles. The locally
importable Ray wheel is 2.56.0, not CSCC's 2.58.0; no 2.58.0 runtime compatibility
claim is made. The pinned vLLM 0.11.2 source confirms the native rank keyword.
Faults and corrections are recorded in
[resident-ray-binding-20261114.json](validation/resident-ray-binding-20261114.json).

Remaining before native handoff/F1/F2: cross-host lease handling, actual Ray
actor/reservation retirement, Qwen peer loading, combined CSCC hooks, automatic
planner invocation and native numerical/KV/preemption correctness. No image
build, GPU experiment, tolerance relaxation or formal-gate override was made.

## Original request/result ownership boundary (2026-11-14)

A CPU diagnostic of the actual router request coroutine reproduced the next
gap: a source-engine exception was returned to the original request even when
a separate target response was available. The previous transaction callbacks
did not own that request's result channel.

`ResidentRouterTransaction.run_for_request()` now explicitly claims one live
source request before the source fence. The real router awaits its owned result
instead of treating source shutdown as a retry/replay trigger. A certain abort
or preflight failure returns ownership to the original source await; an uncertain
native outcome yields a terminal frontend error without freeing uncertain native
ownership. Ordinary, unclaimed request cancellation remains unchanged. Duplicate
request IDs cannot steal or untrack the first request's entry.

This opt-in pilot accepts only explicit-token, greedy, ignore-EOS, single-sequence,
non-streaming generation. It checks the exported request/transaction, full sampled
prefix, snapshot digest, computed-prefix digest and one-pending-token boundary,
then passes the native KV descriptor and remaining output budget to the supplied
target-admission callback. The existing backend's full-token response assembly is
reused; target response IDs, prefix, completion length, original prompt and usage
must match before the original external request ID is restored. Internal token
IDs are removed unless the original request asked for them. No text-fragment
concatenation, original-prompt recomputation or output-tolerance relaxation was
added.

Target capacity stays reserved during resumed decoding. A client disconnect does
not cancel a claimed native transaction; a response timeout does not cancel the
committed target or free its live slot. Unknown receive/commit outcomes retain
holds for reconciliation. Detached source awaits remain tracked and observed;
this is not a proof that those processes have exited.

A new cancellation fault-injection test initially reproduced source admission
reopening after the client disconnected during preflight. A client-detached
marker now prevents that restoration; the orphan source remains held at the
router for reconciliation instead of being advertised as free capacity.

Final validation: 105 pytest cases passed (29 new request-ownership cases, existing
router/deployment/executor/core-evidence tests), plus 92 transaction/planner
unittest cases. All use CPU/fake transport, with GPUs hidden in the router tests.
There was no HTTP-server, Ray-cluster, native model, CSCC, image-build or GPU test.
Evidence: [resident-request-result-20261114.json](validation/resident-request-result-20261114.json).

Still required after that increment: real Ray backend/client binding and target-rank admission,
distributed source teardown ACKs, Qwen peer loading, multi-request/instance
transactions and native numerical/KV correctness. The planner does not
automatically invoke this pilot. EP4 survivor resize and F1/F2 remain unsupported;
`formal_model_context_readiness()` remains false. The r13 build handoff stays
deferred and both existing build archives are unchanged.

## Consolidated delivery and router integration boundary (2026-11-14)

The user requested local integration before another image handoff. The existing
r13 MoE-block build context is retained unchanged but **deferred, not the next
requested build**. No new image, CSCC submission or local GPU experiment was run.

CPU fault injection first reproduced a foreign target-commit transaction being
accepted before source release. `ResidentHandoffAdapter` now checks transaction
and ABI on capabilities, source export, native KV completion, commit, abort and
source resume. An unverified receipt cannot authorize either commit or abort.
The actual router switch now accepts an optional expected-source/route-epoch
guard, checked atomically after the scheduler await. A replaced source or dead
target cannot be overwritten by that guarded path; legacy calls remain available.

`ResidentRouterTransaction` binds the prepared single EP1-to-peer-loaded-EP2
transaction callbacks to the actual router pools/admission and switch function.
It holds generic scaling, requires matching weight/KV/commit proofs, publishes
only against the same source handles/epoch, and removes the old source only after
an explicit physical-release ACK. A certain precommit abort can restore source
admission; unknown outcomes keep sources/holds for reconciliation and do not
blindly reopen admission. An external preemption is never undone. This helper
is **not invoked automatically by the planner**. Its opt-in request-result
lifecycle is added in the later increment above, not a native deployment pass.

`NativeResidentSourceRelease` supplies an opt-in strict callback for an owned
local EP1 UniProc engine only: revalidate source release authorization, explicitly
call native shutdown, then observe its owned process exit. It rejects unsupported
Ray/DP managers instead of treating the legacy error-swallowing stop or garbage
collection as a release ACK. It does not prove arbitrary worker/GPU memory release.

The final CPU regression ran 92 unittest cases and 55 pytest cases, all passed.
The latter imports the actual router/handles with fake backend transport and
all GPUs hidden; it starts no Ray cluster. An initial sandbox event-loop teardown
hang was isolated with a bounded stack diagnostic and resolved by local-socket
permission, not a production-code workaround. Three older tests needed explicit
fake node inventories; production discovery was not changed. Full scoped evidence:
[resident-router-integration-20261114.json](validation/resident-router-integration-20261114.json).

Remaining after that increment: real Ray backend binding/request-result ownership, Qwen peer transport,
CSCC combined hooks, multi-instance transitions, native abort/release correctness
and the unresolved cross-shape numerical boundary. The prepared pilot is not
general EP4 resize or F1/F2 support, and the formal gate remains closed.

## CSCC r12 evidence and next frozen-MoE boundary (2026-11-14)

The user returned `passed_tiny_native_joint_rollback_only` from four distinct
CSCC workers running r12. The received raw tail and compact report agree on the
transaction, four frozen source digests, weight/Core/coordinator/frontend
rollback, admission reopening and no reported cleanup errors. The user's
read-only audit of saved token IDs reports exact 256-token same-EP4 continuation.
The full raw report and token arrays were not received here; this is not an
independent full receipt/content or post-job resource census. The scoped record
is [native-joint-r12-20261114.json](validation/native-joint-r12-20261114.json).
Candidate forward, resize commit, KV transfer and formal readiness remain false.

The next opt-in increment adds one transaction-bound frozen worker RPC for
temporary EP3 **MoE-block** computation on the loaded tiny two-layer, twelve-expert
Qwen model. It exercises forced routed-expert coverage plus loaded router/shared
expert paths, restores worker groups and weights, verifies exact original-shape
MoE outputs, then separately discards staging before original EP4 engine resume.
It deliberately does not run ModelRunner/attention, activate target Core serving,
transfer KV or release a departing GPU. Uncertain outcomes keep pins and admission
closed; the isolated diagnostic owner must tear down the affected engines.

CPU contract/Gloo, image-upgrade and old-boundary regressions ran 55 tests:
53 passed and two cloudpickle dependency skips. Both skipped serialization checks
passed separately in an environment with cloudpickle. Three additional CPU tests
exercise the real helper body with labelled non-native block fixtures. The
digest-pinned r13 build context passes source-byte, gzip, syntax and extracted
dry-run checks. **No r13 image build or GPU job was performed.** See
[frozen-moe-forward-r13-20261114.json](validation/frozen-moe-forward-r13-20261114.json).
Passing this next MoE-block diagnostic will still not open the F1/F2 gate.

## Latest local four-card increment (2026-11-13)

The user authorized idle background `sllm-store` contexts to coexist. The local
four RTX 5070 Ti devices passed an isolated NCCL FP32/BF16 check. The real
fingerprinted Granite 3.1 3B-A800M checkpoint then passed native vLLM EP1 and
EP2 short inference: distinct owner GPUs, 32 routed layers, 40/20 experts per
rank, finite decode log probabilities and identical 64-token greedy outputs.
These are correctness diagnostics, not held-out profiles or F1/F2 results.

The old four-core source fence is **not** relaxed to accept other geometries.
`vllm_single_core_fence.py` and its separate two-file patch add a TP1/PP1/DP1,
synchronous/eager/greedy **source-only** utility/admission fence. It rejects KV
connectors, stages nothing and cannot authorize source release. Unknown outcomes
keep frontend admission closed. Generic mutating utilities and incoming ADD/ABORT
cannot mutate a frozen source; transaction replay and changed metadata fail closed.
No installed or running container source was overwritten. The exact cached
Ray 2.48.0/vLLM 0.11.2 sources were copied, fingerprint-guarded, and patched as
read-only mounts in a new disposable container; this is not the CSCC r11 stack
or a production image upgrade.

The real Granite EP1 source-pause diagnostic passed with 4,096 deterministic
input token IDs and 128 generated tokens. It froze at 18 output / 4,113 computed
tokens with 258 KV blocks, held source metadata and parameter-allocation metadata
unchanged, blocked a newcomer, reopened admission, and matched uninterrupted
continuation exactly. Its recorded 120.071 seconds includes startup and reference
generation: **not recovery latency**. KV tensor bytes and weight content digests
were not compared, no target engine received KV, and no serving resize committed.
The native shutdown emitted a process-group warning; independent post-container
GPU/process inspection showed all diagnostic allocations released and only the
two original background store PIDs. Existing services and checkpoints were untouched.

The relevant CPU regression ran 302 tests: 299 passed, three dependency/artifact
skips. Four additional structural-audit/source-overlay-guard tests passed.
The saved execution record and raw reports are under
`results/local5070ti_4gpu_20261113/`; `execution-state.json` names each artifact.

The next **necessary cross-instance KV boundary** now passes on two preinitialized
Granite EP1 engines, each on a different local GPU. The opt-in
`NixlHandoffScheduler` / `SpotServeNixlConnector` uses native NIXL device transport
and native successful-receive completion. It holds the source's request/blocks,
holds the target before its first resumed decode, binds the early target-owned
ACK to the transaction/model/prefix/cache allocation, authorizes source release,
then commits target decode only after the source process has exited. The complete
128-token output matches uninterrupted generation from the same 4,096-token input.
The target owns 257 BF16 KV blocks for 4,112 computed tokens; its first pending
token is deliberately not counted as already computed KV. This is **same-host
EP1 KV correctness**, not weight resize, a connected serving transaction, or F1/F2.

Attempt 1 failed closed at source block coverage, without freeing the source.
Source inspection and a CPU boundary fixture identified the last sampled but
uncomputed token: it may require a new block only after target commit. The opt-in
connector now requests exactly the exported computed prefix rather than the
whole prompt, while all copying/completion remains native. Attempt 2 passed;
six focused safety tests cover failed receive/no recompute, ACK/commit binding,
identity/prefix rejection and this boundary. No full regression or unrelated GPU
diagnostic was repeated. The measured 0.9307 seconds is freeze-to-release-ACK in
this correctness check, **not a formal recovery metric**. The total 134.501 seconds
includes startup and reference generation. Its raw evidence is
`granite-nixl-handoff-attempt2/nixl-handoff-state.json`. Cleanup returned all four
GPUs to 479 MiB / 0%, with only the same two background store PIDs; existing
services and installed image sources were untouched. This opt-in diagnostic
does not yet supply rollback or the formal router/planner integration.

An offline F2 counterexample confirms that two complete expert placements with
different conditional source-rank locality receive identical deployment-coverage
costs. Those counts are synthetic, not measured GPU routes. The installed
`AgRsAll2AllManager` gathers hidden states and router logits across all DP ranks
and reduce-scatters combined outputs, so logical top-k locality alone is not
physical traffic savings for that backend. No policy coefficients, treatment
flags, registered predictions or formal readiness gates were changed to create
a visible performance gap.

**Remaining boundary:** production frontend/router commit/departure release with
rollback and actually executed MoE decisions remain unconnected. The scoped
joining-weight and combined transaction evidence below do not open the formal
gate. F1/F2 have not started.

### Joining-target weight path (2026-11-13, 14:22 Taipei)

The four-card protocol starts two EP1 instances and reserves two spare GPUs.
When an EP1 instance's sole GPU departs, there is no surviving rank inside that
instance to resize in place. Its still-live GPU (or a verified full replica)
can instead supply the new EP2 target. This case is distinct from the old
EP4-to-EP3 survivor-buffer diagnostic. Native elastic-EPLB assumes fixed local
expert capacity and calls EngineCore shutdown/reinitialization; it is not used
as an unverified substitute for this joining-worker transaction.

`ResidentPeerModelLoader` is an opt-in native loader, not a replacement serving
engine. Native vLLM initializes the EP2 model/communicators and post-load state;
only weight acquisition changes to NIXL GPU READs from a pinned EP1 owner.
`joining_peer_plan` rejects incomplete routed/non-routed coverage, wrong model,
transaction, shapes, duplicates, unpinned sources or a supposed new target on
the source GPU. Unquantized CUDA BF16 Granite/Triton, TP1/PP1, linear EP2 only;
other layouts, EPLB and checkpoint fallback are rejected. Existing source
weights/allocations remain unchanged; new target GPUs necessarily receive new
allocations. This does not claim survivor in-place rebinding or general resize.

The real-model check passed on source GPU0 and target GPUs2/3. Both native ranks
received 1,443 logical shards (1,280 routed weight shards and 163 non-routed
shards per target), 3,577,875,456 unique peer bytes each. Their expert halves cover
all 40 experts on all 32 layers; attention/embedding/etc. reach both targets.
Every received shard digest matched the pinned source. Both ranks' 64-token
greedy outputs matched the previously saved exact EP1 reference; no redundant
reference/model benchmark was rerun. The target directory contains only model
configuration/tokenizer files, not checkpoint files. Source full-content digests
and allocation identities remained unchanged after target inference.

Attempt 1 stopped before transfer because NIXL 1.5's `loadRemoteMD` returned
`bytes` while `agent.name` is `str`. A 0.74-second, no-GPU DRAM metadata check
reproduced this SDK behavior. Strict UTF-8 identity comparison, retaining the
SDK's original key for transfers, fixed it; five focused CPU checks and native
attempt 2 passed. The raw result is
`results/local5070ti_4gpu_20261113/granite-resident-peer-attempt2/resident-peer-state.json`,
with per-rank receipts in `target-0.json` and `target-1.json`.

Recorded load times (25.82 / 15.60 seconds) include registration, transfer and
full-content verification, and the total 174.501 seconds includes startup and
inference. **None is a formal recovery latency or proof of the 30-second full
recovery deadline.** No KV handoff, router commit, source departure or rollback
was exercised in this check. All diagnostic allocations were released; four
cards returned to 479 MiB / 0%, with only the two authorized background stores.
The remaining essential work is one joined weight/KV/frontend transaction and
then an actual end-to-end preemption case, not another standalone weight test.

### Combined transaction and safety stop (2026-11-13, 15:23 Taipei)

`ResidentHandoffAdapter` now connects the existing `ModelContextTransaction`
to explicit native per-core weight receipts, source admission/freeze, target
KV receive/hold, source release authorization, target commit, caller-supplied
router-epoch ACK, and source release. It verifies **both** EP2 weight owners;
native DPLB's broadcast utility returning only the first result is not treated
as all-rank coverage. The EP2 receiver is restricted to the peer loader and a
real two-rank native DP group/coordinator. Source freeze remains EP1-only.
An uncertain commit/router reply preserves the source and keeps admission
closed. Known precommit abort/resume has guards and CPU checks but is **not yet
native-GPU verified**. No production HTTP/RoundRobin router is wired to this
adapter yet; the diagnostic uses an explicitly labelled local callback epoch.

The first combined check reached target commit/local route/source release but
failed the uninterrupted-EP1 exact-output assertion. Attempt 2 added an explicit
diagnostic-only KV content hash and one plain-EP2 full-prefix recompute control.
All 32 layers, 274,726,912 bytes, matched the source byte-for-byte before commit.
The source's frozen 87-token output prefix matched EP1, but the first resumed
token (global index 87) differed. Plain EP2 prefill of that token prefix also
differed; this does **not** isolate shape rounding, because recomputing the prefix
changes the historical KV computation too.

The third and final attempt used the **same historical KV, same EP2** native
receive/decode path without the SpotServe hold/commit descriptor as the control.
It generated all 42 remaining tokens. Every token matched the held/committed
transaction output. The held request's KV content remained unchanged across
the control. Its frozen 86-token source prefix matched EP1; the old EP1 sequence
first differed at global index 87. Thus the observed difference is reproduced
by native EP2 execution of the same state, not introduced by the new hold/commit
wrapper. This is not a measurement of acceptable logit/FP error, and the
cross-shape EP1 exact-output criterion has **not** been silently relaxed.
All three raw reports retain status `blocked`; the CPU transaction's `released`
status is not a passed end-to-end correctness or formal result.

Evidence: `granite-combined-handoff-attempt{1,2,3}/nixl-handoff-state.json` under
the local result root. Attempt 3 records the 2,886 validated logical weight
receipts, one target-owned KV receipt, the full output sequences and the native
control. Logical plan bytes (7,458,134,016) include tied aliases; do not confuse
them with the unique physical peer-copy bytes (7,155,750,912) measured by the
separate joining-weight loader. Target cold preparation and startup warmup were
outside the diagnostic's 30-second freeze timer, so **no full recovery-time or
30-second notice-budget claim** is made. All new hooks remain opt-in/read-only
mounts in disposable containers. Nineteen focused CPU contracts pass across the
four new modules; the 302-test baseline was not unnecessarily repeated.

Per the user's anti-loop rule, no fourth GPU attempt is authorized automatically.
The smallest later numerical test would compare next-token logits at fixed
historical state and exercise the certain-abort/source-resume branch; it must
not be another full F1/F2 rerun or a guessed tolerance increase.

**Additional hardware safety blocker:** after attempt 3 all diagnostic containers
and EngineCore processes were gone and memory returned to 479 MiB per GPU, but
GPU3 continued at 100% utilization, P1, 3007 MHz and about 62.5 W for minutes.
Only the two original `sllm-store` PIDs were reported: 2146941 (user `cpy`) and
3675929 (this user). NVML per-process utilization is unavailable here; the holder
of the load and its cause are **not established**. `fuser` is not installed and
kernel NVIDIA/Xid logs are permission-denied. Existing stores/containers were
not stopped and no GPU reset/driver change was attempted. Further GPU work is
stopped pending workload-owner clarification or authorized maintenance. Do not
report all four cards idle or start F1/F2 in this state.

## Implemented in this increment

1. `sllm/spot/model_context.py` defines strict model-shard identity, resident
   inventory, target requirements, and movement receipts. Revision, logical
   tensor/expert name, shape, dtype, layout, device, allocation and digest are
   checked; rank IDs or a model path alone are not a weight identity.
2. Device mapping maximizes existing model/KV byte intersection over a small
   GPU pool using exact assignment, rather than sorting node IDs. Only observed
   staging budgets are accepted. KV contributions must be supplied as actual
   overlap bytes; missing KV observations are explicitly marked unavailable.
   This is the mapping algorithm, not yet a connected GPU-device mapper.
3. A subsequent movement plan prefers same-owner/same-device allocation reuse,
   then a live peer, and permits checkpoint recovery only with an explicit
   fallback option and only if no usable live copy exists. It covers non-routed
   parameters in the same way as routed experts. Unrelated model revisions and
   retained allocation aliases cannot be released by that plan.
4. `sllm/vllm_model_context.py` inventories actual loaded tensor views, including
   logical routed experts, attention/shared-expert parameters and persistent
   model buffers. Digest computation is explicit and potentially expensive;
   metadata-only inventories cannot authorize reuse. Pinning holds references
   without cloning all parameters and uses a caller-chosen snapshot ID so a
   partial RPC can be cleaned up idempotently.
5. The worker inventory RPC patch and `VllmBackend` RPCs visit every DP
   EngineCore. Missing owner/rank coverage is rejected. Unpin is an explicit
   RPC. These calls do not execute implicitly during a benchmark.
6. The transaction controller specifies prepare/stage/verify/KV-ACK/commit/release
   ordering, bounded awaits, and abort handling. A KV ACK must identify the
   committed prefix and target-owned allocation; a source-dependent lease does
   not authorize release. Commit timeout is ambiguous and preserves both sides;
   cleanup failure after commit is not reported as a safe rollback.
7. Original and MoE stateful formal treatments both require model-context reuse.
   Until the actual runtime transport and GPU gate exist, the wrapper/direct
   formal entrypoints return `FORMAL_RUNTIME_BLOCKED` **before** output replacement,
   GPU placement groups, inventory hashing or profiling. Legacy recreate controls
   remain available for isolated diagnostics; they are not accepted as the new
   resident-weight transition. No environment override bypasses this gate.
8. `sllm/vllm_retained_ep.py` now implements **weight staging**, not a completed
   resize: on a four-rank old process group, it prepares three survivors' packed
   expert buffers, copies locally available experts on-device, and transfers only
   peer-owned expert rows. Attention/shared/non-routed parameters retain their
   original allocations. Every target row receives a digest-checked receipt;
   local repacking is accounted separately from cross-worker bytes. No checkpoint
   loader or replacement engine is called by this staging implementation.
9. `RetainedEPStagingAdapter`, EngineCore barrier helpers, and the companion
   `runtime_retained_ep_staging.patch` expose this as an **explicit, exclusive
   diagnostic** through `VllmBackend.diagnose_retained_ep_weight_staging`. All
   four cores must acknowledge quiescence and prepare before entering transfer.
   Incoming ADD/ABORT/START_DP_WAVE messages are deferred in order. A successful
   diagnostic verifies then discards new buffers, unpins the snapshot and leaves
   the original EP4 installed. It never fabricates resize commit or KV ACKs.
   Transport timeout/cancellation or malformed outcomes preserve pins and the
   admission barrier for reconciliation; they do not trigger blind retries.
10. `sllm/vllm_retained_install.py` adds reversible expert-buffer installation
    and independent three-rank candidate groups. Real CPU tests cover actual
    Parameter storage rebinding (preserving Parameter objects), new expert-map
    and kernel-metadata geometry, old pinned views, FP32/BF16 routed outputs,
    all-rank rollback after one-rank failure, and refusal to free bound storage.
    Pinned vLLM GroupCoordinator/All2AllManager **CPU methods** are also tested
    with real Gloo groups: EP construction sees the new DP group, avoiding a
    cached four-rank manager. CUDA communicators/kernels are not tested by that
    extracted-method fixture. Ambiguous installation or failed rollback retains
    sources and requires reconciliation, rather than claiming safe abort.
11. A checkpoint-free four-GPU hardware diagnostic is prepared in
    `deploy/cscc-ray/run_retained_context_canary.py`, with its CPU equivalent and
    report validation tests. It uses twelve tiny synthetic experts, NCCL and
    ordinary PyTorch arithmetic; it is not Qwen or vLLM fused-kernel validation.
    See [RETAINED_CONTEXT_CANARY.md](../deploy/cscc-ray/RETAINED_CONTEXT_CANARY.md).
    It was submitted by the user from WSL and passed as
    `retained-tiny-4gpu-20261111-225305`. The complete user-returned report has
    four distinct GPUs, matching source hashes and no cleanup errors. See
    [the evidence summary](validation/retained-tiny-20261111-225305.md).
12. `sllm/vllm_context_fence.py`, `sllm/spot/context_fence_adapter.py` and
    `runtime_context_fence.patch` add an explicit **source-only pause/resume**.
    Admission closes under the same lock used by every patched DP client add;
    the coordinator broadcasts freeze on the ordered START_DP_WAVE stream and
    suppresses subsequent native wave notifications. Cores stop real token
    steps but finish the native DP idle reduction using dummy passes before
    exposing snapshots. Requests and source KV block IDs remain owned by the
    source. Resumption requires all cores to verify unchanged source metadata
    and acknowledge prepare-resume before the coordinator reopens the wave.
    Uncertain send/cancel/timeout keeps admission closed; mutating utility RPCs
    cannot bypass the barrier. This is not wired into the formal resize path.
13. A separate **native vLLM fused-layer hardware diagnostic** is prepared in
    `sllm/spot/retained_vllm_kernel_canary.py` and
    `deploy/cscc-ray/run_retained_vllm_kernel_canary.py`. It uses a twelve-expert
    BF16 FusedMoE layer, native vLLM DP/EP candidate groups and the unquantized
    metadata factory, without Qwen/checkpoint/EngineCore/KV. Independent reference
    outputs and exact old storage/outputs must match; failure is injected before
    a second installation. The departing rank does not claim EP3 execution.
    The r2 failure was reproduced before resize by the r3 initial-EP4 diagnostic.
    Analysis of its returned GPU tensors and pinned CUDA activation source
    identified a missing BF16 SiLU return cast in the reference arithmetic.
    The r4 oracle corrects this cast without widening tolerances or changing
    transport/kernel code. Seventeen local tests include offline comparison
    against those immutable GPU outputs. The user-submitted r4 job
    `retained-vllm-kernel-r4-4gpu-20261112-021922` passed all four EP4 checks,
    three candidate EP3 checks, exact source-storage/output restoration and
    injected-failure rollback, with no cleanup errors. Source identities and
    transfer totals were independently validated from the returned report.
    See [the scoped hardware evidence](validation/retained-vllm-kernel-r4-20261112-021922.json).
14. The online planner now separates cold-start shape support from an executable
    resident serving transition. The router supplies its current ready deployment
    plan; profiling or configuration flags cannot fabricate transition support.
    With `require_model_context_reuse`, only an unchanged live plan is currently
    eligible. It preserves the actual worker/rank order and reports `unchanged`;
    unsupported changes return `transition_blocked` before the legacy executor.
    Batch changes, worker replacement and changed expert mappings are not no-ops.
    Occupied surviving GPUs no longer require an additional idle GPU pool.
15. Context mapping now accepts explicit repacked shards and per-position staging
    overhead, counting the full new packed storage while old allocations remain
    pinned. Cold-start shape profiles are labeled separately from resident
    transition costs. The old initial-EP-fraction expert movement estimate was
    removed; absent/invalid movement cost stays unknown rather than measured zero.
    An unchanged source has zero load/migration work, including when legacy
    fallback costs are configured. Profile-based and weighted-score selection
    remain separate and unchanged in objective. These are planning corrections,
    not a newly activated GPU resize path.
16. `vllm_frozen_weight_stage.py` and `FrozenSourceWeightStaging` add a dedicated
    transaction/digest-bound entrypoint for staging and discard while retained
    source requests remain frozen. They reuse the receipt/accounting validator,
    verify original tensor content and allocations before unpinning, and block
    resume until owned scratch/pin cleanup is acknowledged. Generic collective
    RPCs and the legacy idle-only barrier remain blocked. A real four-process
    Gloo test uses actual tensors and a test-double token scheduler. This does
    not install weights or activate new EngineCore/worker serving groups.
17. A separate r10 thin-image handoff and native composition harness are prepared.
    The harness stages a 12-expert synthetic model's candidate EP3 scratch buffers,
    discards them and checks exact continuation on the original EP4 engine. It
    never claims an EP3 serving commit or target-owned KV. The package reuses
    r9's binary stack; it is not the complete planner/router deployment or an
    override of formal readiness. The user's first CSCC build passed the new
    staging and fence source checks, then failed the inherited loader patch
    check; no native frozen-staging GPU result is available yet.
18. The failed r10 build was reproduced with pinned r9 sources: staging methods
    inserted between `save_serverless_llm_state` and `collective_rpc` invalidated
    the old loader patch's trailing context, without changing the loader method.
    The r2 correction moves only that insertion before `reset_prefix_cache`.
    All patch-added/removed lines, original EngineCore method ASTs, old loader
    metadata, checker and guards remain unchanged. Two new regressions cover the
    old loader and previous affected engine/worker patch checks. The CPU suite
    now reports 216 tests, 213 passes and three dependency/artifact skips; the
    extracted 19-file r2 archive also passes pinned install and loader reversal.
    This corrects a test-coverage omission, not a demonstrated runtime loader
    failure. The user subsequently returned the successful installed-source
    check `inspect-r10-r2-20261112-183726-2790`; all 14 reported source hashes
    match the immutable r2 archive. This head-only result does not establish
    GPU-worker composition or serving resize. See
    [the returned source evidence](validation/frozen-weight-stage-r10-r2-source-20261112-183726.json)
    and
    [the build-failure diagnosis and r2 evidence](validation/frozen-weight-stage-r10-build-fix-20261112.json).
19. The user submitted the first native frozen-source composition diagnostic
    `native-frozen-stage-4gpu-20261112-184342-28153`. Returned logs show four
    native DP/EP ranks, completed staging/discard, source resumption and
    `passed_tiny_native_frozen_weight_staging_only`. The user subsequently ran
    the read-only saved-report verifier on CSCC Workspace and returned all 17
    checks passed: 135 receipts (48 routed expert receipts), exact continuation,
    source/pin cleanup and transfer accounting. Returned sent/received totals
    independently sum to 4,718,592 bytes, as does local repacking. The complete
    raw JSON/token arrays/GPU UUIDs were not transferred here. No checkpoint
    fallback was reported, but OS checkpoint I/O was not measured. Do not rerun
    this successful GPU diagnostic. This does not install candidate weights,
    activate new serving groups, acknowledge target KV or enable formal runs.
    See [the scoped log evidence](validation/native-frozen-stage-20261112-184342.json).
20. The r11 increment connects temporary expert-buffer binding/rollback to the
    existing transaction/digest-bound frozen entrypoint. All four old ranks
    agree on metadata preparation, rollback, original tensor/content/allocation
    restoration and candidate-group disposal before scratch/pin discard is
    permitted. Candidate groups are constructed but never activated, and no
    candidate forward is run. Unknown outcomes keep the source fence and pins
    closed rather than automatically resuming. The original EP4 resumes only
    through the previously tested explicit source-resume protocol. A new thin
    image is required for the WorkerBase RPC and two supporting modules; it
    retains r10-r2's binary stack and does not deploy the planner/router or
    enable formal readiness. The user submitted
    `native-binding-4gpu-20261113-090353-26672` and returned its compact saved
    report: `passed_tiny_native_binding_rollback_only`, four distinct GPU
    workers, one transaction/snapshot, three survivor bindings plus standby
    rank 3, all-rank source restoration, exact 256-token continuation and no
    reported cleanup errors. Program-recorded duration is 143.267 seconds;
    this is not formal-model startup or resize latency. Raw token arrays and
    full receipts are not part of this compact report. The WSL log download
    separately failed DNS resolution after Ray had already returned SUCCEEDED.
    See [the returned native evidence](validation/native-binding-20261113-090353.json).
21. Five new CPU diagnostic tests execute the pinned native topology methods.
    They establish why worker binding alone cannot authorize serving resize:
    EngineCore has a separate DP control group, frontend identity removal in
    the legacy scale-down method precedes Core acknowledgements, native Core
    reinitialization invokes shutdown callbacks, and worker elastic shrink
    requires EPLB state. The current source fence and resident planner continue
    to reject unsupported transitions. No production runtime, running image or
    formal gate was changed by this diagnosis. The next boundary is coordinated
    source-preserving worker/Core/coordinator/frontend activation with actual
    request/KV ownership, not another weight-only GPU run. See
    [the CPU boundary diagnosis](validation/native-topology-boundary-20261113.json).
22. `CandidateCoreControlGroup` now prepares, probes and discards an independent
    candidate EngineCore Gloo control group of size two or three while retaining
    all four source Core groups, configurations and request snapshots. It uses
    a transaction-bound descriptor, one explicit endpoint and bounded Gloo/store
    timeouts, without native port retries or default-group registration. All
    four old Core acknowledgements are required, including standby ranks;
    snapshot digests are recomputed rather than trusting an unchanged label.
    Four real CPU processes execute the pinned vLLM Gloo initialization helper,
    prove old-group collectives still work during and after candidate lifetime,
    and validate the actual captured receipts. This is preparation only: no
    native RPC exposes it, no candidate group is activated, and EP2 control-group
    preparation does not establish EP2 worker installation or inference support.
    A separate optional `runtime_context_resize_guard.patch` rejects legacy
    frontend scale calls before local state mutation when the source admission
    fence is active. It applies after the immutable r11 source stack and preserves
    previous affected patch checks; it is not installed by the existing image
    scripts or present in the running r11 image. These additions do not change
    formal readiness or implement a jointly serialized resize/pause transaction.
    See [the preparation evidence](validation/candidate-control-plane-20261113.json).
23. A small lifecycle counterexample showed that the source-only prepare/resume
    helper, which predates candidate control groups, can resume while a candidate
    is still owned. That makes the candidate's later source-frozen discard
    precondition fail and strands it for reconciliation. The optional
    `runtime_candidate_control_resume_guard.patch` now checks the candidate
    ledger at the native utility-dispatch boundary before prepare-resume runs.
    Every member and standby must have a known discarded candidate with no
    remaining group. Unknown creation/cleanup, foreign ownership or malformed
    records reject resume without mutating request/KV metadata. A four-Core
    integration fixture proves that one pending standby prevents the resume
    broadcast and keeps a waiting newcomer blocked; only an explicit resume
    after verified discard reopens admission. The actual patched native utility
    handler returns the rejection as a utility error rather than killing the
    source. Seven new tests and the existing control-group suites pass; the
    combined local regression reports 267 tests, 264 passes and three skips.
    The patch remains local/opt-in, is absent from the running r11 image and
    does not enable candidate activation, request/KV migration or formal runs.
    See [the lifecycle evidence](validation/candidate-control-resume-guard-20261113.json).
24. The idle-tail frontend boundary now has two executable counterexamples:
    an empty source request snapshot omits deferred ADD/ABORT, and shortening
    `core_engines` without changing old load counts can make native DPLB choose
    the removed rank and raise IndexError. A narrow, read-only
    `inspect_idle_tail` action on the existing frozen utility reports request
    ownership and deferred-input count without worker RPCs, pinning or dequeue.
    `IdleTailFrontendPreparation` requires all four current observations, the
    original closed source/coordinator wave, idle departing Cores and no
    frontend in-flight route to a departing Core. It constructs detached target
    membership/load/abort-routing metadata, then can synchronously bind it to
    the frontend, exercise the pinned native selection method and restore every
    original reference/configuration before yielding. The original event loop
    is required; foreign ownership or uncertain reads keep admission closed.
    The source Core Request objects/token/KV-block metadata are unchanged in
    these fixtures. The immutable r11 comparison confirms every old helper body
    and legacy weight-action body is unchanged apart from the new explicit
    read-only dispatch and explanatory docstring. The final selected regression
    ran 288 tests: 285 passed, three skipped, including all 21 new tests.
    This is a frontend binding/rollback diagnostic, **not** a joined serving
    shrink: worker/Core/coordinator activation, target decode and GPU release
    still do not occur. No CSCC image/session, GPU job or historical artifact
    was changed. See [the idle-tail evidence](validation/idle-tail-frontend-preparation-20261113.json).
25. Core and coordinator now have separate reversible native binding probes.
    Diagnosis first reproduced two hazards: polling the geometry-bearing source
    snapshot during an unscoped Core size change poisons the source fence, and
    unfenced native coordinator shrink can publish old four-rank cached counts
    and fail on a late departing-rank stats message. The Core probe is synchronous
    on its creating thread, uses a detached configuration, binds the actual
    candidate control group, executes the pinned native idle-reduction methods,
    then restores original group/configuration/snapshot/step metadata. Four real
    CPU processes cover target sizes two and three; standby Cores remain on the
    old group, and all four source ranks can still perform old-group collectives.
    Uncertain collective outcomes forbid retry, discard and source resume.
    The opt-in coordinator patch performs its own synchronous membership/count
    binding and rollback on the existing ordered control channel. Real native
    event-loop/ZMQ tests verify receipt publication only after rollback, stable
    original four-engine counts, no probe-generated wave, and subsequent explicit
    source-only resume to all four old subscribers. An isolated fence subclass
    provides detached receipts; the common fence helper is byte-identical to
    immutable r10-r2 and historical installer hash checks remain unchanged.
    An initial combined regression rejected a shared-helper change; that change
    was removed, not whitelisted. A constructor patch-context failure was then
    diagnosed from exact text and GNU patch's asymmetric-context rule, and fixed
    with symmetric context while preserving `fuzz=0`. The final selected CPU
    regression ran 311 tests: 308 passed, three skipped. This does not compose
    the worker/Core/coordinator/frontend participants into a serving transaction,
    handle late epochs after permanent shrink, decode on a target, move KV or
    release a GPU. No image build, CSCC job, old archive or formal gate changed.
    See [the Core/coordinator evidence](validation/core-coordinator-binding-20261113.json).
26. A joined **rollback diagnostic**, not a serving resize transaction, now
    composes the preceding boundaries under one owned source transaction. The
    existing frozen utility dispatches only explicit `control_prepare`,
    `control_probe`, `control_bind` and `control_discard` actions to the scoped
    Core lifecycle. `JointTopologyRollbackProbe` requires EP4-to-EP3, checks all
    four Core receipts, reuses the existing validated worker staging/binding
    rollback/discard adapter, checks coordinator descriptor/wave and frontend
    routing restoration, then explicitly discards candidate Core groups and
    rechecks the original source snapshots. It returns with admission closed;
    only the caller's later explicit same-source resume can reopen it. Partial,
    forged, cancelled or timed-out outcomes do not auto-clean, retry or resume.
    A distinct `topology_reconciliation_required` phase prevents the legacy
    source-resume adapter from treating an uncertain joint probe as recoverable.
    The native candidate resume guard is a required part of the image upgrade.
    Four real CPU processes verify the narrow Core utility/Gloo lifecycle;
    joined worker/control orchestration uses declared fixtures, not GPU claims.
    The r12 installer preflights an exact immutable r11 predecessor, preserves
    inherited source/patch checks and refuses unknown modules or metadata.
    Twenty new tests pass; the final selected regression ran 331 tests, with
    328 passes and three skips. A 35-regular-file, no-Markdown build context
    with a root Dockerfile was packaged, byte-compared to source, AST-checked,
    extracted and dry-run verified. No image was built or job submitted.
    The next required external step is to build the diagnostic image, inspect
    its installed source, then run the new tiny four-GPU same-EP4 continuation
    canary. This does not yet activate a candidate worker topology, decode on
    EP3, migrate KV, release a GPU or make F1/F2 ready. See
    [the prebuild evidence](validation/joint-topology-probe-prebuild-20261113.json).

## Important limits

- `WorkerModelContext` lives in the worker process. Its references do not survive
  that process being killed. This does **not** implement a separate persistent
  GPU daemon or make actor recreation safe.
- CPU/Gloo peer transfer and reversible storage rebinding now exist, including
  three-rank numerical tests and restoration of the old four-rank computation.
  Both the tiny PyTorch CUDA/NCCL and native vLLM synthetic fused-layer
  diagnostics have passed. **Real EngineCore activation of a new serving topology
  has not**. The separate tiny native source-pause/resume test has passed.
  Worker-only candidate DP/EP
  activation does not update EngineCore's separate DP-control group or the
  frontend's engine list/coordinator. Those runtime identities,
  target-owned KV installation ACK, router commit and departure release are
  **not connected** to the full transaction controller. The diagnostic barrier
  is not an online interrupted-request handoff protocol.
- The new source-only fence separately supports one internal-LB frontend
  managing all four synchronous TP1/PP1 DP cores, eager execution and greedy
  requests. It rejects async/batched/speculative execution, LoRA, multimodal,
  encoder-decoder models, EPLB and KV connectors. The older idle staging
  diagnostic still cannot overlap this pause. The new dedicated frozen-source
  staging/discard path passed the r10 installed-source and tiny native GPU
  validation; the newer r11 temporary binding/rollback composition also has a
  user-returned tiny native GPU pass. It still does not switch serving topology.
  Snapshot digests cover source metadata/token
  prefixes/block IDs, **not KV tensor content or target installation**. In-flight
  ADD/ABORT messages are deferred for source resumption, not claimed migrated.
- This first diagnostic retains old ranks 0/1/2 and evacuates rank 3, with linear
  expert placement. It rejects EPLB, quantization, TP/PP slicing, fused shared
  experts, mixed/offloaded storage and incompatible layouts. Arbitrary departing
  ranks, worker addition and MoE-aware placement are not implemented by it.
- Growing packed expert tensors requires out-of-place buffers: local source
  weights are reused as data, but their new packed allocation is not falsely
  counted as unchanged allocation reuse. Admission requires the **entire new
  packed expert buffers** plus maps to fit measured CUDA free memory after an
  explicit reserve. Keeping only enough memory for the additional expert rows
  is insufficient. The abstract device mapper assumes directly retainable local
  allocations unless the caller explicitly supplies repacked shards and staging
  overhead. It now accounts for that larger budget, but is still not wired into
  an online serving transition. The runtime stager's full-buffer check remains
  authoritative and fails before transfer.
- Worker inventory currently requires unquantized TP=PP=1. EPLB physical replica
  layouts are rejected rather than guessed. The existing EPLB/fixed-remap
  ownership conflict is not resolved by this increment.
- The old MoE selection/locality gaps are not claimed fixed here. Follow the
  agreed order: connect and validate the common runtime first, then add the MoE
  policy on the same ownership mechanism.
- The user built the immutable r9 source-context-fence image and returned a
  successful installed-source/import check from the running head in
  `inspect-r9-source-20261112-144030-2930`. All nine engine markers and the
  three supporting module hashes match the r9 bundle. That head check alone was
  not a native pass. The subsequent user-run tiny native source-pause canary
  passed on four GPUs (below); the newer planner correction remains local.
  At that earlier CSCC increment this environment had not patched a running
  worker or submitted a GPU job. The later isolated local GPU diagnostics are
  recorded above; they still do not authorize a formal experiment.

## Validation performed

The new control-plane preparation suites pass 20 local tests, including one
four-process real Gloo case and optional-patch execution against pinned native
client methods. The combined regression now runs 257 tests: 254 passed and three
skipped (two require CPU transformers; one requires an explicitly supplied
external CUDA artifact). It includes the earlier five topology diagnostics.
The initial optional-patch test identified one malformed hunk count; correcting
that count, without changing the inserted guard, resolved the two affected
test failures. No new GPU job, image build or archive was requested. The
immutable r11 archive SHA-256 is unchanged. No full installed-vLLM or CSCC
control-plane activation is claimed by these CPU/source-fixture results.

The user-returned verifier for `native-source-pause-auto-4gpu-20261112-165426-15290`
reports all ten checks passed: the corrected runner, four distinct GPU workers,
four frozen cores, exact 256-token continuation, stable source metadata, blocked
and reopened admission, and no reported cleanup errors. The raw token arrays and
an independent resource census were not received here. This verifies only the
tiny synchronous/eager/greedy same-source pause/resume, not native KV tensor
bytes, migration, resize or formal readiness. See
[the scoped native evidence](validation/native-source-pause-auto-20261112-165426.json).

The r11 combined local regression ran 232 tests: 229 passed and three skipped
(two require CPU transformers; one needs an external artifact). New tests cover
four real CPU/Gloo processes performing weight binding and rollback with pinned
vLLM coordinator methods, FP32/BF16, single-rank metadata/installation faults,
closed-fence ordering, malformed or missing proof, cancellation and timeout.
The exact immutable r10-r2 archive supplies the image-upgrade baseline; installed
unknown-source variants are rejected before overwrite, and inherited affected
engine/worker patch reverse-check results and old WorkerBase ASTs are preserved.
These are CPU and source-fixture results, not an actual r11 build or native GPU
pass. See [the preparation evidence](validation/frozen-binding-r11-preparation-20261112.json).

The earlier frozen-stage increment's combined local regression ran 214 tests: 211 passed
and three skipped (two require CPU transformers; one needs an external artifact).
It includes real four-process Gloo transfer under frozen source contracts,
retained content/allocation and pin ownership checks, failure/uncertain transport,
and zero-fuzz ordered patch application/reversal and byte-idempotent installation.
The r10 build archive contains 19 regular files, a root Dockerfile and no
instruction Markdown. Extracted source-description and native-harness dry-run
checks passed. Its initial build failure and subsequent successful r2 build,
source check and tiny native GPU pass are recorded separately above.
See [the preparation evidence](validation/frozen-weight-stage-r10-preparation-20261112.json).

The r9 running-head check passed with Ray 2.58.0, vLLM 0.11.2 and Torch
2.9.0+cu128. See [the scoped report](validation/context-fence-r9-head-20261112-144030.json).
The next native-source-pause canary uses an 8,402,432-byte synthetic Qwen2-MoE
checkpoint, not the user's full checkpoint. Its local suite ran 18 tests:
17 passed and one real HF CPU-forward test was skipped because transformers is
not installed in the temporary CPU environment. The remote runner performs that
strict state-dictionary/finite-forward check before requesting GPUs. Neither
this suite nor its dry-run establishes GPU pause/resume or resize correctness.

The user-submitted `native-source-pause-4gpu-20261112-155031-12304` subsequently
reached GPU model loading but failed checkpoint discovery: the diagnostic wrote
`pytorch_model.bin` while requesting vLLM's explicit `pt` mode, which searches
only `*.pt`. Two new CPU regressions execute the original pinned discovery/filter
methods, reproduce that exception, and verify that the runner's corrected
`auto` mode selects and reads the actual generated weights. Only that engine
option and its explanatory comment changed; the checkpoint tensors, r9 image,
timeouts and fence protocol did not. The combined canary/image/formal-gate suite
now runs 36 tests, with 35 passing and the same HF CPU test skipped. This is a
diagnostic-runner correction, not native pause/resume success. The returned
selected state report confirms four verified workers, strict finite HF CPU
validation and an empty cleanup-error list; an independent resource census was
not performed. The corrected source-only GPU run subsequently passed as recorded
above; this is not a frozen-stage GPU pass. See
[the loader-fix evidence](validation/native-source-pause-loader-fix-20261112.json).

The 2026-11-12 planner correction adds 19 CPU tests covering transition rejection,
live source snapshots, worker/rank-order retention, occupied survivors, batch and
expert-map changes, non-fabricated movement costs and metric preservation. The
broader local CPU regression ran 166 tests: 165 passed and one external-artifact
case was skipped. It includes actual four-process Gloo transfer/rollback and the
source-fence IPC tests, not a GPU EngineCore run. Another 56 dependency-free
planner/placement/migration test functions passed. The first combined regression
invocation used stdin, which is incompatible with multiprocessing spawn; running
the same suites through the normal unittest module entrypoint fixed that harness
issue without changing or skipping the multiprocess product tests. See
[the correction evidence](validation/resident-planner-correction-20261112.json).
No CSCC files, images, historical results or previously supplied immutable r9
archives were overwritten. The pause/staging exclusion and KV-connector safety
checks remain intact pending native EngineCore evidence.

The dependency-free model-context suite has 49 passing CPU tests, including an EP4-to-EP3
**synthetic inventory plan**, target receipt validation, failure/cancellation
injection, tensor-reference pinning, all-DP RPC dispatch, and refusal of formal
execution before GPU reservation. Fourteen additional adapter/barrier tests pass,
including actual patched dispatch with deferred cancellation, all-prepared
ordering, malformed reports, collective timeout/cancellation and cleanup
failure. On downloaded upstream vLLM-0.11.2 `core.py` and `worker_base.py`, the
affected existing patch stack followed by the new patch applies with zero fuzz,
parses, reverses in order and restores the original bytes. This is a two-file
source compatibility test, not a complete installed-wheel/image check.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover \
  -s tests/spotserve_test -p 'test_*model_context*.py' -v
```

An isolated temporary environment with **CPU-only PyTorch 2.9.0** also passes
four real-tensor tests. The four-process Gloo test performs real send/recv and
local copies, validates all target hashes and byte counts, checks the resulting
tiny expert-MLP outputs against reference weights, and verifies that original
parameter pointers/content remain unchanged. It injects a different plan on
one rank and corrupts a sender weight in separate failure cases. The remaining
tests cover topology-buffer exclusion, wire identity, and insufficient peak
memory before model rebinding. These are 12-expert CPU fixtures, **not** Qwen
inference, vLLM MoE kernels, CUDA/NCCL evidence, or a new three-rank communicator.

Reproduce the optional tests using a CPU PyTorch environment and, for the patch
test, an explicitly supplied directory containing the two pinned upstream source
files. Downloads/installations are not performed by the tests themselves.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest discover \
  -s tests/spotserve_test -p 'test_retained_ep_adapter.py' -v
GLOO_SOCKET_IFNAME=lo PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /path/to/cpu-venv/bin/python -m unittest discover \
  -s tests/spotserve_test -p 'test_retained_ep_staging.py' -v
```

Existing checks: 14 split-batch tests passed; 56 dependency-free planner/placement
test functions passed by direct invocation. The DP-name unittest suite passed
five CPU tests and skipped three requiring an installed vLLM source. Batch-only
tests explicitly mock the separate readiness gate; real entrypoints do not.

Four installation tests and six canary tests now pass in the temporary CPU
environment, in addition to the earlier suites. Pure-source/default-Python runs
skip tests that require PyTorch or explicitly provided upstream fixtures.

The source-only fence adds **23 passing tests** in that CPU environment. These
include actual patched upstream coordinator code over ZMQ IPC, and four real
Gloo processes executing the patched vLLM DP loop with a **test-double token/KV
executor**, mixing initially busy and idle ranks. Token progress, CPU test KV
values, Request identities and block IDs are preserved during the pause and
continue on the same source after resume. Other tests cover stale/conflicting
controls, rank coverage, admission races, cancellation, failed source integrity,
unsupported runtime modes and source compatibility. The affected five-file
stack applies with zero fuzz, parses, reverses exactly, and preserves individual
reverse checks for preceding overlapping patches. The existing elastic patch
needed two additional trailing context lines; its executable change is unchanged.
These checks do not import a complete vLLM wheel or prove GPU KV preservation.

```bash
SPOTSERVE_PINNED_SOURCE_FIXTURE=/path/to/downloaded/vllm-0.11.2-sources \
GLOO_SOCKET_IFNAME=lo PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. \
  /path/to/cpu-venv/bin/python -m unittest discover \
  -s tests/spotserve_test -p 'test_context_fence.py' -v
```

Optional dependencies for this test are CPU PyTorch 2.9.0, pyzmq 26.4.0 and
msgspec 0.19.0. Fixtures contain `core.py`, `worker_base.py`, `core_client.py`,
`coordinator.py`, and upstream engine `__init__.py` named `engine_init.py`.
Tests never download sources, connect to CSCC or reserve GPUs themselves.

No full pytest suite, full-model inference equivalence, or committed serving
EP4-to-EP3 transition has passed. The tiny ordinary-PyTorch NCCL canary and the
separate r4 native vLLM fused-layer canary now have user-returned GPU evidence;
neither is an EngineCore/KV/full-model or actual preemption test.

## Next implementation boundary

The next boundary is **runtime integration**, not another checkpoint-loading
benchmark or a repeat of the passed layer canary. Tiny native same-source
pause/resume and frozen binding/rollback have passed; the subsequent Core,
coordinator and frontend binding probes remain local, separate boundaries rather
than a joined serving transition. The new joined rollback harness is locally
validated and its r12 build context is ready; build/source inspection and one
native tiny four-GPU run are now required before accepting hardware integration.
That run must still be labeled rollback-only, not a serving resize. Connect the worker and Core group
lifecycle, coordinator waves and frontend identities in one bounded transaction,
with explicit active-request/KV ownership before serving-target activation.
The legacy resize guard only rejects a source fence already active at entry;
it is not a mutual-exclusion protocol for an independently started resize and
later pause. Do not deploy the preparation primitive alone as a serving resize.
The old configuration is retained until the
new one can be committed or rolled back. The present subgroup test keeps the
old default four-rank world alive and must not be presented as a released GPU
or a complete serving resize.
The native elastic-EPLB path is not interchangeable: it assumes fixed local
expert capacity, while the 60-expert EP4-to-EP3 case grows from 15 to 20 experts
per survivor. Its EngineCore shutdown also touches KV state, so reusing it
without an explicit KV lifecycle review is not safe.

After the small installation test, validate weight staging/installation on GPUs
with an explicit peak-memory budget and observed checkpoint I/O. Then connect
the interrupted-request/KV transaction. A weight-only pass is not stateful
SpotServe recovery. Only after the real GPU/KV gate passes should formal
readiness be changed and the affected profiles regenerated. The initial
two-instance deployment and worker-addition path need separate correctness cases.

## External evidence and next hardware boundary

The user submitted the tiny canary from WSL and returned its complete report;
see the evidence summary linked above. This environment still has no usable
GPU driver or CSCC/k8s credentials and has not submitted jobs itself.
The immutable diagnostic bundle is
`/work/containers/s112060021/retained-context-canary-20261111-r1.tar.gz` (24,249 bytes),
SHA-256 `d40c1f10abbbd65b5126f6dfdeaf7e14a7d74ee7062450d942e0340072289411`.
Its gzip integrity, eight-entry contents and extracted-source dry-run pass.
Current local regression: 49 model-context + 28 retained-context + 23
source-fence tests previously passed; the fused-layer preparation/diagnostic
suite now passes 15 local tests. Fourteen split-batch
tests also pass. GPU evidence comes
from the separately scoped user-returned report, not from these counts.

The next user-submitted artifact is
`/work/containers/s112060021/retained-context-vllm-kernel-20261111-r2.tar.gz`,
25,459 bytes, SHA-256
`0fbb98a49ab50f4206cb8576b507e10e56aebf221d4edf63df2766ee3ef21823`.
Its eight regular entries, gzip integrity and extracted-source dry-run pass.
The four common source hashes still match the returned r1 report. It does not
include the source-fence patch or require a new image. It was submitted by the
user and failed a numerical assertion, not reported passed. The original
archive remains unchanged. See the failure evidence linked above and the
[r3 initial-EP4 evidence](validation/ep4-numerics-20261112-004222.json).

The subsequent r4 archive
`/work/containers/s112060021/retained-vllm-kernel-oracle-20261112-r4.tar.gz`
has SHA-256
`0163a430e77345174b66a7c150b744d2d3aea71c9ffa7ec08e48d301a1cce58d`.
Its seven entries contain no instruction Markdown. The user returned the
successful r4 report linked above. This confirms only synthetic worker-layer
NCCL transfer/native DP/EP activation and rollback. No formal gate was changed.

The goal remains incomplete. Beyond the hardware canary, serving-control
identity changes, target-owned KV ACKs, joining workers, bounded-memory
progressive migration and actual full-model inference still need integration
and evidence. The existing `core_validation.py` also explicitly lists JIT
interruption and early connector ACK as unverified. MoE policy/locality wiring
and matched k8s F1/F2 must not be declared complete while these gaps remain.
