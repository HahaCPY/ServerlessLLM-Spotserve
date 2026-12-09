# Model-source Candidate r2 integrated Session preparation + one submission

2026-11-29 (Asia/Taipei). User selected WSL submission. No CSCC HTTP request,
Session creation, GPU allocation or GPU Job submission was performed by Codex.
Codex's environment was checked locally: no configured CSCC authorization/CA,
Jobs API environment or Ray client. User's WSL environment is separate; its
credentials were not transferred or saved in this workspace.

## Why this is a different attempt

The r2 archive and dependency checks passed in WSL, but the prepared Session
`session_2026-11-29_04-21-10_927263_1` disappeared before Canary submission.
No r2 Canary was reported submitted. We do not investigate or assert the cause
of Session disappearance. The user approved an integrated workflow, then chose
to keep execution in WSL rather than provision a Codex-side client.

The new workflow reduces manual gaps: validate locally, reserve an exclusive
durable attempt record, prepare/connect Session once, inspect Session/Head/
Job/PG/Worker state, recheck Session identity and invoke ONE Ray CLI submission.
It does not claim to prevent platform-side Session expiry, preemption, or
automatic proxy Session creation between requests. The GPU driver still checks
the observed Head ID before requesting its initial PG.

## Changes and artifacts

- `scripts/submit_qwen_model_source_candidate_r2.py`: independent, stdlib-only
  client based on the existing guarded r1 workflow. No r1 files changed.
- `tests/spotserve_test/test_qwen_model_source_submit_r2.py`: 19 CPU fake HTTP/CLI
  tests; no actual CSCC, Ray runtime or GPU execution.
- Standalone download:
  `/work/containers/s112060021/submit-qwen-model-source-r2-integrated.py`.
  Byte-identical to repository client, SHA-256:
  `63afffd179e1e9407f3fd709333abe04765d339d0428280d9672481eef86c1eb`.
- Canary archive remains unchanged:
  `/work/containers/s112060021/qwen-real-model-source-nixl-candidate-importfix-20261129-r2.tar.gz`.
  SHA-256:
  `0d60261c74fa6c73bef3afef81560f8f548ad00db2e6943d313a9102ce5c3042`.

The tool pins the r2 package_revision, 27 regular archive members, 26 file hashes,
the full expert-remap dependency SHA and all seven API names. Transfer wire
revision remains r1 intentionally; artifact identity is the r2 package_revision
and exact archive SHA. Source rank 0 / expert 0, target Candidate rank 1, maximum
two GPUs / one fresh EP2 model load / no extra transport GPU actors are enforced.
Worker registration has no default deadline; PG deadline is 600 seconds.
All formal/rebinding/EP-switch scope restrictions stay unchanged.

## Safe modes and durable guard

Default invocation is LOCAL validation only, with `NO_HTTP_REQUEST` output.
Only `--create-or-connect-and-submit` enables the resource-allocating workflow.
`--ray-cli` and `--state-root` optionally support explicit client/state paths;
WSL defaults remain the existing client venv and personal state directory.

New guard:
`~/.local/state/cscc-qwen-model-source-candidate/model-source-r2-integrated-0d60261c74fa6c73/submission.json`.

This is a separately approved integrated attempt after the earlier standalone
Session disappeared. The old r1 and r2 session-prepare records are preserved,
not removed/renamed to bypass a prior actual Canary submission.
The new guard is created before the FIRST potentially resource-allocating HTTP
request and never automatically removed. Duplicate execution fails before even
the Ray version subprocess. Local configuration/hash failures do not consume it.

The record saves reserved Job ID, persistent result directory, extracted workdir,
archive SHA, package revision, observed Session/Head, submit command and whether
CLI invocation started. It NEVER stores auth headers or keys. Reserved Job ID
alone is not proof of submission. HTTP failure, identity change, active/unknown
Job or PG, partial State API results, malformed worker geometry and CLI error
all stop without retry. A lost/nonzero CLI acknowledgement is not proof that the
server did not create the Job; inspect the recorded ID and keep the guard.

No redirect following and no application retry loop are enabled for the direct
preflight HTTP requests. Any CSCC proxy GET can have Session side effects. There
is no demonstrated atomic Session pin in the platform API; client checks cannot
eliminate the race between final preflight, SDK calls and actual job startup.
Expected Head verification in the driver prevents initial PG creation if it
starts on a different Head; it cannot undo platform-side Session creation.

## Tests actually run

Focused integration/client/source/lifecycle suite: 82 passed before adding one
additional explicit workspace CLI/state-root portability test.
Final full regression: **505 run, 504 passed, 0 failed, 1 skipped**, 14.092s,
with `CUDA_VISIBLE_DEVICES=`. Existing optional source-fixture skip remains.

One first-run test error occurred because an isolated HTTP-redaction test cleared
the environment without supplying a fake Home. The exact traceback identified
Path.home before the target code path. Only the test fixture was corrected;
no production behavior was weakened to hide it. Subsequent focused/full runs
passed. This was not a GPU or platform failure.

New client coverage includes one submit, fresh observed Head argument, zero
Workers allowed, matching r2 bytes/manifests, old r1/r3 rejection, default local
mode, explicit flag, duplicate guard, HTTP loss, Session change, Job/PG conflicts,
partial state, nonzero/ambiguous CLI results, missing CA, preserved old guards,
secret redaction and absence of GPU/runtime imports. Existing source, transfer,
receipt, unknown READ, signal and cleanup regression tests remain passing.

## WSL execution sequence

Use the already loaded two-GPU/Gang/Image/auth/CA environment; do NOT separately
call /api/version or prepare a Session first. Download the standalone tool and
verify its SHA, run local-only validation, then run the explicit integrated flag
once. Do not use the r1 submission tool. All status/logs/stop commands emitted
by this client explicitly use the CSCC HTTPS Jobs API, not GCS :6379.

Results are a fresh directory under
`/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-model-source-r2-<UTC>-<random>/`,
main file `qwen-loaded-candidate-state.json`. The client prints the exact ID and
directory before its single CLI invocation and records the acknowledgement.

Worker registration may wait indefinitely, holding Session GPU quota. Inspect
image-pull/Worker progress and Session health; manually stop the exact recorded
Job if appropriate. Job stop/owned Actor+PG cleanup does not prove Session quota
release. Session disappearance or ambiguous submission requires inspection,
not automatic rebuild/resubmission. Real model-owned GPU transfer, subsequent
runtime rebinding, EP2→EP4, cross-physical-host evidence and F1/F2 readiness are
not established by these CPU tests or by package/client validation.
