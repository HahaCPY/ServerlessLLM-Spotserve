# Separate F1 and F2 jobs (2026-11-09)

## Status and scope

These commands are for use **after** the EP4 startup problem is diagnosed and
the startup/recovery gates pass. No formal GPU run was launched to implement
this change. CPU routing tests are not evidence of working KV recovery or
successful multi-GPU inference. Keep the verified r8 image; no image rebuild
is needed for this shared-checkout runner change.

The wrapper and underlying driver now accept `--experiment f1` or
`--experiment f2`. The default `all` preserves the previous combined behavior
for compatibility; explicitly select a batch for the new workflow.

| Job | Treatments | Repetitions | Actual formal GPU runs |
| --- | --- | --- | --- |
| F1 | rerouting, reparallelization, original_spotserve, moe_spotserve | 3 each | 12 |
| F2 | original_spotserve, reparallelization_only, migration_only, full_moe_spotserve | 3 each | 12 |

Each job keeps the original workload, candidate set, graceful capacity trace,
runtime checks and fail-closed gates. It runs smoke -> profile -> core-probe ->
selected formal batch -> report. Within each repetition its four treatments
are randomized with the existing fixed seed convention. There is no extra
pilot. F2 measures Original and Full again within its own session, instead of
aliasing F1 rows across two allocation windows. Thus separate jobs require
**24 actual formal runs**, versus the combined mode's 18. Repetitions remain
three, not one.

Use separate, fresh output directories and run the jobs sequentially. The
scope guards reject an F1 output reused for F2, legacy combined state used as
an independent batch, and foreign/aliased ledger rows. Each report's `passed`
applies only to the selected batch; the other analysis is `not_requested`.
Do not concatenate ledgers to claim a new paired run or additional samples.
Analyze F1 and F2 within their respective sessions, with session allocation,
topology and measurement conditions recorded.

The existing ledger can skip completed rows in the same compatible execution
environment. This change does **not** establish safe arbitrary cross-session
resume: worker IDs and network conditions are part of profile provenance.
Do not resume a partial batch after session/worker replacement without a
separate provenance review. Do not copy old preflight/profile/core-probe
files to a new batch, or edit recorded Node IDs to bypass a check.

## Time budget (not measured completion times)

The last trace event is at 1320 s (22 min). Twelve successful formal runs
therefore require at least **264 min = 4 h 24 min** of trace replay, excluding
deployment, warmup, request completion, recovery and cleanup. The plan's
`trace_end_s=1440` is not an enforced sleep of 24 min by the current runner;
it must not be used as an exact run duration.

If actual formal wall-clock averages 40--60 min/run, the formal portion of
**each batch** takes roughly **8--12 hours**. This is a planning assumption,
not an upper bound or a measured result. Each job additionally performs its
own preflight, profiling and recovery gate; their duration and success are
not yet established. Queueing is not included. Failures are not budgeted as
an automatic retry campaign. A request/ready timeout of 1800 s is per
operation and is not a total-job time limit.

Obtain a measured full-run duration before committing to a full reservation.
Provisioning/priority changes do not solve the unresolved EP4 initialization
issue. A two-hour window is not enough for either full three-repeat batch.

## Install the targeted patch (CSCC Workspace, no Ray needed)

Upload the handoff archive to `/home/ps2026004/`, verify the SHA256 supplied
in the handoff, and extract it to the shared checkout. The archive contains
a targeted patch, this guide and a CPU test, not replacement runtime files.

Only when no experiment is using the checkout:

```bash
bash -e <<'BASH'
cd /home/ps2026004/ServerlessLLM-Spotserve
git apply --check deploy/cscc-ray/split_f1_f2.patch
CSCC_SPLIT_BACKUP=$(mktemp -d /home/ps2026004/formal-split-backup.XXXXXX)
cp --parents deploy/cscc-ray/run_formal_f1_f2.py scripts/run_k8s_moe_f1_f2.py "$CSCC_SPLIT_BACKUP"
printf 'Backup: %s\n' "$CSCC_SPLIT_BACKUP"
git apply deploy/cscc-ray/split_f1_f2.patch
python3 -m unittest discover -s tests/spotserve_test -p test_formal_split_batches.py -v
python3 deploy/cscc-ray/run_formal_f1_f2.py --help
BASH
```

The test should report **14 tests, OK**. If `git apply --check` fails, stop:
the patch may already be installed or the remote source may differ. Do not
force/partially apply it or overwrite the checkout. Keep the backup until
the new scripts have been verified. This patch does not include the earlier
profile run_name repair; that prerequisite must already be installed.

## Submit F1 (WSL, authenticated cscc-ray-client)

Do not submit yet while EP4 initialization remains unresolved. After gates
are verified and a slot is agreed with the administrator, verify the existing
session/image and that no other formal/GPU job is active. Do not silently
change queues to an unapproved queue. Both batches still need 8 GPU workers,
one GPU each, with migration headroom. Gang/priority policy must be agreed
with the administrator; the CLI does not reserve a scheduled time for you.

```bash
export CSCC_F1_TAG="$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)"
export CSCC_F1_ID="formal-f1-${CSCC_F1_TAG}"
export CSCC_F1_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/formal_f1_${CSCC_F1_TAG}"
printf 'Job: %s\nResults: %s\n' "$CSCC_F1_ID" "$CSCC_F1_OUT"

ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_F1_ID" \
  --no-wait \
  --runtime-env-json '{"env_vars":{"N_GPUS":"8","WAIT_SECONDS":"3600","SLLM_ALLOW_RAY_NODE_ID_WORKERS":"1","SLLM_DIRECT_VLLM_NO_STORE":"1","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' \
  -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_formal_f1_f2.py \
  --experiment f1 \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --repeats 3 \
  --output-dir "$CSCC_F1_OUT"
```

Read the same job's status/logs (do not resubmit on a log connection error):

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_F1_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_F1_ID"
```

Verify wrapper/state selection `f1`, status `passed`, and 12 valid actual
formal rows, three per F1 treatment. Save results, confirm no other users/jobs
share the session, then end your idle session via the platform to release
resources rather than holding eight GPUs until the next reservation.

## Submit F2 in its own approved time slot (WSL)

Restore/authenticate the client and verify the r8 image/queue/GPU settings
again for the new slot. Do not reuse the F1 directory or copy its cached
evidence. Then:

```bash
export CSCC_F2_TAG="$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)"
export CSCC_F2_ID="formal-f2-${CSCC_F2_TAG}"
export CSCC_F2_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/formal_f2_${CSCC_F2_TAG}"
printf 'Job: %s\nResults: %s\n' "$CSCC_F2_ID" "$CSCC_F2_OUT"

ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_F2_ID" \
  --no-wait \
  --runtime-env-json '{"env_vars":{"N_GPUS":"8","WAIT_SECONDS":"3600","SLLM_ALLOW_RAY_NODE_ID_WORKERS":"1","SLLM_DIRECT_VLLM_NO_STORE":"1","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' \
  -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_formal_f1_f2.py \
  --experiment f2 \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --repeats 3 \
  --output-dir "$CSCC_F2_OUT"
```

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_F2_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_F2_ID"
```

F2 success requires its own 12 valid actual formal rows (three per treatment),
no `reused_without_gpu_rerun` aliases, `experiment_selection=f2`, and both
wrapper and driver status `passed`. This does not retroactively verify F1.
Likewise, paper claims still require the measured mechanism evidence and
must retain negative/no-improvement results.
