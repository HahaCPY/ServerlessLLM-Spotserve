# Four-GPU retained-context canary

This is one bounded **synthetic NCCL mechanism diagnostic**, not F1/F2, Qwen
inference, vLLM fused-MoE kernel validation or KV recovery. It does not turn off
the formal readiness gate. It requires no new image or vLLM package patch.

## Purpose and limits

The old four workers keep their tensor allocations while experts are staged
into three workers' new buffers. The canary checks target hashes, three-rank
top-2 expert arithmetic in FP32/BF16, original attention/shared-weight allocation
identity, rollback to four-rank arithmetic, and all-rank rollback after a
deliberately injected installation failure. All twelve synthetic experts are
covered. No model/checkpoint path is accepted and no existing controller actor
is created, killed or looked up. The computation uses ordinary PyTorch, not the
vLLM kernels; successful results remain `formal_ready=false`.

The local CPU equivalent passes, including the same failure injection. A CPU
result cannot satisfy the GPU/NCCL report validator. Actual GPU results are
pending. This first hardware diagnostic isolates resident storage/communication
from the historical shared-storage/model-loading problem.

## Install the verified source bundle in the CSCC workspace

Upload the binary `.tar.gz` into `/home/ps2026004/` using the platform file UI.
Compare `sha256sum` against the checksum supplied with that exact download;
do not proceed on a mismatch and do not repair an unknown archive by truncating
it. Only use the artifact produced for this increment, not an old image archive.

After validating the checksum, run these in the CSCC workspace terminal (not
WSL). The full source-tree backup preserves overlapping local modifications;
the archive replaces only the explicitly listed diagnostic Python files and
this guide. Models and historical result directories are not changed.

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
CSCC_CANARY_BACKUP=$(mktemp -d /home/ps2026004/retained-canary-backup.XXXXXX)
tar -czf "$CSCC_CANARY_BACKUP/source-before.tar.gz" sllm deploy/cscc-ray
```

Only after the backup command succeeds:

```bash
tar -tzf /home/ps2026004/retained-context-canary-20261111-r1.tar.gz
tar -xzf /home/ps2026004/retained-context-canary-20261111-r1.tar.gz -C /home/ps2026004/ServerlessLLM-Spotserve
python3 /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_retained_context_canary.py --output-dir /tmp/canary-unused-dry-run --dry-run
```

The last command must print `dry_run_not_executed`, four GPU workers, no
checkpoint model, and `formal_ready: false`. It creates no output directory and
does not import Ray/Torch. Do not restore the whole backup over later edits;
the backup is a recovery copy to inspect/select from if needed.

## WSL submission

Use the existing, working Ray-2.58.0 virtual environment and verified CSCC CA.
Do not set TLS verification to false. The four-GPU r8 session must have no other
active workload; modifying local headers does not safely shrink an existing
session. Do not end another active job/session to make this diagnostic fit.

The bundle contains `deploy/cscc-ray/wsl_ep4_client.py` for the previously used
hidden-token setup and bounded public-API check. If a fresh login is needed,
extract the bundle into a new local directory and run that helper there. Never
paste the token or the complete headers into a log/chat.

After the existing four-GPU/r8 client preflight passes, execute this **single
submission command** in WSL. The unique ID avoids ambiguity after an HTTP timeout.
Do not repeat the submit on a timeout: query that same ID first.

```bash
export CSCC_CANARY_TAG=$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)
export CSCC_CANARY_ID="retained-tiny-4gpu-${CSCC_CANARY_TAG}"
export CSCC_CANARY_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/retained_tiny_${CSCC_CANARY_TAG}"
ray job submit --address "$RAY_ADDRESS" --submission-id "$CSCC_CANARY_ID" --no-wait --runtime-env-json '{"env_vars":{"N_GPUS":"4","WAIT_SECONDS":"600","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_retained_context_canary.py --output-dir "$CSCC_CANARY_OUT"
```

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_CANARY_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_CANARY_ID"
```

There is one STRICT_SPREAD placement group of four one-GPU bundles. Reservation
wait is limited to 600 seconds; worker execution is limited to 240 seconds with
90-second individual collective timeouts. These are bounds, not a measured GPU
runtime estimate. No automatic retries or submissions occur. Actor teardown is
scoped to this job's four actors; placement-group removal is checked before
reporting clean success. Runtime startup/image-pull time is additional.

## Return these results

Read/download `$CSCC_CANARY_OUT/canary-state.json` from the CSCC workspace and
provide it together with `ray job status` and non-following `ray job logs`.
The state is written to shared storage at each phase, so it can outlive a
session whose job listing disappears. Do not infer success from a missing job.

The success status is `passed_tiny_nccl_only`, with four unique GPU UUIDs/node
IDs, consistent code hashes, two precision cases per rank, matching send/receive
bytes, and empty cleanup errors. `blocked` or `cleanup_pending` is not success.
This hardware result does **not** authorize F1/F2: vLLM EngineCore DP-control
groups, frontend engine identities, KV ownership/ACKs, EP addition/removal and
full-model correctness still need their separate integration gates.
