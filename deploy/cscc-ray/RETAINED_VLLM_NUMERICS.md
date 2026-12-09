# r3: one initial-EP4 numerical diagnostic

## Why this is a different experiment

The user-returned r2 full canary failed a 10/3,072-element numerical assertion.
The broad phase did not identify the failing forward call/rank. Source review
found that its oracle uses all-FP32 intermediate arithmetic, whereas pinned
vLLM 0.11.2 uses BF16 intermediates. A CPU-only rounding model exceeds the
unchanged threshold without any transport or resize. This supports a precision
hypothesis, not a finding that the actual kernel error is harmless.

This experiment keeps the same four workers, native initial EP4, 12 experts,
BF16, hidden/intermediate size 128, top-2, 24 tokens/rank, inputs, weights and
AG/RS backend. It runs **one native forward** and measures both original FP32
and BF16-intermediate references with the original `rtol=0.02, atol=0.002`.
It checks exact resident expert weights and unchanged parameter storage/content,
saves actual input/output/reference tensors, and records per-rank progress and
full tracebacks. It does not execute staging, EP3, rollback, Qwen, checkpoint
loading, EngineCore, KV recovery or F1/F2. No tolerance is widened; the original
complete-canary acceptance predicate is unchanged.

Only `--numerics-only` selects this experiment. `measured_ep4_numerics_only`
means all four measurements/artifacts and cleanup completed, **not a correctness
pass**. Ray `SUCCEEDED` is only successful diagnostic execution. Inspect the
two `comparisons` on every rank. All formal-readiness flags stay false. If the
BF16 comparison also fails, inspect saved evidence before another GPU job.

## Install once in CSCC Workspace

Upload `retained-vllm-ep4-numerics-20261112-r3.tar.gz` to `/home/ps2026004/`.
Verify SHA-256 against the value delivered with this exact archive; stop on any
mismatch. Its eight regular entries must be exactly:

```text
sllm/spot/model_context.py
sllm/vllm_model_context.py
sllm/vllm_retained_ep.py
sllm/vllm_retained_install.py
sllm/spot/retained_vllm_kernel_canary.py
deploy/cscc-ray/run_retained_vllm_kernel_canary.py
deploy/cscc-ray/wsl_ep4_client.py
deploy/cscc-ray/RETAINED_VLLM_NUMERICS.md
```

The four common source files are unchanged from the r1/r2 handoffs. This is a
diagnostic-source update, not a new runtime/image patch; **no image rebuild or
git pull is needed**. Ensure no active job uses these source files. After hash
and archive-list verification, back up before extraction:

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
CSCC_NUM_BACKUP=$(mktemp -d /home/ps2026004/retained-numerics-backup.XXXXXX)
tar -czf "$CSCC_NUM_BACKUP/source-before.tar.gz" sllm deploy/cscc-ray && tar -xzf /home/ps2026004/retained-vllm-ep4-numerics-20261112-r3.tar.gz -C /home/ps2026004/ServerlessLLM-Spotserve && python3 deploy/cscc-ray/run_retained_vllm_kernel_canary.py --numerics-only --output-dir /tmp/unused-numerics-dry-run --dry-run
```

Dry-run must show `mode: ep4_numerics_only`, `old_ep_size: 4`,
`new_ep_size: null`, `resize_tested: false`, original thresholds and
`formal_ready: false`. It imports no Ray and creates no result directory.

## WSL: prepare the existing client and submit only once

Use the verified Ray 2.58.0 environment and CA. Extracting the archive to a new
temporary client directory does not replace local project files:

```bash
source "$HOME/.venvs/cscc-ray-client/bin/activate"
CSCC_NUM_CLIENT_DIR=$(mktemp -d /tmp/cscc-numerics-client.XXXXXX)
tar -xzf /mnt/c/Users/USER/Downloads/retained-vllm-ep4-numerics-20261112-r3.tar.gz -C "$CSCC_NUM_CLIENT_DIR"
export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$HOME/cscc-root-ca.pem}"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export RAY_ADDRESS="https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
```

Keep valid existing four-GPU r8 credentials. Only if login/header setup is
needed, run the unchanged hidden-token helper (never paste full headers):

```bash
CSCC_NUM_HEADERS=$(python3 "$CSCC_NUM_CLIENT_DIR/deploy/cscc-ray/wsl_ep4_client.py" --headers) && export RAY_JOB_HEADERS="$CSCC_NUM_HEADERS"
```

The single bounded preflight checks CA, exact image/queue/GPU headers, version,
and absence of other PENDING/RUNNING jobs. Session provisioning can take up to
150 seconds on the first API call. A timeout is not permission to resubmit or
recreate sessions. Do not terminate other workloads to pass this check.

```bash
unset CSCC_NUM_READY
python3 "$CSCC_NUM_CLIENT_DIR/deploy/cscc-ray/wsl_ep4_client.py" --check && export CSCC_NUM_READY=1
```

Only after `WSL_PREFLIGHT: PASSED`:

```bash
export CSCC_NUM_TAG=$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)
export CSCC_NUM_ID="retained-ep4-numerics-4gpu-${CSCC_NUM_TAG}"
export CSCC_NUM_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/retained_ep4_numerics_${CSCC_NUM_TAG}"
test "${CSCC_NUM_READY:-}" = 1 && ray job submit --address "$RAY_ADDRESS" --submission-id "$CSCC_NUM_ID" --no-wait --runtime-env-json '{"env_vars":{"N_GPUS":"4","WAIT_SECONDS":"600","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_retained_vllm_kernel_canary.py --numerics-only --output-dir "$CSCC_NUM_OUT"
```

Do not repeat on HTTP timeout; query the same ID first. GPU provisioning wait is
bounded to 600s, actor execution to 240s, default NCCL collectives to 90s; image
startup is additional. No full model is read or downloaded.

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_NUM_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_NUM_ID"
printf 'SUBMISSION_ID: %s\nOUTPUT_DIR: %s\n' "$CSCC_NUM_ID" "$CSCC_NUM_OUT"
```

## Return evidence; do not launch another experiment yet

From CSCC Workspace read the durable JSON (substitute the printed output path):

```bash
cat /path/printed/as/OUTPUT_DIR/kernel-canary-state.json
```

Return that JSON together with Ray status/logs. If blocked, include
`rank-0-state.json` through `rank-3-state.json` that exist; these retain precise
stages/full tracebacks even when a Ray actor batch fails. Download the complete
new output directory, including four `rank-*-numerics.pt` tensor artifacts, for
offline diagnosis. They are synthetic tensors, not model checkpoints or tokens.
Do not delete the previous r2 result or overwrite/reuse an output directory.

Local evidence: 15 preparation/diagnostic tests pass using CPU PyTorch 2.9.0,
including unchanged full-canary rejection, non-finite/threshold/identity checks,
negative routing controls, artifact integrity and strict scope separation.
They do not execute the vLLM CUDA kernel; the user-returned GPU result is pending.
