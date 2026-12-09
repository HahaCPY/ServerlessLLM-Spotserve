# r2: four-GPU native vLLM fused-layer diagnostic

**Paused after a user-returned numerical failure.** Do not rerun the unchanged
full canary. The next single experiment is the
[r3 initial-EP4 numerical diagnostic](RETAINED_VLLM_NUMERICS.md), not a tolerance
increase or a different EP size. The original immutable r2 archive is retained
for reproducibility; the commands below describe that historical protocol.

Prerequisite: the ordinary-PyTorch r1 canary has passed. This is a **different
hypothesis**, not a repetition: can the actual vLLM 0.11.2 FusedMoE layer use
staged weights with native candidate DP/EP coordinators and then restore the
old weights/groups? It is not a Qwen EngineCore, KV recovery or formal F1/F2.

## Scope and expected evidence

Four one-GPU Ray workers run a twelve-expert BF16 layer with hidden/intermediate
size 128 and top-2 routing. Every rank has different inputs covering all experts.
Native EP4 outputs must match independent FP32 PyTorch expert arithmetic;
surviving ranks 0/1/2 then use native EP3 groups, new packed weights and fresh
kernel metadata. The departing rank stays idle during EP3 and explicitly does
not claim an EP3 numerical result. After rollback, old Parameter objects,
allocation addresses, digests and EP4 outputs must match. A second installation
injects one-rank failure and requires all-rank rollback. Non-routed tiny linear
weights are checked for unchanged storage/content; they are not transformer
attention or KV. The expected tensor payload per staging round is 589,824 bytes
sent and received in total, not measured NIC traffic.

No checkpoint/model path, downloader, controller actor, API service, native
elastic-EPLB resize or runtime patch is used. Four common source files are
identical to the passed r1 version. The new source-context-fence patch is **not
included or exercised**. Use the existing verified r8 image; no image rebuild or
`git pull` is required for this isolated diagnostic.

Local validation covers ten admission/report/oracle tests, syntax and a dry-run.
It does **not** execute a vLLM CUDA kernel. The actual user-submitted r2 run
failed a numerical assertion; see the linked r3 diagnostic for the next step.
Do not report dry-run or CPU validation as GPU success.

## Workspace installation

Upload `retained-context-vllm-kernel-20261111-r2.tar.gz` to `/home/ps2026004/`.
Check its SHA-256 against the value delivered with that exact archive. Stop on
any mismatch; do not truncate/repair an unknown gzip file. List the archive and
verify it has exactly these eight regular files and no absolute/parent paths:

```text
sllm/spot/model_context.py
sllm/vllm_model_context.py
sllm/vllm_retained_ep.py
sllm/vllm_retained_install.py
sllm/spot/retained_vllm_kernel_canary.py
deploy/cscc-ray/run_retained_vllm_kernel_canary.py
deploy/cscc-ray/wsl_ep4_client.py
deploy/cscc-ray/RETAINED_VLLM_KERNEL_CANARY.md
```

Ensure no other workload is using this session, then in the CSCC Workspace:

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
CSCC_KERNEL_BACKUP=$(mktemp -d /home/ps2026004/retained-kernel-backup.XXXXXX)
tar -czf "$CSCC_KERNEL_BACKUP/source-before.tar.gz" sllm deploy/cscc-ray
```

Only after backup succeeds:

```bash
tar -tzf /home/ps2026004/retained-context-vllm-kernel-20261111-r2.tar.gz
tar -xzf /home/ps2026004/retained-context-vllm-kernel-20261111-r2.tar.gz -C /home/ps2026004/ServerlessLLM-Spotserve
python3 /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_retained_vllm_kernel_canary.py --output-dir /tmp/unused-kernel-dry-run --dry-run
```

Expect `dry_run_not_executed`, four workers, no checkpoint and
`formal_ready: false`. No Ray import or output directory is created by dry-run.

## WSL client and one submission

Use the working Ray 2.58.0 venv and verified CA. If credentials are still valid,
keep them. The unchanged helper in this archive can also configure hidden-token
headers for the exact four-GPU r8 protocol; never print/paste the full headers.
To extract a local copy without touching project files:

```bash
CSCC_KERNEL_CLIENT_DIR=$(mktemp -d /tmp/cscc-kernel-client.XXXXXX)
tar -xzf /mnt/c/Users/USER/Downloads/retained-context-vllm-kernel-20261111-r2.tar.gz -C "$CSCC_KERNEL_CLIENT_DIR"
source "$HOME/.venvs/cscc-ray-client/bin/activate"
export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$HOME/cscc-root-ca.pem}"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export RAY_ADDRESS="https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray"
```

For a fresh login (token entered hidden, not written to a file):

```bash
CSCC_KERNEL_HEADERS=$(python3 "$CSCC_KERNEL_CLIENT_DIR/deploy/cscc-ray/wsl_ep4_client.py" --headers) && export RAY_JOB_HEADERS="$CSCC_KERNEL_HEADERS"
```

Run the bounded public API check once. It refuses other PENDING/RUNNING jobs;
do not stop unrelated work to make the diagnostic fit. A failed request is not
permission to recreate the session or resubmit blindly.

```bash
unset CSCC_KERNEL_CLIENT_READY
python3 "$CSCC_KERNEL_CLIENT_DIR/deploy/cscc-ray/wsl_ep4_client.py" --check && export CSCC_KERNEL_CLIENT_READY=1
```

Only after `WSL_PREFLIGHT: PASSED`:

```bash
export CSCC_KERNEL_TAG=$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)
export CSCC_KERNEL_ID="retained-vllm-kernel-4gpu-${CSCC_KERNEL_TAG}"
export CSCC_KERNEL_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/retained_vllm_kernel_${CSCC_KERNEL_TAG}"
test "${CSCC_KERNEL_CLIENT_READY:-}" = 1 && ray job submit --address "$RAY_ADDRESS" --submission-id "$CSCC_KERNEL_ID" --no-wait --runtime-env-json '{"env_vars":{"N_GPUS":"4","WAIT_SECONDS":"600","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_retained_vllm_kernel_canary.py --output-dir "$CSCC_KERNEL_OUT"
```

Do not repeat this submit on HTTP timeout. Query the **same** ID first:

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_KERNEL_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_KERNEL_ID"
printf 'SUBMISSION_ID: %s\nOUTPUT_DIR: %s\n' "$CSCC_KERNEL_ID" "$CSCC_KERNEL_OUT"
```

The GPU reservation wait is bounded to 600 seconds, worker execution to 240
seconds, and the initial process group to a 90-second collective timeout. Native
vLLM subgroup creation/compilation is also bounded by the driver's actor timeout;
an uncertain failure terminates only this diagnostic's actors, not a production
instance. Image/session startup is additional. There is no measured runtime yet;
allow a short four-GPU diagnostic slot, not a full-model benchmark reservation.

## Return the durable result

From the CSCC Workspace, read/download the new output directory's
`kernel-canary-state.json`, together with Ray status and logs. Its success is
`passed_vllm_fused_layer_nccl_only` with four matching source/package identities,
all numerical/storage/failure checks and empty cleanup errors. `blocked`,
`cleanup_pending` or a missing job is not success. If failure occurs, stop and
return the error/report; do not change backend flags or increase timeouts blindly.

Even a pass leaves `engine_core_tested`, `kv_recovery_verified` and `formal_ready`
false. It does not authorize running F1/F2, releasing the departing GPU in a
serving system, or claiming measured checkpoint-avoidance bandwidth. Those
boundaries require subsequent runtime/KV correctness tests.
