# Sync the formal runner after an unrecognized --repeats error

If the CSCC log rejects `--repeats 3` and its usage output does not list
`--repeats`, the job has executed an older wrapper. The entrypoint uses the
checkout under `/home/ps2026004/ServerlessLLM-Spotserve`; updating a local
checkout or rebuilding code under `/app` does not update that shared checkout.
Keep `--repeats 3`: removing it would execute the older protocol.

The runner update archive contains exactly these five experiment files:

- `deploy/cscc-ray/run_formal_f1_f2.py`
- `scripts/run_k8s_moe_f1_f2.py`
- `scripts/analyze_spotserve_benchmark.py`
- `benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json`
- `benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu_trace_plan.json`

It does not install dependencies, modify the image, apply vLLM patches, or
certify that the runtime can pass the smoke and core probes. Those gates remain
required when the formal job runs.

## 1. Upload and back up

Download `cscc-formal-runner-20261107-r1.tar.gz` and upload it through the CSCC
Workspace file manager to `/home/ps2026004/`. Run the commands below in that
Workspace terminal, where the shared checkout and model paths are visible.
Make sure no formal job is currently using the checkout before replacing files.

Verify the uploaded archive before extracting it:

```bash
printf '%s  %s\n' \
  '275b90e99f0941be6708773605db33b4685d63dc6c1edfaed9c0641185939449' \
  '/home/ps2026004/cscc-formal-runner-20261107-r1.tar.gz' \
  | sha256sum --check
```

The original archive is 53,863 bytes and must report `OK`. If verification
fails, stop and transfer the original archive again. A gzip message saying
`decompression OK, trailing garbage ignored` still makes tar fail; some files
may already have been extracted. Do not suppress that error or assume all five
files have been updated. After obtaining a matching archive, extract the same
five files again to complete the update. Keep the original pre-update backup.

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve

test ! -e /home/ps2026004/formal-runner-before-sync-20261107-01.tar.gz && \
tar -czf /home/ps2026004/formal-runner-before-sync-20261107-01.tar.gz \
  deploy/cscc-ray/run_formal_f1_f2.py \
  scripts/run_k8s_moe_f1_f2.py \
  scripts/analyze_spotserve_benchmark.py \
  benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu.json \
  benchmarks/spotserve/formal/k8s_qwen15_moe_a27b_8gpu_trace_plan.json
```

Continue only after the backup command succeeds. If that backup name already
exists, use a new backup filename; do not overwrite an earlier backup.

## 2. Replace the five files and check the entrypoint

```bash
printf '%s  %s\n' \
  '275b90e99f0941be6708773605db33b4685d63dc6c1edfaed9c0641185939449' \
  '/home/ps2026004/cscc-formal-runner-20261107-r1.tar.gz' \
  | sha256sum --check \
&& tar -xzf /home/ps2026004/cscc-formal-runner-20261107-r1.tar.gz \
  -C /home/ps2026004/ServerlessLLM-Spotserve \
&& python3 /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_formal_f1_f2.py --help
```

The usage output must include `--repeats REPEATS`, `--force-smoke`,
`--force-profile`, and `--force-core-probe`.

Run the GPU-free config check in a separate output directory:

```bash
python3 deploy/cscc-ray/run_formal_f1_f2.py \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --repeats 3 \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261107/formal_runner_dry_run_01 \
  --dry-run
```

Check that its `state.json` says `dry_run_passed` and
`unique_formal_gpu_runs_expected` is `18`. Do not use this dry-run output directory
for a formal run.

## 3. Submit with a fresh ID and output directory

Back in the WSL Ray client terminal, retain the working headers and submit:

```bash
export CSCC_SUBMISSION_ID="formal-f1-f2-20261107-r3-01"

ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_SUBMISSION_ID" \
  --no-wait \
  --runtime-env-json '{"env_vars":{"N_GPUS":"8","WAIT_SECONDS":"3600","SLLM_ALLOW_RAY_NODE_ID_WORKERS":"1","SLLM_DIRECT_VLLM_NO_STORE":"1","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' \
  -- \
  bash -lc 'cd /home/ps2026004/ServerlessLLM-Spotserve && python -u deploy/cscc-ray/run_formal_f1_f2.py --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat --repeats 3 --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261107/formal_f1_f2_r3_01'

ray job logs --address "$RAY_ADDRESS" "$CSCC_SUBMISSION_ID"
```

Do not reuse the failed submission ID: the original job has already been
accepted and entered its entrypoint. The revised wrapper runs smoke, profile,
core-probe, formal, and report in order. A failure at an evidence gate must be
diagnosed before another GPU attempt.

Both `SLLM_ALLOW_RAY_NODE_ID_WORKERS=1` and `SLLM_DIRECT_VLLM_NO_STORE=1` must be
declared in the submitted Ray runtime environment, not only in the shell
environment of the entrypoint or server subprocess. This propagates the
managed-Ray discovery and direct-vLLM configuration to the remote controller,
scheduler, store manager, and backend actors. Updating the job submission
configuration is sufficient for this propagation issue; it does not require
replacing the five-file runner archive again.

The job runtime env must also set
`PYTHONPATH=/home/ps2026004/ServerlessLLM-Spotserve` to select the shared source
instead of an older `sllm` wheel in the image. The five-file archive does not
contain `sllm/utils.py`: confirm that the shared checkout implements
`_managed_ray_fallback_enabled` before relying on this source override. The
remote environment check must verify both the imported module path and worker
discovery. See [the restart guide](RESTART_FORMAL_F1_F2.md).
