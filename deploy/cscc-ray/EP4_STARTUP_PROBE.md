# One-shot EP4 startup diagnostic (r8, no image rebuild)

## Evidence and hypothesis

The failed original job loaded all four ranks' model weights in about 7--8
seconds. It subsequently reported KV memory and the end of FlashInfer
autotuning, but never became READY before the benchmark's ready timeout. The
trace does not identify a specific failing kernel or collective. The later
`ray.kill` is timeout cleanup, not evidence of GPU preemption.

This is a new diagnostic experiment, not another full profiling attempt. Its
hypothesis is that per-rank phase boundaries and periodic Python stacks will
locate the incomplete operation between memory profiling, KV initialization,
kernel warmup/dummy forwards, and backend initialization. Do not change CUDA,
NCCL, precision, batching limits, expert placement, or the startup timeout to
make it pass. No such performance/runtime fix is included here.

## Scope

The runner copies the original EP4 short-r1 backend config. It requests four
one-GPU Ray bundles on four nodes and starts exactly one engine, with no
application requests, profiling matrix, recovery test, or formal run. The
ready timeout is read from the original matrix (1800 seconds in the reported
run). GPU provisioning has a separate default limit of 3600 seconds. A Ray
Job can therefore spend time provisioning before its engine startup limit.

The process uses the existing r8 vLLM image and shared repository. Its opt-in
`worker_cls` subclass and process-local wrappers log method entry/exit without
changing their arguments/results. Every worker and the backend save Python
stacks every 120 seconds. These are Python, not CUDA kernel/C++ stack traces.
No installed vLLM file or formal config is edited. Trace overhead means the
timings must not be used as paper benchmark measurements.

The diagnostic bypasses HTTP/router/FCFS control and pins four current Ray
workers directly. This isolates backend initialization and avoids the observed
autoscaler-on-delete activity, but it is not a bit-identical system rerun.
Worker identities are recorded. Fresh nodes/caches and direct control can
affect reproduction; successful startup alone does not prove the original
problem fixed. An existing eight-worker CSCC gang session may retain eight
worker pods even though this diagnostic requests only four GPU bundles. Do
not rebuild or restart a session just to change the GPU header to four.

## Install

Upload `cscc-ep4-startup-probe-20261109-r1.tar.gz` to `/home/ps2026004/` and
verify its handoff SHA256. In the CSCC Workspace terminal:

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
tar -xzf /home/ps2026004/cscc-ep4-startup-probe-20261109-r1.tar.gz -C /home/ps2026004/ServerlessLLM-Spotserve
python3 -m unittest discover -s tests/spotserve_test -p test_ep4_startup_probe.py -v
```

These local tests use fake worker/Ray objects and no GPU. They validate argument
preservation, phase tracing, environment forwarding, protocol guards, scoped
ownership, and no-Ray dry-run behavior. They do not establish real Ray/vLLM
integration success; that is what the single submitted diagnostic tests.

## Submit once from WSL

Use the existing authenticated client and the verified r8 header. Do not run
`cscc-ray-use` again after checking the image, as it may overwrite headers.
Check `ray job list` first: do not submit alongside a running formal/GPU job.
The runner also rejects a live `sllm` controller or existing Ray GPU allocation.

```bash
export CSCC_EP4_TAG="$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)"
export CSCC_EP4_PROBE_ID="ep4-startup-probe-${CSCC_EP4_TAG}"
export CSCC_EP4_PROBE_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ep4_startup_probe_${CSCC_EP4_TAG}"

ray job submit \
  --address "$RAY_ADDRESS" \
  --submission-id "$CSCC_EP4_PROBE_ID" \
  --no-wait \
  --runtime-env-json '{"env_vars":{"N_GPUS":"8","WAIT_SECONDS":"3600","SLLM_ALLOW_RAY_NODE_ID_WORKERS":"1","SLLM_DIRECT_VLLM_NO_STORE":"1","PYTHONPATH":"/home/ps2026004/ServerlessLLM-Spotserve"}}' \
  -- python -u /home/ps2026004/ServerlessLLM-Spotserve/deploy/cscc-ray/run_ep4_startup_probe.py \
    --source-output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261108-224120/formal_f1_f2_r3_r8 \
    --output-dir "$CSCC_EP4_PROBE_OUT"
```

After acceptance, query the same ID. A log-stream disconnect is not grounds
to submit another engine. `ray job logs` without `-f` is a one-shot read.

```bash
ray job status --address "$RAY_ADDRESS" "$CSCC_EP4_PROBE_ID"
ray job logs --address "$RAY_ADDRESS" "$CSCC_EP4_PROBE_ID"
```

## Artifacts and stop conditions

The output directory must be new and separate from original evidence. The
runner never writes the original profiles, summaries, wrapper state, or ledger.

- `probe-state.json`: live/final status, original/diagnostic config, workers,
  remaining startup time, per-process latest steps, and cleanup warnings.
- `worker-*.jsonl`: per-rank phase entry/exit events. `dp_rank` identifies rank
  after the worker constructor establishes its parallel config.
- `worker-*.stacks.txt`: periodic Python stacks and any captured exception.
- `backend-*.jsonl` / `.stacks.txt`: backend constructor/initialization evidence.
- `pre-cleanup-state.json`: final initialization snapshot before cleanup.
- `owned-resources.json`: only this probe's named actors and placement groups.

There is no automatic retry. Stop the investigation after this one attempt:

- `engine_initialized`: initialization returned; no requests or inference
  correctness were tested. Examine phase timings before considering next steps.
- `blocked`: timeout, preflight guard, interruption, or initialization error;
  keep the first error, latest steps, and stack files. Do not resubmit unchanged.
- `cleanup_needs_review`: inspect owned-resource records before any new GPU job.

Normal completion/timeout kills the probe backend, then only recorded owned
DP actors/groups, plus its reservation/keeper handles. No global actors, model
controllers, or placement groups are deleted. On success, graceful backend
shutdown is bounded to 15 seconds before scoped forced cleanup. An external
hard kill, node loss, or SIGKILL can bypass Python cleanup; do not assume
finally ran. Preserve the ownership file and inspect exact recorded resources
before attempting any manual cleanup. SIGTERM received by the driver is handled
as an interruption so the normal cleanup path can run when Ray permits it.
