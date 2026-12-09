# EP4 post-load gate: one controlled functional diagnostic

## Evidence and hypothesis

The 2026-11-11 11:41:37 short-inference submission failed before sending any
requests. Ranks 1–3 loaded weights in approximately 9.5–9.8 seconds, then failed
after waiting about 600 seconds for NCCL communicator initialization in startup
profiling. Rank 0's five stack samples remained in weight-loading paths and
included a change between Safetensors iteration and embedding weight loading.
This supports a load-readiness skew; it does not prove a particular storage,
cache, memory, or network cause. An earlier startup completed with all four
ranks loading for approximately 965 seconds.

The single intervention is a diagnostic-only shared-directory rendezvous after
successful `Worker.load_model`, before startup profiling. Every rank records
its own completed-load marker in the new run's unique output directory. Only
after all four markers are visible can a rank continue. No new GPU collective
is introduced. Namespace/rank/size checks reject foreign markers; existing
per-rank markers are not reused or cleared. Waiting is bounded to 1500 seconds
per rank; the original outer 1800-second startup timeout remains unchanged.
The per-rank load timing ends before the new wait, so the two costs remain
separate. Gate status and per-rank waits are saved under `load-gate/` and in
`probe-state.json`.

All model, placement, math, NCCL/RDMA, memory, and short-inference settings remain
unchanged. No image rebuild, full benchmark, F1/F2 run, cache warming, local
checkpoint staging, or loading-strategy change is part of this experiment.
The default gate timeout is zero, preserving previous diagnostic behavior.
Formal configurations never select this instrumented worker.

## WSL handoff

Use the same verified four-GPU r8 image, queue, gang headers, VPN and CA as the
previous WSL submission. Extract only this small handoff into a fresh WSL
directory, not a directory containing credentials or model data. The unchanged
`wsl_ep4_client.py` provides hidden-token configuration and a bounded public API
check. Stop unless `WSL_PREFLIGHT: PASSED` is reported. Session headers do not
resize or replace a running managed session.

Submit `run_uploaded_ep4_load_gate.py` with the handoff directory as Ray's
`--working-dir`, entrypoint CPU/GPU zero, and runtime env containing N_GPUS=4,
WAIT_SECONDS=1200, managed worker discovery enabled, direct vLLM/no-store
enabled, and PYTHONPATH=/home/ps2026004/ServerlessLLM-Spotserve. Required arguments:

* `--startup-evidence-dir`: the clean zero-request startup directory
  `results/cscc_ep4_startup_probe_4gpu_20261111-095054` under the shared repository.
* `--control-evidence-dir`: the failed ungated short-inference directory
  `results/cscc_ep4_short_inference_20261111-114137` under the shared repository.
* `--output-dir`: a fresh shared `results/` directory, separate from all evidence.

The entrypoint requires the already installed r1 short-inference helpers. It
validates both evidence records and unchanged source settings, checks patch
applicability and new-file conflicts, backs up the three diagnostic sources,
applies the patch, runs CPU-only tests, and executes the one diagnostic in a
fresh interpreter. The backup directory is printed and includes the patch,
source checksums, and control-state hash. It does not force-apply conflicting
changes, overwrite old result files, or retry failed runs. Installation failure
is a failure: do not continue manually past it.

Save the submission ID and new output directory. Submit exactly once. A client
timeout does not prove rejection. Query existing status/logs without following
WebSockets; do not resubmit or create a fresh ID just because a query fails.
If the session and job metadata disappear, inspect shared files rather than
starting another Ray job to read them.

## Result interpretation

`LOAD_GATE_PREFLIGHT_PASSED` only means setup and CPU tests passed. It does not
mean engine startup or GPU inference succeeded.

A complete functional pass requires `status: short_inference_passed`,
`load_gate.all_released: true`, `requests_sent: 5`, one warmup plus four validation
passes, and `cleanup_errors: []`. The short-inference workload remains sequential
512-input/64-output synthetic-token requests; this is neither numerical/semantic
correctness proof nor a performance benchmark.

If ranks finish loading at different times, the gate releases all four, and the
rest succeeds, that is evidence consistent with the readiness-skew hypothesis,
not proof that all storage/network problems are resolved. Different sessions
and cache states remain confounders. If all four load quickly in this new run,
a pass alone does not isolate the gate as the cause of improvement. A gate
timeout names missing ranks and focuses further investigation on their load
paths. A communication failure after successful gate release requires separate
communication diagnosis. Stop after one attempt and interpret its evidence.

Prior cold startup took roughly 17 minutes. Plan around 30–60 minutes including
provisioning and overhead, not a guaranteed duration. GPU wait (20 minutes),
startup (30 minutes), and inference (5 minutes) have separate limits. Cleanup
is scoped to this diagnostic; ending the managed session to release its GPU
claims is a separate platform action after confirming no other jobs need it.
