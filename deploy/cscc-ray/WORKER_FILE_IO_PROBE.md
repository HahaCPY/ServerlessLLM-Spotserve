# One bounded worker file-I/O diagnostic

## Why this experiment is different

The previous ungated EP4 startup hit a 600-second communicator setup wait while
one rank was still loading weights. A diagnostic-only 1500-second post-load gate
then showed two workers still loading, while two others loaded in approximately
nine seconds and waited. Repeating engine startup or extending timeouts is not
the next experiment. This job only samples checkpoint files; it does not import
Torch/vLLM, initialize a model, copy tensors to a GPU, or run any collective.
It changes no existing project code, image, loading strategy, or result file.

## Protocol and resource cost

The job requests four distinct one-GPU Ray workers using a STRICT_SPREAD
placement group with one CPU and one reserved GPU per bundle. The actual
sampling tasks request one CPU and zero GPUs inside those bundles. Consequently
the GPU computation is unused, but four logical GPU reservations and CSCC GPU
claims are still occupied. This is not a free CPU-only session; schedule the
brief diagnostic within an allowed four-GPU time slot. Worker IPs identify pods,
not proven physical hosts.
There are no MoE ranks in this job: `worker-N` is a new sampling slot, not a
historical EP4 rank. Compare identities/IPs and placement, not slot numbers.

On every worker, the same eight shards are selected from the existing checkpoint
index. A four-MiB, page-aligned range following each shard's header is read using
`mmap.ACCESS_READ`. Two planned passes access the same ranges: 32 MiB per pass,
64 MiB total per worker, plus small metadata reads. Kernel readahead can fetch
more actual bytes than the explicitly accessed ranges. Only sizes, offsets,
sample hashes, timings, page-fault counters, process I/O and CPU counters,
visible cgroup-v2 memory/CPU/pressure counters, and filesystem type/mountpoint
are recorded. Mount options, tokens and credentials are not collected. A hash
of a sampled range is not validation of the complete checkpoint.

The first pass is NOT guaranteed cold; the second is only a repeated-read
observation, not a controlled cold/warm experiment. No cache is dropped or
warmed by a separate preparatory scan, and no model is copied to local storage.
Workers sharing a physical host may share caches. Successful requests do not
prove the full loading path or storage is healthy. Zero `read_bytes` in procfs
does not by itself prove a cache hit, particularly with remote filesystems.
Visible cgroup limits and Ray's logical memory resources are not physical-host
RAM capacity. Missing kernel counters are saved as null, not treated as zero.

GPU provisioning waits at most 180 seconds by default (CLI maximum 300). Workers
check a 60-second sampling deadline between reads. The driver waits at most 120
seconds for the task batch, then cancels its own tasks and removes its own
placement group. A single kernel/filesystem call may block past a userspace
deadline, and cancellation cannot guarantee immediate interruption of an
uninterruptible kernel I/O operation. Resource cleanup errors must be reviewed.
No automatic retries occur. The two passes are the planned measurement, not a
retry of a failed read; a failure stops that worker's sampling.

## Submission from WSL

Use the supplied small archive as Ray's `--working-dir`, with the same verified
four-GPU r8 image/queue/gang headers and CA settings. `wsl_ep4_client.py --check`
must pass, with no other active jobs. The control directory is
`/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ep4_load_gate_20261111-140524`.
Choose a fresh shared `results/cscc_worker_file_io_<timestamp>` output directory.
The entrypoint is:

```text
python3 -u deploy/cscc-ray/run_worker_file_io_probe.py --control-dir <control-directory> --output-dir <new-output-directory>
```

Request entrypoint CPU/GPU zero and runtime env N_GPUS=4, WAIT_SECONDS=180.
No PYTHONPATH override or sllm runtime flags are needed: this standalone script
does not use the serving backend. The original failed diagnostic files remain
untouched. The supplied tests use only synthetic sparse checkpoint files and
standard-library mocks; run them in WSL before provisioning a session:

```bash
python3 -m unittest discover -s tests/spotserve_test -p 'test_worker_file_io_probe.py' -v
```

## Evidence and interpretation

Save `io-probe-state.json` plus all `worker-N/identity.json` and
`worker-N/worker-result.json` files. Each worker saves the current shard/pass
before reading, so partial results remain available after failure. The root
summary reports `sampled` only if all four distinct workers complete both passes
and sample fingerprints/config hashes agree. This is a measurement completion,
not a model/correctness/performance pass. A missing/blocked worker is not a pass.

Compare the same ranges across current workers, first and second passes,
page-fault deltas, pressure counters and CPU throttling. Slower reads correlated
with placement or repeated-read improvements support further storage/cache
investigation, but do not establish causation. Different placements, sessions
and cache contents remain confounders. Fast samples do not rule out problems
elsewhere in a shard, memory pressure during full model allocation, or H2D
copies. No CUDA copy speed is measured. The job does not force either historical
IP prefix to be present; if all current workers have the same prefix, that
particular cross-prefix hypothesis is not tested.

After this one attempt, inspect the recorded evidence before choosing any fix.
Do not rerun a full engine, switch loaders, rebuild images or extend timeouts
merely because these small samples finish quickly. Once no other work needs
the session, end it in the platform to release its claims; placement-group
cleanup alone does not end the managed Ray session.
