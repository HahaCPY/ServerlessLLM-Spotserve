# Real Qwen EP2 load and inference baseline r3

This is the next baseline after the r6 synthetic NIXL canary. It cold-loads
Qwen1.5-MoE-A2.7B-Chat once with TP1/PP1/DP2/EP2, executes a fixed prompt for
16 continuation tokens, and captures full-vocabulary raw next-token logits
twice for both the original prompt and the identical prompt plus continuation.
Finite logits, valid token IDs and repeated chosen tokens are required. Output
quality, equality to a reference model and exact logit equality are not certified.

There is no NIXL transfer, source model retention, runtime rebinding, historical
KV import, resize or F1/F2 execution in this baseline. `formal_ready` stays false.
The r6 runner and its experiment semantics are unchanged.

r2 fixes the diagnostic failure in `qwen-ep2-permfix-20261127T163645Z-12937`.
That run completed native EP2 load in 93.45 seconds, but the following topology
query sent a callable through vLLM's msgpack utility channel and was rejected.
r2 selects `qwen_ep2_topology_rpc.BaselineWorkerExtension` using the native
`worker_extension_cls` option. Its named, read-only identity method queries
actual GPU workers in both DP cores, preserving all topology/UUID/PG checks.
No function or pickled payload traverses the utility channel, and insecure
serialization is explicitly set to `0` in the frontend runtime environment.
No image rebuild or live source patch is needed.
The state now distinguishes topology-before/after phases from model loading.

r2 subsequently completed native model startup (66.46s), actual two-worker
topology validation, and the initial 16-token continuation. Its first full-vocab
capture (`prompt-ep2-r0`, 40 prefix tokens, `logprobs=151936`) reached native
`LogprobsTensors.tolists()` and crashed at `self.logprobs.cpu().numpy()` with
`TypeError: Got unsupported ScalarType BFloat16`. Engine shutdown preceded the
TCPStore broken-pipe warnings; the driver's later 180s RPC timeout was secondary.
The continuation reaching the first capture does not certify inference quality
or repeatability; it was not separately persisted by r2.

r3 explicitly installs a process-local compatibility guard through a separate
named worker RPC on BOTH actual EP2 workers before requests. Only BF16 **output
scores** are copied to CPU and widened to FP32 for NumPy export. Existing BF16
score values are preserved, not recomputed at higher model precision. Weights,
sampling, token IDs/ranks, source score tensors and all correctness gates remain
unchanged. FP16/FP32 use the original exporter unmodified. This is a temporary
in-memory method wrapper in the baseline workers, not a read-only action or an
image/file/production-serving patch; it ends with those worker processes.
Installation/status are recorded per rank in `ep2/bf16-export-install.json`,
`ep2/bf16-export-status.json`, and `output_export_before/after` in the state.
Successful export counts, BF16 conversion calls/elements and input dtypes are
reported. Unsupported vLLM versions/APIs and missing guard evidence fail closed.
Four successful measurement exports are required in addition to all original
full-vocabulary/finite-value/argmax/repeatability checks. Raw logits remain raw
logits; do not substitute log-probabilities or top-k to avoid this error.

## Environment and resources

Use an existing approved two-GPU CSCC Ray Session. The image must have Ray
2.58.0, vLLM 0.11.2, CUDA PyTorch, and the existing explicit per-rank placement
and unique DP name patches. The selected two Ray nodes must each expose exactly
one full RTX 5090 GPU and distinct IPs. CPU capacity must be at least 3 on the
first selected node and 2 on the other. Model and results paths must be visible
at the same absolute path on the driver and both workers. No downloads occur.
Workspace Python does not need PyTorch/vLLM: GPU execution is inside the image.

The saved metadata report is revalidated against the current checkpoint headers
on driver and workers. This authenticates metadata consistency, not tensor bytes.
Worker probes record GPU identity/free memory and write unique storage markers
which the driver must read before any model load. Storage mismatch stops the job.

One two-bundle CPU1/GPU1 STRICT_SPREAD PG supplies initial readiness demand.
Registration defaults to unlimited wait, observed every 10 seconds; optionally
set `--worker-registration-max-wait-s SECONDS`. On first observing two eligible
workers, a separate monotonic 600-second PG readiness deadline begins. Actor
probes are terminated and observed dead, then this PG is removed and its removal
acknowledged BEFORE the engine starts. Native vLLM creates its per-rank groups;
these never overlap the initial reservation, and peak GPU demand is two.
CPU-only keeper actors bridge the handoff, but do not guarantee Session survival.

No other active PG or existing GPU allocations are allowed. This is a conservative
conflict check, not a cluster-wide lock: the operator must also confirm no other
jobs are being submitted. `--expected-head-node-id` pins the approved Head
identity. The runner connects using `ray.init(address="auto")` and cannot create
a new Ray cluster. The CSCC HTTPS proxy itself may create a Session; never call
it or submit unless a new environment is approved or a current Session exists.

## Local dry run (no Ray/GPU/model imports)

```bash
python3 run_qwen_ep2_baseline.py \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/ep2-not-executed \
  --dry-run
```

## Candidate entrypoint after environment approval

Use a fresh output directory (never overwrite earlier runs). The maximum startup
wait is 1800s, inference wait 180s, and worker probing wait 120s by default. No
automatic retry, second engine load or EP4 stage occurs.

```bash
python -u run_qwen_ep2_baseline.py \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/UNIQUE_JOB_ID \
  --expected-head-node-id APPROVED_HEAD_NODE_ID \
  --gpu-wait-timeout-s 600
```

The submit client must use the CSCC HTTPS Jobs API, never the driver's GCS
address. Require the previously validated private-registry image plus 2 GPU/Gang
headers and authentication, and verify the returned HTTP body on errors. This
document deliberately does not issue a submission or allocate a Session.

## Results and stopping

`qwen-ep2-baseline-state.json` contains phases, Head/worker identities, metadata
signature, timings, topology before/after inference, output-export evidence and cleanup evidence.
`ray-node-timeline.jsonl`, `ray-events.jsonl`, autoscaler/Kubernetes diagnostics
and `failure-summary.json` are flushed during readiness. Model-load/inference
RPCs also produce snapshots every 10 seconds while pending. Each measurement JSON
under `ep2/` contains full raw logits. `fixed-prefixes.json` preserves token IDs.
The source checkpoint is never changed.

SIGINT/SIGTERM request a stop and cleanup. Stop from WSL using:

```bash
ray job stop --address https://api.cscc.nthu.edu.tw/api/v1/projects/P26000110/ray JOB_ID
```

Ray Job stop may forcibly kill the driver before cleanup finishes. SIGKILL,
Session loss or platform termination cannot guarantee final writes or cleanup;
persisted `cleanup_unconfirmed=true` must not be interpreted as success.
Unlimited registration can hold allocated GPUs indefinitely: stop manually on
confirmed pull failure, unhealthy Head, or no resource progress after checking
Pod Events. No automatic retry or Session recreation is authorized.

Success is `passed_Qwen_EP2_load_and_fixed_prefix_repeatability_only` with
`cleanup_confirmed=true`. Cleanup tracks owned named cores, actor termination
and native PG removal; it never claims the Session's GPU allocation was released.
A pass advances the load/inference baseline only. Real-weight migration,
source pin lifetime, target rebinding and cross-host proof remain separate gates.
