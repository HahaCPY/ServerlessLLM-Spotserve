# Real EP2 model-owned expert NIXL candidate smoke — r1

Entry: `run_qwen_loaded_tensor_candidate.py`. Scope is selected expert transport,
NOT full model migration, active rebinding, inference, EP resize, KV or F1/F2.
GPU execution has NOT been verified merely because CPU mocks pass.

## Placement and source provenance

- At most TWO GPUs, one GPU per Ray worker, one fresh private EP2 engine load,
  TP1/PP1/DP2/EP2. Same reviewed Image and complete loader source profiles as the
  successful layout r3. No serving hooks, Image patches or global monkeypatches.
- Initial two-bundle STRICT_SPREAD demand waits for both ALIVE workers without
  a default registration deadline; optional `--worker-registration-max-wait-s`
  is explicit. After registration the separate PG deadline is exactly 600s.
- Reuse the established layout-probe handoff: confirm probe Actor death and
  initial PG removal BEFORE native EP2 per-rank PGs allocate the same two GPUs.
  This is NOT a single-PG native engine. CPU keepers prevent the intended idle
  handoff, not platform preemption or Session expiry.
- Both ranks cold-load their native Qwen model shards normally. Rank 0 publishes
  its ACTUAL model-owned layer-0 Expert-0 gate/up/down CUDA views; no source
  checkpoint payload read, clone, CPU reconstruction or Parameter rebinding is
  performed by the publisher. Driver reads independent checkpoint hashes.
- Rank 1 retains its original EP2 model and allocates three independent CUDA
  Candidate projection tensors (17,301,504 bytes for the approved model).
  No extra GPU Actor/PG/demand is created for transport. Source and target are on
  distinct GPUs/Ray nodes, but the receiver shares its GPU with its OWN existing
  EP2 model. This is deliberately NOT the original 8-GPU EP2 -> EP4 experiment.
- Candidate is not a complete target runtime, has no installed Expert Map and
  is NEVER attached to active Parameters. Native NIXL receipt/content validation
  does not validate packed candidate installation or post-bind inference.
- `candidate_checkpoint_fallback_bytes=0` concerns ONLY transfer candidate data.
  It does NOT mean the target rank never read checkpoints: its native model was
  cold-loaded. Registration of model-owned w13/w2 covers full backing storages
  (gate/up share one registration), but only selected projection bytes are READ.

## Evidence and lifetimes

Before/after topology checks bind actual GPU Actor IDs, Ray nodes, GPU UUIDs,
PGs and approved Head. Installed Head/probe/model source profiles, typed backend
guards, source/target selected checkpoint hashes, layout and source Parameter
identities must all match. The internal current-Head Dashboard State API must
confirm exact live GPU Actors before publication; unavailability fails closed.

Named JSON-only worker actions run once in order:
bind -> publish -> receive -> close -> discard -> audit.
The fresh private diagnostic Frontend accepts no user inference requests;
internal model initialization/warmup is allowed. This is NOT a general live
serving quiescence/fence implementation. There is no retry on a failed phase.

Three NIXL READ receipts must be DONE, CUDA/UCX and match independent hashes.
Driver validates them BEFORE receiver ACK/source deregistration. Source holds
model, module, Parameter/buffer owners and projection views through target
discard and final source audit. Selected source contents, allocation metadata
and owner identity are checked; full model content is NOT hashed. Both original
selected model experts (0 and 30) are rechecked after Candidate discard.

READ uncertainty is saved BEFORE RPC dispatch. On unknown READ outcome, cleanup
first reconciles ONLY owned receiver core/PG and requires the exact target GPU
Actor state DEAD before explicitly shutting down the source/Frontend. Missing
Actor records, missing named cores/PGs and unavailable State APIs are not death
proof. If receiver death cannot be confirmed, mark cleanup_unconfirmed and do
not explicitly release source buffers/pins or source PG. Native engine/platform
cascading shutdown, driver death or SIGKILL cannot be controlled or guaranteed;
the Job must not report confirmed cleanup/service preservation in that case.

Normal cleanup verifies named owned resources AND exact GPU Actor deaths 2/2;
this does not release or prove release of CSCC Session GPU quota. Cross-physical-
host validation stays blocked without trusted mapping. formal_ready stays false.

## Persistent output and safe operation

Output must be a NEW directory under
`/home/ps2026004/ServerlessLLM-Spotserve/results/`.
Main state: `qwen-loaded-candidate-state.json`; receipts/manifest and phase results
are retained in it. Raw per-worker phase files are in `ep2/loaded-candidate-*.json`;
readiness and monitored RPC waits update persistent diagnostics about every 10s.
SIGTERM/SIGINT record a stop reason and attempt bounded cleanup. Hard platform
termination may prevent the last write/cleanup; absence of a terminal record is
not confirmed cleanup. Unbounded worker registration can hold allocated GPUs
until manual cancellation/platform lifetime expiry; inspect progress manually.

Use an existing approved two-GPU Session, no active Job/PG and a freshly verified
Head. Never reuse an old expected Head or use the old layout submission helper.
Session creation/replacement and GPU submission require separate approval.
No command in this package creates a local Ray runtime; `ray.init(address='auto')`
connects only to the existing cluster and checks the Head before PG creation.

Dry-run without Ray/model/GPU access:

```bash
python3 run_qwen_loaded_tensor_candidate.py --dry-run \
  --metadata-report /unused --output-dir /unused
```

Approved future Job entrypoint (NOT a submission command):

```bash
python -u run_qwen_loaded_tensor_candidate.py \
  --model /home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat \
  --metadata-report /home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/NEW_UNIQUE_JOB_ID \
  --expected-head-node-id FRESH_VERIFIED_HEAD_NODE_ID \
  --layer 0 --gpu-wait-timeout-s 600
```

All external Jobs CLI status/logs/stop calls must use the CSCC HTTPS Jobs API,
never GCS :6379. Internal State API calls explicitly address the current Head's
Dashboard, not the auto-provisioning CSCC proxy. The public Ray 2.58.0 source
documents `get_actor` returning None on missing records and DEAD as permanent
death: https://github.com/ray-project/ray/blob/ray-2.58.0/python/ray/util/state/api.py
and https://github.com/ray-project/ray/blob/ray-2.58.0/python/ray/util/state/common.py.
