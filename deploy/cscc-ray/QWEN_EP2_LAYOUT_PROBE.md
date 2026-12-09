# EP2 loaded-expert layout probe r3

Independent diagnostic, not a replay of the passed EP2 inference baseline or
real-tensor NIXL smoke. One fresh Qwen model load is needed to observe actual
model-owned CUDA storage and backend flags. No user inference, model binding,
NIXL transfer, EP resize, serving/KV commit or formal-readiness change occurs.
Engine initialization may execute its normal model warmup kernels.

The r1 run stopped before PG/model load because the source gate accepted only
upstream files, while the deployed image contains reviewed SpotServe patches.
The r2 GPU run passed the source gate and loaded EP2, but its backend guard
incorrectly required the ROCm AITER flag to be literally False. Both NVIDIA
workers reported None, consistent with the upstream non-ROCm decorator.
No GPU run has been performed for r3. CPU fake-cluster/tensor tests
do not establish installed-image, CUDA or actual model correctness.

## Future resource requirements (approval required, no automatic submission)

- An approved existing Ray 2.58.0 two-GPU Session/Head, no conflicting Job/PG.
- Same compatible image as prior experiments; no image build is performed.
- Two different one-GPU Ray workers, CPU capacity at least 3 on rank0's node
  and 2 on rank1's node, persistent model/metadata/results visible to workers.
- The known real checkpoint geometry: 60 experts, hidden 2048, intermediate
  1408, 24 layers; BF16, TP1/PP1, native EP2, AG/RS, no quantization/EPLB.

The source-only gate checks a complete three-file vLLM 0.11.2 SHA tuple on the
Head before any PG/model load, on initial probe workers before model load, and
again in each loaded GPU worker. It accepts either the exact upstream tuple or
the reviewed `spotserve_loader_elastic_ep_moe_metadata_v1` tuple. The latter is
reconstructed from upstream plus the repository's elastic-EP and MoE-metadata
patches and matches the actual r1 Head report. Per-file mixtures and unknown
bytes are rejected. All workers must match the SAME tuple observed on the Head.
The generic source inspector remains upstream-only unless a caller explicitly
selects named reviewed profiles. No free-form hash override exists. A mismatch
blocks, not silently patches files. Source evidence covers only these three
files, not the entire image or its active backend; all runtime checks remain.

The initial two-bundle STRICT_SPREAD reservation provides autoscaler demand.
Worker registration defaults to unbounded with an optional explicit
`--worker-registration-max-wait-s`; observations are saved every 10 seconds.
After workers register, PG readiness has an independent 600-second deadline.
Probe actors must be observed dead and the initial PG removal acknowledged
before the native vLLM engine creates per-rank PGs. Reservations never overlap;
peak GPU demand remains two. This is NOT the synthetic canary's single-PG layout.
Zero-GPU keepers protect raylet selection during the handoff.

## New evidence collected

For one selected layer (default 0), driver hashes exactly the checkpoint
gate/up/down projections for global experts 0 and 30 (one per native linear
EP2 rank). Per rank the selected weight payload is 17,301,504 bytes. The full
model still has to cold-load; these are not the total checkpoint I/O/load bytes.

The named worker RPC reads actual loaded expert_map, complete packed-buffer
shape/stride/storage identity, quant-method type and active backend flags. It
requires the plain unquantized layout and compares three model-owned projection
view digests with the independently hashed selected checkpoint bytes. It checks
source/map allocation identity before and after the capture. Driver checks real
actor/node/GPU/native-PG identities before/after, revalidates the checkpoint and
rejects mismatched mapping or receipts. Only rank0/global0 and rank1/global30
in the selected layer have their values verified, not all 60 experts/24 layers.

The private utility RPC carries a method string and bounded ordinary JSON only;
never a Python callable, tensor or insecure-pickle opt-in. No BF16-to-NumPy output
guard is installed because no logits export is requested. Digesting views uses
uint8 bytes, not NumPy's unsupported direct BF16 export.

Source identity/map/content are sampled in a new isolated engine without user
requests. This is not a durable service quiescence fence, remote pin ownership,
or a safe runtime-commit protocol. Full model correctness, active rebinding,
EP2->EP4, KV and physical cross-host evidence remain unverified.

## Entrypoint (future approved run only)

`run_qwen_ep2_layout_probe.py --model ... --metadata-report ... --output-dir ...
--expected-head-node-id <fresh-approved-head> --gpu-wait-timeout-s 600`

Optional layer and explicit registration cap are documented in --help. Startup
has a separate finite default 1800-second limit; no automatic retry/reload occurs.
`--dry-run` needs neither model access nor Ray and does not create results.
`--inspect-only` verifies payload/real checkpoint metadata and hashes both expert
selections on CPU, without importing Ray/torch, inspecting Image packages or
creating GPU resources. It is suitable for the torch-free Workspace IDE. This
mode has its own `passed_CPU_EP2_expert_selection_only` status and zero GPU/engine
limits; it cannot certify the loaded-layout gate.

Results must be inside `/home/ps2026004/ServerlessLLM-Spotserve/results`:
`qwen-ep2-layout-state.json`, `selected-checkpoint-projections.json`,
`loaded-expert-layout.json`, `ep2/loaded-expert-layout.json`, native ownership
manifest and node/autoscaler diagnostics. SIGTERM/SIGINT persist the failure and
attempt owned-resource cleanup. SIGKILL/platform loss cannot guarantee cleanup.
Failed/unconfirmed cleanup never becomes success; this does not free Session
GPU quota or automatically end/recreate the Session.
Head/initial Worker source mismatch reports and
`ep2/loaded-layout-worker-<rank>.json` preserve partial source/backend/allocation
observations on failed loaded-worker captures; an unsupported backend never
becomes a passed layout merely because its observed shape matches.

## r2 source compatibility audit (CPU-only)

The deployed r1 Head reported vLLM 0.11.2 and these three loader hashes:

| File | Reviewed patched SHA-256 |
| --- | --- |
| qwen2_moe.py | a84e2a651a9805d8db36a4fe80541cb46a5da3d789a1b1079fcb71b998bb5157 |
| fused_moe/layer.py | 325702cc8728990de2871bb423deaa9a8fe0bcc1b7c1e37ba9fb86af154b8d25 |
| unquantized_fused_moe_method.py | 1417865a33ecb3897c594f5488d19a395bbf4413f9bb95c02c58c7b8e538de81 |

The two changed files were reconstructed in memory from upstream commit
`275de34170654274616082721348b7edd9741d32` plus existing repository patches,
without modifying vLLM or the Image. The resulting full-file hashes match the
actual Head report exactly. Seven selected mapping/load/postprocess/forward
method ASTs are unchanged; the FusedMoE layer file is byte-identical. The elastic
patch also changes initialization/EPLB metadata, so these selected-method checks
are NOT a statement that all model/runtime behavior is unchanged.

The r2 regression command covered 333 CPU-only tests, all passed. New checks
include exact reconstruction and patch provenance, full-tuple versus hybrid
matching, unknown changes/missing/syntax-invalid files, wrong versions, unchanged
upstream-only defaults, offline evidence exclusion, Head/worker profile drift,
raw source failure persistence, r1-manifest rejection and actual packaged no-site
dry-run/CPU fixture inspection. These do not prove actual GPU layout or backend
compatibility. That gate still requires a separately approved single GPU probe.

The r2 archive and its revision remain immutable historical artifacts.
Do not replace Image files, disable source gates, auto-retry, or create a Session
to validate this CPU-only packaging change. Old archives remain unchanged.

## r3 nullable AITER guard and complete diagnostics (CPU-only)

R3 preserves the raw `rocm_aiter_moe_enabled: null` value rather than rewriting
it to false. Only a PRESENT None is recognized, and only with explicit native
CUDA platform evidence: is_cuda true, is_rocm false, a nonempty torch CUDA build
version, no torch HIP build, CUDA model buffer device, and a PRESENT None AITER
callable. Explicit False remains supported; missing fields, 0, empty strings,
unknown values and true are rejected. No null handling was added to FlashInfer.
This rule never permits a ROCm/CPU/unknown platform or an active AITER callable.

Every predicate saves raw value, Python type, presence, expected value, pass/fail
and the complete failed-predicate list in `backend_guard` in each worker's
persistent raw report. Unknown platform-probe failures are recorded and block.
Driver independently recomputes all typed predicates and checks the nullable
recognition markers, rather than trusting a worker's success boolean.

All original source, quantization/EPLB, EP/DP/TP/rank, backend, selected weight
hashes, allocation/map, fresh topology, checkpoint stability, signal and owned
cleanup checks remain. No dtype, buffer data or Image file is modified. Worker
registration is unbounded by default, PG readiness stays 600 seconds, model
startup remains separately bounded, with at most two GPUs and one model load.

CPU tests reproduce the pinned non-ROCm decorator result and cover None/False,
missing/unknown flags, active ROCm callables, wrong platforms, strict field types,
all missing guard fields, multiple failure reasons, platform errors, actual
failure-report persistence and tampered driver evidence. Other remote guard
values omitted by r2 remain unproven; r3 may correctly block them and will show
which predicates failed. Passing CPU tests cannot certify native GPU layout.

Archive: `qwen-real-ep2-layout-probe-20261128-r3.tar.gz`.
Revision: `qwen_EP2_loaded_expert_layout_probe_r3`.
Backend guard revision: `cuda_non_rocm_nullable_aiter_v1`.
Do not use the frozen r2 WSL submit helper for r3: it deliberately pins the old
archive/revision and keeps the prior submission guard. No GPU run is submitted
by this release process. Any future single GPU test needs fresh environment
checks and approval; do not rerun r2 or reuse stale Session/Head IDs.

Success label: `passed_selected_loaded_EP2_expert_layout_only`. Even on success,
`active_model_rebound`, `runtime_rebinding_verified`, `weight_migration_verified`,
`native_inference_verified`, `gpu_transition_verified` and `formal_ready` stay false.
