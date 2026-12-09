# Real Qwen EP2 r2 diagnosis and r3 CPU/GPU baseline verification

## Observed GPU run (not a new submission)

- Job: `qwen-ep2-r2-20261127T171952Z-25309`.
- Session: `session_2026-11-27_09-16-25_468525_1`.
- User-supplied state excerpt and full 1,621-line log were inspected. The state
  excerpt begins mid-object, so unavailable top-level fields are not invented.
- Two registered, distinct RTX 5090 workers; initial STRICT_SPREAD PG CREATED,
  later removal acknowledged before native per-rank engine PG creation.
- Native Qwen EP2 load completed in 66.463s, about 15.096 GiB model memory per
  GPU, with 30 of 60 routed experts per rank. Actual engine topology passed.
- The log at 09:22:21 identifies request `prompt-ep2-r0`, prefix length 40,
  `max_tokens=1`, full-vocabulary `logprobs=151936`. Reaching that request in
  `Frontend.measure()` proves the preceding 16-token-generation loop and its
  completion checks returned. Its tokens were not separately saved; no quality,
  repeatability or reference-model-correctness claim follows.
- First fatal exception: Ray GPU worker rank 0 (`pid=1360`, `10.245.1.152`),
  `gpu_model_runner._bookkeeping_sync` -> `LogprobsTensors.tolists` ->
  `self.logprobs.cpu().numpy()` -> `TypeError: Got unsupported ScalarType BFloat16`.
- Native EngineCore logged shutdown before rank 1 TCPStore connection errors.
  The later driver `EP2_fixed_prompt_inference_RPC_timeout_no_retry` is not the
  underlying cause. No evidence supports increasing the timeout or tuning NCCL.
- No measurement JSON completed; `ep2/` contained only `owned-resources.json`.
- Probe actor deaths 2/2, frontend 1/1 and keepers 2/2 observed; native named
  cores/PGs absent from registry at cleanup. Registry absence is not an explicit
  per-child-worker death record or proof of Session GPU deallocation.

## Minimal r3 change

1. Reproduce the exact pinned vLLM 0.11.2 exporter failure using real CPU torch
   BF16 tensors and NumPy, with CUDA hidden. No model or Ray runtime is started.
2. Through the existing opt-in baseline worker extension, install a separate
   named, primitive-only RPC guard on each EP2 worker. No pickle is enabled.
3. The original exporter receives an immutable named-tuple replacement ONLY
   for BF16 scores: temporary CPU `float32` copy. Source tensors and pointers,
   model dtype, weights, sampling, ranks/token IDs and vocabulary stay unchanged.
   FP16/FP32 follow the native path. NaN/Inf are NOT sanitized. BF16 values are
   preserved exactly when widened; lost BF16 precision is not restored.
4. Record guard/counter evidence before and after inference. Refuse success if
   both guard installations or four successful export calls are not confirmed;
   all original measurement validations still apply.
5. Guard is in-memory and process-local, not a patch to installed files, formal
   serving, r6, NIXL, Expert Placement, KV Recovery or `formal_ready`. Native EP2
   worker processes are cleaned using unchanged ownership mechanisms. No extra
   GPU actor/PG, model load or resource demand is created by the guard RPCs.

## CPU verification

Use `CUDA_VISIBLE_DEVICES=''` with the existing local Python 3.12 venv for actual
torch/NumPy/codec tests. Local torch is **2.11.0+cu130**, not image torch 2.9.0;
output-class code is extracted unchanged from the local **vLLM v0.11.2 tag**.
Tests do not import the GPU model runtime or imply image/GPU integration passed.

- Export regression: 9 tests, including the original failure, full 151,936-value
  export, all finite BF16 bit patterns, source pointer/bit preservation, FP16/FP32,
  NaN/Inf preservation, idempotence, unsupported APIs/version, and isolation.
- Baseline orchestration: 32 tests with Fake Ray, including guard setup before
  requests, no extra load, install failure cleanup, missing export counters,
  delayed registration, independent deadlines, loss, cancellation and cleanup.
- Named RPC/codec: 14 tests, including both worker guard routes and primitive
  arguments, all-worker evidence rejection, and pinned msgpack codec regression.
- Additional regressions: fixed-history runner 28 passed; metadata preflight 20
  passed; dynamic topology 19 passed; r6 eight-worker runner 21 passed/1 skipped;
  diagnostics 19 passed. Total across these eight suites: **162 passed, 1 skipped**.
  These are CPU tests (including actual CPU tensor conversion), not GPU evidence.
- `git diff --check` passed; package manifest hashes and syntax are checked, and
  extracted payload dry-run works without site packages. The prior r2 and r6
  archive SHA-256 values are unchanged.

## Subsequent r3 GPU evidence: baseline passed

The user manually submitted one r3 job after same-Session/resource/conflict
preflight. No GPU job or Session was created by the agent during the local fix.

- Job: `qwen-ep2-r3-20261127T174157Z-19160`.
- Package: `qwen-real-ep2-baseline-bf16-export-20261128-r3.tar.gz`.
- Package SHA-256: `5f5e94e48474468ff8d488f095181b09f3091bd6377549a75aef83cb74607c87`.
- Persistent result directory:
  `/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-ep2-r3-20261127T174157Z-19160`.
- Evidence supplied by user: complete startup/completion log (150 lines), four
  capture-file audits and selected state fields. This is not a claim that the
  agent directly inspected the remote storage or authenticated all checkpoint
  payload bytes.
- Ray Job `SUCCEEDED`; runner status
  `passed_Qwen_EP2_load_and_fixed_prefix_repeatability_only`.
- Log covers native BF16 Qwen EP2 load, actual topology before/after inference,
  explicit output compatibility installation and completion. Each rank loaded
  30/60 routed experts; model allocation about 15.096 GiB per GPU.

| Persisted measurement | Values | Finite | Chosen token is argmax |
| --- | ---: | --- | --- |
| `ep2/prompt-r0.json` | 151936 | true | true |
| `ep2/prompt-r1.json` | 151936 | true | true |
| `ep2/continuation16-r0.json` | 151936 | true | true |
| `ep2/continuation16-r1.json` | 151936 | true | true |

For both prefixes the repeated full vectors are exactly equal within this run:
`max_absolute_delta=0`, `rms_delta=0`, `exact_value_matches=151936`.
Prompt chosen token is 12020 with top-1 margin 2.125; continuation16 chosen token
is 432 with margin 0.5. `chosen_token_repeatability_verified=true`.
This proves these tested repeat pairs, not all prompts, cross-run determinism,
reference-model equivalence, natural-language quality or a numeric accuracy gate.

Both GPU worker guards reported installed under vLLM 0.11.2 / torch 2.9.0+cu128.
Rank 0 recorded four successful BF16 exports, four conversions, 607748 elements;
rank 1 recorded zero exports. Requests explicitly target DP rank 0; zero rank-1
exports is not evidence that rank 1 failed to participate in expert-parallel
computation. The native tensor layout has a sampled-token slot in addition to
the requested score entries: the count is consistent with `4*(151936+1)`;
persisted capture dictionaries still contain 151936 vocabulary entries each.
Audit flags confirm `model_dtype_changed=false` and `score_values_recomputed=false`.

State reports `cleanup_confirmed=true`, `cleanup_unconfirmed=false`,
`cleanup_errors=[]`. This is the owned-resource cleanup contract, not Session
GPU deallocation or an individually supplied death record for every internal
child. TCPStore warnings in this run follow the explicit executor shutdown;
they do not contradict the baseline pass or establish an earlier inference error.

## Remaining gates / next smallest experiment

Do NOT repeat r3 just to reconfirm the passed baseline. Preserve its four logits
files, fixed-prefix tokens, state, export counters and ownership/cleanup records.

Verified experiments now remain separate:

1. r6: tiny synthetic native CUDA NIXL weight transport and owned cleanup.
2. EP2 r3: real Qwen cold load and the tested fixed-prefix repeatability baseline.

Neither connects real checkpoint/model-owned weights to NIXL and then to target
runtime inference. The existing `qwen8_weight_endpoint` / `vllm_qwen8_weight_stage`
are opt-in plan-bound staging endpoints; they do not cold-load a checkpoint,
install received weights into a live model, change EP groups, or authorize source
release. Their strict existing eight-worker experiment contract must not be
silently repurposed as an equivalent two-worker EP2->EP4 experiment.

Next: design a separate, bounded two-GPU real-checkpoint expert-weight transfer
smoke test using existing transport/receipt/digest primitives. First CPU-test
exact checkpoint name/shape/dtype and expert-ID mapping, byte accounting and
rollback/cleanup. Then, with explicit resource/conflict checks, test only the
selected real tensors, source preservation, native CUDA NIXL receipt and target
byte/digest equality. Label it checkpoint-tensor transport, not active-runtime
rebinding or full EP resizing. It must not overwrite/patch the working r3/r6
experiments or automatically allocate/submit a GPU job.

Still unverified: live model weight ownership and quiescence, real tensor fused
layout mapping, target runtime rebinding, post-rebind inference, safe commit and
rollback, EP2->EP4 integrated transition, historical KV continuity, physical-host
evidence and formal F1/F2. `formal_ready=false` remains unchanged. Large/new
8-GPU integration environments require separate user confirmation.
