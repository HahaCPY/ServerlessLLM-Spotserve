# EP2 baseline r2: named topology RPC correction

## Supplied GPU result

Input: complete 46,203-byte JSON supplied for Job
`qwen-ep2-permfix-20261127T163645Z-12937`, read and parsed locally.
No cluster API or GPU Job was invoked during this investigation.

| Stage | Evidence | Conclusion |
| --- | --- | --- |
| Metadata/tokenizer | Same metadata signature `830c99a6edf897bda497d591745e1b3aa5fa54f781def7986ccf6375e81faa19`; fixed prompt contains 40 token IDs | Earlier permission blocker was passed |
| Worker registration | Two distinct ALIVE one-GPU workers; first observation at 0.131s | Passed |
| Initial STRICT_SPREAD PG | Two bundles mapped to distinct Ray nodes; ready observed with 0s additional wait | Passed |
| Worker GPU/storage probes | Two distinct RTX 5090 UUIDs; probe markers passed | Passed for probe actors |
| Actual model startup | `engine_start={ep_size:2, engine_ready:true}`, `native_model_load_verified=true`, `model_load_elapsed_s=93.44864691700786` | Native EP2 cold load/warmup completed |
| Actual engine topology | `Frontend.topology` called `topology_evidence.engine_evidence`, which sent a Python function through `_call_utility_async` | Blocked by msgpack encoder before identity RPC reached workers |
| Inference/repeatability | No measurements; both flags false | Not executed |
| Cleanup | Probe 2/2, frontend 1/1, keepers 2/2 deaths observed; two named native cores absent; two native PGs absent; initial PG removal acknowledged; no errors | Completed according to owned resource evidence; not Session GPU deallocation |
| NIXL/resize/F1/F2 | Scope flags remain false | Not tested by this baseline |
| Cross-host | Pod/Kubernetes/physical-host evidence unavailable | Not established |

The original `phase=EP2_native_model_load` is imprecise: the model had already
loaded, and the next topology call failed before the phase label changed.
Shutdown log messages are cleanup, not evidence that model loading failed.
Two native core names absent after shutdown are not two explicit actor death
events; the report preserves that distinction.

## Confirmed cause and correction

The traceback ends at vLLM's `MsgpackEncoder.enc_hook` rejecting a function.
The helper had assumed a callable could cross the utility channel with default
settings. The real vLLM 0.11.2 codec rejects it when insecure serialization is
disabled. Earlier orchestration mocks did not simulate that codec boundary.

r2 uses the existing vLLM `worker_extension_cls` option. An uploaded worker
extension exposes one read-only named method for this EP2 diagnostic, returning
the existing actual-worker identity, CUDA UUID, assigned resources, PG identity
and DP rank. The utility RPC transmits only the method name, timeout, epoch and
empty keyword dictionary. Both DP cores must reply with exactly one worker in
the expected rank order. Existing topology validation remains unchanged.

The extension modifies only the worker class of these newly created diagnostic
engine actors, via native vLLM configuration. No installed source file or live
serving worker is patched. `VLLM_ALLOW_INSECURE_SERIALIZATION=0` is explicit.
Unknown methods, missing ranks and timeouts block the experiment; there is no
callable/pickle fallback or automatic retry.

Changes:

- `run_qwen_fixed_history_logits.py`: factors its unchanged engine argument
  construction into an overridable method; old default arguments are preserved.
- `run_qwen_ep2_baseline.py`: EP2-specific frontend selects the extension and
  named RPC path; accurate before/after topology phases and r2 revision flag.
- `qwen_ep2_topology_rpc.py`: new named worker identity and all-core dispatcher.
- `package_qwen_ep2_baseline.py`: r2 manifest and new helper included.
- `QWEN_EP2_BASELINE.md`: revised scope and correction details.
- `test_qwen_ep2_baseline.py`: topology-failure phase regression and package check.
- `test_qwen_ep2_topology_rpc.py`: primitive-only routing, missing/wrong ranks,
  named-method failure, timeout, extension configuration and pinned codec tests.

## CPU evidence

| Test module | Passed |
| --- | ---: |
| EP2 baseline | 29 |
| EP2 topology RPC, including pinned codec | 10 |
| Existing fixed-history runner | 28 |
| Existing metadata/logit preflight | 20 |
| Existing topology contracts | 19 |
| Total distinct tests | 106 |

The two codec tests use the actual `MsgpackEncoder` class extracted from the
local vLLM `v0.11.2` git tag (`275de34170654274616082721348b7edd9741d32`),
with real msgspec in the existing Python 3.12 environment and CUDA hidden.
Optional tensor/multimodal type guards are CPU test doubles; no tensor encoding
or GPU behavior is claimed. One test reproduces the old callable failure with
insecure mode disabled; the other roundtrips the named request and primitive
identity response under the same codec. System Python lacks msgspec and skips
those two tests; the Python 3.12 run executes all ten RPC tests successfully.

## Limits and next experiment

Archive: `/work/containers/s112060021/qwen-real-ep2-baseline-named-rpc-20261128-r2.tar.gz`

SHA-256: `6094df1bb4e651c4fe59fc84594380cbd66d8bb9f57c44cdaecca5326623f5a8`

The actual archive's per-file hashes, syntax and extracted Python `-S` dry run
passed. The original r6 runner, diagnostics and topology helper still match
the r6 archive's source manifest.

No additional GPU Job was submitted. Inference, real-weight migration and
cross-host transfer are still unverified. The uploaded worker extension has CPU
contract coverage but has not yet been exercised on the CSCC GPU image.

Next minimal GPU experiment, only after explicit confirmation: reuse the same
healthy two-GPU Session if it still exists, verify no conflicting resources,
and submit r2 once. The changed hypothesis is specifically that named identity
RPC passes the codec gate and preserves actual-engine topology validation, so
the already-supported inference path can be reached. Preserve both old failed
Jobs and submission guards. If the Session is gone, do not recreate it silently.
