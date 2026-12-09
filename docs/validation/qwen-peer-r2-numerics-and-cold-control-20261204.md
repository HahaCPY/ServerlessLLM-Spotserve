# r2 numeric failure: evidence and one four-GPU cold control

## User-provided actual r2 evidence (not local GPU execution)

Job `qwen-peer-EP2-EP4-r2-20261203T032705Z-32222` completed Source EP2
checkpoint load/inference, full-model publication, native Target EP4 peer model
load and all four live weight receipt checks. The full model transfer flag is
true. It then captured EP4 logits and failed the original numeric regression
gate outside the timed native inference RPC, not a load/communication timeout.

The user supplied the state/traceback and all six comparison summaries via chat
attachments, then computed failing-element counts on the persisted raw logits.
The agent has NOT directly fetched the remote complete raw vectors or CSVs.

| Case | EP2 repeat max delta | EP4 repeat max delta | EP2/EP4 max delta | EP2/EP4 mean absolute delta | Failing logits / 151,936 |
| --- | ---: | ---: | ---: | ---: | ---: |
| prompt | 0 | 0 | .40625 | .0488784854 | 78,886 |
| continuation16 | 0 | 0 | .5 | .0543129959 | 80,895 |

Chosen tokens agree (prompt 12020, continuation16 432). Prompt top5 ordering
agrees; continuation16 swaps third/fourth order and top1 margin is .5 vs .375.
These observations neither establish normal BF16 rounding nor prove transport
or tensor mapping corruption. The preregistered rtol=.02/atol=.002 gate really
failed; a matching greedy token alone does not override that policy.

The previous r1 parameter guard obstacle is no longer blocking execution. This
sample does not support within-configuration repeat instability: each full
151,936-element repeat vector matched exactly for both prefixes. Remaining
hypotheses include EP/configuration arithmetic paths and peer-load semantic or
runtime-state differences, not just a transport byte error.

Cleanup: all four actual Target and both actual Source GPU Actors were observed
DEAD, owned native groups absent/removed, Frontends and CPU keepers dead;
cleanup_confirmed=true, cleanup_unconfirmed=false, cleanup_errors=[]. The final
Source preservation audit was skipped after the numeric failure, so its false
flag is not evidence of Source corruption. Cleanup does not release Session
quota or prove trusted physical host topology. formal_ready remains false.

Selected broad stage wall times: Source cold load 95.802s; Source inference
71.261s; publication 20.113s; Target peer model load 146.174s; receipt checking
17.439s; EP4 inference 33.805s; cleanup .747s. These are not pure network/kernel
times, formal F1/F2 latency or serving TTFT.

## Smallest causal control prepared, NOT submitted

One native checkpoint-loaded EP4 engine, four GPUs, exact saved prefixes, two
repeats each. No new EP2, peer transfer, single-Expert smoke, kernel canary,
Image patch or tolerance change. Compare cold EP4 to saved peer EP4 and saved
Source EP2. Matching cold/peer with reproduced EP2/EP4 difference supports a
configuration-associated difference independent of peer loading; it does not
identify a specific kernel or exclude cross-run hardware effects.

New isolated modules are `qwen_ep4_cold_control.py` and
`run_qwen_ep4_cold_control.py`; packaging script mechanically specializes the
already-tested submission helper to four GPUs and an independent durable guard.
The entire old r2 archive is included byte-for-byte unchanged, with a separate
control manifest hashing every old and new member. Existing runner/transport/
serving/formal source was not modified for this diagnostic.

## CPU verification actually executed

Initial unit test fixture used SimpleNamespace where a real ColdFrontend
subclass instance was needed for Python super(); the fixture was corrected, not
the runtime inference configuration. The system Python lacks torch, so one
existing peer-boundary test failed to import it. The combined suite was then
run in the existing torch-capable vLLM virtual environment, GPU visibility off:

```text
env CUDA_VISIBLE_DEVICES= \
 PYTHONPATH=tests/spotserve_test:deploy/cscc-ray:scripts \
 ../vllm/.venv/bin/python -B -m unittest \
 test_qwen_ep4_cold_control test_qwen_peer_experiment test_qwen_peer_submit

Ran 49 tests in 2.252s
OK
```

19 new control tests + 30 existing peer/controller/submission tests; no skips in
this run. This checks policy/identity, preserved r2 members, raw-logit comparison
classification, native argument parity, four-worker unbounded registration /
independent 600s PG timeout, exact cleanup identity requirement, local-only
default, exclusive guard before fake HTTP, one fake CLI submit, conflict/changed
Session failure. Fake runtime/HTTP/CLI tests are not native Ray/CUDA evidence.

The extracted final-content payload passed SHA/manifest checks and dry-run in a
fresh `python -S -B` process without importing torch/ray/vllm/nixl. All payload
Python files passed Python 3.11 AST parsing. `git diff --check` passed.

## Immutable new artifacts

- `/work/containers/s112060021/qwen-ep4-cold-control-20261204-r1.tar.gz`
  SHA256 `4453348c634f3446e3e10097453b7f7dd66632ff821dc2593d50bf8989086b4a`.
- `/work/containers/s112060021/submit-qwen-ep4-cold-control-20261204-r1.py`
  SHA256 `28ce678eba098b2c5a19c1d7cad85e14ebaab0410c957a848a36ebc26a305e5a`.

52 regular archive members; old r2 archive SHA remains
`31474f2797a656b4b9372aa67ae88c0357aa405833a37db0eb0edf988028d5ff`.
No prior artifacts or user submission guards were overwritten/deleted. No CSCC
HTTP, Session, model load or Job was performed locally. Actual cold EP4 results
remain UNVERIFIED. A completed control Job still does not mean formal F1/F2 is
ready, regardless of its measurement classification.
