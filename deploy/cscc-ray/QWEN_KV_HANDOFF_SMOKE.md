# Qwen EP2 to EP4: one live-KV smoke

This Job performs one source cold load, a full peer-loaded target, and one active
request handoff. It captures the original computed prefix on EP2, waits for native
NIXL receive completion on EP4, obtains receipt-bound permits from both source
cores, observes owned source actor/worker retirement, then commits the target
and requires the requested output length to complete. EP2/EP4 logits need not
match. No uncalibrated numeric-equality gate or additional numerical control runs.

Six GPUs are required concurrently (two source, four target). A fresh gang
Session should request six. Worker registration waits indefinitely by default;
the PG-ready deadline remains 600 seconds. There is one submission and no
automatic retry. Persistent output retains the existing name
`qwen-peer-experiment-state.json`, plus `stages.csv` and weight/native evidence.

The r12 core source is reconstructed from the pinned vLLM commit and existing
patches and matches the user-returned SHA256. Two existing Qwen hooks plus the
smoke-specific source-release utility are compiled by an import overlay. This
affects only this Job's driver and Ray workers. Installed image files are not
written. Unknown or already imported cores stop execution; executed code hashes
are recorded separately from the installed source hash. All added imports are
included in the payload and checked before model loading.

Source retirement is distinct from source release permission. The controller
requires two matching permits, then independently observes owned native actor
and GPU-worker death. It never kills an unrelated actor or tears down the Session.
The target remains held before explicit commit. Failure cleanup remains receiver
first, using the exercised peer experiment's resource owner journals.

A passed smoke proves this isolated one-request path only. It does not publish
a serving route, operate the dual-instance production router, enable formal
readiness, test every EP3/EP4 transition, or collect F1/F2 performance samples.
The planner patch remains separately installed and is not used to choose this
fixed diagnostic topology. Formal integration still needs the affected instance
set, calibrated movement inputs and a declared amortization horizon.

The WSL submission helper is local-only unless its explicit submit flag is used.
Keep its durable submission record. A transport/log connection failure does not
authorize a second submit or removal of the submission guard.

Revision r2 splits source first-token preparation (120s inside the actor, 150s
driver RPC) from the unchanged 30s freeze/export/receive/retirement/commit grace.
An r1 GPU run passed full model-owned peer transfer but the combined preparation
and freeze RPC hit its outer 30s limit. This is not proof that freeze itself hung.
The new preparation stage and source progress messages distinguish these cases.
No KV lease exists while waiting for first tokens, and its safety duration is not
extended. CPU tests do not establish native CUDA handoff correctness.
