# One EP4 checkpoint-load control of r2 numeric regression

Reference Job: `qwen-peer-EP2-EP4-r2-20261203T032705Z-32222`.

The saved experiment completed full-model peer loading and all four live weight
receipts. EP2 and EP4 were each repeatable; the two cross-EP comparisons failed
the original rtol=.02 / atol=.002 gate. Prompt failed 78,886 / 151,936 logits;
continuation16 failed 80,895 / 151,936. The chosen tokens still matched. All six
native GPU Actors were observed DEAD. This is not formal F1/F2 success.

## Only one new native model load

- Four GPUs, one fresh EP4 safetensors checkpoint load, zero new EP2 engines,
  zero NIXL transfers, four next-token captures (two original prefixes x two).
- Replay the exact saved Source prefix/history token IDs, not regenerated text
  or a new continuation. Validate all old measurement identities before demand.
- Reuse the immutable r2 base engine arguments, reviewed startup dependency
  closure, Image source gate, real GPU topology and BF16 export implementation.
  The intentional change is the loading method and its registration entrypoint.
- Preserve original tolerances and comparison direction. No automatic retries,
  no setting formal_ready or retuning a gate after observing these numbers.
- Registration waits without a default deadline; PG ready deadline remains
  600 seconds after four eligible workers register. Initial reservation is
  removed only after probe death, before native engine GPU demand.
- Native cleanup must observe the exact four Actor IDs/node IDs DEAD and owned
  PG removal. Startup failure before native identities return remains cleanup
  unconfirmed rather than claiming absent names prove GPU worker death.

The control archive contains every r2 archive member byte-for-byte unchanged;
`cold-control-manifest.json` additionally hashes the old manifest and new files.
No Image files, loader, Source publication or formal-serving code is modified.

## Interpretation

If cold EP4 agrees with saved peer EP4 but not saved EP2, the cross-EP difference
is reproduced without the peer loader. This supports an EP/configuration-path
explanation, but does not prove a particular BF16 reduction or kernel cause.
If cold EP4 disagrees with peer EP4, the loader remains a hypothesis; do not
automatically label NIXL corrupt, since these are separate runs with hardware
identity / process state not held constant. A cold repeat failure is unresolved.
Classification is measurement, not an independent model correctness verdict.

## Output and submission

Persistent directory: `/home/ps2026004/ServerlessLLM-Spotserve/results/<new-job-id>`.

- `qwen-ep4-cold-control-state.json`, `stages.csv`
- `cold-control-comparisons.json`: old EP2/cold EP4, cold repeats, saved peer EP4 /
  cold EP4 for both repeats and both cases
- `cold/inference.json`, four `cold/<case>-r<repeat>.json` raw full-vocab captures
- `cold/engine-arguments.json`, native ownership manifest, exact cleanup evidence
- Historical Source/Target inference + state SHA256, without overwriting them

The exported WSL helper defaults to LOCAL ONLY. It requires four-GPU/Gang/
queue/Image/auth/CA configuration. Only `--create-or-connect-and-submit` authorizes
one potentially Session-creating HTTP check and one CLI submit, with an exclusive
durable guard before any HTTP. Never delete the guard or automatically resubmit.
No Session or Job has been created by packaging, CPU tests or dry-run.
