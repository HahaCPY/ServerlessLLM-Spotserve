# Qwen EP2 load/inference baseline preparation — 2026-11-28 Asia/Taipei

## Evidence available

- User-supplied r6 result `weight-node8-r6-20261127-203846-19049` reports
  `passed_tiny_native_weight_stage_only`, all seven synthetic weight checks true,
  eight actor deaths observed, and owned PG removal acknowledged. Cross-host
  remains blocked. The earlier job `...163938-14776` did not pass registration.
- User-supplied metadata report at
  `/home/ps2026004/ServerlessLLM-Spotserve/results/qwen-preflight.CFUsyx/metadata/report.json`
  reports `metadata_preflight_only`, signature
  `830c99a6edf897bda497d591745e1b3aa5fa54f781def7986ccf6375e81faa19`.
  Qwen1.5-MoE-A2.7B-Chat has 24 layers, 60 routed experts per layer, BF16,
  4,659 indexed tensors in eight shards, and 28,631,568,384 tensor bytes.
  Only metadata/headers were read; tensor values have not been authenticated.
- The user reports no current Ray Session. Workspace hostname is
  `ide-u26000102-vscode`; its Python lacks torch/ray/vllm/nixl. This is not
  evidence of the GPU image's installed packages.

## Implemented locally

New files, without edits to r6, NIXL, expert placement or formal serving:

- `deploy/cscc-ray/run_qwen_ep2_baseline.py`: independent EP2-only entrypoint.
  Reuses the fixed-history runner's actual model load and measurement methods.
  Revalidates saved metadata, checks Head identity and conflicts, probes worker
  topology/checkpoint/CPU capacity/shared storage, loads one real EP2 model,
  checks engine topology before/after inference and saves repeatability evidence.
- `deploy/cscc-ray/qwen_ep2_baseline_runtime.py`: unbounded-by-default worker
  registration with explicit optional cap, separate 600-second PG deadline,
  fresh-node checks, pending-RPC snapshots and confirmed actor/PG cleanup.
- `scripts/package_qwen_ep2_baseline.py`: exclusive isolated archive builder,
  manifest with per-file SHA-256 and no model/image build/submission.
- `deploy/cscc-ray/QWEN_EP2_BASELINE.md`: scope, resources, candidate command,
  outputs and stopping behavior. Included as payload README.
- `tests/spotserve_test/test_qwen_ep2_baseline.py`: CPU tests with Fake Ray.

The initial two-bundle STRICT_SPREAD PG is removed before native vLLM per-rank
groups are created. This is not the r6 synthetic single-PG execution: native
vLLM needs its own engine groups. Peak demand stays two GPUs; no overlapping
initial/engine GPU reservations are permitted. Two CPU-only keepers bridge the
handoff; they do not guarantee platform Session persistence.

The new success label certifies completed load and repeatable chosen tokens
for two fixed prefixes only. Full finite raw logits are retained for analysis;
there is no arbitrary numerical tolerance or reference-model equivalence claim.

## CPU verification

Executed with Python 3.13 and stdlib unittest (pytest not installed):

| Test module under `tests/spotserve_test/` | Passed | Skipped |
| --- | ---: | ---: |
| `test_qwen_ep2_baseline.py` | 28 | 0 |
| `test_qwen_numerics_preflight.py` | 20 | 0 |
| `test_qwen_fixed_history_runner.py` | 28 | 0 |
| `test_qwen8_weight_node_canary.py` | 21 | 1 |
| `test_weight_node_diagnostics.py` | 19 | 0 |
| Total | 116 | 1 |

The skipped case needs CPU PyTorch, which is absent locally. All GPU actors,
native model loads, logits and session failures in these tests are simulated.
The archive is also extracted and its entrypoint dry-run executed with Python
site packages disabled, checking that all uploaded import dependencies exist.

## Remaining gates and deployment boundary

Prepared archive:
`/work/containers/s112060021/qwen-real-ep2-baseline-20261128-r1.tar.gz`

SHA-256:
`26a1eb01d6bba6fb2501479dc785b189f9a127893d37b62c70eb183d759da660`

The actual archive's per-file hashes and dependency-free dry-run passed.
The r6 archive SHA remains
`b1541944b24e02f27a3ebe0a136182f90aa0af561a157bccab7b92bfb8d150c3`;
its runner, diagnostics and topology helper still match the r6 manifest.

No Session was created and no GPU Job was submitted. Actual image compatibility,
two-GPU model memory headroom, real checkpoint loading, logits, inference and
resource cleanup are not yet GPU-verified for this entrypoint.

Next: download/hash-check/extract to a fresh persistent directory, dry-run the
entrypoint on Workspace, then obtain approval for a new at-most-two-GPU Session.
Inspect approved Session/Head identity and competing jobs before one submission.
Use the private-registry r12 joint-probe image only after confirming its runtime
patch checks. A pull failure is an environment failure, not a migration result.

After this baseline passes, real loaded-tensor inventory, checkpoint-to-runtime
packing/expert maps, bounded GPU-to-GPU transfer with content digests, source
pin preservation, candidate forward/rebinding, rollback, KV and EP transition
correctness remain to be connected and validated. Physical-host attestations
remain necessary for cross-host claims. `formal_ready` remains false.
