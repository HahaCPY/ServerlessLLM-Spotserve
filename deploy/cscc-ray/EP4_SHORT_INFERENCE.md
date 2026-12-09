# Four-GPU EP4 short-inference diagnostic

This is a direct-backend functional smoke, not F1/F2 or a performance result.
The original startup-only mode remains the default. The opt-in flag adds one
warmup and four sequential validation requests after successful engine startup.
No vLLM image rebuild, model configuration change, or original-results rewrite
is required. The existing r8 runtime patches are still required on every worker.

## Protocol and interpretation

Use the successful zero-request startup evidence at
`results/cscc_ep4_startup_probe_4gpu_20261111-095054`. The submit helper verifies
that its source configuration and 1800-second startup deadline have not changed.
Four distinct Ray workers are reserved; these need not be on one physical host.
TP=1, PP=1, DP=4, expert parallelism enabled, and all original backend settings
are retained. Current worker identities replace the historical allocation IDs.

Two synthetic tokenized prompt variants are each repeated/truncated to 512
tokens. The sequence is warmup A, then A/B/A/B, with concurrency one,
temperature zero, seed zero, and exactly 64 generated tokens (`ignore_eos=True`).
Each response must contain nonempty text, valid token IDs, the original prompt
IDs, and consistent 512/64/576 usage counts. Repeated-prompt equality is recorded
but is not a pass/fail condition. This does not establish semantic or numerical
correctness, HTTP/router behavior, recovery, elastic resizing, or formal
performance. The reported elapsed times are diagnostic observations only.

The old successful engine was shut down. This run must initialize a new engine.
The prior startup took approximately 17 minutes, mostly model loading; do not
interpret that single observation as a guaranteed duration or proven storage
bottleneck. Separate limits are 1200 seconds for GPU provisioning, the unchanged
1800 seconds for startup, 120 seconds per request, and 300 seconds for the whole
inference phase. Bootstrap, preflight and cleanup add overhead. Budget roughly
30–60 minutes including startup and potential provisioning, not a hard deadline.
The tool does not automatically retry failed generation or submission requests.

## Install once in the CSCC Workspace terminal

Alternatively, use WSL as the only command terminal: extract the supplied
archive into a fresh local directory and submit with `ray job submit
--working-dir <that-directory> --entrypoint-num-cpus 0 --entrypoint-num-gpus 0`.
Use `python3 -u deploy/cscc-ray/run_uploaded_ep4_short.py --startup-evidence-dir
/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ep4_startup_probe_4gpu_20261111-095054
--output-dir <new-shared-results-directory>` as the entrypoint. Set the same
four-GPU r8 headers and runtime environment as described below. Do not upload a
home directory, token file, or CA certificate as the working directory.
`wsl_ep4_client.py --headers` safely prompts for a token and emits JSON intended
only for shell command substitution into `RAY_JOB_HEADERS`; do not run that mode
uncaptured or paste its output. Its `--check` mode checks the local Ray/CA/header
configuration and makes one bounded request each to the public version and jobs
endpoints, with no retry. Stop unless it reports `WSL_PREFLIGHT: PASSED`.

The uploaded entrypoint checks existing destination files for conflicts, checks
and backs up the startup runner before applying its opt-in patch, installs only
the matching new helper files, runs 14 CPU tests, verifies the successful startup
evidence, and then executes the short-inference runner. It refuses differing
existing files and does not rebuild the image, submit a nested job, or change
the original experiment data. The remaining manual-install instructions are an
optional Workspace alternative, not an additional WSL requirement.

Upload the handoff archive into `/home/ps2026004/`, verify the checksum supplied
with it, and stop on any failed command. Extract with `tar --keep-old-files` so
existing handoff files are not silently overwritten. The archive contains only
new helper files, this document, tests, and a patch for the existing startup
runner; it does not replace the whole runner.

From `/home/ps2026004/ServerlessLLM-Spotserve`, run
`git apply --check deploy/cscc-ray/ep4_short_inference.patch`. If that succeeds,
back up `deploy/cscc-ray/run_ep4_startup_probe.py` into a fresh `mktemp -d`
directory, then apply the patch. If the check fails, stop and retain its output;
do not force application or overwrite the installed runner. The handoff assumes
the same original runner used for the successful startup. No `git pull` is
required.

Run CPU-only handoff tests before requesting GPUs:

```bash
python3 -m unittest discover -s tests/spotserve_test -p 'test_ep4_short_inference.py' -v
```

## Submit once

Use the Workspace terminal where the CA and shared home are available. A correct
idle four-GPU r8 session can be reused. Headers only select resources/image when
a new session is created; they do not resize an existing one. Do not run this
alongside another Ray job or formal controller. Do not end a session that hosts
someone else's work. If an existing session has the wrong GPU limit/image,
resolve that explicitly before submission.

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
export REQUESTS_CA_BUNDLE="$HOME/cscc-root-ca.pem"
export SSL_CERT_FILE="$REQUESTS_CA_BUNDLE"
export CSCC_EP4_SHORT_OUT="/home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ep4_short_inference_$(TZ=Asia/Taipei date +%Y%m%d-%H%M%S)"
python3 deploy/cscc-ray/submit_ep4_short_inference.py --submit --startup-evidence-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ep4_startup_probe_4gpu_20261111-095054 --output-dir "$CSCC_EP4_SHORT_OUT"
```

Enter the same verified CSCC API token at the hidden prompt. It is used only for
HTTPS requests, not saved or forwarded into the Ray runtime. The helper requests
four GPUs, `rtx-5090-preemptible-queue`, gang scheduling, and
`192.168.110.1:30003/p26000110/spotserve-moe-ray:2.58.0-vllm0.11.2-roce-r8-dp-names`.
TLS verification remains enabled. No Ray CLI is required in the Workspace.

Save the printed submission ID, output directory and sibling `.submission.json`
receipt. The receipt prevents resubmission even after an ambiguous POST timeout.
If any client request fails, preserve those details and stop; do not generate a
fresh output directory and retry. A submission timeout does not prove rejection.

## Read results without network or authentication

```bash
python3 deploy/cscc-ray/submit_ep4_short_inference.py --report --output-dir "$CSCC_EP4_SHORT_OUT"
```

This command may be repeated; it never submits or provisions resources. If no
state file exists yet, the job may still be pending; do not resubmit. A completed
success requires `status: short_inference_passed`, `requests_sent: 5`, one warmup
and four validation passes, and `cleanup_errors: []`. `short-inference-results.json`
records the actual generated text and IDs. A running/blocked result is not a
pass. On failure, inspect the saved evidence before choosing another experiment.

Cleanup is scoped to this diagnostic's owned actors and placement groups; it
does not end the managed Ray session. When finished, confirm that no other jobs
need the session before using the platform's End session button to release GPUs.

## Client-path conclusion

Workspace CA verification, the official Ray REST canary, job submission and
four-GPU startup have succeeded. This is a verified working path, not proof that
the original WSL timeout was repaired. WSL has not been retested under equivalent
conditions, and the original network/session timeout cause remains unresolved.
