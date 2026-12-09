# Recover the confirmed `name` / `run_name` profiling failure

This is a script-only repair. Keep the verified r8 vLLM image. Do not rebuild
the image, delete the failed experiment, or use `--force-profile` merely to
repair this parsing error. EP4's separate benchmark execution failure remains
unresolved and is not converted to a success by this tool.

The original job `formal-f1-f2-r8-20261108-224120` has been reported FAILED with
exit code 2. Its smoke passed. EP2 and EP3 each have four completed profile runs
whose summary, request counts, token lengths, EP audit flags, and decode slope
passed an initial read-only check. The recovery command performs additional
config/hardware/prompt hash and run identity checks before proposing changes.
Local tests use synthetic files only; they do not establish that the real
recovery has already been applied on CSCC.

## Install the small repair package

Upload the supplied tar.gz to `/home/ps2026004/`. Check the SHA256 supplied in
the handoff before extracting it. The package contains this guide, the small
patch, the recovery tool, and its CPU tests. It does not overwrite the main
experiment driver, models, or results during extraction.

In the CSCC Workspace terminal (not WSL):

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
tar -xzf /home/ps2026004/cscc-profile-pairing-recovery-20261109-r1.tar.gz -C /home/ps2026004/ServerlessLLM-Spotserve
```

Back up the driver before applying the patch. Dry-run and apply must both
succeed; if either fails, stop and preserve its output. Do not repeat blindly
or overwrite the entire driver with a different snapshot.

```bash
CSCC_PROFILE_FIX_BACKUP=$(mktemp -d /home/ps2026004/profile-pairing-code-backup.XXXXXX)
cp -p scripts/run_k8s_moe_f1_f2.py "$CSCC_PROFILE_FIX_BACKUP/"
printf 'Driver backup: %s\n' "$CSCC_PROFILE_FIX_BACKUP"
patch --batch --fuzz=0 --forward --dry-run -p1 < deploy/cscc-ray/profile_run_name_fix.patch
```

Only after a successful dry-run:

```bash
patch --batch --fuzz=0 --forward -p1 < deploy/cscc-ray/profile_run_name_fix.patch
python3 -m unittest discover -s tests/spotserve_test -p 'test_profile*.py' -v
```

If the Workspace does not have the `patch` executable, the backup is still
usable and no source modification has occurred when the preceding dry-run
stopped at `patch: command not found`. No image rebuild or package installation
is required if Git is available. Use this alternative instead of the two
`patch` commands, not in addition to a successful application:

```bash
command -v git
git apply --check deploy/cscc-ray/profile_run_name_fix.patch
git apply deploy/cscc-ray/profile_run_name_fix.patch
python3 -m unittest discover -s tests/spotserve_test -p 'test_profile*.py' -v
```

Stop if either the availability check or `git apply --check` fails. Do not
force-apply, reset, stage, or overwrite other working-tree changes. The Git
alternative has been checked against a temporary pre-fix source copy and
reproduces the same two-line correction byte-for-byte.

## Revalidate without changing results

```bash
python3 deploy/cscc-ray/recover_profile_pairing.py \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261108-224120/formal_f1_f2_r3_r8
```

Expected: `validated_not_applied`, `gpu_runs: 0`, EP2 and EP3 in
`eligible_profiles`, EP4 in `skipped` with `not_a_pairing_failure_left_unchanged`.
Any failed check exits 2. Do not bypass it or manually mark a profile passed.

## Apply after inspecting the read-only report

This optional command is intentionally separate. It is not needed to inspect
the report. Confirm no other job is using the same output directory first.

```bash
python3 deploy/cscc-ray/recover_profile_pairing.py \
  --output-dir /home/ps2026004/ServerlessLLM-Spotserve/results/cscc_ray_20261108-224120/formal_f1_f2_r3_r8 \
  --apply
```

Before replacing any eligible profile, the command saves byte-for-byte original
files and proposed replacements under
`<output-dir>/profile-pairing-recovery/attempt-*/`. A recovery manifest records
input SHA256 hashes and per-profile application progress. Each replacement uses
the driver's atomic JSON write. A filesystem failure may leave only some
profiles replaced; inspect `apply_interrupted` and `applied_profiles` in that
manifest instead of assuming multi-file atomicity or rerunning blindly.

The command does not touch request logs, summaries, config, preflight files,
wrapper state, formal state, ledgers, or unrelated failures. The wrapper remains
blocked until a later legitimate resumed execution passes its remaining gates.

## Before any GPU resume

Do not infer full-system correctness from profile recovery. EP4's exit-2 cause
still needs evidence, and the intended candidate set must not be silently
changed. Saved worker placements must also be checked against the live session:
the profile input hash includes worker node IDs/IPs, so profiles must not be
blindly reused after worker replacement or a new Ray session. Smoke evidence,
live-KV core-probe, planner capability, trace calibration, and the complete
formal matrix retain their normal gates. No automatic Ray submission or
experiment rerun is performed by this package.
