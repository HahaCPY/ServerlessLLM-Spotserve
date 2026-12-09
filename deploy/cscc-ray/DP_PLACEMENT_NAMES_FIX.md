# r8: isolate vLLM Ray DP placement-group names

## Confirmed failure

The r6 CSCC deployment passed the eight-worker reserved-placement marker check,
but two EP2 instances failed to coexist in the `sllm` Ray namespace. The server
log reports `name 'dp_rank_0' already exists`. vLLM 0.11.2 uses rank-only names
for both initial DP placement groups and elastic additions.

## Change and scope

`runtime_ray_dp_unique_names.patch` imports `uuid` and appends a fresh UUID to
each group's existing rank label in both creation paths. Placement bundles,
worker selection, DP/EP sizes, policies and workloads are unchanged. Existing
vLLM cleanup continues to remove groups by their stored handles; the patch does
not look up or delete another engine's group by name.

`check_dp_placement_names.py` extracts the actual installed vLLM allocation and
cleanup methods by AST and runs them against a mock Ray resource/name registry.
It exercises two EP2 engines, reserved-worker selection, two elastic additions,
rank reuse after scale-down, startup retry, and owner-only cleanup. It neither
starts Ray nor imports a model or CUDA. Passing this check is not a claim that
GPU inference, cross-worker communication, KV recovery or F1/F2 has passed.

## Build

The incremental Dockerfile starts from the existing project-owned r6 RoCE image.
It applies only the new naming patch and updates the patch verification tools;
it does not reinstall Ray, PyTorch, CUDA, vLLM or RDMA dependencies. The ordinary
full Dockerfile also applies the new patch and runs the regression check.

From the repository containing these changes:

```bash
python3 scripts/package_cscc_ray_image.py --dockerfile deploy/cscc-ray/Dockerfile.dp-names-fix --output dist/spotserve-cscc-ray-r8-dp-names-20261108.tar.gz
```

Upload this archive to project P26000110's Builds tab. Suggested image name:
`spotserve-moe-ray`; new tag: `2.58.0-vllm0.11.2-roce-r8-dp-names`. Never overwrite
the r6 tag. Save the build log, resolved base-image digest and new image digest.
If the build fails, inspect that failure before retrying; do not bypass checks.

The incremental patch uses `--fuzz=0` and fails closed if the r6 base source is
different from the tested patch context. Successful build output must include
the CPU check's `status: passed` and scope
`real_vllm_methods_with_mocked_ray_no_gpu`.

## Deployment

Stop only the known failed formal Job if it is still retrying. A running Ray
session keeps its initial image: first confirm no other needed Jobs remain,
then end that session and set `X-CSCC-Image` to the new successful image's exact
reference. Keep the working queue, eight-GPU and gang settings. Do not rerun a
login/use helper after changing the image without checking whether it resets
the header.

Before GPU/model work, run this check in the new image:

```bash
python /app/deploy/cscc-ray/check_dp_placement_names.py
```

An eight-worker verification must also check the new UUID naming expressions,
not just `VLLM_RAY_DP_PLACEMENT_NODE_IPS`; the latter already passes in r6.
Then run the two-EP2 smoke and only proceed through the existing gated pipeline
if it passes. Use a new output directory and retain prior failure evidence.

## Local tests

No pytest installation is required:

```bash
python3 -m unittest discover -s tests/spotserve_test -p test_dp_placement_names.py -v
```

The actual-method positive/negative tests additionally accept
`SPOTSERVE_VLLM_TEST_UTILS_SOURCE` (fully patched source) and
`SPOTSERVE_VLLM_R6_UTILS_SOURCE` (source before the naming patch). They skip when
these external test inputs are absent. This release was tested against official
vLLM v0.11.2 with the repository's complete patch sequence applied in order.

The container build and real CSCC smoke remain pending; no GPU benchmark was
rerun as part of the local patch validation.
