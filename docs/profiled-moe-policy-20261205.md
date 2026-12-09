# Profiled MoE selection: CPU implementation, formal runtime still blocked

The baseline `spotserve_algorithm1` keeps its existing selection rule. The new
opt-in `spotserve_algorithm1_moe` keeps throughput feasibility as the first
constraint. Among candidates meeting arrival demand, it minimizes:

    measured_service_latency_ms + optional_queue_delay_ms
        + movement_weight * estimated_expert_movement_ms / amortization_requests

`transition_amortization_requests` must be an explicitly supplied positive
integer. No value is inferred from the formal request count or arrival window.
This is a modeling horizon, not evidence of how many requests will arrive.
The default movement weight is 1; an explicit finite nonnegative value is allowed.
The extension requires complete source-aware movement observations and finite
nonnegative estimated costs for every profiled candidate. Unknown costs stop
selection, including when the movement weight is zero. A verified unchanged
plan may carry a known zero cost. Cold-start timings do not supply movement cost.

If no candidate meets demand, maximum throughput remains the primary criterion;
amortized latency breaks throughput ties. The selected service latency is not
overwritten with the transition penalty. Queue delay and movement penalty are
reported separately. Placement-specific profiles, when supplied, continue to
provide recurring service latency; this change does not add a second recurring
communication penalty.

CPU fixtures demonstrate a decision changing when the extension is selected,
and the expected tradeoff changing with the explicit request horizon. These
synthetic inputs establish selection behavior only, not calibration or GPU speedup.

## Deployment boundary

The current formal runner still selects `spotserve_algorithm1` for all treatments.
This patch does not switch it to the extension. The formal runtime readiness
remains false. Before enabling the extension in F2, connect the current resident
ownership/placement observations and a labeled, calibrated movement-time estimate,
freeze the request horizon, and record the resolved per-treatment policy.

The serving adapter currently replaces the complete route pool, and the opt-in
resident transaction supports only a single EP1-to-EP2 transition. The formal
dual-EP2 workload needs a connected Qwen transition with target-owned KV receipt,
route publication and acknowledged source retirement over its affected instance
set. Changing readiness flags or bypassing these checks is insufficient.
The legacy native validator accepts only an EP1 source and an EP1 or specially
prepared EP2 target (`sllm/vllm_nixl_handoff.py:validate_core`). Separate opt-in
Qwen EP2 source and EP4 receiver modules also exist. The isolated
`run_qwen_kv_handoff_smoke.py` now composes those Qwen modules with a pinned,
Job-local core overlay and a receipt-bound source retirement controller. Its
native GPU result is pending. This is not the production router connection or
a formal-readiness override.

No CSCC session, profile collection or GPU job is required to install this patch.
Apply it only while no job is using the shared checkout. In the CSCC IDE terminal,
after uploading and extracting the patch archive to a separate directory:

```bash
cd /home/ps2026004/ServerlessLLM-Spotserve
git apply --check /path/to/extracted/planner-moe-policy.patch
```

If the check fails, retain the current source and diagnose the mismatch. Do not
force the patch or replace the entire source file. Before applying a successful
check, back up `sllm/spot/reparallelization.py`, then use `git apply` on the same
patch. Copy the included new test into `tests/spotserve_test/` only if that target
does not already exist. The test can run with the standard library:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest discover \
  -s tests/spotserve_test -p test_profiled_moe_selection.py -v
```

Installing this patch alone does not authorize a formal GPU submission.
