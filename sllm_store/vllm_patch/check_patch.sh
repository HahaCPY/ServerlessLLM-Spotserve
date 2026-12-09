#!/bin/bash
# ---------------------------------------------------------------------------- #
#  serverlessllm                                                               #
#  copyright (c) serverlessllm team 2024                                       #
#                                                                              #
#  licensed under the apache license, version 2.0 (the "license");             #
#  you may not use this file except in compliance with the license.            #
#                                                                              #
#  you may obtain a copy of the license at                                     #
#                                                                              #
#                  http://www.apache.org/licenses/license-2.0                  #
#                                                                              #
#  unless required by applicable law or agreed to in writing, software         #
#  distributed under the license is distributed on an "as is" basis,           #
#  without warranties or conditions of any kind, either express or implied.    #
#  see the license for the specific language governing permissions and         #
#  limitations under the license.                                              #
# ---------------------------------------------------------------------------- #
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")"; pwd)
PATCH_FILES=(
    "$SCRIPT_DIR/sllm_load.patch"
    "$SCRIPT_DIR/runtime_kv_metadata.patch"
    "$SCRIPT_DIR/runtime_kv_restore.patch"
    "$SCRIPT_DIR/runtime_moe_metadata.patch"
    "$SCRIPT_DIR/runtime_sparse_a2a.patch"
    "$SCRIPT_DIR/runtime_elastic_ep.patch"
    "$SCRIPT_DIR/runtime_ray_dp_placement.patch"
    "$SCRIPT_DIR/runtime_ray_dp_unique_names.patch"
    "$SCRIPT_DIR/runtime_model_context_inventory.patch"
    "$SCRIPT_DIR/runtime_retained_ep_staging.patch"
    "$SCRIPT_DIR/runtime_context_fence.patch"
    "$SCRIPT_DIR/runtime_frozen_weight_stage.patch"
    "$SCRIPT_DIR/runtime_qwen4_source.patch"
    "$SCRIPT_DIR/runtime_qwen4_target.patch"
)

VLLM_PATH_OUTPUT=$(python -c "import vllm; import os; print(os.path.dirname(os.path.abspath(vllm.__file__)))" 2>/dev/null)
VLLM_PATH=$(echo "$VLLM_PATH_OUTPUT" | tail -n 1)

# Sanity check the path
echo "Detected VLLM_PATH: '$VLLM_PATH'"
if [ ! -d "$VLLM_PATH" ]; then
    echo "Error: Detected VLLM_PATH is not a valid directory: '$VLLM_PATH'"
    echo "Full output from python command was:"
    echo "$VLLM_PATH_OUTPUT"
    exit 1
fi

for PATCH_FILE in "${PATCH_FILES[@]}"; do
    if [ ! -f "$PATCH_FILE" ]; then
        echo "File does not exist: $PATCH_FILE"
        exit 1
    fi
    if patch -p2 --dry-run -d "$VLLM_PATH" < "$PATCH_FILE" > /dev/null 2>&1; then
        echo "$(basename "$PATCH_FILE") is not applied"
    elif patch -R -p2 --dry-run -d "$VLLM_PATH" < "$PATCH_FILE" > /dev/null 2>&1; then
        echo "$(basename "$PATCH_FILE") has been applied"
    elif [[ "$(basename "$PATCH_FILE")" == "runtime_kv_metadata.patch" ]] &&
        grep -q "def get_request_kv_metadata" "$VLLM_PATH/v1/engine/async_llm.py" &&
        grep -q "def get_all_request_kv_metadata" "$VLLM_PATH/v1/engine/async_llm.py" &&
        grep -q "def supports_state_restore" "$VLLM_PATH/v1/engine/async_llm.py"; then
        # runtime_kv_restore.patch intentionally touches the same async/core
        # hunks, so a strict reverse dry-run of metadata can fail even though
        # both patches are present.  Check the exported runtime markers in
        # that overlap case instead of reporting a false incompatibility.
        echo "$(basename "$PATCH_FILE") has been applied (overlap markers)"
    elif [[ "$(basename "$PATCH_FILE")" == "runtime_kv_restore.patch" ]] &&
        grep -q "async def export_inference_state" \
            "$VLLM_PATH/v1/engine/async_llm.py" &&
        grep -q "def restore_inference_state" \
            "$VLLM_PATH/v1/engine/async_llm.py" &&
        grep -q "def export_active_request" \
            "$VLLM_PATH/distributed/kv_transfer/kv_connector/v1/nixl_connector.py"; then
        # runtime_moe_metadata.patch extends engine/core.py after the restore
        # patch, which can make a strict reverse dry-run fail even though the
        # restore hooks are installed. Verify the public hook markers instead.
        echo "$(basename "$PATCH_FILE") has been applied (overlap markers)"
    else
        echo "$(basename "$PATCH_FILE") is incompatible with the installed vLLM"
        exit 1
    fi
done

# Guard against the deployment regression this smoke check is intended to
# catch: old revisions assigned a field that is absent on deployed Request
# objects, and accidentally advertised cross-node restore support.
if grep -qE '^\+.*request\.kv_transfer_params\s*=' \
    "$SCRIPT_DIR/runtime_kv_restore.patch"; then
    echo "runtime_kv_restore.patch writes Request.kv_transfer_params directly" >&2
    exit 1
fi
if ! grep -q '"can_restore_cross_node": False' \
    "$SCRIPT_DIR/runtime_kv_restore.patch"; then
    echo "runtime_kv_restore.patch must keep cross-node restore disabled" >&2
    exit 1
fi

if [[ "${SPOTSERVE_REQUIRE_MOE_ROUTE_INSTRUMENTATION:-0}" == "1" ||
    "${SPOTSERVE_REQUIRE_EXPERT_PLACEMENT_RUNTIME_HOOKS:-0}" == "1" ||
    "${SPOTSERVE_REQUIRE_ALL_TO_ALL_INSTRUMENTATION:-0}" == "1" ]]; then
    MISSING_MOE_MARKERS=()
    if [[ ! -f "$VLLM_PATH/spotserve_moe.py" ]] ||
        ! grep -q "def record_moe_routing" "$VLLM_PATH/spotserve_moe.py"; then
        MISSING_MOE_MARKERS+=("vllm.spotserve_moe")
    fi
    if [[ -f "$VLLM_PATH/spotserve_moe.py" ]] &&
        ! grep -q "def inspect_runtime_expert_placement" \
            "$VLLM_PATH/spotserve_moe.py"; then
        MISSING_MOE_MARKERS+=("vllm.spotserve_moe.inspect_runtime_expert_placement")
    fi
    if [[ -f "$VLLM_PATH/spotserve_moe.py" ]] &&
        ! python -m py_compile "$VLLM_PATH/spotserve_moe.py"; then
        MISSING_MOE_MARKERS+=("vllm.spotserve_moe.py_compile")
    fi
    if ! grep -q "record_moe_routing(" \
        "$VLLM_PATH/model_executor/layers/fused_moe/fused_moe_modular_method.py"; then
        MISSING_MOE_MARKERS+=("fused_moe_modular_method.record_moe_routing")
    fi
    if ! grep -q "record_moe_routing(" \
        "$VLLM_PATH/model_executor/layers/fused_moe/unquantized_fused_moe_method.py"; then
        MISSING_MOE_MARKERS+=("unquantized_fused_moe_method.record_moe_routing")
    fi
    if ! grep -q "moe_request_context(req_ids, num_scheduled_tokens_np)" \
        "$VLLM_PATH/v1/worker/gpu_model_runner.py"; then
        MISSING_MOE_MARKERS+=("gpu_model_runner.moe_request_context")
    fi
    if [[ "${SPOTSERVE_REQUIRE_ALL_TO_ALL_INSTRUMENTATION:-0}" == "1" ]] &&
        ! grep -q "record_all_to_all_collective" \
            "$VLLM_PATH/distributed/device_communicators/cuda_communicator.py"; then
        MISSING_MOE_MARKERS+=("cuda_communicator.record_all_to_all_collective")
    fi
    if ! grep -q "def get_request_moe_metadata" \
        "$VLLM_PATH/v1/worker/worker_base.py"; then
        MISSING_MOE_MARKERS+=("worker_base.get_request_moe_metadata")
    fi
    if ! grep -q "def apply_expert_placement_plan" \
        "$VLLM_PATH/v1/engine/async_llm.py"; then
        MISSING_MOE_MARKERS+=("async_llm.apply_expert_placement_plan")
    fi
    if ! grep -q "def verify_expert_placement_plan" \
        "$VLLM_PATH/v1/engine/async_llm.py"; then
        MISSING_MOE_MARKERS+=("async_llm.verify_expert_placement_plan")
    fi
    if ! grep -q "def _spotserve_call_placement_hook_all_dp_engines" \
        "$VLLM_PATH/v1/engine/async_llm.py"; then
        MISSING_MOE_MARKERS+=("async_llm.all_dp_engine_placement_hook")
    fi
    if ! grep -q '"prepare_expert_placement_plan"' \
        "$VLLM_PATH/v1/engine/async_llm.py"; then
        MISSING_MOE_MARKERS+=("async_llm.all_dp_engine_preflight")
    fi
    if ! grep -q "def prepare_expert_placement_plan" \
        "$VLLM_PATH/v1/engine/core.py"; then
        MISSING_MOE_MARKERS+=("engine_core.prepare_expert_placement_plan")
    fi
    if ! grep -q "def apply_expert_placement_plan" \
        "$VLLM_PATH/v1/worker/worker_base.py"; then
        MISSING_MOE_MARKERS+=("worker_base.apply_expert_placement_plan")
    fi
    if ! grep -q "def verify_expert_placement_plan" \
        "$VLLM_PATH/v1/worker/worker_base.py"; then
        MISSING_MOE_MARKERS+=("worker_base.verify_expert_placement_plan")
    fi
    if ! grep -q "def _spotserve_runtime_expert_placement_snapshot" \
        "$VLLM_PATH/v1/worker/worker_base.py"; then
        MISSING_MOE_MARKERS+=("worker_base.runtime_expert_placement_snapshot")
    fi
    if [[ "${#MISSING_MOE_MARKERS[@]}" -gt 0 ]]; then
        echo "Missing patched vLLM MoE/placement markers: ${MISSING_MOE_MARKERS[*]}" >&2
        exit 1
    fi
fi

if ! grep -q '"spotserve_sparse"' "$VLLM_PATH/envs.py" ||
    ! grep -q "SpotServeSparsePrepareAndFinalize" \
        "$VLLM_PATH/model_executor/layers/fused_moe/all2all_utils.py"; then
    echo "Missing patched vLLM SpotServe sparse A2A backend" >&2
    exit 1
fi
if ! grep -q "falling back to ray.nodes()" \
    "$VLLM_PATH/v1/engine/utils.py"; then
    echo "Missing patched vLLM elastic EP Ray node fallback" >&2
    exit 1
fi
if ! grep -q '"VLLM_RAY_DP_PLACEMENT_NODE_IPS"' "$VLLM_PATH/envs.py" ||
    ! grep -q "placement_node_ips =" "$VLLM_PATH/v1/engine/utils.py"; then
    echo "Missing patched vLLM reserved-worker Ray DP placement" >&2
    exit 1
fi
if ! grep -Fq 'name=f"dp_rank_{len(placement_groups)}_{uuid.uuid4().hex}"' \
    "$VLLM_PATH/v1/engine/utils.py" ||
    ! grep -Fq 'name=f"dp_rank_{rank}_{uuid.uuid4().hex}"' \
    "$VLLM_PATH/v1/engine/utils.py"; then
    echo "Missing patched vLLM unique Ray DP placement-group names" >&2
    exit 1
fi
