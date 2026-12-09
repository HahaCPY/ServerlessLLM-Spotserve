#!/usr/bin/env python3
"""Add the narrow NIXL control hook to the exact passed single-core overlay."""

import argparse
import json
from pathlib import Path

from prepare_single_core_fence_overlay import prepare

EXPECTED_SINGLE_CORE = {
    "v1/engine/core.py": "e6e699d96a6a588b5ee0644f789cefd8ad4a47e9ad53fa44920af4a0c45354b8",
    "v1/engine/core_client.py": "ae1ecf4314dc8428ad8d1b80435624b97d6b89b39deffc36656497650076615d",
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    patch = Path(__file__).resolve().parents[1] / "sllm_store/vllm_patch/runtime_nixl_handoff.patch"
    print(json.dumps(prepare(args.source, args.destination, patch,
                             expected_sources=EXPECTED_SINGLE_CORE), indent=2))
