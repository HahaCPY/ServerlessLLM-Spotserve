# Detached Expert kernel source audit ONLY

This is NOT a GPU Canary package. It contains no Job submit or kernel execution
entrypoint, no torch/Ray/vLLM/NIXL runtime imports, model loads or HTTP requests.
It reads distribution metadata and three installed vLLM source files only.

Use in an ALREADY EXISTING Ray Image terminal, NOT the torch/vLLM-free Workspace
IDE or WSL. Do not create a Session/Job merely to run this audit. If no Image
terminal exists, retain this artifact for the next separately approved test.

After extracting into a separate directory, verify the manifest:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('payload-manifest.json').read_text())
for name, expected in manifest['sha256'].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
print('AUDIT_PAYLOAD_SHA256: OK')
PY
python3 inspect_qwen_candidate_kernel.py
```

Success is `passed_pinned_kernel_source_only`, with source_origin
`installed_distribution_files`, vllm_version `0.11.2`, and exact pins for
fused_moe.py, config.py and moe_align_block_size.py. Failure blocks future
kernel use; do not edit the expected hashes to pass. Explicit --vllm-root is an
offline CPU source-fixture mode, NEVER installed-runtime proof.

The new development helper qwen_candidate_kernel_probe.py is NOT included here
and is not wired into the frozen r3 Runner. This source report cannot prove
Triton/CUDA ABI, native Expert computation, active model rebinding, full Qwen
inference, cross-host placement or formal readiness. It is not a complete
Image fingerprint. formal_ready remains false.
