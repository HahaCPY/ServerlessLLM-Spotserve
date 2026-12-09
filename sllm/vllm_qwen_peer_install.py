"""Explicit vLLM worker-extension entrypoint for Qwen full-model peer loading.

Import this module in the approved frontend before engine creation and set
worker_extension_cls to this module's QwenPeerWorkerExtension. Resolving that
qualified name registers the loader in each native worker before model load.
Not imported by ordinary serving, the old r5, or formal-readiness evaluation.
"""

from sllm.vllm_qwen_peer_loader import (
    QwenPeerWorkerExtension, register_qwen_ep4_peer_loader,
)

register_qwen_ep4_peer_loader()
