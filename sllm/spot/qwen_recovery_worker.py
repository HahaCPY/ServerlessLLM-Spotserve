"""Importable serving worker extension; no dependency on smoke driver modules."""

from sllm.vllm_qwen_peer_loader import QwenPeerWorkerExtension, register_qwen_ep4_peer_loader

register_qwen_ep4_peer_loader()


class QwenRecoveryWorker(QwenPeerWorkerExtension):
    pass
