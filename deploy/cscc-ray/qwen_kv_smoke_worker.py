"""Explicit worker extension, registered before native peer-model loading."""

from qwen_peer_experiment_worker import PeerExperimentWorker
from sllm.vllm_qwen_peer_loader import register_qwen_ep4_peer_loader

register_qwen_ep4_peer_loader()


class KVWorker(PeerExperimentWorker):
    def qwen_ep4_KV_inventory(self, transaction_id):
        from sllm.vllm_qwen4_target import collect_target_inventory
        return collect_target_inventory(self, transaction_id)
