"""Explicit target-worker entrypoint: register peer loader before native load."""

from qwen_peer_experiment_worker import PeerExperimentWorker
from sllm.vllm_qwen_peer_loader import register_qwen_ep4_peer_loader

register_qwen_ep4_peer_loader()
