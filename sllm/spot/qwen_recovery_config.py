"""Explicit native serving configuration; never silently changes formal treatments."""

from pathlib import Path

from sllm.spot.model_context import ModelContextError


def configure(config):
    policy = config.get("spotserve_qwen_recovery")
    if policy is None:
        return config
    config = dict(config)
    if (not isinstance(policy, dict) or policy.get("role", "source") not in ("source", "target")
            or any(not isinstance(policy.get(key), str) or len(policy[key]) != 64
                   or any(c not in "0123456789abcdef" for c in policy[key])
                   for key in ("fingerprint", "config_sha256"))
            or not Path(policy.get("evidence_dir", "")).is_absolute()
            or config.get("data_parallel_backend") != "ray"
            or config.get("tensor_parallel_size", 1) != 1
            or config.get("pipeline_parallel_size", 1) != 1
            or config.get("enable_eplb", False)
            or config.get("enable_expert_parallel") is not True
            or config.get("enforce_eager") is not True):
        raise ModelContextError("qwen_recovery_explicit_native_configuration_required")
    source = policy.get("role", "source") == "source"
    if config.get("data_parallel_size") != (2 if source else 4):
        raise ModelContextError("qwen_recovery_source_EP2_target_EP4_only")
    flags = dict(config.get("additional_config") or {})
    flags["spotserve_checkpoint_fingerprint"] = policy["fingerprint"]
    flags["spotserve_qwen4_ep2_source" if source else "spotserve_qwen_ep4_peer_target"] = True
    config.update(additional_config=flags,
        worker_extension_cls="sllm.spot.qwen_recovery_worker.QwenRecoveryWorker",
        scheduler_cls=("sllm.spot.nixl_handoff_scheduler.NixlHandoffScheduler" if source
                       else "sllm.spot.qwen4_target_scheduler.Qwen4TargetScheduler"),
        kv_transfer_config=dict(kv_connector="SpotServeNixlConnector",
            kv_connector_module_path="sllm.spot.nixl_handoff_connector",
            kv_role="kv_producer" if source else "kv_consumer", kv_buffer_device="cuda"))
    if not source:
        from sllm.vllm_qwen_peer_loader import LOAD_FORMAT, register_qwen_ep4_peer_loader
        register_qwen_ep4_peer_loader()
        config.update(load_format=LOAD_FORMAT, model_loader_extra_config=dict(
            manifest_path=policy["manifest_path"], transaction_id=policy["transaction_id"],
            model_fingerprint=policy["fingerprint"], peer_load_timeout_s=30))
    return config
