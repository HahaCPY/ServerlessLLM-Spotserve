"""Opt-in native full-model Qwen EP2 -> fresh EP4 peer loader.

No import-time vLLM/Ray/CUDA initialization. Explicit registration must run in
the frontend and every GPU worker before native model construction. This is a
weight-load implementation, NOT a router, KV handoff, live resize or F1/F2 gate.
The controller must keep both source workers alive until a later committed
transaction permits release; this module intentionally has no unpin API.
"""

import base64
import copy
import functools
import hashlib
import importlib.metadata
import inspect
import json
import math
from pathlib import Path
import time
from dataclasses import asdict

from sllm.spot.model_context import ModelContextError, WeightReceipt
from sllm.spot.qwen_peer_load import (
    SCOPE, SOURCE_EP, TARGET_EP, LAYERS, EXPERTS, HIDDEN, INTERMEDIATE,
    joining_qwen_ep4_plan,
)
from sllm.spot.resident_peer_plan import EXPERT, verify_peer_agent_identity
from sllm.vllm_model_context import (
    WorkerModelContext, allocation_identity, tensor_digest, worker_inventory,
)
from sllm.vllm_nixl_handoff import digest

LOAD_FORMAT = "spotserve_qwen_ep2_to_ep4_peer"
PINS = {
    "model_executor/models/qwen2_moe.py": "a84e2a651a9805d8db36a4fe80541cb46a5da3d789a1b1079fcb71b998bb5157",
    "model_executor/layers/fused_moe/layer.py": "325702cc8728990de2871bb423deaa9a8fe0bcc1b7c1e37ba9fb86af154b8d25",
    "model_executor/layers/fused_moe/unquantized_fused_moe_method.py": "1417865a33ecb3897c594f5488d19a395bbf4413f9bb95c02c58c7b8e538de81",
    "model_executor/layers/fused_moe/fused_moe.py": "fc914838b21bee49cb91322840aeeabc5334975f7d2d3aadc7c92f133193b829",
    "model_executor/layers/fused_moe/config.py": "742f8ead74fa2fb9a90b8222e6d50fa595a63fb0eb3d86a321de1da4b4fbbd89",
    "model_executor/layers/fused_moe/moe_align_block_size.py": "4422e4c60aade60e68b825191e0ec8c0bcc23d7c3c2f00a643db6e655a8e6ab6",
}
_LOADER = None
EVIDENCE_RESULTS_ROOT = Path("/home/ps2026004/ServerlessLLM-Spotserve/results")


def _require(ok, reason):
    if not ok:
        raise ModelContextError("qwen_peer_" + reason)


def require_runtime_sources():
    distribution = importlib.metadata.distribution("vllm")
    _require(distribution.version == "0.11.2", "vllm_0_11_2_required")
    root = Path(distribution.locate_file("vllm")).resolve()
    for name, expected in PINS.items():
        path = root / name
        _require(path.is_file() and not path.is_symlink()
                 and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                 "unreviewed_runtime_source:" + name)
    return root


def _config_geometry(config, ep_size):
    import torch
    p, hf = config.parallel_config, config.model_config.hf_config
    rank = p.data_parallel_rank
    _require(ep_size in (SOURCE_EP, TARGET_EP)
             and (p.tensor_parallel_size, p.pipeline_parallel_size, p.data_parallel_size) == (1, 1, ep_size)
             and type(rank) is int and rank in range(ep_size)
             and p.enable_expert_parallel is True and p.enable_eplb is False
             and config.quant_config is None and config.lora_config is None
             and config.speculative_config is None and config.model_config.enforce_eager is True
             and config.model_config.dtype == torch.bfloat16
             and (hf.model_type, hf.num_hidden_layers, hf.num_experts, hf.hidden_size,
                  hf.moe_intermediate_size) == ("qwen2_moe", LAYERS, EXPERTS, HIDDEN, INTERMEDIATE),
             "plain_Qwen_BF16_TP1_PP1_EP2_or_EP4_required")


def inference_only(function):
    """Disable graph construction without mutating any Parameter.requires_grad.

    nn.Linear/nn.Parameter factories can retain requires_grad=True even under
    inference_mode; that flag alone is not evidence of a training execution.
    Lazy torch import preserves the import-time no-runtime contract.
    """
    @functools.wraps(function)
    def execute(*args, **kwargs):
        import torch
        with torch.inference_mode():
            return function(*args, **kwargs)
    return execute


def parameter_contract(model):
    """Metadata only. Do not copy/cast/freeze parameters or infer GPU success."""
    import torch
    rows = [dict(name=name, device=str(t.device), dtype=str(t.dtype),
                 shape=list(t.shape), stride=list(t.stride()), contiguous=t.is_contiguous(),
                 requires_grad=t.requires_grad, gradient_present=t.grad is not None)
            for name, t in model.named_parameters()]
    devices = sorted({r["device"] for r in rows})
    checks = dict(parameters_present=bool(rows),
        single_CUDA_device=bool(rows) and len(devices) == 1 and all(
            t.device.type == "cuda" for t in model.parameters()),
        all_BF16=bool(rows) and all(r["dtype"] == "torch.bfloat16" for r in rows),
        all_contiguous=bool(rows) and all(r["contiguous"] for r in rows),
        no_accumulated_gradients=bool(rows) and not any(r["gradient_present"] for r in rows),
        inference_mode_enabled=torch.is_inference_mode_enabled(),
        grad_tracking_disabled=not torch.is_grad_enabled())
    return dict(scope="parameter_metadata_only_not_weight_transfer_or_inference_proof",
        checks=checks, parameter_count=len(rows), devices=devices,
        model_training=model.training,
        requires_grad_parameter_names=[r["name"] for r in rows if r["requires_grad"]],
        parameters=rows, formal_ready=False)


def require_parameter_contract(model, config, ep_size):
    report = parameter_contract(model)
    report["checks"]["source_eval_mode"] = ep_size != SOURCE_EP or model.training is False
    model._spotserve_qwen_peer_parameter_report = report
    extra = getattr(config, "additional_config", None) or {}
    directory = extra.get("spotserve_qwen_peer_evidence_dir")
    if directory is not None:
        path = Path(directory).resolve()
        _require(path.is_relative_to(EVIDENCE_RESULTS_ROOT) and path.is_dir(),
                 "owned_parameter_diagnostic_directory_required")
        role = "source" if ep_size == SOURCE_EP else "target"
        target = path / f"{role}-parameter-contract-{config.parallel_config.data_parallel_rank}.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(report, allow_nan=False))
        temporary.replace(target)
    failed = [name for name, ok in report["checks"].items() if not ok]
    _require(not failed, "parameter_contract_failed:" + ",".join(failed))
    return report


def _plain_qwen(model, config, ep_size):
    import torch
    from vllm.platforms import current_platform
    from vllm.model_executor.layers.fused_moe import FusedMoE
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod

    root = require_runtime_sources()
    _config_geometry(config, ep_size)
    rank = config.parallel_config.data_parallel_rank
    _require(current_platform.is_cuda() and torch.version.hip is None
             and type(model).__name__ == "Qwen2MoeForCausalLM", "native_CUDA_Qwen_model_required")
    for cls, name in ((type(model), "model_executor/models/qwen2_moe.py"),
                      (FusedMoE, "model_executor/layers/fused_moe/layer.py"),
                      (UnquantizedFusedMoEMethod,
                       "model_executor/layers/fused_moe/unquantized_fused_moe_method.py")):
        _require(Path(inspect.getfile(cls)).resolve() == (root / name).resolve(),
                 "shadowed_native_model_or_backend_module")
    modules = {name: m for name, m in model.named_modules() if isinstance(m, FusedMoE)}
    _require(set(modules) == {f"model.layers.{layer}.mlp.experts" for layer in range(LAYERS)},
             "all_Qwen_MoE_layers_required")
    count = EXPERTS // ep_size
    expected_map = [-1] * EXPERTS
    for slot in range(count):
        expected_map[rank * count + slot] = slot
    for module in modules.values():
        method, parallel = module.quant_method, module.moe_parallel_config
        _require(type(method) is UnquantizedFusedMoEMethod
                 and method.flashinfer_cutlass_moe_enabled is False
                 and (method.rocm_aiter_moe_enabled is None or method.rocm_aiter_moe_enabled is False)
                 and getattr(method, "rocm_aiter_fused_experts", None) is None
                 and module.quant_config is None and module.enable_eplb is False
                 and module.num_fused_shared_experts == 0
                 and (parallel.ep_size, parallel.ep_rank, parallel.tp_size,
                      parallel.dp_size, parallel.all2all_backend) ==
                     (ep_size, rank, 1, ep_size, "allgather_reducescatter")
                 and module.global_num_experts == EXPERTS and module.local_num_experts == count
                 and tuple(module.w13_weight.shape) == (count, 2 * INTERMEDIATE, HIDDEN)
                 and tuple(module.w2_weight.shape) == (count, HIDDEN, INTERMEDIATE)
                 and module.expert_map is not None and module.expert_map.dtype == torch.int32
                 and tuple(module.expert_map.shape) == (EXPERTS,)
                 and module.expert_map.detach().cpu().tolist() == expected_map,
                 "native_linear_plain_expert_layout_required")
    require_parameter_contract(model, config, ep_size)


def _tensor(model, name):
    if match := EXPERT.fullmatch(name):
        module = model.get_submodule(match[1])
        slot = int(module.expert_map[int(match[3])])
        _require(0 <= slot < module.local_num_experts, "target_expert_not_local")
        return getattr(module, match[2])[slot]
    try:
        return model.get_parameter(name)
    except AttributeError:
        return model.get_buffer(name)


def model_binding_metadata(model, owner_id):
    """No CUDA reads/sync: safe to observe while other EP ranks decode."""
    rows = [(name, allocation_identity(owner_id, t), str(t.dtype))
            for name, t in model.named_parameters(remove_duplicate=False)]
    for name, module in model.named_modules():
        transient = getattr(module, "_non_persistent_buffers_set", set())
        rows.extend((f"{name}.{key}".lstrip("."), allocation_identity(owner_id, t), str(t.dtype))
                    for key, t in module.named_buffers(recurse=False) if key not in transient)
    return sorted(rows)


def _agent():
    from nixl._api import nixl_agent, nixl_agent_config
    import uuid
    return nixl_agent("qwen-full-peer-" + uuid.uuid4().hex,
                      nixl_agent_config(backends=["UCX"], num_threads=1))


def _registrations(tensors):
    return sorted({(t.untyped_storage().data_ptr(), t.untyped_storage().nbytes(),
                    t.device.index or 0, "") for t in tensors})


def record_load_owner(config, model, owner, *, stage):
    """Optional experiment journal BEFORE READ; not a transfer acknowledgement.

    A timed-out frontend may never return its worker topology. Persist exact
    receiver Actor IDs before any READ so cleanup can still prove their death
    before explicitly tearing down a source publication. Ordinary users of the
    loader do not enable this journal.
    """
    extra = config.additional_config or {}
    directory = extra.get("spotserve_qwen_peer_evidence_dir")
    if directory is None:
        return
    import ray
    path = Path(directory).resolve()
    manifest = Path(config.load_config.model_loader_extra_config["manifest_path"]).resolve()
    _require(path.is_relative_to(EVIDENCE_RESULTS_ROOT)
             and path == manifest.parent and path.is_dir() and ray.is_initialized(),
             "owned_shared_persistent_load_journal_required")
    context = ray.get_runtime_context()
    rank = config.parallel_config.data_parallel_rank
    ledger = getattr(model, "_spotserve_qwen_peer_ledger", {})
    row = dict(rank=rank, actor_id=str(context.get_actor_id()),
        ray_node_id=str(context.get_node_id()), gpu_uuid=owner.device_identity,
        transaction_id=config.load_config.model_loader_extra_config["transaction_id"],
        stage=stage, READ_may_be_active=(stage == "before_READ" or ledger.get("READ_may_be_active", False)),
        READ_completion_confirmed=(ledger.get("native_NIXL_DONE") is True
            and ledger.get("cleanup_confirmed") is True and not ledger.get("READ_may_be_active", False)),
        source_release_authorized=False, formal_ready=False)
    target = path / f"target-load-owner-{rank}.json"
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row, allow_nan=False))
    temporary.replace(target)


class QwenPeerWorkerExtension:
    """Explicit source publication; no admission/epoch/source-release mutation."""

    @inference_only
    def export_qwen_ep2_peer_weights(self, transaction_id, fingerprint, config_sha256):
        import torch
        _require(not hasattr(self, "_spotserve_qwen_peer_source"), "publication_cannot_be_retried")
        ledger = self._spotserve_qwen_peer_source = dict(status="preflight", transaction_id=transaction_id)
        model = self.model_runner.model
        _plain_qwen(model, self.vllm_config, SOURCE_EP)
        actual_config = hashlib.sha256((Path(self.vllm_config.model_config.model) / "config.json").read_bytes()).hexdigest()
        _require(actual_config == config_sha256 and isinstance(fingerprint, str)
                 and len(fingerprint) == 64 and all(c in "0123456789abcdef" for c in fingerprint)
                 and isinstance(transaction_id, str) and transaction_id,
                 "source_checkpoint_identity_mismatch")
        try:
            inventory = worker_inventory(self, fingerprint, include_digests=True, pin=True,
                                         snapshot_id="qwen-peer-" + transaction_id)
            owner = self._spotserve_model_context
            tensors = owner.pins[inventory["snapshot_id"]]
            ledger.update(owner=owner, inventory=inventory, tensors=tensors, agent=_agent(), status="registering")
            torch.cuda.synchronize(self.device)
            ledger["registrations"] = ledger["agent"].register_memory(
                _registrations(tensors.values()), "VRAM", backends=["UCX"])
            manifest = dict(transaction_id=transaction_id, model_fingerprint=fingerprint,
                config_sha256=config_sha256, scope=SCOPE, inventory=inventory,
                agent_name=ledger["agent"].name,
                agent_metadata_b64=base64.b64encode(ledger["agent"].get_agent_metadata()).decode(),
                views={name: dict(address=t.data_ptr(), nbytes=t.numel() * t.element_size(),
                                  nixl_device=t.device.index or 0) for name, t in tensors.items()})
            manifest["manifest_digest"] = digest(manifest)
            ledger.update(status="published_keep_source_pins", manifest=manifest)
            return copy.deepcopy(manifest)
        except BaseException:
            ledger["status"] = "publication_failed_keep_source_owners"
            raise

    @inference_only
    def audit_qwen_ep2_peer_source(self, transaction_id):
        ledger = getattr(self, "_spotserve_qwen_peer_source", {})
        _require(ledger.get("status") == "published_keep_source_pins"
                 and ledger.get("transaction_id") == transaction_id, "owned_source_publication_required")
        old = ledger["inventory"]
        current = ledger["owner"].inventory(self.model_runner.model,
            ledger["manifest"]["model_fingerprint"], include_digests=True)
        _require(current["shards"] == old["shards"]
                 and ledger["owner"].pins.get(old["snapshot_id"]) is ledger["tensors"],
                 "source_contents_allocations_or_pins_changed")
        return dict(source_contents_and_allocations_preserved=True, source_pins_held=True,
                    transaction_id=transaction_id, source_release_authorized=False)

    def qwen_ep4_peer_weight_receipt(self):
        report = getattr(self.model_runner.model, "_spotserve_qwen_peer_receipt", None)
        _require(report is not None, "target_post_load_receipt_missing")
        return copy.deepcopy(report)


def receive_model_weights(model, plan, manifests, *, timeout_s, agent_factory,
                          synchronize, clock=time.monotonic, pause=time.sleep):
    """Fill *fresh* model allocations. No hidden CPU/checkpoint fallback.

    Production callers are CUDA-gated. CPU tests explicitly supply fake agents
    and a sync double; they cannot generate a native weight-load receipt.
    Unknown READ completion retains the agent/handles/registrations/tensors on
    the model, without a finally-block deregistration or an automatic retry.
    """
    _require(not hasattr(model, "_spotserve_qwen_peer_ledger"), "target_load_cannot_be_retried")
    _require(type(timeout_s) in (int, float) and math.isfinite(timeout_s) and 0 < timeout_s <= 600,
             "finite_peer_load_timeout_required")
    tensors = {m.target.shard.name: _tensor(model, m.target.shard.name) for m in plan.moves}
    ledger = model._spotserve_qwen_peer_ledger = dict(status="preparing", tensors=tensors,
        agent=None, registrations=None, handles=[], remotes=[], READ_may_be_active=False,
        native_NIXL_DONE=False, transfer_DONE=False, cleanup_confirmed=False,
        cleanup_attempted=False,
        execution_scope=("native_CUDA_NIXL_UCX" if agent_factory is _agent
                         and all(t.device.type == "cuda" for t in tensors.values())
                         else "explicit_CPU_or_injected_transport_not_GPU_evidence"))
    sources = {m["inventory"]["owner"]: m for m in manifests}
    deadline = clock() + timeout_s
    try:
        batches, aliases = {}, {}
        for move in plan.moves:
            t, source = tensors[move.target.shard.name], sources[move.source.owner]
            view = source["views"][move.source.shard.name]
            size = move.target.shard.nbytes
            _require(t.numel() * t.element_size() == size and tuple(t.shape) == move.target.shard.shape
                     and str(t.dtype) == move.target.shard.dtype and t.is_contiguous(),
                     "target_allocation_differs_from_plan")
            key = (t.data_ptr(), size, t.device.index or 0)
            remote = (view["address"], size, view["nixl_device"])
            identity = (move.source.owner, remote)
            if key in aliases:
                _require(aliases[key] == identity, "tied_target_alias_source_mismatch")
                continue
            # Partial overlap is not a tied parameter and must never cause
            # concurrent/wrong logical-shard writes into one model allocation.
            _require(all(key[0] + size <= k[0] or k[0] + k[1] <= key[0] for k in aliases),
                     "overlapping_target_views_forbidden")
            aliases[key] = identity
            local, remote_rows = batches.setdefault(move.source.owner, ([], []))
            local.append(key)
            remote_rows.append(remote)
        ledger["unique_peer_bytes"] = sum(k[1] for k in aliases)
        ledger["agent"] = agent_factory()
        agent = ledger["agent"]
        ledger["registrations"] = agent.register_memory(_registrations(tensors.values()), "VRAM", backends=["UCX"])
        for owner, (local, remote_rows) in sorted(batches.items()):
            _require(clock() < deadline, "peer_load_deadline_expired")
            source = sources[owner]
            remote_name = agent.add_remote_agent(base64.b64decode(source["agent_metadata_b64"], validate=True))
            ledger["remotes"].append(remote_name)
            verify_peer_agent_identity(remote_name, source["agent_name"])
            ledger["READ_may_be_active"] = True  # Before a possibly side-effecting native call.
            handle = agent.initialize_xfer("READ", agent.get_xfer_descs(local, "VRAM"),
                agent.get_xfer_descs(remote_rows, "VRAM"), remote_name, backends=["UCX"])
            ledger["handles"].append(handle)
            agent.transfer(handle)
            while True:
                status = agent.check_xfer_state(handle)
                _require(clock() < deadline, "peer_load_deadline_expired")
                if status == "DONE":
                    break
                _require(status == "PROC", "native_READ_failed:" + str(status))
                pause(min(.01, max(0, deadline - clock())))
            synchronize()
            ledger["READ_may_be_active"] = False
        ledger["transfer_DONE"] = True
        ledger["native_NIXL_DONE"] = ledger["execution_scope"] == "native_CUDA_NIXL_UCX"
        agent_cleanup(ledger)
        ledger["status"] = "received_pending_native_post_load_and_digest_verification"
        return ledger
    except BaseException as original:
        ledger["status"] = "load_failed_keep_owned_target_and_source_pins"
        ledger["failure"] = repr(original)
        if not ledger["READ_may_be_active"] and not ledger["cleanup_attempted"]:
            try:
                agent_cleanup(ledger)
            except BaseException as cleanup_error:
                ledger["cleanup_error"] = repr(cleanup_error)
        raise


def agent_cleanup(ledger):
    _require(not ledger["READ_may_be_active"], "uncertain_READ_keep_all_owners")
    _require(not ledger["cleanup_attempted"], "cleanup_already_attempted_no_retry")
    ledger["cleanup_attempted"] = True
    agent = ledger["agent"]
    if agent is None:
        ledger["cleanup_confirmed"] = True
        return
    # Pop only after acknowledgement. A cleanup exception leaves the remaining
    # ledger intact for owned-process reconciliation, not a blind second try.
    while ledger["handles"]:
        agent.release_xfer_handle(ledger["handles"][-1])
        ledger["handles"].pop()
    if ledger["registrations"] is not None:
        agent.deregister_memory(ledger["registrations"], backends=["UCX"])
        ledger["registrations"] = None
    while ledger["remotes"]:
        agent.remove_remote_agent(ledger["remotes"][-1])
        ledger["remotes"].pop()
    ledger["cleanup_confirmed"] = True


def post_load_receipt(model, plan, manifests, target, *, fingerprint, config_sha256):
    """Called after native postprocessing, never just after a DONE response."""
    ledger = model._spotserve_qwen_peer_ledger
    _require(ledger["transfer_DONE"] and ledger["cleanup_confirmed"]
             and not ledger["READ_may_be_active"], "completed_owned_READ_and_cleanup_required")
    receipts = []
    for move in plan.moves:
        tensor = _tensor(model, move.target.shard.name)
        _require(allocation_identity(move.target.owner, tensor) == allocation_identity(
                 move.target.owner, ledger["tensors"][move.target.shard.name]),
                 "native_post_load_changed_target_allocation")
        actual = tensor_digest(tensor)
        _require(actual == move.target.digest, "post_load_weight_digest_mismatch:" + move.target.shard.name)
        receipt = WeightReceipt(plan.transaction_id, move.target, "peer", move.source.owner,
            move.source.allocation, allocation_identity(move.target.owner, tensor), actual, 0, True)
        from sllm.spot.model_context import validate_weight_receipt
        validate_weight_receipt(plan, move, receipt)
        receipts.append(asdict(receipt))
    ranked = sorted(manifests, key=lambda m: m["inventory"]["data_parallel_rank"])
    ledger["status"] = "verified_after_native_post_load"
    native = ledger["native_NIXL_DONE"]
    return dict(status=("verified_full_Qwen_peer_model_weights" if native
                       else "verified_CPU_or_injected_peer_load_contract_only"), transaction_id=plan.transaction_id,
        model_fingerprint=fingerprint, config_sha256=config_sha256,
        source_manifest_digests=[m["manifest_digest"] for m in ranked],
        target_inventory=target, receipts=receipts, logical_peer_bytes=plan.peer_bytes,
        unique_peer_bytes=ledger["unique_peer_bytes"], native_NIXL_DONE=native,
        execution_scope=ledger["execution_scope"],
        post_load_verified=True, checkpoint_fallback_bytes=0, source_release_authorized=False,
        new_target_engine_created=True, source_engine_resized=False,
        native_inference_verified=False, KV_handoff_verified=False, formal_ready=False)


def register_qwen_ep4_peer_loader():
    """Explicitly opt into the pinned native loader; no default-serving change."""
    global _LOADER
    if _LOADER is not None:
        return _LOADER
    require_runtime_sources()
    from vllm.model_executor.model_loader import register_model_loader, _LOAD_FORMAT_TO_MODEL_LOADER
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    _require(LOAD_FORMAT not in _LOAD_FORMAT_TO_MODEL_LOADER,
             "refusing_to_overwrite_existing_peer_loader")

    class QwenEP4PeerModelLoader(BaseModelLoader):
        def download_model(self, model_config):
            raise ModelContextError("qwen_peer_checkpoint_fallback_forbidden")

        @inference_only
        def load_model(self, vllm_config, model_config):
            self._config = vllm_config
            _require(not hasattr(self, "_load_started"), "loader_cannot_be_replayed")
            self._load_started = True
            _config_geometry(vllm_config, TARGET_EP)  # Before native allocations.
            model = super().load_model(vllm_config, model_config)
            _plain_qwen(model, self._config, TARGET_EP)
            self._verify(model)
            return model

        @inference_only
        def load_weights(self, model, model_config):
            # Standalone/in-place reload is explicitly prohibited. Only the
            # BaseModelLoader's freshly initialized, unrouted model is accepted.
            _require(getattr(self, "_load_started", False) and not hasattr(self, "_model"),
                     "fresh_native_model_construction_required")
            self._model = model
            _plain_qwen(model, self._config, TARGET_EP)
            extra = self.load_config.model_loader_extra_config
            _require(isinstance(extra, dict) and set(extra) == {
                "manifest_path", "transaction_id", "model_fingerprint", "peer_load_timeout_s"},
                "explicit_manifest_identity_and_timeout_required")
            path = Path(extra["manifest_path"])
            _require(path.is_file() and path.stat().st_size <= 64 * 1024**2,
                     "bounded_source_manifest_file_required")
            manifests = json.loads(path.read_text())
            config_sha = hashlib.sha256((Path(model_config.model) / "config.json").read_bytes()).hexdigest()
            import torch
            device = next(model.parameters()).device
            self._owner = WorkerModelContext(str(torch.cuda.get_device_properties(device).uuid))
            target = self._owner.inventory(model, extra["model_fingerprint"])
            target.update(data_parallel_size=TARGET_EP,
                          data_parallel_rank=self._config.parallel_config.data_parallel_rank)
            self._plan = joining_qwen_ep4_plan(manifests, target, transaction=extra["transaction_id"],
                fingerprint=extra["model_fingerprint"], config_sha256=config_sha)
            self._manifests, self._target, self._config_sha = manifests, target, config_sha
            record_load_owner(self._config, model, self._owner, stage="before_READ")
            receive_model_weights(model, self._plan, manifests, timeout_s=extra["peer_load_timeout_s"],
                                  agent_factory=_agent, synchronize=lambda: torch.cuda.synchronize(device))

        def _verify(self, model):
            _require(model is self._model, "native_model_owner_changed")
            # Re-inventory all parameters after native processing: no missing,
            # replaced or newly introduced tensor can evade the load contract.
            current = self._owner.inventory(model, self._target["shards"][0]["shard"]["revision"])
            current.update(data_parallel_size=TARGET_EP,
                           data_parallel_rank=self._config.parallel_config.data_parallel_rank)
            _require(current["shards"] == self._target["shards"],
                     "post_load_full_model_layout_changed")
            report = post_load_receipt(model, self._plan, self._manifests, current,
                fingerprint=self._plan.moves[0].target.shard.revision, config_sha256=self._config_sha)
            model._spotserve_qwen_peer_owner = self._owner
            model._spotserve_qwen_peer_bindings = model_binding_metadata(model, self._owner.owner_id)
            model._spotserve_qwen_peer_receipt = report
            record_load_owner(self._config, model, self._owner, stage="verified_after_native_post_load")

    _LOADER = register_model_loader(LOAD_FORMAT)(QwenEP4PeerModelLoader)
    return _LOADER
