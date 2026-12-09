"""One live request across the existing Qwen EP2/EP4 native KV protocols."""

import asyncio
import copy
from pathlib import Path
import time

from run_qwen_ep2_ep4_peer_experiment import Frontend as PeerFrontend
from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import KEY


class HandoffFrontend(PeerFrontend):
    def engine_args(self, model, ips, vocab):
        result = super().engine_args(model, ips, vocab)
        flags = result.setdefault("additional_config", {})
        flags["spotserve_checkpoint_fingerprint"] = self.fingerprint
        flags["spotserve_qwen4_ep2_source" if self.role == "source"
              else "spotserve_qwen_ep4_peer_target"] = True
        result["scheduler_cls"] = ("sllm.spot.nixl_handoff_scheduler.NixlHandoffScheduler"
            if self.role == "source" else "sllm.spot.qwen4_target_scheduler.Qwen4TargetScheduler")
        result["kv_transfer_config"] = dict(
            kv_connector="SpotServeNixlConnector",
            kv_connector_module_path="sllm.spot.nixl_handoff_connector",
            kv_role="kv_producer" if self.role == "source" else "kv_consumer",
            kv_buffer_device="cuda")
        result["worker_extension_cls"] = "qwen_kv_smoke_worker.KVWorker"
        return result

    async def controls(self, action, payloads, timeout=20):
        client = self.engine.engine_core
        size = 2 if self.role == "source" else 4
        if (len(payloads) != size or list(client.engine_ranks_managed) != list(range(size))
                or len(client.core_engines) != size):
            raise ModelContextError("qwen_KV_smoke_native_core_coverage_changed")
        method = "qwen4_source_control" if self.role == "source" else "qwen4_target_control"
        rows = await asyncio.wait_for(asyncio.gather(*(
            client._call_utility_async(method, action, self.transaction, payloads[rank], engine=engine)
            for rank, engine in enumerate(client.core_engines))), timeout=timeout)
        if any(row.get("transaction_id") != self.transaction
               or type(row.get("dp_rank")) is not int or row["dp_rank"] != rank
               for rank, row in enumerate(rows)):
            raise ModelContextError("qwen_KV_smoke_rank_or_transaction_changed")
        return rows

    async def source_identities(self):
        return await self.controls("smoke_identity", [{}, {}])

    async def prepare_target(self):
        from qwen_peer_experiment_worker import all_workers
        rows = await all_workers(self.engine.engine_core, 4, "qwen_ep4_KV_inventory",
                                 (self.transaction,), timeout=120)
        self.KV_inventories = rows
        return rows

    async def _collect(self, request_id, tokens, count, *, extra=None, seen=None):
        from vllm import SamplingParams
        output, finished = [], False
        async for row in self.engine.generate({"prompt_token_ids": tokens}, SamplingParams(
                temperature=0, max_tokens=count, ignore_eos=True, detokenize=False,
                seed=17, extra_args=extra), request_id, data_parallel_rank=0):
            if len(row.outputs) != 1:
                raise RuntimeError("qwen_KV_smoke_single_output_required")
            current = list(row.outputs[0].token_ids)
            if current[:len(output)] != output:
                raise RuntimeError("qwen_KV_smoke_output_prefix_changed")
            output, finished = current, row.finished
            if seen is not None:
                self.KV_output_count = len(output)
                if len(output) == 1:
                    print("KV_SMOKE_SOURCE_STAGE: first_output_token", flush=True)
            if seen is not None and len(output) >= 8:
                seen.set()
        if not finished or len(output) != count:
            raise RuntimeError("qwen_KV_smoke_incomplete_output")
        return output

    async def prepare_active_request(self, prompt):
        """Wait for live decode before starting any frozen-KV grace budget."""
        if self.role != "source" or getattr(self, "KV_task", None) is not None:
            raise RuntimeError("qwen_KV_smoke_source_is_single_use")
        started = time.monotonic()
        print("KV_SMOKE_SOURCE_STAGE: request_preparation_started timeout_s=120", flush=True)
        count = min(256, 512 - len(prompt))
        if count < 64:
            raise RuntimeError("qwen_KV_smoke_prompt_leaves_insufficient_decode_budget")
        seen = asyncio.Event()
        self.KV_prompt = list(prompt)
        self.KV_total_output = count
        self.KV_output_count = 0
        self.KV_task = asyncio.create_task(self._collect("KV-source-active", prompt, count, seen=seen))
        ready = asyncio.create_task(seen.wait())
        try:
            done, _ = await asyncio.wait((self.KV_task, ready), timeout=120,
                                         return_when=asyncio.FIRST_COMPLETED)
            if self.KV_task in done:
                await self.KV_task
                raise RuntimeError("qwen_KV_smoke_source_completed_before_freeze_inconclusive")
            if ready not in done:
                raise TimeoutError("qwen_KV_smoke_source_first_tokens_timeout")
        finally:
            ready.cancel()
            await asyncio.gather(ready, return_exceptions=True)
        if self.KV_task.done():
            await self.KV_task
            raise RuntimeError("qwen_KV_smoke_source_completed_before_freeze_inconclusive")
        print("KV_SMOKE_SOURCE_STAGE: first_tokens_ready output_tokens="
              + str(self.KV_output_count), flush=True)
        return dict(status="source_active_first_tokens_ready", output_tokens=self.KV_output_count,
                    total_output_tokens=count, elapsed_s=time.monotonic() - started,
                    frozen=False, KV_grace_started=False)

    async def freeze_active_request(self, prompt):
        from sllm.spot.qwen4_source_fence import Qwen4SourceFence
        task = getattr(self, "KV_task", None)
        if (self.role != "source" or task is None or task.done()
                or getattr(self, "KV_prompt", None) != list(prompt)
                or getattr(self, "KV_output_count", 0) < 8
                or getattr(self, "KV_started", None) is not None):
            raise RuntimeError("qwen_KV_smoke_prepared_still_active_request_required")
        self.KV_fence = Qwen4SourceFence(self.engine.engine_core, self.transaction, timeout_s=20)
        self.KV_started = time.monotonic()
        print("KV_SMOKE_SOURCE_STAGE: freeze_started grace_s=30", flush=True)
        frozen = await self.KV_fence.pause()
        print("KV_SMOKE_SOURCE_STAGE: freeze_acknowledged", flush=True)
        remaining = 30 - (time.monotonic() - self.KV_started)
        if remaining <= 0:
            raise TimeoutError("qwen_KV_smoke_freeze_exceeded_grace")
        reports = await self.controls("export_requests", [dict(lease_duration_s=remaining)] * 2,
                                      timeout=remaining)
        print("KV_SMOKE_SOURCE_STAGE: export_requests_returned", flush=True)
        exports = [row for report in reports for row in report["exports"]]
        if len(exports) != 1 or self.KV_task.done():
            raise RuntimeError("qwen_KV_smoke_requires_one_still_active_frozen_request")
        snapshot = exports[0]["request_snapshot"]
        if snapshot["all_token_ids"] != prompt + snapshot["output_token_ids"]:
            raise RuntimeError("qwen_KV_smoke_original_request_prefix_changed")
        self.KV_reports = reports
        return dict(source_reports=reports, frozen=frozen, total_output_tokens=self.KV_total_output,
                    frozen_output_tokens=len(snapshot["output_token_ids"]),
                    remaining_grace_s=max(0, 30 - (time.monotonic() - self.KV_started)))

    async def receive(self, frozen, timeout_s):
        from sllm.spot.qwen_kv_release import validate_receipts
        if self.role != "target" or getattr(self, "KV_task", None) is not None:
            raise RuntimeError("qwen_KV_smoke_target_is_single_use")
        deadline = time.monotonic() + timeout_s
        reports = frozen["source_reports"]
        exports = [row for report in reports for row in report["exports"]]
        if len(exports) != 1:
            raise RuntimeError("qwen_KV_smoke_one_request_required")
        manifests = __import__("json").loads(Path(self.manifest_path).read_text())
        manifest_digests = [row["manifest_digest"] for row in manifests]
        payloads = [dict(worker_inventory=self.KV_inventories[rank],
                         source_manifest_digests=manifest_digests,
                         exports=exports if rank == 0 else []) for rank in range(4)]
        registered = await self.controls("register", payloads, timeout=timeout_s)
        if any(row.get("status") != "target_registered" for row in registered):
            raise RuntimeError("qwen_KV_smoke_target_registration_unconfirmed")
        identities = [row["identity"] for row in registered]
        export, snapshot = exports[0], exports[0]["request_snapshot"]
        count = frozen["total_output_tokens"] - len(snapshot["output_token_ids"])
        if count <= 0:
            raise RuntimeError("qwen_KV_smoke_no_tokens_left_to_resume")
        self.KV_task = asyncio.create_task(self._collect("KV-target-resumed",
            snapshot["all_token_ids"], count, extra={
                "kv_transfer_params": copy.deepcopy(export["kv_transfer_params"]),
                KEY: copy.deepcopy(export["descriptor"])}))
        while True:
            if self.KV_task.done():
                await self.KV_task
                raise RuntimeError("qwen_KV_smoke_target_decoded_before_commit")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("qwen_KV_smoke_native_receive_timeout")
            rows = await self.controls("receipts", [{} for _ in range(4)], timeout=remaining)
            if any(row["status"] == "failed" for row in rows):
                raise RuntimeError("qwen_KV_smoke_native_receive_failed_no_recompute")
            if all(row["status"] == "received_held" for row in rows):
                receipts = [row["receipts"] for row in rows]
                break
            await asyncio.sleep(min(.02, max(0, deadline - time.monotonic())))
        proof = validate_receipts(reports, identities, receipts, self.transaction, self.fingerprint)
        self.KV_received = dict(source_reports=reports, target_identities=identities,
                                receipts_by_rank=receipts)
        self.KV_count, self.KV_prefix = count, snapshot["output_token_ids"]
        return dict(self.KV_received, receipt_set_digest=proof)

    async def authorize_retirement(self, received):
        if received["source_reports"] != self.KV_reports:
            raise RuntimeError("qwen_KV_smoke_source_export_ownership_changed")
        remaining = 30 - (time.monotonic() - self.KV_started)
        if remaining <= 0:
            raise TimeoutError("qwen_KV_smoke_source_grace_expired")
        return await self.controls("authorize_EP4_received_retirement", [received] * 2,
                                   timeout=remaining)

    async def commit_complete(self, remaining_s):
        from sllm.spot.qwen4_target_client import Qwen4TargetClient
        if self.KV_task.done():
            await self.KV_task
            raise RuntimeError("qwen_KV_smoke_target_not_held_before_commit")
        client = Qwen4TargetClient(self.engine.engine_core, self.transaction, ep_size=4)
        progress = await client.commit_and_observe(self.KV_received["receipts_by_rank"],
                                                  timeout_s=remaining_s)
        suffix = await asyncio.wait_for(asyncio.shield(self.KV_task), timeout=180)
        return dict(status="target_completed_after_source_retirement", commit=progress,
                    restored_computed_tokens=next(iter(self.KV_received["receipts_by_rank"][0].values()))["computed_tokens"],
                    frozen_prefix_token_ids=self.KV_prefix, resumed_token_ids=suffix,
                    total_output_tokens=len(self.KV_prefix) + len(suffix),
                    historical_KV_received=True, recompute_fallback_used=False)
