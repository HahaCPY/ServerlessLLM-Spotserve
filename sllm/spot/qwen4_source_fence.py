"""EP2 frontend adapter for the isolated four-GPU source protocol."""

import asyncio
import time

from sllm.spot.context_fence_adapter import SourceContextFence
from sllm.spot.model_context import ModelContextError
from sllm.vllm_qwen4_source import SOURCE_ABI


class Qwen4SourceFence(SourceContextFence):
    def _scope(self):
        if (self.client.client_count != 1
                or list(self.client.engine_ranks_managed) != [0, 1]
                or len(self.client.core_engines) != 2):
            raise ModelContextError("qwen4_source_fence_requires_both_cores_of_one_EP2_instance")

    async def _all(self, method, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelContextError("qwen4_source_fence_deadline_exceeded")
        rows = await asyncio.wait_for(asyncio.gather(*(
            self.client._call_utility_async(method, self.transaction_id, engine=engine)
            for engine in self.client.core_engines
        ), return_exceptions=True), timeout=remaining)
        if any(isinstance(row, BaseException) for row in rows):
            raise ModelContextError("qwen4_source_fence_core_rpc_failed")
        if (any(not isinstance(row, dict) or row.get("transaction_id") != self.transaction_id
                or type(row.get("dp_rank")) is not int
                for row in rows) or {row.get("dp_rank") for row in rows} != {0, 1}):
            raise ModelContextError("qwen4_source_fence_rank_or_transaction_coverage_mismatch")
        if method == "prepare_context_fence" and any(
                row.get("qwen4_source_abi") != SOURCE_ABI or row.get("ep_size") != 2 for row in rows):
            raise ModelContextError("qwen4_source_fence_native_EP2_support_missing")
        return rows
