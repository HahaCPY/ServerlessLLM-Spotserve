"""Explicit tiny worker-MoE forward hook, not an engine serving transition."""

import asyncio

from sllm.spot.model_context import ModelContextError
from sllm.spot.frozen_weight_stage_adapter import FrozenSourceWeightStaging
from sllm.vllm_frozen_moe_forward import SCOPE, validate_forward_receipt


class FrozenSourceMoeForwardStaging(FrozenSourceWeightStaging):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, probe_binding=True)

    async def get_model_context_inventory(self, *args, **kwargs):
        report = await super().get_model_context_inventory(*args, **kwargs)
        self._moe_owners = tuple(row["owner"] for row in report["workers"])
        return report

    async def _probe_binding(self):
        replies = await asyncio.gather(*(
            asyncio.wait_for(self._operation(engine, "probe_moe_forward", {}), self.timeout_s)
            for engine in self.client.core_engines
        ), return_exceptions=True)
        if any(not isinstance(row, list) or len(row) != 1 or not isinstance(row[0], dict)
               for row in replies):
            raise ModelContextError("frozen_moe_forward_rpc_incomplete_keep_source")
        workers = [reply[0] for reply in replies]
        if ({row.get("rank") for row in workers} != set(range(4))
                or len({row.get("owner") for row in workers}) != 4
                or any(not isinstance(row.get("owner"), str) or not row["owner"] for row in workers)):
            raise ModelContextError("frozen_moe_forward_worker_coverage_invalid")
        for rank, row in enumerate(workers):
            validate_forward_receipt(row, self.transaction_id, self.snapshot_id, rank, self._moe_owners[rank])
        self.binding_report = {"status": "four_rank_moe_forward_rolled_back", "workers": workers,
                               "scope": SCOPE, "full_model_forward_tested": False,
                               "resize_committed": False, "kv_recovery_verified": False, "formal_ready": False}

    async def run(self):
        report = await super().run()
        return {**report, "scope": SCOPE, "moe_block_forward_tested": True,
                "full_model_forward_tested": False}
