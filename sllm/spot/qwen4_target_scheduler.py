"""Explicit Qwen KV scheduler: existing EP2 or separately opted-in peer EP4.

The native target controls enforce geometry and weight provenance; this class
never enables the EP4 mode by itself or replaces the ordinary serving default.
"""

from vllm.v1.core.sched.scheduler import Scheduler

from sllm.vllm_qwen4_target import Qwen4TargetMixin


class Qwen4TargetScheduler(Qwen4TargetMixin, Scheduler):
    def _qwen4_native_add(self, request):
        return Scheduler.add_request(self, request)
