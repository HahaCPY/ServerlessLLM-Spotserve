"""Explicit single-core NIXL handoff scheduler, not the default serving path."""

from vllm.v1.core.sched.scheduler import Scheduler
from sllm.vllm_nixl_handoff import NixlHandoffMixin


class NixlHandoffScheduler(NixlHandoffMixin, Scheduler):
    pass
