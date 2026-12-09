"""Pinned control-plane counterexamples; not GPU/serving validation."""

from contextlib import nullcontext
import copy
import os
from types import SimpleNamespace as NS
import unittest

from sllm.spot.model_context import ModelContextError
from sllm.vllm_context_fence import core_fence_state
from test_candidate_control_group import frozen_core
from test_native_topology_boundary import pinned_method


class CoreBindingDiagnosisTests(unittest.TestCase):
    def test_poll_during_unscoped_geometry_change_poison_is_not_repaired_by_config_rollback(self):
        core, digest = frozen_core()
        config = core.vllm_config.parallel_config
        config.data_parallel_size = 3
        with self.assertRaisesRegex(ModelContextError, "source_changed_while_frozen"):
            core_fence_state(core, "control-test")
        config.data_parallel_size = 4
        # Do not clear a real source-integrity error to manufacture a rollback.
        with self.assertRaisesRegex(ModelContextError, "source_changed_while_frozen"):
            core_fence_state(core, "control-test")
        self.assertEqual(core._spotserve_context_snapshot[1], digest)
        self.assertTrue(core._spotserve_context_frozen)


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM source")
class CoordinatorBindingDiagnosisTests(unittest.TestCase):
    def test_native_shrink_publishes_cached_four_counts_then_crashes_on_late_tail_stats(self):
        # Execute the exact native loop with deterministic socket/poller doubles.
        # The two successive stats steps populate its otherwise inaccessible
        # last_step_counts local BEFORE the scale-down message arrives.
        published = []
        stats = lambda rank, step: NS(outputs=[], utility_output=None, engine_index=rank,
            scheduler_stats=NS(step_counter=step, current_wave=0,
                               num_waiting_reqs=0, num_running_reqs=1),
            wave_complete=None, start_wave=None)
        front = NS(recv=lambda: ("SCALE_ELASTIC_EP", 3), send=published.append)
        rows = iter([stats(0, 1), stats(0, 2), stats(3, 3)])
        back = NS(recv=lambda: next(rows))
        publish_back = NS(recv=lambda: b"\x01", send=lambda _: None)
        sockets = {"front": front, "output": back, "back": publish_back}
        # SimpleNamespace is unhashable; the native poller event dictionary
        # requires socket identities with hash semantics.
        class Socket:
            def __init__(self, values):
                self.__dict__.update(vars(values))
        sockets = {key: Socket(value) for key, value in sockets.items()}
        front, back = sockets["front"], sockets["output"]
        events = iter([[(back, 1)], [(back, 1)], [(front, 1)], [], [(back, 1)]])
        ns = {"MsgpackDecoder": lambda _: NS(decode=lambda value: value),
              "EngineCoreOutputs": object,
              "make_zmq_socket": lambda **kw: nullcontext(sockets[kw["path"]]),
              "zmq": NS(XPUB=1, PULL=2, POLLIN=1,
                        Poller=lambda: NS(register=lambda *_: None, poll=lambda **_: next(events))),
              "time": NS(time=lambda: 1), "msgspec": NS(msgpack=NS(
                  encode=lambda value: copy.deepcopy(value), decode=lambda value: value)),
              "logger": NS(info=lambda *_: None, warning=lambda *_: None)}
        loop = pinned_method("coordinator.py", "DPCoordinatorProc", "process_input_socket", ns)
        counts = pinned_method("coordinator.py", "DPCoordinatorProc", "_get_engine_counts", {"copy": copy})
        coordinator = NS(ctx=None, engines=[NS(request_counts=[0, 0]) for _ in range(4)],
                         stats_update_interval_ms=100)
        coordinator._get_engine_counts = lambda **kw: counts(coordinator, **kw)
        with self.assertRaises(IndexError):
            loop(coordinator, "front", "output", "back")
        self.assertEqual(len(coordinator.engines), 3)
        self.assertEqual(len(published), 1)
        self.assertEqual(len(published[0][0]), 4)


if __name__ == "__main__":
    unittest.main()
