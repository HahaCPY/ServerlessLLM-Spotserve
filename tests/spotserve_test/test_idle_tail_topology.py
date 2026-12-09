"""Idle-tail preparation only; no activation, KV transfer or GPU release."""

import ast
import asyncio
import copy
import hashlib
import os
from pathlib import Path
import sys
import tarfile
from types import MethodType, SimpleNamespace as NS
import unittest

from sllm.spot.context_fence_adapter import SourceContextFence, admission_fence, fenced_add_request
from sllm.spot.idle_tail_topology import IdleTailFrontendPreparation
from sllm.spot.model_context import ModelContextError
from sllm.vllm_candidate_control_group import ControlGroupSpec
from sllm.vllm_context_fence import core_fence_control, core_fence_state, defer_core_message, guard_core_utility
from sllm.vllm_frozen_weight_stage import frozen_context_weight_stage
from test_candidate_control_group import frozen_core
from test_context_fence import Kind, make_core
from test_native_topology_boundary import pinned_method

ROOT = Path(__file__).resolve().parents[2]


def source_core(rank, size):
    core = make_core(rank)
    request = core.scheduler.requests.pop("request")
    if rank < size:
        core.scheduler.requests[f"request-{rank}"] = request
    core.dp_group = NS(size=lambda: 4, rank=lambda: rank)
    core_fence_control(core, ("freeze", "control-test"))
    core.engines_running = False
    return core, core_fence_state(core, "control-test")


def fixture(size=3):
    spec = ControlGroupSpec("control-test", size, "127.0.0.1", 27130)
    pairs = [source_core(rank, size) for rank in range(4)]
    cores, sources = [row[0] for row in pairs], [row[1] for row in pairs]
    config = NS(data_parallel_size=4, tensor_parallel_size=1, pipeline_parallel_size=1,
                enable_eplb=False, data_parallel_external_lb=False, data_parallel_hybrid_lb=False)
    engines = [rank.to_bytes(2, "little") for rank in range(4)]
    client = NS(client_count=1, client_index=0, engine_ranks_managed=list(range(4)),
                core_engines=engines, core_engine=engines[0], eng_start_index=0, current_wave=0,
                engines_running=False, lb_engines=[[0, int(rank < size)] for rank in range(4)],
                vllm_config=NS(parallel_config=config),
                resources=NS(engine_dead=False),
                _spotserve_context_capabilities={"spotserve_context_fence": 1,
                    "active_transaction": spec.transaction_id, "phase": "holding", "error": None},
                reqs_in_flight={f"request-{rank}": engines[rank] for rank in range(size)})
    calls = []

    async def rpc(method, *args, engine):
        calls.append((method, args, engine))
        if method != "frozen_context_weight_stage":
            raise AssertionError("must use the narrow frozen utility")
        return frozen_context_weight_stage(cores[int.from_bytes(engine, "little")], *args)

    client._call_utility_async = rpc
    fence = SourceContextFence(client, spec.transaction_id)
    fence.status = fence.fence.phase = "frozen"
    fence.fence.transaction = spec.transaction_id
    fence.fence.gate.clear()
    control = [{"status": "probe_verified", "transaction_id": spec.transaction_id,
                "descriptor_id": spec.identity, "source_metadata_digest": source["metadata_digest"],
                "rank": rank, "candidate_size": size, "candidate_member": rank < size,
                "candidate_group_present": rank < size, "source_control_group_unchanged": True,
                "source_configuration_unchanged": True, "source_request_metadata_unchanged": True,
                "source_still_frozen": True, "serving_topology_activated": False,
                "kv_recovery_verified": False, "formal_ready": False} for rank, source in enumerate(sources)]
    preparation = IdleTailFrontendPreparation(fence, spec, sources, control)
    return preparation, cores, client, calls


class IdleTailBoundaryDiagnosis(unittest.TestCase):
    def test_empty_request_snapshot_does_not_include_deferred_ADD_or_ABORT(self):
        core, _ = frozen_core(3)
        core.scheduler.requests.clear()
        core._spotserve_context_snapshot = None  # Capture the idle source fixture.
        before = core_fence_state(core, "control-test")
        self.assertEqual(before["source_snapshot"]["requests"], [])
        for kind in (Kind.ADD, Kind.ABORT):
            self.assertTrue(defer_core_message(core, kind, "pending input", Kind))
        after = core_fence_state(core, "control-test")
        self.assertEqual(after["metadata_digest"], before["metadata_digest"])
        self.assertEqual(after["source_snapshot"]["requests"], [])
        self.assertEqual(len(core._spotserve_context_deferred), 2)

    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned vLLM source")
    def test_shorter_engine_list_with_old_load_counts_still_selects_removed_idle_rank(self):
        choose = pinned_method("core_client.py", "DPLBAsyncMPClient", "get_core_engine_for_request",
                               {"sys": sys})
        client = NS(core_engines=[rank.to_bytes(2, "little") for rank in range(3)],
                    lb_engines=[[0, 1], [0, 1], [0, 1], [0, 0]],
                    eng_start_index=0, client_count=1, reqs_in_flight={})
        with self.assertRaises(IndexError):
            choose(client, NS(data_parallel_rank=None, request_id="new-request"))
        self.assertEqual(client.reqs_in_flight, {})


class NativeIdleTailObservationTests(unittest.TestCase):
    def observe(self, core, source, payload=None):
        return frozen_context_weight_stage(core, "control-test", source["metadata_digest"],
                                          "inspect_idle_tail", {"target_size": 3} if payload is None else payload)

    def test_observation_includes_deferred_inputs_without_dequeue_pin_or_worker_RPC(self):
        core, source = source_core(3, 3)
        core.model_executor = NS(collective_rpc=lambda *_args, **_kwargs: self.fail("no worker RPC permitted"))
        core._spotserve_context_snapshot = None  # Capture this executor fixture before observation.
        source = core_fence_state(core, "control-test")
        before = dict(core.__dict__)
        report = self.observe(core, source)
        self.assertTrue(report["idle"])
        self.assertEqual(core.__dict__, before)
        self.assertEqual(core._spotserve_context_deferred, [])
        self.assertFalse(hasattr(core, "_spotserve_frozen_weight_pin"))
        self.assertFalse(hasattr(core, "_spotserve_frozen_weight_stage"))

    def test_idle_and_busy_sources_report_truthfully_without_mutating_source(self):
        for rank in range(4):
            core, source = source_core(rank, 3)
            before = dict(core.__dict__)
            report = self.observe(core, source)
            self.assertIs(report["idle"], rank == 3)
            self.assertEqual(core.__dict__, before)
            self.assertFalse(hasattr(core, "_spotserve_frozen_weight_stage"))
            self.assertFalse(hasattr(core, "_spotserve_weight_stage_txn"))
            guard_core_utility(core, "frozen_context_weight_stage")
            with self.assertRaises(ModelContextError):
                guard_core_utility(core, "collective_rpc")

    def test_deferred_ADD_or_ABORT_is_not_misreported_as_idle(self):
        for kind in (Kind.ADD, Kind.ABORT):
            core, source = source_core(3, 3)
            defer_core_message(core, kind, "pending", Kind)
            before = list(core._spotserve_context_deferred)
            report = self.observe(core, source)
            self.assertFalse(report["idle"])
            self.assertEqual(report["deferred_input_count"], 1)
            self.assertEqual(core._spotserve_context_deferred, before)
            self.assertEqual(core_fence_state(core, "control-test"), source)

    def test_invalid_geometry_transaction_digest_or_payload_rejects(self):
        for fault in ("size", "rank", "digest", "transaction", "payload", "running", "not_frozen"):
            core, source = source_core(3, 3)
            if fault == "size":
                core.dp_group.size = lambda: 3
            elif fault == "rank":
                core.dp_group.rank = lambda: 0
            elif fault == "digest":
                source["metadata_digest"] = "foreign"
            elif fault == "transaction":
                core._spotserve_context_txn = "foreign"
            elif fault == "running":
                core.engines_running = True
            elif fault == "not_frozen":
                core._spotserve_context_frozen = False
            payload = {"target_size": True} if fault == "payload" else None
            with self.assertRaises(ModelContextError, msg=fault):
                self.observe(core, source, payload)

    def test_legacy_weight_actions_and_all_previous_helper_bodies_match_immutable_r11(self):
        archive = ROOT.parents[1] / "cscc-frozen-binding-r11-build-context-20261112-r1.tar.gz"
        if not archive.is_file():
            self.skipTest("requires explicitly supplied immutable r11 source archive")
        self.assertEqual(hashlib.sha256(archive.read_bytes()).hexdigest(),
                         "65bc8f9bc1507a58c0dfc587164939a91a543b7effbdb203c93a421247a95660")
        relative = "sllm/vllm_frozen_weight_stage.py"
        with tarfile.open(archive) as source:
            old = ast.parse(source.extractfile(relative).read())
        current = ast.parse((ROOT / relative).read_text())
        old_methods = {node.name: node for node in old.body if isinstance(node, ast.FunctionDef)}
        new_methods = {node.name: node for node in current.body if isinstance(node, ast.FunctionDef)}
        self.assertEqual(set(new_methods) - set(old_methods), {"inspect_frozen_idle_tail"})
        for name, previous in old_methods.items():
            candidate = new_methods[name]
            if name == "frozen_context_weight_stage":
                candidate, previous = copy.deepcopy(candidate), copy.deepcopy(previous)
                candidate.body.pop(0)  # Explanatory docstring, not executable behavior.
                previous.body.pop(0)
                dispatch = candidate.body.pop(0)
                self.assertIsInstance(dispatch, ast.If)
                self.assertEqual(ast.unparse(dispatch.test), "action == 'inspect_idle_tail'")
                control_dispatch = candidate.body.pop(0)
                self.assertEqual(ast.unparse(control_dispatch.test),
                    "action in ('control_prepare', 'control_probe', 'control_bind', 'control_discard')")
                self.assertEqual(ast.unparse(control_dispatch.body[-1]),
                    "return frozen_control_probe(core, transaction_id, metadata_digest, action, payload)")
            self.assertEqual(ast.dump(candidate, include_attributes=False),
                             ast.dump(previous, include_attributes=False), name)


class IdleTailFrontendTests(unittest.IsolatedAsyncioTestCase):
    async def test_preparation_copies_members_load_counts_and_routes_without_source_change(self):
        for size in (2, 3):
            preparation, cores, client, calls = fixture(size)
            before = {key: getattr(client, key) for key in preparation.FIELDS}
            snapshots = [core_fence_state(core, "control-test") for core in cores]
            result = await preparation.prepare()
            self.assertEqual(result["status"], "frontend_shadow_prepared")
            self.assertEqual(len(calls), 4)
            self.assertEqual(preparation.routing_view.core_engines, client.core_engines[:size])
            self.assertEqual(preparation.routing_view.engine_ranks_managed, list(range(size)))
            self.assertEqual(len(preparation.routing_view.lb_engines), size)
            self.assertIsNot(preparation.routing_view.reqs_in_flight, client.reqs_in_flight)
            self.assertTrue(all(getattr(client, key) is value for key, value in before.items()))
            self.assertEqual([core_fence_state(core, "control-test") for core in cores], snapshots)
            self.assertFalse(result["resize_committed"])
            self.assertFalse(preparation.fence.fence.gate.is_set())

    async def test_busy_tail_deferred_tail_or_frontend_tail_route_prevents_preparation(self):
        for fault in ("tail_request", "deferred_ADD", "deferred_ABORT", "pending_output_route", "wrong_owner"):
            preparation, cores, client, _ = fixture()
            if fault == "tail_request":
                request = cores[0].scheduler.requests["request-0"]
                cores[3].scheduler.requests["late-request"] = copy.deepcopy(request)
                cores[3]._spotserve_context_snapshot = None
                preparation.sources[3] = core_fence_state(cores[3], "control-test")
                preparation.control_receipts[3]["source_metadata_digest"] = preparation.sources[3]["metadata_digest"]
                client.reqs_in_flight["late-request"] = client.core_engines[3]
            elif fault.startswith("deferred_"):
                defer_core_message(cores[3], Kind.ADD if fault.endswith("ADD") else Kind.ABORT, "pending", Kind)
            elif fault == "pending_output_route":
                client.reqs_in_flight["finished-not-acknowledged"] = client.core_engines[3]
            else:
                client.reqs_in_flight["request-0"] = client.core_engines[1]
            with self.assertRaises(ModelContextError, msg=fault):
                await preparation.prepare()
            self.assertEqual(len(client.core_engines), 4)
            self.assertFalse(preparation.fence.fence.gate.is_set())
            self.assertIsNone(preparation.routing_view)

    async def test_stale_missing_or_forged_observation_cannot_prepare(self):
        for fault in ("missing", "digest", "rank", "idle", "claim"):
            preparation, _, client, _ = fixture()
            original = client._call_utility_async

            async def rpc(*args, engine):
                row = await original(*args, engine=engine)
                if int.from_bytes(engine, "little") == 3:
                    if fault == "missing":
                        return None
                    field, value = {"digest": ("metadata_digest", "foreign"), "rank": ("dp_rank", 0),
                                    "idle": ("idle", False), "claim": ("formal_ready", True)}[fault]
                    row[field] = value
                return row

            client._call_utility_async = rpc
            with self.assertRaises(ModelContextError, msg=fault):
                await preparation.prepare()
            self.assertIsNone(preparation.routing_view)
            self.assertFalse(admission_fence(client).gate.is_set())

    async def test_wrong_coordinator_source_or_frontend_geometry_does_not_send_RPC(self):
        for fault in ("coordinator", "source_wave", "engine_dead", "load_count_shape", "open_gate"):
            preparation, _, client, calls = fixture()
            if fault == "coordinator":
                client._spotserve_context_capabilities["active_transaction"] = "foreign"
            elif fault == "source_wave":
                client.current_wave += 1
            elif fault == "engine_dead":
                client.resources.engine_dead = True
            elif fault == "load_count_shape":
                client.lb_engines.pop()
            else:
                admission_fence(client).gate.set()
            with self.assertRaises(ModelContextError, msg=fault):
                await preparation.prepare()
            self.assertEqual(calls, [])
            self.assertIsNone(preparation.routing_view)

    async def test_changed_routes_after_preparation_are_not_silently_replaced(self):
        preparation, _, client, _ = fixture()
        await preparation.prepare()
        client.reqs_in_flight["new-source-request"] = client.core_engines[0]
        with self.assertRaisesRegex(ModelContextError, "routes_changed"):
            preparation.probe_routing_binding()
        self.assertIn("new-source-request", client.reqs_in_flight)
        self.assertEqual(len(client.core_engines), 4)
        self.assertFalse(admission_fence(client).gate.is_set())

    async def test_probe_on_a_foreign_thread_is_rejected_before_binding(self):
        preparation, _, client, _ = fixture()
        original = {key: getattr(client, key) for key in preparation.FIELDS}
        await preparation.prepare()
        with self.assertRaisesRegex(ModelContextError, "original_frontend_event_loop"):
            await asyncio.to_thread(preparation.probe_routing_binding)
        self.assertTrue(all(getattr(client, key) is value for key, value in original.items()))
        self.assertFalse(admission_fence(client).gate.is_set())

    async def test_tampered_or_aliased_candidate_never_binds_to_the_live_frontend(self):
        for fault in ("removed_rank", "rank_list", "route_alias", "count_alias", "count_shape"):
            preparation, _, client, _ = fixture()
            before = {key: getattr(client, key) for key in preparation.FIELDS}
            await preparation.prepare()
            view = preparation.routing_view
            if fault == "removed_rank":
                view.core_engines.append(client.core_engines[3])
            elif fault == "rank_list":
                view.engine_ranks_managed.append(3)
            elif fault == "route_alias":
                view.reqs_in_flight = client.reqs_in_flight
            elif fault == "count_alias":
                view.lb_engines = client.lb_engines[:3]
            else:
                view.lb_engines[0] = [0]
            with self.assertRaisesRegex(ModelContextError, "detached", msg=fault):
                preparation.probe_routing_binding()
            self.assertTrue(all(getattr(client, key) is value for key, value in before.items()))
            self.assertFalse(admission_fence(client).gate.is_set())

    async def test_missing_runtime_action_fails_closed_without_falling_back_to_generic_RPC(self):
        preparation, _, client, _ = fixture()
        calls = []

        async def old_runtime(method, *args, engine):
            calls.append((method, args, engine))
            raise ModelContextError("frozen_weight_stage_action_or_payload_invalid")

        client._call_utility_async = old_runtime
        with self.assertRaisesRegex(ModelContextError, "action_or_payload_invalid"):
            await preparation.prepare()
        self.assertTrue(all(method == "frozen_context_weight_stage" for method, _, _ in calls))
        self.assertEqual(len(calls), 4)
        self.assertEqual(preparation.status, "reconciliation_required")
        self.assertFalse(admission_fence(client).gate.is_set())

    async def test_observation_timeout_is_bounded_single_use_and_does_not_retry(self):
        preparation, _, client, _ = fixture()
        preparation.timeout_s = .02
        calls = []

        async def wait(*args, **kwargs):
            calls.append(kwargs["engine"])
            await asyncio.Event().wait()

        client._call_utility_async = wait
        with self.assertRaises(asyncio.TimeoutError):
            await preparation.prepare()
        self.assertEqual(len(calls), 4)
        self.assertEqual(preparation.status, "reconciliation_required")
        self.assertFalse(admission_fence(client).gate.is_set())
        with self.assertRaisesRegex(ModelContextError, "single_use"):
            await preparation.prepare()
        self.assertEqual(len(calls), 4)

    async def test_pending_read_blocks_source_resume_and_new_admission_and_cancellation_stays_closed(self):
        preparation, _, client, _ = fixture()
        entered = asyncio.Event()
        delivered = []

        async def rpc(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        async def add(request):
            delivered.append(request)

        client._call_utility_async = rpc
        client._spotserve_add_request_unfenced_async = add
        task = asyncio.create_task(preparation.prepare())
        newcomer = asyncio.create_task(fenced_add_request(client, "new"))
        try:
            await asyncio.wait_for(entered.wait(), 1)
            with self.assertRaisesRegex(ModelContextError, "no_matching_paused_source"):
                await preparation.fence.resume_source()
            self.assertFalse(newcomer.done())
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(preparation.status, "reconciliation_required")
            self.assertFalse(admission_fence(client).gate.is_set())
            self.assertEqual(delivered, [])
        finally:
            task.cancel()
            newcomer.cancel()
            await asyncio.gather(task, newcomer, return_exceptions=True)

    @unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires native routing method")
    async def test_native_routing_binding_rolls_back_every_original_frontend_reference(self):
        for size in (2, 3):
            preparation, cores, client, _ = fixture(size)
            choose = pinned_method("core_client.py", "DPLBAsyncMPClient", "get_core_engine_for_request", {"sys": sys})
            client.get_core_engine_for_request = MethodType(choose, client)
            before = {key: getattr(client, key) for key in preparation.FIELDS}
            contents = copy.deepcopy((client.lb_engines, client.reqs_in_flight))
            snapshots = [core_fence_state(core, "control-test") for core in cores]
            await preparation.prepare()
            result = preparation.probe_routing_binding()
            self.assertEqual(result["status"], "frontend_binding_rolled_back")
            self.assertTrue(all(getattr(client, key) is value for key, value in before.items()))
            self.assertEqual((client.lb_engines, client.reqs_in_flight), contents)
            self.assertEqual(client.vllm_config.parallel_config.data_parallel_size, 4)
            self.assertEqual([core_fence_state(core, "control-test") for core in cores], snapshots)
            self.assertFalse(admission_fence(client).gate.is_set())
            with self.assertRaises(ModelContextError):
                preparation.probe_routing_binding()

    async def test_known_routing_error_restores_source_but_foreign_metadata_requires_reconciliation(self):
        for fault in ("routing_error", "foreign_owner"):
            preparation, _, client, _ = fixture()
            original = client.core_engines

            def choose(_):
                if fault == "foreign_owner":
                    client.core_engines = [b"foreign"]
                raise RuntimeError("injected_selection_error")

            client.get_core_engine_for_request = choose
            await preparation.prepare()
            expected = ModelContextError if fault == "foreign_owner" else RuntimeError
            with self.assertRaises(expected):
                preparation.probe_routing_binding()
            if fault == "routing_error":
                self.assertIs(client.core_engines, original)
                self.assertEqual(preparation.status, "routing_failed_source_restored")
            else:
                self.assertEqual(client.core_engines, [b"foreign"])
                self.assertEqual(preparation.status, "reconciliation_required")
            self.assertFalse(admission_fence(client).gate.is_set())

    async def test_uncertain_phase_during_probe_is_not_overwritten_as_success(self):
        preparation, _, client, _ = fixture()

        def choose(_):
            admission_fence(client).phase = "reconciliation_required"
            return client.core_engines[0]

        client.get_core_engine_for_request = choose
        await preparation.prepare()
        with self.assertRaisesRegex(ModelContextError, "unknown_binding_ownership"):
            preparation.probe_routing_binding()
        self.assertEqual(preparation.status, "reconciliation_required")
        self.assertFalse(admission_fence(client).gate.is_set())


@unittest.skipUnless(os.getenv("SPOTSERVE_PINNED_SOURCE_FIXTURE"), "requires pinned engine wrapper")
class NativeFrozenEntrypointTests(unittest.TestCase):
    def test_existing_native_weight_utility_reaches_read_only_inspector_without_new_patch(self):
        import test_frozen_binding_image as existing
        if not existing.R10.is_file():
            self.skipTest("immutable r10-r2 archive required")
        fixture = existing.BindingImageUpgradeTests()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        existing.image.install(fixture.vllm, fixture.sllm, ROOT, fixture.metadata)
        cls = next(node for node in ast.parse((fixture.vllm / "v1/engine/core.py").read_text()).body
                   if isinstance(node, ast.ClassDef) and node.name == "EngineCore")
        method = next(node for node in cls.body
                      if isinstance(node, ast.FunctionDef) and node.name == "frozen_context_weight_stage")
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), "native-wrapper", "exec"), namespace)
        core, source = source_core(3, 3)
        guard_core_utility(core, method.name)
        report = namespace[method.name](core, "control-test", source["metadata_digest"],
                                       "inspect_idle_tail", {"target_size": 3})
        self.assertTrue(report["idle"])
        self.assertEqual(report["deferred_input_count"], 0)
        self.assertFalse(hasattr(core, "_spotserve_weight_stage_txn"))


if __name__ == "__main__":
    unittest.main()
