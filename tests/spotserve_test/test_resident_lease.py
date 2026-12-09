"""ABI 2 time ownership with real handoff methods and CPU scheduler doubles."""

import copy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import (
    LEASE_PROTOCOL, MAX_LEASE_S, LeaseError, descriptor_duration, expired,
    lease_duration, local_deadline,
)
from sllm.vllm_nixl_handoff import KEY, control, digest, validate_descriptor
from test_nixl_handoff import descriptor, target_fixture


class DurationTests(unittest.TestCase):
    def test_invalid_or_unbounded_duration_rejected(self):
        for value in (True, False, 0, -1, float("nan"), float("inf"), MAX_LEASE_S + 1, "5", None):
            with self.subTest(value=value), self.assertRaises(LeaseError):
                lease_duration(value)

    def test_legacy_absolute_timestamp_never_silently_accepted(self):
        for case in ("only_legacy", "mixed", "wrong_protocol"):
            row = descriptor()
            if case != "wrong_protocol":
                row["deadline_monotonic_s"] = 1e12
            if case == "only_legacy":
                row.pop("lease_duration_s")
            if case == "wrong_protocol":
                row["lease_protocol"] = "legacy_absolute_v1"
            with self.subTest(case=case), self.assertRaises(ModelContextError):
                validate_descriptor(row)

    def test_unrelated_clock_origins_only_compare_with_owner_local_deadline(self):
        for origin in (1.0, 1e6, 1e12, -1e6):
            deadline = local_deadline(origin, 5)
            self.assertFalse(expired(deadline, origin + 4))
            self.assertTrue(expired(deadline, origin + 5))

    def test_controller_charges_entire_freeze_RPC_not_reply_arrival(self):
        # Simulated request at 100, reply at 102: a one-second lease is spent.
        deadline = local_deadline(100, 1, hard_deadline=500)
        self.assertTrue(expired(deadline, 102))
        self.assertFalse(expired(local_deadline(102, 1), 102))  # unsafe reset control
        self.assertEqual(local_deadline(100, 10, hard_deadline=103), 103)


def source_fixture():
    core, scheduler, _, target_identity = target_fixture()
    request = NS(request_id="src-req", sampling_params=NS(temperature=0), kv_transfer_params=None)
    scheduler.requests[request.request_id] = request
    row = {"request_id": "src-req", "all_token_ids": [10, 11, 12, 13],
           "output_token_ids": [12, 13], "num_computed_tokens": 3,
           "pending_token_ids": [13], "kv_block_ids": [[1, 2]]}
    snapshot = {"requests": [row]}
    identity = dict(target_identity, engine_id="source", gpu_uuid="gpu-source")
    return core, scheduler, identity, snapshot


class NativeLocalDeadlineTests(unittest.TestCase):
    def export(self, duration=5, now=100):
        core, scheduler, identity, snapshot = source_fixture()
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=now), \
                patch("sllm.vllm_nixl_handoff._identity", return_value=identity), \
                patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
            result = control(core, "freeze_export", "txn", {
                "model_fingerprint": "model-fingerprint", "lease_duration_s": duration})
        return core, scheduler, identity, snapshot, json.loads(json.dumps(result))

    def receive(self, export, *, target_now):
        core, scheduler, request, identity = target_fixture()
        request.sampling_params.extra_args[KEY] = copy.deepcopy(export["descriptor"])
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=target_now):
            scheduler.add_request(request)
            scheduler.finished_recving_kv_req_ids.add(request.request_id)
            scheduler._update_waiting_for_remote_kv(request)
            with patch("sllm.vllm_nixl_handoff._identity", return_value=identity):
                receipt = control(core, "target_receipt", "txn", {})
        return core, scheduler, request, identity, receipt

    def test_large_positive_and_negative_cross_host_offsets_do_not_change_protocol(self):
        for target_now in (1.0, 2e6):
            source_core, source, identity, snapshot, export = self.export(now=1e6)
            target_core, target, request, target_identity, receipt = self.receive(export, target_now=target_now)
            self.assertNotIn("deadline_monotonic_s", export["descriptor"])
            self.assertEqual(descriptor_duration(export["descriptor"]), 5)
            self.assertEqual(source.handoff_source["lease_deadline_monotonic_s"], 1e6 + 5)
            self.assertEqual(target.handoff_targets[request.request_id]["receive_deadline_monotonic_s"], target_now + 5)
            with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=1e6 + 1), \
                    patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
                self.assertEqual(control(source_core, "authorize_source_release", "txn", {"receipt": receipt})["status"],
                                 "source_release_authorized")
            with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=target_now + 1), \
                    patch("sllm.vllm_nixl_handoff._identity", return_value=target_identity):
                self.assertEqual(control(target_core, "commit_target", "txn", {"receipt_digest": digest(receipt)})["status"],
                                 "target_committed")

    def test_source_expiry_blocks_release_even_when_target_timer_is_still_valid(self):
        core, source, identity, snapshot, export = self.export(duration=1)
        _, target, request, _, receipt = self.receive(export, target_now=1e9)
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=102), \
                patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
            with self.assertRaisesRegex(ModelContextError, "matching_early_target_owned_ACK"):
                control(core, "authorize_source_release", "txn", {"receipt": receipt})
        self.assertEqual(source.handoff_source["phase"], "held")
        self.assertIn("src-req", source.requests)
        self.assertIn(request.request_id, target.requests)

    def test_status_poll_does_not_renew_target_timer_or_allow_late_commit(self):
        _, _, _, _, export = self.export(duration=1)
        core, target, request, identity, receipt = self.receive(export, target_now=500)
        deadline = target.handoff_targets[request.request_id]["receive_deadline_monotonic_s"]
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=502), \
                patch("sllm.vllm_nixl_handoff._identity", return_value=identity):
            control(core, "target_receipt", "txn", {})
            with self.assertRaisesRegex(ModelContextError, "local_lease_expired_keep_held"):
                control(core, "commit_target", "txn", {"receipt_digest": digest(receipt)})
        self.assertEqual(target.handoff_targets[request.request_id]["receive_deadline_monotonic_s"], deadline)
        self.assertEqual(target.handoff_targets[request.request_id]["phase"], "received_held")

    def test_receive_expiry_does_not_consume_native_completion_or_recompute(self):
        _, _, _, _, export = self.export(duration=1)
        _, scheduler, request, _ = target_fixture()
        request.sampling_params.extra_args[KEY] = export["descriptor"]
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=10):
            scheduler.add_request(request)
        scheduler.finished_recving_kv_req_ids.add(request.request_id)
        with patch("sllm.vllm_nixl_handoff.time.monotonic", return_value=12):
            self.assertFalse(scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(scheduler.native_receive_calls, 0)
        self.assertEqual(scheduler.handoff_targets[request.request_id]["phase"], "failed")

    def test_slow_export_expires_source_lease_without_freeing_pins(self):
        core, scheduler, identity, snapshot = source_fixture()
        with patch("sllm.vllm_nixl_handoff.time.monotonic", side_effect=[100, 102]), \
                patch("sllm.vllm_nixl_handoff._identity", return_value=identity) as pin, \
                patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
            with self.assertRaisesRegex(ModelContextError, "expired_during_export_keep_pins"):
                control(core, "freeze_export", "txn", {"model_fingerprint": "model-fingerprint", "lease_duration_s": 1})
        self.assertEqual(pin.call_count, 1)
        self.assertIsNotNone(scheduler.handoff_source)
        self.assertIn("src-req", scheduler.requests)

    def test_invalid_lease_fails_before_source_pin(self):
        core, scheduler, identity, snapshot = source_fixture()
        with patch("sllm.vllm_nixl_handoff._identity") as pin, \
                patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
            with self.assertRaisesRegex(ModelContextError, "duration_lease_invalid"):
                control(core, "freeze_export", "txn", {"model_fingerprint": "model-fingerprint", "lease_duration_s": 100})
        pin.assert_not_called()
        self.assertIsNone(scheduler.handoff_source)


if __name__ == "__main__":
    unittest.main()
