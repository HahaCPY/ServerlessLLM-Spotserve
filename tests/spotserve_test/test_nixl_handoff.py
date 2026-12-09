"""Critical receive/hold/release contracts; CPU fixtures are not NIXL evidence."""

import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from types import ModuleType
import time
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.spot.resident_lease import LEASE_PROTOCOL
from sllm.vllm_nixl_handoff import NixlHandoffMixin, control, digest, validate_descriptor


def descriptor():
    return {"transaction_id": "txn", "source_engine_id": "source", "source_request_id": "src-req",
            "source_gpu_uuid": "gpu-source", "snapshot_digest": "frozen-digest",
            "all_tokens_digest": digest([10, 11, 12, 13]), "model_fingerprint": "model-fingerprint",
            "computed_prefix_digest": digest([10, 11, 12]),
            "computed_tokens": 3, "all_tokens_count": 4, "block_size": 2,
            "source_block_ids": [1, 2], "lease_protocol": LEASE_PROTOCOL, "lease_duration_s": 30.0}


class NativeFixture:
    def __init__(self, *args, **kwargs):
        self.requests, self.finished_recving_kv_req_ids, self.failed_recving_kv_req_ids = {}, set(), set()
        self.block_size, self.native_receive_calls = 2, 0
        self.kv_cache_manager = NS(get_block_ids=lambda key: ([7, 8],))

    def add_request(self, request):
        self.requests[request.request_id] = request

    def has_requests(self):
        return bool(self.requests)

    def has_finished_requests(self):
        return False

    def _update_waiting_for_remote_kv(self, request):
        self.native_receive_calls += 1
        if request.request_id not in self.finished_recving_kv_req_ids:
            return False
        self.finished_recving_kv_req_ids.remove(request.request_id)
        request.num_computed_tokens = 3
        return True


class Scheduler(NixlHandoffMixin, NativeFixture):
    pass


def target_fixture():
    desc = descriptor()
    p = NS(data_parallel_size=1, tensor_parallel_size=1, pipeline_parallel_size=1,
           data_parallel_rank=0, enable_eplb=False)
    config = NS(parallel_config=p, additional_config={"spotserve_checkpoint_fingerprint": "model-fingerprint"},
                speculative_config=None, lora_config=None, kv_transfer_config=NS(kv_buffer_device="cuda"),
                model_config=NS(enforce_eager=True, is_encoder_decoder=False, multimodal_config=None))
    connector = type("SpotServeNixlConnector", (), {"export_active_request": lambda *args: {}})()
    scheduler = Scheduler(vllm_config=config)
    scheduler.get_kv_connector = lambda: connector
    request = NS(request_id="target-req", prompt_token_ids=[10, 11, 12, 13], output_token_ids=[],
                 num_computed_tokens=0,
                 kv_transfer_params={"do_remote_prefill": True, "remote_engine_id": "source",
                                     "remote_request_id": "src-req", "remote_block_ids": [1, 2],
                                     "remote_num_tokens": 3},
                 sampling_params=NS(temperature=0, extra_args={"spotserve_native_handoff": desc}))
    core = NS(scheduler=scheduler, vllm_config=config, has_coordinator=False, client_count=1,
              async_scheduling=False, batch_queue=None)
    identity = {"engine_id": "target", "gpu_uuid": "gpu-target", "KV_allocation_digest": "target-allocation",
                "cache_dtypes": ["torch.bfloat16"], "cache_layers": 32, "layout": "HND", "block_size": 2}
    return core, scheduler, request, identity


class HandoffContracts(unittest.TestCase):
    def test_opt_in_connector_reserves_only_existing_KV_and_keeps_native_default(self):
        native_module = "vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector"
        module = ModuleType(native_module)
        module.NixlConnector = type("Native", (), {
            "get_num_new_matched_tokens": lambda *args: (99, False)})
        spec = importlib.util.spec_from_file_location(
            "handoff_connector_fixture", Path(__file__).resolve().parents[2] /
            "sllm/spot/nixl_handoff_connector.py")
        loaded = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {native_module: module}):
            spec.loader.exec_module(loaded)
        connector = loaded.SpotServeNixlConnector()
        desc = descriptor()
        desc.update(computed_tokens=4, all_tokens_count=5)
        request = NS(sampling_params=NS(extra_args={"spotserve_native_handoff": desc}),
                     kv_transfer_params={"do_remote_prefill": True, "remote_num_tokens": 4})
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (4, True))
        request.sampling_params.extra_args = None
        self.assertEqual(connector.get_num_new_matched_tokens(request, 0), (99, False))

    def test_sampled_but_uncomputed_token_does_not_require_source_block(self):
        desc = descriptor()
        desc.update(computed_tokens=4, all_tokens_count=5)
        self.assertIs(validate_descriptor(desc), desc)
        desc["source_block_ids"] = [1]
        with self.assertRaisesRegex(ModelContextError, "block_coverage"):
            validate_descriptor(desc)

    def test_native_receive_success_is_held_until_receipt_bound_commit(self):
        core, scheduler, request, identity = target_fixture()
        scheduler.add_request(request)
        self.assertFalse(scheduler._update_waiting_for_remote_kv(request))
        self.assertTrue(scheduler.has_requests())
        scheduler.finished_recving_kv_req_ids.add(request.request_id)
        self.assertFalse(scheduler._update_waiting_for_remote_kv(request))
        self.assertFalse(scheduler.has_requests())
        with patch("sllm.vllm_nixl_handoff._identity", return_value=identity):
            receipt = control(core, "target_receipt", "txn", {})
            self.assertEqual(receipt["status"], "target_owned_received_held")
            self.assertTrue(receipt["target_owned"])
            self.assertEqual(receipt["resumed_output_tokens"], 0)
            with self.assertRaisesRegex(ModelContextError, "receipt_mismatch"):
                control(core, "commit_target", "txn", {"receipt_digest": "wrong"})
            control(core, "commit_target", "txn", {"receipt_digest": digest(receipt)})
        self.assertTrue(scheduler.has_requests())
        self.assertTrue(scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(scheduler.native_receive_calls, 2)  # Not consumed twice after commit.

    def test_failed_receive_does_not_fall_back_to_recompute(self):
        core, scheduler, request, identity = target_fixture()
        scheduler.add_request(request)
        scheduler.failed_recving_kv_req_ids.add(request.request_id)
        scheduler.finished_recving_kv_req_ids.add(request.request_id)
        self.assertFalse(scheduler._update_waiting_for_remote_kv(request))
        self.assertEqual(scheduler.native_receive_calls, 0)
        self.assertEqual(control(core, "target_receipt", "txn", {})["status"], "failed")

    def test_wrong_model_or_prefix_is_rejected_before_admission(self):
        for changed in ("model", "tokens"):
            core, scheduler, request, identity = target_fixture()
            if changed == "model":
                request.sampling_params.extra_args["spotserve_native_handoff"]["model_fingerprint"] = "other-model"
            else:
                request.prompt_token_ids[0] = 99
            with self.subTest(changed=changed), self.assertRaisesRegex(ModelContextError, "identity_prefix"):
                scheduler.add_request(request)
            self.assertFalse(scheduler.requests)

    def test_missing_or_source_dependent_ACK_cannot_release_source(self):
        core, scheduler, request, identity = target_fixture()
        snapshot = {"request": "unchanged"}
        scheduler.handoff_source = {"transaction_id": "txn", "request_id": "src-req",
                                    "snapshot": snapshot, "snapshot_digest": digest(snapshot),
                                    "lease_deadline_monotonic_s": time.monotonic() + 30,
                                    "descriptor": descriptor(), "identity": dict(identity, engine_id="source", gpu_uuid="gpu-source")}
        receipt = {"status": "target_owned_received_held", "transaction_id": "txn",
                   "descriptor_digest": digest(scheduler.handoff_source["descriptor"]),
                   "target_owned": True, "source_dependent_lease": False, "native_receive_success": True,
                   "computed_tokens": 3, "resumed_output_tokens": 0, "target_block_ids": [7, 8],
                   "target_identity": identity}
        with patch("sllm.vllm_nixl_handoff._request_snapshot", return_value=(snapshot, digest(snapshot))):
            for bad in ({}, dict(receipt, source_dependent_lease=True), dict(receipt, target_owned=False)):
                with self.assertRaisesRegex(ModelContextError, "matching_early_target_owned_ACK"):
                    control(core, "authorize_source_release", "txn", {"receipt": bad})
            self.assertEqual(control(core, "authorize_source_release", "txn", {"receipt": receipt})["status"],
                             "source_release_authorized")


if __name__ == "__main__":
    unittest.main()
