"""Only new EP2 ownership and rollback guards; native execution is separate."""

import copy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import _verify_joining_weight_coverage, control, digest, validate_core
from test_nixl_handoff import target_fixture


def joining_fixture():
    core, scheduler, request, identity = target_fixture()
    core.vllm_config.parallel_config.data_parallel_size = 2
    core.vllm_config.load_config = NS(load_format="spotserve_resident_peer")
    core.vllm_config.kv_transfer_config.kv_role = "kv_consumer"
    core.has_coordinator = True
    core.dp_group = NS(size=lambda: 2, rank=lambda: 0)
    identity["parallel"] = {"ep_size": 2, "ep_rank": 0, "tp_size": 1, "pp_size": 1}
    identity["resident_weights"] = {
        "status": "verified_peer_model_weights", "ep_rank": 0, "ep_size": 2,
        "model_fingerprint": "model-fingerprint", "manifest_digest": "manifest",
        "transaction_id": "txn", "source_owner": "owner", "source_GPU": "gpu-source",
        "target_GPU": "gpu-target"}
    request.sampling_params.extra_args["spotserve_native_handoff"]["weight_manifest_digest"] = "manifest"
    return core, scheduler, request, identity


class JoiningHandoffTests(unittest.TestCase):
    def test_KV_content_diagnostic_only_uses_owned_received_blocks(self):
        core, scheduler, request, identity = joining_fixture()
        with patch("sllm.vllm_nixl_handoff._identity", return_value=identity):
            control(core, "capabilities", "txn", {})
        scheduler.add_request(request)
        with self.assertRaisesRegex(ModelContextError, "received_held"):
            control(core, "prefix_content_digest", "txn", {"blocks": [999]})
        scheduler.finished_recving_kv_req_ids.add(request.request_id)
        scheduler._update_waiting_for_remote_kv(request)
        with patch("sllm.vllm_nixl_handoff._identity", return_value={"digest": "observed"}) as rpc:
            self.assertEqual(control(core, "prefix_content_digest", "txn", {"blocks": [999]}),
                             {"digest": "observed"})
        rpc.assert_called_once_with(core, "nixl_handoff_prefix_content", ([7, 8],))

    def test_EP2_is_target_only_and_requires_real_group_and_peer_loader(self):
        core, scheduler, request, identity = joining_fixture()
        validate_core(core, allow_joining_target=True)
        with self.assertRaises(ModelContextError):
            validate_core(core)  # Cannot freeze a DP2 source via the DP1 path.
        core.vllm_config.load_config.load_format = "auto"
        with self.assertRaises(ModelContextError):
            validate_core(core, allow_joining_target=True)

    def test_EP2_admission_needs_verified_model_and_manifest_before_KV(self):
        core, scheduler, request, identity = joining_fixture()
        with self.assertRaisesRegex(ModelContextError, "verified_peer_weights"):
            scheduler.add_request(request)
        with patch("sllm.vllm_nixl_handoff._identity", return_value=identity):
            control(core, "capabilities", "txn", {})
        scheduler.add_request(request)
        self.assertIn(request.request_id, scheduler.requests)

    def test_two_rank_receipts_required_before_source_release(self):
        core, scheduler, request, identity = joining_fixture()
        other = copy.deepcopy(identity)
        other["gpu_uuid"], other["parallel"]["ep_rank"] = "other-GPU", 1
        other["resident_weights"].update(target_GPU="other-GPU", ep_rank=1)
        source = {"identity": {"gpu_uuid": "gpu-source", "resident_source": {
                    "transaction_id": "txn", "manifest_digest": "manifest", "owner": "owner"}},
                  "descriptor": {"model_fingerprint": "model-fingerprint"}}
        _verify_joining_weight_coverage(source, [identity, other], identity)
        with self.assertRaisesRegex(ModelContextError, "all_rank"):
            _verify_joining_weight_coverage(source, [identity], identity)
        other["resident_weights"]["manifest_digest"] = "stale"
        with self.assertRaisesRegex(ModelContextError, "owner_mismatch"):
            _verify_joining_weight_coverage(source, [identity, other], identity)

    def test_source_cannot_resume_on_missing_or_uncertain_target_abort(self):
        core, scheduler, request, identity = target_fixture()
        scheduler.handoff_source = {"transaction_id": "txn", "request_id": "source-request",
                                    "phase": "held", "descriptor": {"tokens": "same"}}
        for receipt in ({}, {"status": "target_aborted_after_native_receive", "transaction_id": "txn",
                            "descriptor_digest": digest({"tokens": "same"}),
                            "native_receive_success": False, "target_request_freed": True,
                            "target_committed": False}):
            with self.assertRaisesRegex(ModelContextError, "certain_precommit"):
                control(core, "resume_source_after_received_abort", "txn", {"abort_receipt": receipt})
        self.assertIsNotNone(scheduler.handoff_source)


if __name__ == "__main__":
    unittest.main()
