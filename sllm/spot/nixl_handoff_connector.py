"""Native NIXL transport with explicit computed-prefix length for active handoff."""

from vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector import NixlConnector

from sllm.spot.model_context import ModelContextError
from sllm.vllm_nixl_handoff import KEY, validate_descriptor


class SpotServeNixlConnector(NixlConnector):
    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        descriptor = extra.get(KEY)
        if descriptor is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        validate_descriptor(descriptor)
        params = request.kv_transfer_params or {}
        if params.get("do_remote_prefill"):
            # The last sampled token has no KV yet. In particular, at a block
            # boundary there is no corresponding source block to read. Reserve
            # only the computed prefix; normal scheduling allocates the pending
            # token's slot after commit. Transport and completion stay native.
            count = descriptor["computed_tokens"] - num_computed_tokens
            if count <= 0 or params.get("remote_num_tokens") != descriptor["computed_tokens"]:
                raise ModelContextError("handoff_native_prefix_length_invalid")
            return count, True
        return 0, False
