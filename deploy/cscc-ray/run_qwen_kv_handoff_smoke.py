#!/usr/bin/env python3
"""Reuse the exercised Ray resource lifecycle for one native Qwen KV smoke."""

import time
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_qwen_ep2_ep4_peer_experiment as peer
import qwen_kv_smoke as smoke
import qwen_kv_smoke_gate as gate
from qwen_kv_smoke_runtime import HandoffFrontend
from qwen_ep2_baseline_runtime import cleanup_native, terminate_actors


class Probe(peer.BaselineProbe):
    def inspect(self, *args):
        checked = gate.inspect()
        return dict(super().inspect(*args), source_gate=checked)


class KVExperiment(peer.RayExperiment):
    def remaining(self, deadline):
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("qwen_KV_smoke_shared_grace_deadline_exceeded")
        return left

    def source_identity(self):
        rows = self.call(self.frontends["source"].source_identities.remote(), 30)
        for rank, row in enumerate(rows):
            identity = row["identity"]
            if (identity["gpu_uuid"] != self.identities["source"][rank]["gpu_uuid"]
                    or identity["qwen_peer_source"]["manifest_digest"] != self.manifests[rank]["manifest_digest"]
                    or row["core_overlay"]["installed_files_modified"] is not False):
                raise RuntimeError("qwen_KV_smoke_source_identity_not_from_owned_actors")
        return rows

    def prepare_target(self):
        return self.call(self.frontends["target"].prepare_target.remote(), 120)

    def prepare_request(self):
        # Includes first-request startup. No export, lease or source retirement
        # exists yet. Inner readiness limit is 120s; allow RPC observation slack.
        return self.call(self.frontends["source"].prepare_active_request.remote(self.prompt), 150)

    def freeze(self):
        return self.call(self.frontends["source"].freeze_active_request.remote(self.prompt), 30)

    def receive(self, frozen, deadline):
        left = self.remaining(deadline)
        return self.call(self.frontends["target"].receive.remote(frozen, left), left)

    def permit(self, received, deadline):
        rows = self.call(self.frontends["source"].authorize_retirement.remote(received), self.remaining(deadline))
        if (len(rows) != 2 or any(row.get("status") != "source_retirement_permitted"
                or row.get("transaction_id") != self.transaction
                or row.get("dp_rank") != rank
                or row.get("receipt_set_digest") != received["receipt_set_digest"]
                for rank, row in enumerate(rows))):
            raise RuntimeError("qwen_KV_smoke_two_matching_source_permits_required")
        self.permits = rows
        return rows

    def retire(self, deadline):
        self.remaining(deadline)
        if len(getattr(self, "permits", [])) != 2:
            raise RuntimeError("qwen_KV_smoke_no_retirement_without_permits")
        record = dict(frontend=terminate_actors(self.ray, [self.frontends["source"]],
                                                timeout_s=self.remaining(deadline)))
        if not record["frontend"]["confirmed"]:
            raise RuntimeError("qwen_KV_smoke_source_frontend_death_unconfirmed")
        record["native"] = cleanup_native(self.ray, self.output / "source", self.transaction + "-source")
        record["GPU_workers"] = peer.confirm_deaths(self.identities["source"], self.state["internal_Dashboard"])
        if not all(record[key]["confirmed"] for key in ("frontend", "native", "GPU_workers")):
            raise RuntimeError("qwen_KV_smoke_source_native_death_unconfirmed")
        self.remaining(deadline)
        return record

    def complete(self, deadline):
        return self.call(self.frontends["target"].commit_complete.remote(self.remaining(deadline)), 210)


def main(argv=None):
    import qwen_kv_core_overlay
    qwen_kv_core_overlay.install()
    # Configure this disposable process only. Remote actor classes have their
    # own importable module names and do not depend on these driver assignments.
    peer.Frontend, peer.Probe = HandoffFrontend, Probe
    peer.gate, peer.experiment, peer.RayExperiment = gate, smoke, KVExperiment
    return peer.main(argv, runtime_env={"worker_process_setup_hook": "qwen_kv_core_overlay.install"})


if __name__ == "__main__":
    raise SystemExit(main())
