"""Local contract tests, deliberately not cross-host runtime evidence."""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


canary = load("cross_host_canary_test_subject", ROOT / "deploy/cscc-ray/run_cross_host_lease_canary.py")
packager = load("cross_host_packager_test_subject", ROOT / "scripts/package_cross_host_lease_canary.py")
protocol = canary.load_protocol(dry_run=True)


class RayTaskError(Exception):
    pass


class Method:
    def __init__(self, method):
        self.method = method

    def remote(self, *args, **kwargs):
        try:
            return NS(value=self.method(*args, **kwargs), error=None)
        except Exception as exc:
            return NS(value=None, error=RayTaskError(str(exc)))


class Actor:
    def __init__(self, probe):
        self.probe = probe

    def __getattr__(self, name):
        return Method(getattr(self.probe, name))


def get(ref, timeout):
    assert timeout > 0
    if isinstance(ref, list):
        return [get(row, timeout) for row in ref]
    if ref.error is not None:
        raise ref.error
    return ref.value


class CanaryTests(unittest.TestCase):
    def test_identity_reports_logical_reservation_without_importing_CUDA(self):
        context = NS(get_node_id=lambda: "node", get_actor_id=lambda: "actor",
            get_placement_group_id=lambda: None, get_assigned_resources=lambda: {},
            get_accelerator_ids=lambda: {})
        fake_ray = NS(is_initialized=lambda: True, get_runtime_context=lambda: context)
        with patch.dict(sys.modules, {"ray": fake_ray, "torch": None}):
            identity = canary.ClockLeaseProbe().identity("epoch", 0)
        self.assertEqual(identity["ray_node_id"], "node")
        self.assertEqual(identity["actor_id"], "actor")
        self.assertEqual(identity["logical_gpu_ids"], [])

    def test_worker_timeout_argument_is_bounded_before_cluster_contact(self):
        for timeout in ("0", "301"):
            with self.subTest(timeout=timeout), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                canary.main(["--dry-run", "--request-one-worker", "--worker-wait-timeout-s", timeout])
            self.assertEqual(error.exception.code, 2)

    def test_same_kernel_or_missing_boot_id_cannot_claim_cross_host(self):
        for rows in (
            [{"ray_node_id": "a", "kernel_boot_id": "same"},
             {"ray_node_id": "b", "kernel_boot_id": "same"}],
            [{"ray_node_id": "a", "kernel_boot_id": None},
             {"ray_node_id": "b", "kernel_boot_id": "other"}],
        ):
            with self.subTest(rows=rows), self.assertRaisesRegex(RuntimeError, "unknown_host_identity"):
                canary.audit_identities(rows)

    def test_distinct_kernel_pair_selected_but_duplicate_ray_identity_rejected(self):
        rows = [{"ray_node_id": str(i), "physical_host_id": boot, "host_identity_verified": True,
                 "pod_uid": f"uid{i}", "kubernetes_node_name": boot, "GPU_capacity": 1}
                for i, boot in enumerate(("a", "a", "b"))]
        self.assertEqual(canary.audit_identities(rows), (0, 2))
        rows[1]["ray_node_id"] = "0"
        with self.assertRaisesRegex(RuntimeError, "identity_mismatch"):
            canary.audit_identities(rows)

    def test_real_helper_control_cases_with_synchronous_fake_transport(self):
        fake_ray = NS(get=get, exceptions=NS(RayTaskError=RayTaskError))
        checks = canary.run_cases(fake_ray, Actor(canary.ClockLeaseProbe()),
                                 Actor(canary.ClockLeaseProbe()), seconds=10, timeout=1)
        self.assertEqual(len(checks), 7)
        self.assertTrue(all(checks.values()), checks)

    def test_poll_and_duplicate_do_not_change_deadline_or_drop_expired_record(self):
        probe = canary.ClockLeaseProbe()
        with patch.object(canary.time, "monotonic", return_value=100):
            descriptor = probe.begin("txn", 1)
        self.assertNotIn("deadline_monotonic_s", descriptor)
        with patch.object(canary.time, "monotonic", return_value=102):
            self.assertFalse(probe.status("txn")["valid"])
            with self.assertRaisesRegex(ValueError, "no_renewal"):
                probe.receive(descriptor)
        self.assertEqual(probe.records["txn"]["deadline"], 101)
        self.assertIn("txn", probe.records)

    def test_invalid_begin_does_not_create_record_or_sleep(self):
        for seconds, delay in ((float("inf"), 0), (31, 0), (1, 2), (1, True)):
            probe = canary.ClockLeaseProbe()
            with self.subTest(seconds=seconds, delay=delay), patch.object(canary.time, "sleep") as sleep:
                with self.assertRaises(ValueError):
                    probe.begin("txn", seconds, reply_delay_s=delay)
                self.assertEqual(probe.records, {})
                sleep.assert_not_called()


class PackagingTests(unittest.TestCase):
    def test_four_regular_files_production_helper_hash_and_extracted_no_ray_dry_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive = directory / "payload.tar.gz"
            report = packager.package(archive)
            self.assertEqual(report["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())
            self.assertFalse(report["image_build_required"])
            with tarfile.open(archive) as tar:
                self.assertEqual(len(tar.getmembers()), 4)
                self.assertTrue(all(row.isfile() and "/" not in row.name for row in tar.getmembers()))
                tar.extractall(directory / "src", filter="data")
            production = (ROOT / "sllm/spot/resident_lease.py").read_bytes()
            self.assertEqual((directory / "src/lease_protocol.py").read_bytes(), production)
            manifest = json.loads((directory / "src/payload-manifest.json").read_text())
            self.assertEqual(manifest["sha256"], report["source_sha256"])
            # This interpreter has no Ray dependency; dry-run must not import Ray.
            result = subprocess.run([sys.executable, "-I", "-S",
                str(directory / "src/run_cross_host_lease_canary.py"), "--dry-run"],
                capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], "dry_run_no_Ray_import_or_submission")

    def test_existing_archive_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "exists.tar.gz"
            path.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                packager.package(path)
            self.assertEqual(path.read_bytes(), b"existing")

    def test_invalid_manifest_gets_persisted_failure_without_importing_ray(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            fake_script = directory / "run_cross_host_lease_canary.py"
            with patch.object(canary, "__file__", str(fake_script)), \
                    patch.object(canary, "load_protocol", return_value=protocol), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = canary.main(["--output-dir", str(directory / "result")])
            self.assertEqual(code, 2)
            report = json.loads((directory / "result/lease-canary-state.json").read_text())
            self.assertEqual(report["status"], "blocked")
            self.assertEqual(report["phase"], "payload_verification")
            self.assertEqual(report["cleanup_errors"], [])


class MainFlowTests(unittest.TestCase):
    def run_fake_cluster(self, *, same_kernel=False, bad_affinity=False, broken_hash=False,
                         only_head=False, request_one_worker=False, unknown_host=False,
                         changed_after=False):
        """Exercise actual main and actor bodies, not actual Ray scheduling."""
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            archive = directory / "payload.tar.gz"
            packager.package(archive)
            with tarfile.open(archive) as tar:
                tar.extractall(directory / "src", filter="data")
            subject = load("packaged_lease_canary_under_test", directory / "src/run_cross_host_lease_canary.py")
            if broken_hash:
                (directory / "src/lease_protocol.py").write_text("# corrupted payload\n")
                # Loading the helper precedes hash verification, but it cannot
                # contact Ray. Supply the valid module to reach verification.
                subject.load_protocol = lambda dry_run: protocol
            actors, killed, initialized, disconnected = [], [], [], []
            attestation = directory / "hosts.json"
            attestation.write_text(json.dumps({"node_to_physical_host": {
                "k8s-" + name: {"verified": True, "physical_host_id": "host-" + name,
                    "source": "platform_attested_mapping", "evidence_reference": "CPU-fixture-not-real-proof"}
                for name in ("a", "b")}}))

            class Remote:
                def __init__(self, cls, node=None, gpu=0):
                    self.cls, self.node, self.gpu = cls, node, gpu

                def options(self, *, scheduling_strategy):
                    assert scheduling_strategy.soft is False
                    return Remote(self.cls, scheduling_strategy.node_id, self.gpu)

                def remote(self):
                    if self.gpu:
                        self.node = "b"
                    probe = self.cls()
                    calls = []
                    def identity(epoch, rank):
                        calls.append(True)
                        return {
                            "ray_node_id": "wrong" if bad_affinity else self.node,
                            "actor_id": "actor-" + self.node, "rank": rank, "topology_epoch": epoch,
                            "evidence_stage": "lease_actor", "pod_name": "pod-" + self.node,
                            "pod_uid": ("replaced" if changed_after and len(calls) > 1 else "uid-" + self.node),
                            "kubernetes_node_name": None if unknown_host else "k8s-" + ("a" if same_kernel else self.node),
                        }
                    probe.identity = identity
                    actor = Actor(probe)
                    actor.gpu = self.gpu
                    actors.append(actor)
                    return actor

            def remote(**options):
                self.assertEqual(options["num_cpus"], 0)
                self.assertEqual(options["max_restarts"], 0)
                self.assertIn(options["num_gpus"], (0, 1))
                return lambda cls: Remote(cls, gpu=options["num_gpus"])

            def nodes():
                head = {"Alive": True, "NodeID": "head", "Resources": {"node:__internal_head__": 1}}
                if only_head:
                    return [head]
                return [head, *[{"Alive": True, "NodeID": name, "Resources": {"GPU": 1}}
                                for name in ("a", "b")]]

            def bounded_get(ref, timeout):
                return get(ref, timeout)

            def kill(actor, *, no_restart):
                self.assertIs(no_restart, True)
                self.assertIn(actor, actors)
                killed.append(actor)

            fake = NS(__version__="fake-not-runtime-proof", get=bounded_get, exceptions=NS(RayTaskError=RayTaskError),
                      init=lambda **kwargs: initialized.append(kwargs), remote=remote,
                      nodes=nodes, cluster_resources=lambda: {"GPU": 2}, available_resources=lambda: {"GPU": 2},
                      kill=kill, shutdown=lambda: disconnected.append(True))
            modules = {"ray": fake, "ray.util.scheduling_strategies": NS(
                NodeAffinitySchedulingStrategy=lambda **kwargs: NS(**kwargs))}
            with patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                code = subject.main(["--output-dir", str(directory / "result")]
                                    + ["--host-attestations", str(attestation)]
                                    + (["--request-one-worker"] if request_one_worker else []))
            report = json.loads((directory / "result/lease-canary-state.json").read_text())
            self.assertEqual(killed, actors)
            self.assertEqual(len(initialized), len(disconnected))
            self.assertEqual(report["cleanup_errors"], [])
            self.assertFalse(report["native_handoff_verified"])
            self.assertFalse(report["formal_ready"])
            self.assertEqual(sum(actor.gpu for actor in actors), 0)
            return code, report, initialized

    def test_success_path_creates_and_kills_only_owned_zero_resource_actors(self):
        code, report, initialized = self.run_fake_cluster()
        self.assertEqual(code, 0)
        self.assertEqual(len(initialized), 1)
        self.assertEqual(report["status"], "passed_cross_host_lease_control_only")
        self.assertTrue(report["host_identity_verified"])
        self.assertFalse(report["gpu_isolation_verified"])
        self.assertTrue(all(report["checks"].values()))

    def test_unproven_cross_host_or_bad_affinity_stops_and_cleans_actors(self):
        for option in ("same_kernel", "bad_affinity"):
            with self.subTest(option=option):
                code, report, _ = self.run_fake_cluster(**{option: True})
                self.assertEqual(code, 2)
                self.assertEqual(report["status"], "failed" if option == "bad_affinity" else "blocked")
                self.assertEqual(report["phase"], "existing_node_identity")
                self.assertEqual(report["checks"], {})

    def test_hash_mismatch_stops_before_cluster_connection(self):
        code, report, initialized = self.run_fake_cluster(broken_hash=True)
        self.assertEqual(code, 2)
        self.assertEqual(initialized, [])
        self.assertEqual(report["phase"], "payload_verification")
        self.assertIn("packaged_source_hash_mismatch", report["error"])

    def test_head_only_without_opt_in_records_count_and_never_requests_gpu(self):
        code, report, _ = self.run_fake_cluster(only_head=True)
        self.assertEqual(code, 2)
        self.assertEqual(report["initial_live_node_count"], 1)
        self.assertEqual(report["live_node_count_at_probe"], 0)
        self.assertFalse(report["GPU_resource_requests_added"])
        self.assertIn("count=0", report["error"])

    def test_old_worker_provisioning_flag_is_rejected_before_cluster_contact(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            canary.main(["--dry-run", "--request-one-worker"])

    def test_unknown_host_blocks_before_control_cases(self):
        code, report, _ = self.run_fake_cluster(unknown_host=True)
        self.assertEqual(code, 2)
        self.assertEqual(report["phase"], "existing_node_identity")
        self.assertIn("unknown_host_identity", report["error"])
        self.assertEqual(report["checks"], {})

    def test_worker_replaced_during_control_cases_is_failed_not_passed(self):
        code, report, _ = self.run_fake_cluster(changed_after=True)
        self.assertEqual(code, 2)
        self.assertEqual(report["status"], "failed")
        self.assertIn("worker_or_placement_changed", report["error"])


if __name__ == "__main__":
    unittest.main()
