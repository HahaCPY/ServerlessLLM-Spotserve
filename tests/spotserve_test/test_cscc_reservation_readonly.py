"""No real HTTP, Kubernetes, Ray connection, GPU or model operations."""

import ast
import contextlib
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/inspect_cscc_reservation_readonly.py"
spec = importlib.util.spec_from_file_location("cscc_reservation_readonly", SCRIPT)
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def envelope(rows):
    return {"result": True, "data": {"result": {"result": rows, "total": len(rows),
        "num_filtered": len(rows), "partial_failure_warning": None}}}


class ReaderTests(unittest.TestCase):
    def test_session_confirmation_is_required_before_any_HTTP_or_credential_read(self):
        with patch.object(reader, "Reader", side_effect=AssertionError("no network")), \
                patch.dict(reader.os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                reader.main([])

    def test_skip_ray_is_offline_without_credentials(self):
        with patch.dict(reader.os.environ, {}, clear=True), \
                patch.object(reader, "Reader", side_effect=AssertionError("no network")), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(reader.main(["--skip-ray"]), 0)
        report = json.loads(output.getvalue())
        self.assertFalse(report["GPU_requests_added"])
        self.assertFalse(report["jobs_submitted"])

    def test_different_session_stops_before_job_nodes_or_logs(self):
        calls, report = [], {}
        def get(path, **kwargs):
            calls.append(path)
            return {"session_name": "new-session"}
        with self.assertRaisesRegex(RuntimeError, "different_session"):
            reader.collect_ray(get, report, job_id="job", expected_session="old-session", pg_name="pg")
        self.assertEqual(calls, ["/api/version"])

    def collect(self, *, head="head", changed_end=False):
        calls, report = [], {}
        def get(path, **kwargs):
            calls.append(path)
            if path == "/api/version":
                return {"session_name": "changed" if changed_end and len(calls) > 1 else "original"}
            if path == "/api/jobs/job":
                return dict(submission_id="job", job_id="01", driver_node_id="head", status="FAILED",
                    start_time=1000, end_time=2000, entrypoint="SECRET_ENTRYPOINT", runtime_env="SECRET_ENV")
            if path.startswith("/api/v0/nodes"):
                return envelope([dict(node_id=head, is_head_node=True, state="ALIVE"),
                    dict(node_id="worker", is_head_node=False, state="ALIVE",
                         start_time_ms=3000, resources_total={"GPU": 1, "CPU": 4})])
            if path.startswith("/api/v0/placement_groups"):
                return envelope([])
            if path.startswith("/api/v0/actors"):
                return envelope([dict(actor_id="a", state="DEAD", runtime_env="SECRET_ENV")])
            if path == "/api/cluster_status?format=1":
                return {"clusterStatus": "No pending demands NOW"}
            if path.startswith("/api/v0/logs/file?"):
                self.assertTrue(kwargs["text"])
                return "saved monitor/GCS text"
            raise AssertionError(path)
        reader.collect_ray(get, report, job_id="job", expected_session="original", pg_name="owned-pg")
        return report, calls

    def test_current_state_is_not_claimed_as_historical_evidence(self):
        report, calls = self.collect()
        self.assertEqual(report["raylet_timeline"][0]["start_minus_job_end_s"], 1)
        self.assertEqual(report["placement_groups_after_failure"]["result"], [])
        self.assertNotIn("root_cause", report)
        self.assertNotIn("SECRET", json.dumps(report))
        self.assertTrue(any("filter_keys=name" in call for call in calls))
        self.assertTrue(any("filter_keys=job_id" in call for call in calls))

    def test_different_head_stops_without_reading_wrong_monitor_logs(self):
        with self.assertRaisesRegex(RuntimeError, "original_head_not_current"):
            self.collect(head="different-head")

    def test_session_change_at_end_invalidates_snapshot(self):
        with self.assertRaisesRegex(RuntimeError, "session_changed_during"):
            self.collect(changed_end=True)

    def test_partial_state_API_warning_is_preserved(self):
        data = envelope([])
        data["data"]["result"]["partial_failure_warning"] = "node unavailable"
        self.assertEqual(reader.state_rows(data)["partial_failure_warning"], "node unavailable")
        with self.assertRaises(ValueError):
            reader.state_rows({"result": False})

    def test_HTTP_transport_only_GET_no_retries_and_redacts_credentials(self):
        requests = []
        class Connection:
            def request(self, *args, **kwargs):
                requests.append((args, kwargs))
            def getresponse(self):
                return NS(status=200, read=lambda limit: b'{"logs":"Bearer dummy-secret cscc_testtoken"}')
            def close(self):
                pass
        with patch.object(reader.ssl, "create_default_context", return_value=object()), \
                patch.object(reader.http.client, "HTTPSConnection", return_value=Connection()):
            client = reader.Reader(reader.BASE, {"Authorization": "Bearer dummy-secret"}, "/CA")
            body = client.get("/api/version")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0][0][0], "GET")
        self.assertNotIn("dummy-secret", json.dumps(body))
        self.assertNotIn("cscc_testtoken", json.dumps(body))
        self.assertEqual(reader.redact("abc", "Bearer "), "abc")

    def test_HTTP_error_stops_instead_of_retry_or_showing_error_body(self):
        connection = NS(request=lambda *args, **kwargs: None,
            getresponse=lambda: NS(status=401, read=lambda limit: b"SECRET_ERROR_BODY"), close=lambda: None)
        with patch.object(reader.ssl, "create_default_context", return_value=object()), \
                patch.object(reader.http.client, "HTTPSConnection", return_value=connection) as factory:
            client = reader.Reader(reader.BASE, {"Authorization": "Bearer dummy"}, "/CA")
            with self.assertRaisesRegex(RuntimeError, "HTTP_401_stop_no_retry") as result:
                client.get("/api/version")
        self.assertEqual(factory.call_count, 1)
        self.assertNotIn("SECRET_ERROR_BODY", str(result.exception))

    def test_kubernetes_GETs_are_namespaced_and_do_not_dump_env_or_volumes(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            if command[2] == "pods":
                data = {"items": [{"metadata": {"name": "ray-session-gpu-workers-worker-x"},
                    "spec": {"nodeName": "gpu2", "containers": [{"name": "worker",
                        "env": ["SECRET_ENV"], "resources": {"requests": {"nvidia.com/gpu": "1"}}}]},
                    "status": {"phase": "Pending"}}, {"metadata": {"name": "unrelated"}}]}
            else:
                data = {"items": [{"involvedObject": {"name": "ray-session-gpu-workers-worker-x"},
                    "reason": "FailedScheduling", "message": "Insufficient nvidia.com/gpu"}]}
            return NS(returncode=0, stdout=json.dumps(data))
        report = reader.kubernetes_evidence(run)
        self.assertEqual(len(report["pods"]), 1)
        self.assertEqual(report["events"][0]["reason"], "FailedScheduling")
        self.assertNotIn("SECRET_ENV", json.dumps(report))
        for command in calls:
            self.assertEqual(command[:2], ["kubectl", "get"])
            self.assertIn(reader.NAMESPACE, command)

    def test_kubernetes_permission_failure_does_not_attempt_escalation_or_retry(self):
        calls = []
        def run(command, **kwargs):
            calls.append(command)
            return NS(returncode=1, stdout="", stderr="Forbidden SECRET")
        report = reader.kubernetes_evidence(run)
        self.assertEqual(len(calls), 1)
        self.assertNotIn("SECRET", json.dumps(report))

    def test_no_ray_import_or_task_creation_in_collector(self):
        tree = ast.parse(SCRIPT.read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
        self.assertFalse(any(name == "ray" or name.startswith("ray.") for name in imports))


if __name__ == "__main__":
    unittest.main()
