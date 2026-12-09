"""Local GNU-dd tests with synthetic files; never start Ray or a model."""

import ast
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'deploy/cscc-ray/run_worker_sequential_probe.py'
spec = importlib.util.spec_from_file_location('sequential_probe_tests', SCRIPT)
probe = importlib.util.module_from_spec(spec)
with patch.object(sys, 'path', [str(SCRIPT.parent), *sys.path]):
    spec.loader.exec_module(probe)


class SequentialTests(unittest.TestCase):
    def test_command_has_fixed_read_limit_and_null_output(self):
        command = probe.dd_command('/usr/bin/dd', Path('/model/weights'))
        self.assertEqual(command, ['/usr/bin/dd', 'if=/model/weights', 'of=/dev/null',
                                   'bs=16M', 'count=4', 'iflag=fullblock', 'status=progress'])
        self.assertFalse(any('direct' in a or 'nocache' in a for a in command))

    def test_parse_final_byte_count_not_progress(self):
        text = '10 bytes copied, 1 s\r20 bytes copied, 2 s\n4+0 records in\n67108864 bytes (67 MB) copied, 3 s, 22 MB/s\n'
        self.assertEqual(probe.parse_dd_bytes(text), probe.BYTES_PER_FILE)
        self.assertEqual(probe.parse_dd_bytes('1 byte copied, 0.1 s, 10 B/s'), 1)
        with self.assertRaises(ValueError):
            probe.parse_dd_bytes('unsupported dd implementation')

    @unittest.skipUnless(shutil.which('dd'), 'GNU dd unavailable')
    def test_real_bounded_read_of_sparse_synthetic_file(self):
        with tempfile.TemporaryDirectory(prefix='bounded-dd-test-') as directory:
            path = Path(directory) / 'synthetic'
            with path.open('wb') as stream:
                stream.truncate(probe.BYTES_PER_FILE)
            before = path.stat()
            result = probe.read_one(shutil.which('dd'), path, 30)
            self.assertEqual(result['status'], 'read', result)
            self.assertEqual(result['bytes'], probe.BYTES_PER_FILE)
            self.assertEqual(path.stat().st_size, before.st_size)
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    @unittest.skipUnless(shutil.which('dd'), 'GNU dd unavailable')
    def test_eof_is_not_success(self):
        with tempfile.TemporaryDirectory(prefix='bounded-dd-short-') as directory:
            path = Path(directory) / 'synthetic'
            path.write_bytes(b'x')
            result = probe.read_one(shutil.which('dd'), path, 30)
            self.assertEqual(result['status'], 'blocked')
            self.assertIn('short dd read', result['error'])

    def test_expired_deadline_does_not_start_process(self):
        with patch.object(probe.subprocess, 'Popen') as popen, self.assertRaises(TimeoutError):
            probe.read_one('dd', Path('/unused'), 0)
        popen.assert_not_called()

    def test_nonzero_dd_exit_stops_without_retry(self):
        proc = MagicMock(pid=99999999, returncode=1)
        proc.communicate.return_value = (None, 'dd: synthetic failure')
        proc.poll.return_value = 1
        with patch.object(probe.subprocess, 'Popen', return_value=proc) as popen:
            result = probe.read_one('dd', Path('/synthetic'), 30)
        self.assertEqual(result['status'], 'blocked')
        self.assertIn('nonzero', result['error'])
        popen.assert_called_once()

    def test_timeout_kills_only_own_child_and_reports_unconfirmed_termination(self):
        proc = MagicMock(pid=99999999)
        proc.poll.return_value = None
        proc.communicate.side_effect = probe.subprocess.TimeoutExpired('dd', 5)
        with patch.object(probe.subprocess, 'Popen', return_value=proc) as popen, \
                patch.object(probe.time, 'monotonic', side_effect=[0, 31, 31]):
            result = probe.read_one('dd', Path('/synthetic'), 30)
        self.assertEqual(result['status'], 'blocked')
        self.assertTrue(result['termination_unconfirmed'])
        proc.kill.assert_called_once()
        popen.assert_called_once()

    def test_linear_index_expectation_is_not_file_per_rank(self):
        with tempfile.TemporaryDirectory(prefix='ep4-index-test-') as directory:
            root = Path(directory)
            names = [f'model-{i:05d}-of-00008.safetensors' for i in range(1, 9)]
            mapping = {f'model.layers.0.mlp.experts.{i}.w.weight': names[i] for i in range(8)}
            mapping['model.embed_tokens.weight'] = names[-1]
            (root / 'config.json').write_text('{"num_experts":8}')
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': mapping}))
            result = probe.static_ep4_index(root)
            self.assertEqual(result['status'], 'indexed')
            self.assertIn('not_runtime_audit', result['scope'])
            self.assertEqual(result['ranks'][1]['expected_expert_id_range'], [2, 3])
            self.assertEqual(result['ranks'][0]['files_containing_expected_tensors'], [names[0], names[1], names[7]])

    def test_unsupported_expert_count_is_not_fabricated(self):
        with tempfile.TemporaryDirectory(prefix='ep4-index-unsupported-') as directory:
            root = Path(directory)
            (root / 'config.json').write_text('{"num_experts":7}')
            (root / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
                str(i): f'model-{i:05d}-of-00008.safetensors' for i in range(1, 9)}}))
            self.assertEqual(probe.static_ep4_index(root)['status'], 'unsupported_expert_count_no_inference')

    def test_no_model_imports_or_privileged_commands(self):
        source = SCRIPT.read_text()
        modules = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                modules.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.add(node.module.split('.')[0])
        self.assertFalse(modules & {'torch', 'vllm', 'cupy', 'numpy'})
        self.assertNotIn('drop_caches', source)
        self.assertNotIn('sudo', source)


if __name__ == '__main__':
    unittest.main()
