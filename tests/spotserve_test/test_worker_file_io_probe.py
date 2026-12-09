"""CPU-only, synthetic sparse checkpoints; no Ray cluster or model execution."""

import ast
import importlib.util
import json
import mmap
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / 'deploy/cscc-ray/run_worker_file_io_probe.py'
spec = importlib.util.spec_from_file_location('worker_io_probe_tests', SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class ReadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='worker-file-io-test-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model, self.output = self.root / 'model', self.root / 'output'
        self.model.mkdir()
        self.output.mkdir()
        self.names = [f'model-{i:05d}-of-00008.safetensors' for i in range(1, 9)]
        (self.model / 'config.json').write_text('{"model_type":"test"}')
        (self.model / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {f'parameter-{i}': name for i, name in enumerate(self.names)},
        }))
        for name in self.names:
            with (self.model / name).open('wb') as stream:
                stream.write((32).to_bytes(8, 'little'))
                stream.write(b' ' * 32)
                stream.truncate(mmap.PAGESIZE + probe.SAMPLE_BYTES)

    def test_two_fixed_read_only_passes_and_no_model_file_changes(self):
        before = {name: (self.model / name).stat().st_mtime_ns for name in self.names}
        with patch.object(probe, 'snapshot', return_value={'test_snapshot': True}):
            report = probe.run_samples(self.model, self.output)
        self.assertEqual(report['status'], 'sampled')
        self.assertFalse(report['protocol']['cold_cache_guaranteed'])
        self.assertFalse(report['protocol']['imports_or_initializes_model'])
        self.assertEqual(len(report['passes']), 2)
        for row in report['passes']:
            self.assertEqual(row['sample_bytes'], 32 * probe.MIB)
            self.assertEqual(len(row['files']), 8)
            self.assertTrue(all(f['offset'] == mmap.PAGESIZE for f in row['files']))
        self.assertEqual(before, {name: (self.model / name).stat().st_mtime_ns for name in self.names})

    def test_failed_read_is_not_retried_and_partial_evidence_is_saved(self):
        with patch.object(probe, 'snapshot', return_value={}), \
                patch.object(probe, 'sample_file', side_effect=OSError('test read failure')) as sample, \
                self.assertRaisesRegex(OSError, 'test read failure'):
            probe.run_samples(self.model, self.output)
        sample.assert_called_once()
        report = json.loads((self.output / 'worker-result.json').read_text())
        self.assertEqual(report['status'], 'blocked')
        self.assertEqual(report['current_file'], self.names[0])
        self.assertEqual(len(report['passes']), 1)

    def test_deadline_expires_before_another_read(self):
        with patch.object(probe, 'snapshot', return_value={}), \
                patch.object(probe.time, 'monotonic', side_effect=[0, 61, 61]), \
                patch.object(probe, 'sample_file') as sample, \
                self.assertRaisesRegex(TimeoutError, '60 seconds'):
            probe.run_samples(self.model, self.output)
        sample.assert_not_called()

    def test_repeat_content_mismatch_is_rejected(self):
        original = probe.sample_file
        count = 0
        def changed(path):
            nonlocal count
            row = original(path)
            count += 1
            if count > 8:
                row['sample_sha256'] = 'different'
            return row
        with patch.object(probe, 'snapshot', return_value={}), \
                patch.object(probe, 'sample_file', side_effect=changed), \
                self.assertRaisesRegex(ValueError, 'changed between passes'):
            probe.run_samples(self.model, self.output)

    def test_filename_escape_and_wrong_shard_count_are_rejected(self):
        index = self.model / 'model.safetensors.index.json'
        index.write_text(json.dumps({'weight_map': {str(i): '../' + name for i, name in enumerate(self.names)}}))
        with self.assertRaisesRegex(ValueError, 'filename'):
            probe.shard_names(self.model)
        index.write_text('{"weight_map":{"x":"only-one.safetensors"}}')
        with self.assertRaisesRegex(ValueError, 'eight'):
            probe.shard_names(self.model)

    def test_invalid_headers_are_rejected_without_large_allocation(self):
        bad = self.root / 'bad.safetensors'
        for header in (b'', bytes(8), (1 << 60).to_bytes(8, 'little')):
            bad.write_bytes(header)
            with self.assertRaises(ValueError):
                probe.sample_file(bad)


class ValidationTests(unittest.TestCase):
    def rows(self):
        return [{'node_id': str(i), 'status': 'sampled', 'config_sha256': 'same',
                 'passes': [{'pass': p, 'files': [
                     {'file': f'shard-{j}', 'size_bytes': 100, 'offset': 10,
                      'sample_sha256': 'hash', 'mmap_read_s': i + 0.5}
                     for j in range(8)]} for p in (1, 2)]} for i in range(4)]

    def test_cross_worker_timings_may_differ_but_content_must_match(self):
        rows = self.rows()
        probe.validate_rows(rows)
        rows[2]['passes'][0]['files'][0]['sample_sha256'] = 'different'
        with self.assertRaisesRegex(ValueError, 'ranges differ'):
            probe.validate_rows(rows)

    def test_duplicate_workers_and_incomplete_results_are_rejected(self):
        rows = self.rows()
        rows[1]['node_id'] = rows[0]['node_id']
        with self.assertRaisesRegex(ValueError, 'distinct'):
            probe.validate_rows(rows)
        rows = self.rows()
        rows[1]['passes'].pop()
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            probe.validate_rows(rows)
        rows = self.rows()
        rows[1]['config_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'configs differ'):
            probe.validate_rows(rows)

    def test_control_evidence_must_be_clean_completed_failure_for_same_model(self):
        with tempfile.TemporaryDirectory(prefix='worker-io-control-') as directory:
            root = Path(directory)
            state = {'status': 'blocked', 'phase': 'engine_startup', 'requests_sent': 0,
                     'cleanup_errors': [], 'completed_at': 'test',
                     'load_gate': {'ready_ranks': [2, 3]},
                     'source_backend_config': {'pretrained_model_name_or_path': str(probe.DEFAULT_MODEL)}}
            path = root / 'probe-state.json'
            path.write_text(json.dumps(state))
            self.assertEqual(probe.validate_control(root, probe.DEFAULT_MODEL), state)
            for update in ({'status': 'running'}, {'cleanup_errors': ['bad']}, {'requests_sent': 1}):
                path.write_text(json.dumps({**state, **update}))
                with self.assertRaises(ValueError):
                    probe.validate_control(root, probe.DEFAULT_MODEL)

    def test_module_never_imports_torch_vllm_or_gpu_libraries(self):
        tree = ast.parse(SCRIPT.read_text())
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name.split('.')[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module.split('.')[0])
        self.assertFalse(set(imported) & {'torch', 'vllm', 'cupy', 'numpy'})

    def test_counter_parser_ignores_non_numeric_fields(self):
        self.assertEqual(probe.counters('rchar: 100\nread_bytes: 0\nbad: max\n'),
                         {'rchar': 100, 'read_bytes': 0})


if __name__ == '__main__':
    unittest.main()
