"""Synthetic metadata tests only; no Ray cluster, GPU, checkpoint reads or copies."""

import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / 'deploy/cscc-ray/run_worker_storage_probe.py'
spec = importlib.util.spec_from_file_location('worker_storage_probe_tests', SCRIPT)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class StorageTests(unittest.TestCase):
    def test_mount_parser_does_not_disclose_sources_or_options(self):
        rows = probe.parse_mounts('1 0 0:1 / / rw - overlay overlay lowerdir=/secret\n'
                                  '2 1 0:2 / /home/ps2026004 rw - ceph secret-host:/ secret=credential\n')
        self.assertEqual(probe.containing_mount('/home/ps2026004/model', rows)['filesystem'], 'ceph')
        self.assertEqual(probe.containing_mount('/home/ps20260040', rows)['filesystem'], 'overlay')
        self.assertNotIn('secret', json.dumps(rows))

    def test_escaped_mountpoint(self):
        rows = probe.parse_mounts(r'3 1 8:1 / /local\040disk rw - ext4 /dev/sda rw')
        self.assertEqual(rows[0]['mountpoint'], '/local disk')

    def test_shared_ram_and_overlay_are_not_claimed_local(self):
        self.assertIn('do_not_stage', probe.storage_class('tmpfs'))
        self.assertIn('do_not_assume_local', probe.storage_class('ceph'))
        self.assertIn('do_not_assume_local', probe.storage_class('fuse.anything'))
        self.assertIn('unverified', probe.storage_class('overlay'))
        self.assertIn('unverified', probe.storage_class('ext4'))

    def test_capacity_and_permission_are_hints_not_write_test(self):
        with tempfile.TemporaryDirectory(prefix='storage-inventory-test-') as directory:
            rows = [{'mountpoint': '/', 'filesystem': 'overlay'}]
            row = probe.inspect_path(directory, rows, 1)
            self.assertTrue(row['exists'])
            self.assertTrue(row['capacity_at_snapshot_sufficient'])
            self.assertFalse(row['actual_write_test_performed'])
            self.assertFalse(row['locality_verified'])
            self.assertFalse(row['quota_and_eviction_policy_verified'])
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertFalse(probe.inspect_path(directory, rows, 10**30)['capacity_at_snapshot_sufficient'])
            self.assertFalse(probe.inspect_path(directory + '/absent', rows, 1)['exists'])

    def test_stat_error_is_reported_not_retried(self):
        with tempfile.TemporaryDirectory(prefix='storage-inventory-error-') as directory:
            with patch.object(probe.os, 'statvfs', side_effect=PermissionError) as stat:
                row = probe.inspect_path(directory, [], 1)
            self.assertEqual(row['error'], 'PermissionError')
            stat.assert_called_once()

    def test_model_size_uses_only_index_and_stat(self):
        with tempfile.TemporaryDirectory(prefix='storage-inventory-model-') as directory:
            model = Path(directory)
            names = [f'model-{i:05d}-of-00008.safetensors' for i in range(1, 9)]
            for name in names:
                (model / name).write_bytes(b'synthetic')
            index = model / 'model.safetensors.index.json'
            index.write_text(json.dumps({'weight_map': dict(enumerate(names))}))
            original = Path.read_text
            def only_index(path, *args, **kwargs):
                self.assertEqual(path, index)
                return original(path, *args, **kwargs)
            with patch.object(Path, 'read_text', only_index):
                self.assertEqual(probe.model_size(model), 8 * len(b'synthetic'))
            index.write_text(json.dumps({'weight_map': {'x': '../bad.safetensors'}}))
            with self.assertRaises(ValueError):
                probe.model_size(model)

    def test_completed_control_and_no_partial_or_duplicate_workers(self):
        with tempfile.TemporaryDirectory(prefix='storage-inventory-control-') as directory:
            path = Path(directory) / 'io-probe-state.json'
            good = {'status': 'sampled', 'phase': 'complete', 'completed_at': 'test',
                    'cleanup_errors': [], 'workers': [
                        {'node_id': str(i), 'status': 'sampled'} for i in range(4)]}
            path.write_text(json.dumps(good))
            probe.validate_control(path.parent)
            for change in ({'status': 'running'}, {'cleanup_errors': ['error']},
                           {'workers': good['workers'][:3]},
                           {'workers': [good['workers'][0]] * 4}):
                path.write_text(json.dumps({**good, **change}))
                with self.assertRaises(ValueError):
                    probe.validate_control(path.parent)

    def test_no_model_libraries_copy_or_subprocess_imports(self):
        imported = set()
        for node in ast.walk(ast.parse(SCRIPT.read_text())):
            if isinstance(node, ast.Import):
                imported.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split('.')[0])
        self.assertFalse(imported & {'torch', 'vllm', 'numpy', 'cupy', 'shutil', 'subprocess'})


if __name__ == '__main__':
    unittest.main()
