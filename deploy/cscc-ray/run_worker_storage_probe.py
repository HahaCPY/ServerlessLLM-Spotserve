#!/usr/bin/env python3
"""Read-only mount/capacity inventory on four Ray GPU workers; no model copy."""

import argparse
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import time
import uuid
from zoneinfo import ZoneInfo

RESULTS = Path('/home/ps2026004/ServerlessLLM-Spotserve/results')
MODEL = Path('/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat')
PATHS = ('/tmp', '/var/tmp', '/scratch', '/local', '/local_scratch',
         '/mnt', '/mnt/local', '/mnt/nvme', '/dev/shm', '/home/ps2026004')
REMOTE_FS = {'ceph', 'fuse.ceph', 'nfs', 'nfs4', 'lustre', 'cifs', 'smb3',
             '9p', 'virtiofs', 'fuse.sshfs', 'fuse.glusterfs'}


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def save(path, report):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def parse_mounts(text):
    rows = []
    for line in text.splitlines():
        fields = line.split()
        if '-' not in fields or len(fields) < 7:
            continue
        split = fields.index('-')
        if split + 1 >= len(fields):
            continue
        mountpoint = re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), fields[4])
        # Never collect mount sources, options, Ceph credentials or environment.
        rows.append({'mount_id': fields[0], 'device_major_minor': fields[2],
                     'mountpoint': mountpoint, 'filesystem': fields[split + 1]})
    return rows


def containing_mount(path, mounts):
    matches = [row for row in mounts if path == row['mountpoint']
               or path.startswith(row['mountpoint'].rstrip('/') + '/')]
    return max(matches, key=lambda r: len(r['mountpoint'])) if matches else None


def storage_class(filesystem):
    if filesystem in {'tmpfs', 'ramfs'}:
        return 'memory_filesystem_do_not_stage_model'
    if filesystem in REMOTE_FS or filesystem.startswith('fuse.'):
        return 'shared_or_remote_or_fuse_do_not_assume_local'
    if filesystem == 'overlay':
        return 'container_overlay_backing_and_quota_unverified'
    if filesystem in {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs'}:
        return 'disk_filesystem_backing_locality_and_quota_unverified'
    return 'unknown_do_not_assume_local'


def inspect_path(name, mounts, required_bytes):
    path = Path(name)
    row = {'requested_path': name}
    try:
        row['exists'] = path.exists()
        if not row['exists']:
            return row
        row['is_directory'] = path.is_dir()
        if not row['is_directory']:
            return row
        resolved = str(path.resolve(strict=True))
        mount = containing_mount(resolved, mounts)
        stats = os.statvfs(resolved)
        row.update(resolved_path=resolved, mount=mount,
                   storage_class=storage_class(mount['filesystem']) if mount else 'unknown',
                   total_bytes=stats.f_blocks * stats.f_frsize,
                   available_bytes=stats.f_bavail * stats.f_frsize,
                   reported_read_only=bool(stats.f_flag & getattr(os, 'ST_RDONLY', 1)),
                   access_writable_hint=os.access(resolved, os.W_OK | os.X_OK),
                   capacity_at_snapshot_sufficient=stats.f_bavail * stats.f_frsize >= required_bytes,
                   actual_write_test_performed=False,
                   locality_verified=False, quota_and_eviction_policy_verified=False)
    except OSError as exc:
        row['error'] = type(exc).__name__
    return row


def inspect_worker(required_bytes):
    import ray
    node_id = str(ray.get_runtime_context().get_node_id())
    node = next(n for n in ray.nodes() if n['NodeID'] == node_id)
    mounts = parse_mounts(Path('/proc/self/mountinfo').read_text())
    return {'node_id': node_id, 'ip': node['NodeManagerAddress'],
            'hostname': socket.gethostname(), 'pid': os.getpid(), 'at': now(),
            'paths': [inspect_path(name, mounts, required_bytes) for name in PATHS]}


def model_size(model):
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    names = sorted(set(index['weight_map'].values()))
    if len(names) != 8 or any(Path(n).name != n or not n.endswith('.safetensors') for n in names):
        raise ValueError('expected eight plain checkpoint shard filenames')
    # Metadata only: do not open or read checkpoint payloads.
    return sum((model / name).stat().st_size for name in names)


def validate_control(control):
    report = json.loads((control / 'io-probe-state.json').read_text())
    workers = report.get('workers', [])
    if (report.get('status') != 'sampled' or report.get('phase') != 'complete'
            or report.get('cleanup_errors') != [] or not report.get('completed_at')
            or len(workers) != 4 or len({w.get('node_id') for w in workers}) != 4
            or any(w.get('status') != 'sampled' for w in workers)):
        raise ValueError('control must be a completed four-worker I/O sample with clean cleanup')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--gpu-wait-timeout-s', type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.gpu_wait_timeout_s) or not 0 < args.gpu_wait_timeout_s <= 300:
        parser.error('GPU wait timeout must be finite and in (0, 300]')
    control, output = args.control_dir.resolve(), args.output_dir.resolve()
    if (not output.is_relative_to(RESULTS) or output.exists()
            or output.is_relative_to(control)):
        raise ValueError('output must be new, inside shared results, separate from control')
    validate_control(control)
    size = model_size(MODEL)
    # A screening margin, not a guarantee against quotas/eviction or proof of safety.
    required = math.ceil(size * 1.25)
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'phase': 'provisioning', 'started_at': now(),
              'scope': 'read_only_worker_mount_and_capacity_inventory_not_copy_or_inference',
              'control_dir': str(control), 'output_dir': str(output),
              'model_shard_bytes': size, 'capacity_screen_bytes': required,
              'capacity_screen_margin': 1.25, 'workers': [],
              'logical_gpu_reservations': 4, 'gpu_compute_used': False,
              'model_payload_read': False, 'model_copied': False,
              'local_storage_confirmed': False,
              'not_verified': ['physical_storage_locality', 'write_permission',
                               'storage_quota_and_eviction_policy', 'copy_speed',
                               'full_model_load', 'inference', 'formal_performance']}
    state = output / 'storage-probe-state.json'
    save(state, report)
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    group, refs, code = None, [], 2
    try:
        ray.init(address='auto', namespace='storage-probe-' + uuid.uuid4().hex)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('storage inventory interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            ray.get_actor('controller', namespace='sllm')
        except ValueError:
            pass
        else:
            raise RuntimeError('serving controller exists; do not run concurrently')
        if ray.available_resources().get('GPU', 0) < ray.cluster_resources().get('GPU', 0):
            raise RuntimeError('other GPU allocations exist; do not run concurrently')
        group = placement_group([{'CPU': 1, 'GPU': 1} for _ in range(4)], strategy='STRICT_SPREAD')
        ready = group.ready()
        deadline = time.monotonic() + args.gpu_wait_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('four workers not provisioned; no retry')
            completed, _ = ray.wait([ready], timeout=min(15, remaining))
            if completed:
                ray.get(ready)
                break
            print('STORAGE_PROBE_WAITING_FOR_WORKERS:', ray.cluster_resources().get('GPU', 0), flush=True)
        report['phase'] = 'metadata_inventory'
        save(state, report)
        remote = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(inspect_worker)
        refs = [remote.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=group, placement_group_bundle_index=i,
        )).remote(required) for i in range(4)]
        rows = ray.get(refs, timeout=60)
        report['workers'] = rows
        if len(rows) != 4 or len({r['node_id'] for r in rows}) != 4:
            raise RuntimeError('four distinct workers not inventoried')
        if any(p.get('error') for r in rows for p in r['paths']):
            raise RuntimeError('path inspection errors; review partial inventory, no retry')
        report.update(status='inventoried', phase='complete')
        code = 0
    except BaseException as exc:
        report.update(status='blocked', error=repr(exc))
    finally:
        errors = []
        if code != 0:
            for ref in refs:
                try:
                    ray.cancel(ref, force=True)
                except Exception as exc:
                    errors.append(type(exc).__name__)
        if group is not None:
            try:
                remove_placement_group(group)
            except Exception as exc:
                errors.append(type(exc).__name__)
        report.update(cleanup_errors=errors, completed_at=now())
        if errors:
            report['status'], code = 'cleanup_needs_review', 2
        save(state, report)
        print('STORAGE_PROBE_RESULT=' + json.dumps(report), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
