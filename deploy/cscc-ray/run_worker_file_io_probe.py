#!/usr/bin/env python3
"""One bounded read-only mmap sample per GPU worker; no Torch/vLLM execution."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import time
import uuid
from zoneinfo import ZoneInfo

MIB = 1024 * 1024
SAMPLE_BYTES = 4 * MIB
EXPECTED_SHARDS = 8
READ_DEADLINE_S = 60
DEFAULT_MODEL = Path('/home/ps2026004/models/Qwen1.5-MoE-A2.7B-Chat')
RESULTS = Path('/home/ps2026004/ServerlessLLM-Spotserve/results')


def now():
    return datetime.now(ZoneInfo('Asia/Taipei')).isoformat()


def write(path, row):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(row, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def optional(path, limit=16384):
    try:
        return path.read_text()[:limit]
    except OSError:
        return None


def counters(text):
    result = {}
    for line in (text or '').splitlines():
        words = line.replace(':', ' ').split()
        if len(words) == 2:
            try:
                result[words[0]] = int(words[1])
            except ValueError:
                pass
    return result


def snapshot():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    base = Path('/sys/fs/cgroup')
    for line in (optional(Path('/proc/self/cgroup')) or '').splitlines():
        if line.startswith('0::'):
            candidate = (base / line[3:].lstrip('/')).resolve()
            if candidate.is_relative_to(base) and (candidate / 'memory.current').is_file():
                base = candidate
            break
    memory = counters(optional(base / 'memory.stat'))
    return {
        'at': now(), 'process': {
            'minor_faults': usage.ru_minflt, 'major_faults': usage.ru_majflt,
            'user_cpu_s': usage.ru_utime, 'system_cpu_s': usage.ru_stime,
            'max_rss_kib': usage.ru_maxrss,
            'io_counters': counters(optional(Path('/proc/self/io'))),
            'memory_status': '\n'.join(line for line in (optional(Path('/proc/self/status')) or '').splitlines()
                                      if line.startswith(('VmRSS:', 'VmSwap:', 'VmSize:'))),
        },
        'cgroup_v2': {
            'visible_cgroup_path': str(base),
            'memory_current': optional(base / 'memory.current'),
            'memory_max': optional(base / 'memory.max'),
            'memory_high': optional(base / 'memory.high'),
            'memory_events': counters(optional(base / 'memory.events')),
            'memory_stat': {key: memory[key] for key in ('anon', 'file', 'pgfault', 'pgmajfault') if key in memory},
            'memory_pressure': optional(base / 'memory.pressure'),
            'io_pressure': optional(base / 'io.pressure'),
            'cpu_pressure': optional(base / 'cpu.pressure'),
            'cpu_max': optional(base / 'cpu.max'),
            'cpu_stat': counters(optional(base / 'cpu.stat')),
        },
    }


def mount_info(model):
    matches = []
    for line in (optional(Path('/proc/self/mountinfo'), limit=262144) or '').splitlines():
        fields = line.split()
        if '-' not in fields or len(fields) < 7:
            continue
        mountpoint = fields[4].replace('\\040', ' ').replace('\\134', '\\')
        if str(model) == mountpoint or str(model).startswith(mountpoint.rstrip('/') + '/'):
            separator = fields.index('-')
            # Do not collect mount options or storage credentials.
            matches.append({'mountpoint': mountpoint, 'filesystem': fields[separator + 1]})
    return max(matches, key=lambda row: len(row['mountpoint'])) if matches else None


def shard_names(model):
    index = json.loads((model / 'model.safetensors.index.json').read_text())
    names = sorted(set(index['weight_map'].values()))
    if len(names) != EXPECTED_SHARDS:
        raise ValueError('expected exactly eight checkpoint shards')
    if any(Path(name).name != name or not name.endswith('.safetensors') for name in names):
        raise ValueError('invalid checkpoint filename')
    return names


def sample_file(path):
    """Hash four MiB after the file header using an explicitly read-only mapping."""
    started = time.monotonic()
    with path.open('rb') as stream:
        stat = os.fstat(stream.fileno())
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError('invalid safetensors header')
        header_bytes = int.from_bytes(raw, 'little')
        if not 0 < header_bytes <= 16 * MIB:
            raise ValueError('unexpected safetensors header length')
        offset = ((8 + header_bytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
        if offset + SAMPLE_BYTES > stat.st_size:
            raise ValueError('checkpoint too small for fixed sample')
        with mmap.mmap(stream.fileno(), SAMPLE_BYTES, access=mmap.ACCESS_READ, offset=offset) as mapping:
            content = mapping[:]
        elapsed = time.monotonic() - started
        digest = hashlib.sha256(content).hexdigest()
    return {'file': path.name, 'size_bytes': stat.st_size, 'offset': offset,
            'sample_bytes': SAMPLE_BYTES, 'mmap_read_s': elapsed,
            'sample_sha256': digest}


def run_samples(model, output):
    report = {'status': 'running', 'started_at': now(), 'hostname': socket.gethostname(),
              'pid': os.getpid(), 'model': str(model), 'passes': [],
              'protocol': {'shards': 8, 'sample_bytes_per_shard': SAMPLE_BYTES, 'passes': 2,
                           'read_deadline_s': READ_DEADLINE_S, 'cold_cache_guaranteed': False,
                           'imports_or_initializes_model': False, 'sample_is_not_full_weight_validation': True}}
    write(output / 'worker-result.json', report)
    started = time.monotonic()
    try:
        report['before'] = snapshot()
        report['mount'] = mount_info(model)
        names = shard_names(model)
        report['config_sha256'] = hashlib.sha256((model / 'config.json').read_bytes()).hexdigest()
        first = None
        for repeat in (1, 2):
            measured = {'pass': repeat, 'before': snapshot(), 'files': []}
            report['passes'].append(measured)
            for name in names:
                if time.monotonic() - started >= READ_DEADLINE_S:
                    raise TimeoutError('read sampling exceeded 60 seconds; no retry')
                report['current_file'] = name
                report['current_pass'] = repeat
                write(output / 'worker-result.json', report)
                measured['files'].append(sample_file(model / name))
                write(output / 'worker-result.json', report)
            measured['after'] = snapshot()
            measured['mmap_read_s'] = sum(row['mmap_read_s'] for row in measured['files'])
            measured['sample_bytes'] = sum(row['sample_bytes'] for row in measured['files'])
            fingerprints = [(row['file'], row['size_bytes'], row['offset'], row['sample_sha256'])
                            for row in measured['files']]
            if first is None:
                first = fingerprints
            elif first != fingerprints:
                raise ValueError('sample contents changed between passes')
        if time.monotonic() - started >= READ_DEADLINE_S:
            raise TimeoutError('read sampling exceeded 60 seconds; no retry')
        report['status'] = 'sampled'
    except BaseException as exc:
        report.update(status='blocked', error=repr(exc))
        raise
    finally:
        report['elapsed_s'] = time.monotonic() - started
        report['after'] = snapshot()
        report['completed_at'] = now()
        write(output / 'worker-result.json', report)
    return report


def read_worker(model, output):
    import ray
    context = ray.get_runtime_context()
    node_id = str(context.get_node_id())
    node = next(row for row in ray.nodes() if row['NodeID'] == node_id)
    output = Path(output)
    output.mkdir(exist_ok=False)
    identity = {'node_id': node_id, 'ip': node['NodeManagerAddress'],
                'hostname': socket.gethostname(), 'pid': os.getpid()}
    write(output / 'identity.json', identity)
    report = run_samples(Path(model), output)
    return {**identity, 'status': report['status'], 'output': str(output),
            'config_sha256': report['config_sha256'],
            'passes': [{'pass': row['pass'], 'mmap_read_s': row['mmap_read_s'],
                        'files': row['files']} for row in report['passes']]}


def validate_control(path, model):
    state = json.loads((path / 'probe-state.json').read_text())
    if (state.get('status') != 'blocked' or state.get('requests_sent') != 0
            or state.get('cleanup_errors') != [] or not state.get('completed_at')
            or state.get('phase') != 'engine_startup'
            or state.get('load_gate', {}).get('ready_ranks') != [2, 3]
            or state.get('source_backend_config', {}).get('pretrained_model_name_or_path') != str(model)):
        raise ValueError('control must be the completed load-gate failure for this model')
    return state


def validate_rows(rows):
    if len(rows) != 4 or len({row['node_id'] for row in rows}) != 4:
        raise ValueError('four distinct workers were not sampled')
    if any(row.get('status') != 'sampled' or len(row.get('passes', [])) != 2
           or any(len(p.get('files', [])) != 8 for p in row['passes']) for row in rows):
        raise ValueError('incomplete worker samples')
    if len({row['config_sha256'] for row in rows}) != 1:
        raise ValueError('model configs differ between workers')
    # Compare identity/content fields, not timings.
    fingerprints = [tuple((f['file'], f['size_bytes'], f['offset'], f['sample_sha256'])
                          for f in row['passes'][0]['files']) for row in rows]
    if len(set(fingerprints)) != 1:
        raise ValueError('sampled checkpoint ranges differ between workers')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--control-dir', type=Path, required=True)
    parser.add_argument('--gpu-wait-timeout-s', type=float, default=180)
    args = parser.parse_args()
    if not math.isfinite(args.gpu_wait_timeout_s) or not 0 < args.gpu_wait_timeout_s <= 300:
        parser.error('GPU wait must be positive and no greater than 300 seconds')
    output = args.output_dir.resolve()
    control = args.control_dir.resolve()
    if not output.is_relative_to(RESULTS) or output.exists() or output.is_relative_to(control):
        raise ValueError('output must be new, inside shared results, separate from control')
    validate_control(control, DEFAULT_MODEL)
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'phase': 'provisioning', 'started_at': now(),
              'scope': 'bounded_cpu_file_io_samples_not_inference_or_formal',
              'control_dir': str(control), 'output_dir': str(output), 'workers': [],
              'logical_gpu_reservations': 4, 'gpu_compute_used_by_probe': False,
              'cold_cache_guaranteed': False, 'not_verified': [
                  'full_model_load', 'GPU_copy_speed', 'inference', 'recovery', 'formal_performance']}
    write(output / 'io-probe-state.json', report)
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    group, refs, code = None, [], 2
    try:
        ray.init(address='auto', namespace='file-io-probe-' + uuid.uuid4().hex)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('file-I/O diagnostic interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            ray.get_actor('controller', namespace='sllm')
        except ValueError:
            pass
        else:
            raise RuntimeError('formal controller exists; do not run concurrently')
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
            print('IO_PROBE_WAITING_FOR_WORKERS:', ray.cluster_resources().get('GPU', 0), flush=True)
        report['phase'] = 'read_samples'
        write(output / 'io-probe-state.json', report)
        remote = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(read_worker)
        refs = [remote.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=group, placement_group_bundle_index=i,
        )).remote(str(DEFAULT_MODEL), str(output / f'worker-{i}')) for i in range(4)]
        rows = ray.get(refs, timeout=120)
        report['workers'] = rows
        validate_rows(rows)
        report.update(status='sampled', phase='complete')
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
                    errors.append(str(exc))
        if group is not None:
            try:
                remove_placement_group(group)
            except Exception as exc:
                errors.append(str(exc))
        report.update(cleanup_errors=errors, completed_at=now())
        if errors:
            report['status'], code = 'cleanup_needs_review', 2
        write(output / 'io-probe-state.json', report)
        print('IO_PROBE_RESULT=' + json.dumps(report), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
