#!/usr/bin/env python3
"""One bounded GNU dd read comparison; no model initialization or cache dropping."""

import argparse
import ast
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time
import uuid

from run_worker_file_io_probe import (
    DEFAULT_MODEL, RESULTS, counters, mount_info, now, optional,
    shard_names, snapshot, write,
)

MIB = 1024 * 1024
BYTES_PER_FILE = 64 * MIB
WORKER_DEADLINE_S = 180


def dd_command(binary, path):
    return [binary, 'if=' + str(path), 'of=/dev/null', 'bs=16M', 'count=4',
            'iflag=fullblock', 'status=progress']


def parse_dd_bytes(stderr):
    matches = re.findall(r'(?:^|\n)\s*(\d+) bytes?[^\n]*? copied,', stderr.replace('\r', '\n'))
    if not matches:
        raise ValueError('GNU dd byte count missing; do not infer successful full read')
    return int(matches[-1])


def process_sample(pid):
    root = Path('/proc') / str(pid)
    return {'at': now(), 'io': counters(optional(root / 'io')),
            'wait_channel': (optional(root / 'wchan') or '').strip() or None,
            'status': '\n'.join(line for line in (optional(root / 'status') or '').splitlines()
                                if line.startswith(('State:', 'VmRSS:', 'VmSwap:')))}


def read_one(binary, path, timeout_s):
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise TimeoutError('worker deadline reached before next dd; no retry')
    row = {'file': path.name, 'expected_bytes': BYTES_PER_FILE, 'status': 'running'}
    env = dict(os.environ, LC_ALL='C')
    started = time.monotonic()
    proc = subprocess.Popen(dd_command(binary, path), stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, env=env)
    row.update(pid=proc.pid, observations=[process_sample(proc.pid)])
    try:
        deadline = started + min(timeout_s, 30)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('dd exceeded its read deadline; no retry')
            try:
                _, stderr = proc.communicate(timeout=min(1, remaining))
                break
            except subprocess.TimeoutExpired:
                row['observations'].append(process_sample(proc.pid))
        row.update(elapsed_s=time.monotonic() - started, returncode=proc.returncode,
                   dd_output=stderr[-8192:])
        if proc.returncode != 0:
            raise RuntimeError('dd returned nonzero')
        row['bytes'] = parse_dd_bytes(stderr)
        if row['bytes'] != BYTES_PER_FILE:
            raise ValueError('short dd read; sample is incomplete')
        row.update(status='read', mib_s=row['bytes'] / MIB / row['elapsed_s'])
    except Exception as exc:
        row.update(status='blocked', error=repr(exc), elapsed_s=time.monotonic() - started)
    finally:
        if proc.poll() is None:
            proc.kill()
            try:
                _, stderr = proc.communicate(timeout=5)
                row.update(returncode=proc.returncode, dd_output=stderr[-8192:])
            except subprocess.TimeoutExpired:
                row['termination_unconfirmed'] = True
    return row


def static_ep4_index(model):
    """Expected file footprint only; not a measurement of runtime expert ownership."""
    config = json.loads((model / 'config.json').read_text())
    weight_map = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
    names = shard_names(model)
    count = int(config.get('num_experts') or config.get('num_local_experts') or 0)
    result = {'scope': 'hypothetical_linear_ep4_tp1_pp1_index_only_not_runtime_audit',
              'num_experts': count, 'checkpoint_shards': names, 'ranks': []}
    if count <= 0 or count % 4:
        result['status'] = 'unsupported_expert_count_no_inference'
        return result
    if any(re.search(r'\.experts\.(\d+)\.', name) and
           int(re.search(r'\.experts\.(\d+)\.', name)[1]) >= count for name in weight_map):
        raise ValueError('expert index outside configured expert count')
    per_rank = count // 4
    for rank in range(4):
        routed, shared = [], []
        for name, file in weight_map.items():
            match = re.search(r'\.experts\.(\d+)\.', name)
            if match:
                if rank * per_rank <= int(match[1]) < (rank + 1) * per_rank:
                    routed.append(file)
            else:
                shared.append(file)
        result['ranks'].append({'rank': rank,
            'expected_expert_id_range': [rank * per_rank, (rank + 1) * per_rank - 1],
            'routed_tensor_count': len(routed), 'other_tensor_count': len(shared),
            'files_containing_routed_tensors': sorted(set(routed)),
            'files_containing_other_tensors': sorted(set(shared)),
            'files_containing_expected_tensors': sorted(set(routed + shared))})
    result['status'] = 'indexed' if all(r['routed_tensor_count'] for r in result['ranks']) else 'expert_keys_not_recognized'
    return result


def loader_sources():
    spec = importlib.util.find_spec('vllm')
    if spec is None or not spec.origin:
        return {'status': 'package_not_found'}
    root = Path(spec.origin).parent
    result = {'version': version('vllm'), 'root': str(root), 'files': {}}
    targets = {
        'model_executor/model_loader/weight_utils.py': {'safetensors_weights_iterator'},
        'model_executor/layers/fused_moe/layer.py': {'weight_loader'},
        'model_executor/models/qwen2_moe.py': {'load_weights'},
        'config/load.py': set(),
    }
    for relative, functions in targets.items():
        path = root / relative
        if not path.is_file():
            result['files'][relative] = {'exists': False}
            continue
        raw = path.read_bytes()
        source = raw.decode()
        lines = source.splitlines()
        snippets = []
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in functions:
                snippets.append({'name': node.name, 'line': node.lineno,
                                 'source': '\n'.join(lines[node.lineno - 1:min(node.end_lineno, node.lineno + 109)])})
        result['files'][relative] = {'exists': True, 'sha256': hashlib.sha256(raw).hexdigest(),
                                    'fragments': snippets,
                                    'strategy_lines': [l.strip() for l in lines if 'safetensors_load_strategy' in l]}
    return result


def inspect_worker(model, output):
    import ray
    model, output = Path(model), Path(output)
    output.mkdir(exist_ok=False)
    node_id = str(ray.get_runtime_context().get_node_id())
    node = next(n for n in ray.nodes() if n['NodeID'] == node_id)
    report = {'status': 'running', 'started_at': now(), 'node_id': node_id,
              'pod_hostname': socket.gethostname(), 'ip': node['NodeManagerAddress'],
              'ray_node_name_not_proven_host': node.get('NodeName'),
              'physical_node_hint_unverified': {k: os.getenv(k) for k in
                  ('K8S_NODE_NAME', 'KUBERNETES_NODE_NAME', 'NODE_NAME') if os.getenv(k)},
              'pid': os.getpid(), 'mount': mount_info(model), 'passes': [],
              'tools_present': {k: bool(shutil.which(k)) for k in ('dd', 'iostat', 'nfsiostat', 'py-spy', 'kubectl')}}
    state = output / 'worker-result.json'
    write(state, report)
    try:
        binary = shutil.which('dd')
        if not binary:
            raise RuntimeError('dd is not installed; no installation or fallback attempted')
        names = shard_names(model)
        report['config_sha256'] = hashlib.sha256((model / 'config.json').read_bytes()).hexdigest()
        report['file_sizes'] = {n: (model / n).stat().st_size for n in names}
        if any(size < BYTES_PER_FILE for size in report['file_sizes'].values()):
            raise ValueError('checkpoint file smaller than bounded read')
        deadline = time.monotonic() + WORKER_DEADLINE_S
        for repeat in (1, 2):
            measured = {'pass': repeat, 'before': snapshot(), 'files': []}
            report['passes'].append(measured)
            for name in names:
                report.update(current_pass=repeat, current_file=name)
                write(state, report)
                read = read_one(binary, model / name, deadline - time.monotonic())
                measured['files'].append(read)
                write(state, report)
                if read['status'] != 'read':
                    raise RuntimeError('dd failed; inspect partial report, no retry')
            measured['after'] = snapshot()
            measured['bytes'] = sum(r['bytes'] for r in measured['files'])
            measured['dd_wall_s'] = sum(r['elapsed_s'] for r in measured['files'])
            measured['mib_s'] = measured['bytes'] / MIB / measured['dd_wall_s']
        report['loader_sources'] = loader_sources()
        report['status'] = 'sampled'
    except BaseException as exc:
        report.update(status='blocked', error=repr(exc))
        raise
    finally:
        report['completed_at'] = now()
        write(state, report)
    return {k: report[k] for k in ('node_id', 'pod_hostname', 'ip', 'ray_node_name_not_proven_host',
                                  'physical_node_hint_unverified', 'config_sha256', 'file_sizes',
                                  'mount', 'status', 'passes')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    control, output = args.control_dir.resolve(), args.output_dir.resolve()
    evidence = json.loads((control / 'io-probe-state.json').read_text())
    if (evidence.get('status') != 'sampled' or evidence.get('cleanup_errors') != []
            or evidence.get('phase') != 'complete' or not evidence.get('completed_at')):
        raise ValueError('control must be the completed bounded mmap diagnostic')
    if not output.is_relative_to(RESULTS) or output.exists() or output.is_relative_to(control):
        raise ValueError('output must be new and under shared results, separate from control')
    index = static_ep4_index(DEFAULT_MODEL)
    output.mkdir(parents=True, exist_ok=False)
    report = {'status': 'running', 'phase': 'provisioning', 'started_at': now(),
              'output_dir': str(output), 'control_dir': str(control), 'workers': [],
              'scope': 'bounded_sequential_io_and_static_loader_inspection_not_engine_or_formal',
              'bytes_per_file_per_pass': BYTES_PER_FILE, 'files_per_pass': 8, 'passes': 2,
              'maximum_explicit_read_bytes_all_workers': 4 * 2 * 8 * BYTES_PER_FILE,
              'cold_cache_guaranteed': False, 'gpu_compute_used': False,
              'logical_gpu_reservations': 4, 'expected_ep4_file_footprint': index,
              'not_verified': ['full_checkpoint_throughput', 'runtime_expert_ownership',
                               'tensor_copy_to_GPU', 'inference', 'recovery', 'formal_performance']}
    state = output / 'sequential-probe-state.json'
    write(state, report)
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    group, refs, code = None, [], 2
    try:
        ray.init(address='auto', namespace='sequential-probe-' + uuid.uuid4().hex)
        def interrupted(signum, frame):
            raise KeyboardInterrupt('sequential probe interrupted')
        signal.signal(signal.SIGTERM, interrupted)
        try:
            ray.get_actor('controller', namespace='sllm')
        except ValueError:
            pass
        else:
            raise RuntimeError('serving controller exists; do not run concurrently')
        if ray.available_resources().get('GPU', 0) < ray.cluster_resources().get('GPU', 0):
            raise RuntimeError('other GPU allocations exist; no concurrent diagnostic')
        group = placement_group([{'CPU': 1, 'GPU': 1} for _ in range(4)], strategy='STRICT_SPREAD')
        ref = group.ready()
        deadline = time.monotonic() + 180
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('four workers not provisioned; no retry')
            done, _ = ray.wait([ref], timeout=min(15, remaining))
            if done:
                ray.get(ref)
                break
            print('SEQUENTIAL_PROBE_WAITING_FOR_WORKERS:', ray.cluster_resources().get('GPU', 0), flush=True)
        report['phase'] = 'bounded_dd_reads'
        write(state, report)
        remote = ray.remote(num_cpus=1, num_gpus=0, max_retries=0)(inspect_worker)
        refs = [remote.options(scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=group, placement_group_bundle_index=i,
        )).remote(str(DEFAULT_MODEL), str(output / f'worker-{i}')) for i in range(4)]
        rows = ray.get(refs, timeout=240)
        report['workers'] = rows
        if len({r['node_id'] for r in rows}) != 4 or len({r['config_sha256'] for r in rows}) != 1:
            raise RuntimeError('worker identity/config mismatch')
        if any(r['file_sizes'] != rows[0]['file_sizes'] for r in rows):
            raise RuntimeError('checkpoint file sizes differ')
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
                    errors.append(type(exc).__name__)
        if group is not None:
            try:
                remove_placement_group(group)
            except Exception as exc:
                errors.append(type(exc).__name__)
        report.update(cleanup_errors=errors, completed_at=now())
        if errors:
            report['status'], code = 'cleanup_needs_review', 2
        write(state, report)
        print('SEQUENTIAL_PROBE_RESULT=' + json.dumps(report), flush=True)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
