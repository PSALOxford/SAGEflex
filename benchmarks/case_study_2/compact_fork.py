"""Time compact OpenDSS references in an isolated, JAX-free fork coordinator.

The caller writes reference-setup.pkl, inputs.npz and fork-protocol.json.
Compared runs also provide one oracle-voltage.npy containing the full input
prefix. CPU-KLU validation chunks are outside the reference timing window.
"""

import argparse
from collections import Counter
import hashlib
from importlib import metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import platform
import sys
import time

import numpy as np

from benchmarks.case_study_2.compact_opendss import CompactOpenDSSReference


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _linux_memory(pid):
    fields = {}
    for line in Path(f'/proc/{pid}/smaps_rollup').read_text().splitlines():
        if ':' in line and len(line.split()) >= 2 and line.split()[1].isdigit():
            fields[line.split(':')[0]] = int(line.split()[1])*1024
    return dict(pid=pid, rss_bytes=fields['Rss'], pss_bytes=fields['Pss'],
                uss_bytes=fields['Private_Clean']+fields['Private_Dirty'])


def _solve_scenarios(multipliers):
    voltages, statuses = [], []
    for scale in multipliers:
        _reference.set_load_powers_kVA(scale*_setup['nominal_load_kVA'])
        statuses.append(_reference.solve())
        voltages.append(_reference.bus_voltage_pu())
    return np.stack(voltages), np.asarray(statuses), os.getpid()


def _warm_fork_worker(ready):
    _, converged, _ = _solve_scenarios(np.ones((1, len(_setup['nominal_load_kVA']))))
    ready.put(dict(memory=_linux_memory(os.getpid()), converged=bool(converged.all()),
                   native_threads=len(list(Path('/proc/self/task').iterdir()))))


def main():
    global _reference, _setup
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    protocol = json.loads((args.inputs_dir/'fork-protocol.json').read_text())
    with (args.inputs_dir/'reference-setup.pkl').open('rb') as stream:
        _setup = pickle.load(stream)
    with np.load(args.inputs_dir/'inputs.npz') as archive:
        multipliers = archive['multipliers']
    reference_only = protocol['oracle_mode'] == 'reference_only'
    if reference_only:
        oracle = None
        sageflex_by_batch = {}
    else:
        oracle = np.load(args.inputs_dir/'oracle-voltage.npy', mmap_mode='r')
        sageflex_by_batch = {row['batch_size']: row for row in protocol['sageflex']}
    voltage_rows = np.asarray(protocol['voltage_rows'])
    report = dict(phase='preparation', start_method='prepared_fork',
        multiprocessing_start_method='fork', coordinator_pid=os.getpid(),
        cpu_affinity=sorted(os.sched_getaffinity(0)), protocol=protocol, cpu=[],
        python=platform.python_version(),
        versions={package: metadata.version(package) for package in
                  ('numpy', 'scipy', 'OpenDSSDirect.py', 'dss-python-backend')},
        source_sha256={path.name: _file_sha256(path) for path in
                       (Path(__file__), Path(__file__).with_name('compact_opendss.py'))},
        inputs_sha256={name: _file_sha256(args.inputs_dir/name) for name in
                       ('reference-setup.pkl', 'inputs.npz', 'fork-protocol.json')},
        memory_scope='PSS/USS observations at warmed readiness and after batches; summed RSS includes shared pages.',
        timing='Full task dispatch, load assignment, solves, voltage return and concatenation; preparation, pool startup and warm-up are separate.')
    if not reference_only:
        report['inputs_sha256']['oracle-voltage.npy'] = _file_sha256(args.inputs_dir/'oracle-voltage.npy')

    def save():
        temporary = args.output/'cpu.json.tmp'
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        temporary.replace(args.output/'cpu.json')

    save()
    started = time.perf_counter()
    _reference = CompactOpenDSSReference(_setup)
    report.update(phase='running', reference_preparation_seconds=time.perf_counter()-started,
                  parent_memory_after_preparation=_linux_memory(os.getpid()),
                  parent_has_jax='jax' in sys.modules)
    save()
    for workers in protocol['workers']:
        native_threads = len(list(Path('/proc/self/task').iterdir()))
        # These diagnostics define the isolated prepared-fork execution contract.
        assert 'jax' not in sys.modules and native_threads == 1
        context = mp.get_context('fork')
        ready = context.Queue()
        started = time.perf_counter()
        with context.Pool(workers, _warm_fork_worker, (ready,)) as pool:
            warmed = [ready.get() for _ in range(workers)]
            setup_seconds = time.perf_counter()-started
            pids = [row['memory']['pid'] for row in warmed]
            for batch_size in protocol['batch_sizes']:
                chunks = np.array_split(multipliers[:batch_size], min(workers, batch_size))
                for _ in range(protocol['warmups']):
                    pool.map(_solve_scenarios, chunks)
                entry = dict(processes=workers, worker_pids=pids,
                    actual_unique_worker_count=len(set(pids)), start_method='prepared_fork',
                    parent_native_threads_before_fork=native_threads,
                    worker_ready=warmed, pool_setup_seconds=setup_seconds,
                    batch_size=batch_size, seconds=[], repetition_diagnostics=[])
                report['cpu'].append(entry)
                save()
                for repetition in range(protocol['repeats']):
                    started = time.perf_counter()
                    solved = pool.map(_solve_scenarios, chunks)
                    voltage = np.concatenate([row[0] for row in solved])
                    converged = np.concatenate([row[1] for row in solved])
                    seconds = time.perf_counter()-started
                    finite, comparison_finite = True, True
                    error, all_nodes_error = 0., 0.
                    minimum_signed, maximum_signed = np.inf, -np.inf
                    # Only diagnostics are chunked; the timed solve and return stay whole.
                    for start in range(0, batch_size, protocol['comparison_chunk_size']):
                        stop = min(start+protocol['comparison_chunk_size'], batch_size)
                        finite &= bool(np.isfinite(voltage[start:stop]).all())
                        if not reference_only:
                            difference = voltage[start:stop]-oracle[start:stop]
                            if not np.isfinite(difference).all():
                                comparison_finite = False
                            else:
                                selected = difference[:, voltage_rows]
                                error = max(error, float(np.max(np.abs(selected))))
                                all_nodes_error = max(all_nodes_error, float(np.max(np.abs(difference))))
                                minimum_signed = min(minimum_signed, float(selected.min()))
                                maximum_signed = max(maximum_signed, float(selected.max()))
                    diagnostic = dict(converged_count=int(converged.sum()), finite=finite,
                        reference_converged=bool(converged.all()), reference_voltage_finite=finite,
                        task_execution_pid_counts=dict(Counter(row[2] for row in solved)))
                    if reference_only:
                        diagnostic.update(max_voltage_error_pu=None,
                            max_voltage_error_all_nodes_pu=None, matched=None)
                    else:
                        diagnostic.update(
                            comparison_finite=comparison_finite,
                            max_voltage_error_pu=error if comparison_finite else None,
                            max_voltage_error_all_nodes_pu=all_nodes_error if comparison_finite else None,
                            min_signed_voltage_error_pu=minimum_signed if comparison_finite else None,
                            max_signed_voltage_error_pu=maximum_signed if comparison_finite else None,
                            matched=bool(converged.all() and finite and comparison_finite
                                and error <= protocol['voltage_tolerance']
                                and sageflex_by_batch[batch_size]['converged_count'] == batch_size))
                    entry['seconds'].append(seconds)
                    entry['repetition_diagnostics'].append(diagnostic)
                    matched = None if reference_only else all(row['matched'] for row in entry['repetition_diagnostics'])
                    median = float(np.median(entry['seconds']))
                    jax_seconds = None if reference_only else sageflex_by_batch[batch_size]['median_seconds']
                    entry.update(median_seconds=median, solves_per_second=batch_size/median,
                        converged_count=min(row['converged_count'] for row in entry['repetition_diagnostics']),
                        finite=all(row['finite'] for row in entry['repetition_diagnostics']),
                        reference_converged=all(row['reference_converged'] for row in entry['repetition_diagnostics']),
                        reference_voltage_finite=all(row['reference_voltage_finite'] for row in entry['repetition_diagnostics']),
                        max_voltage_error_pu=(None if reference_only or any(
                            row['max_voltage_error_pu'] is None for row in entry['repetition_diagnostics'])
                            else max(row['max_voltage_error_pu'] for row in entry['repetition_diagnostics'])),
                        max_voltage_error_all_nodes_pu=(None if reference_only or any(
                            row['max_voltage_error_all_nodes_pu'] is None for row in entry['repetition_diagnostics'])
                            else max(row['max_voltage_error_all_nodes_pu'] for row in entry['repetition_diagnostics'])),
                        matched=matched,
                        speedup_cpu_over_jax=median/jax_seconds if matched and jax_seconds is not None else None)
                    save()
                    print(f'CPU prepared_fork workers={workers} B={batch_size} '
                          f'repetition={repetition+1}: {seconds:.6f}s; matched={matched}', flush=True)
                    if repetition == protocol['repeats']-1:
                        np.save(args.output/f'voltage-w{workers}-b{batch_size}.npy', voltage)
                entry['memory_after_batch'] = [_linux_memory(pid) for pid in (os.getpid(), *pids)]
                save()
        ready.close()
        ready.join_thread()
    report['phase'] = 'complete'
    save()


if __name__ == '__main__':
    main()
