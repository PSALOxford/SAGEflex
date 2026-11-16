"""Run the complete CS2 external-reference catalogue in serial CPU pools."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


GIB = 1024**3
ROOT = Path(__file__).resolve().parents[2]


def available_memory_bytes():
    return next(int(line.split()[1])*1024
        for line in Path('/proc/meminfo').read_text().splitlines()
        if line.startswith('MemAvailable:'))


def main():
    from benchmarks.case_study_2.run import snapshot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=ROOT/'.venv/bin/python')
    parser.add_argument('--cpu-affinity', default='0-99')
    parser.add_argument('--pool-memory-budget-gib', type=float, default=180.)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--cases', nargs='+', help='Explicit catalogue subset for a separately sourced extension.')
    parser.add_argument('--include-compact', action='store_true',
        help='Use only after the compact OpenDSS adapter is installed and reviewed.')
    oracle_mode = parser.add_mutually_exclusive_group()
    oracle_mode.add_argument('--oracle-batch-size',type=int,
        help='CPU-KLU validation-only chunks; no KLU performance or CPU/JAX speedup.')
    oracle_mode.add_argument('--reference-only',action='store_true',
        help='Explicit external-solver diagnostic without an available KLU oracle; comparison fields stay null.')
    parser.add_argument('--reference-start-method',choices=('spawn','prepared-fork'),default='spawn')
    parser.add_argument('--coverage-only',action='store_true',
        help='Measure B=1/100 now; retain the seven-batch target as incomplete.')
    parser.add_argument('--retain-coverage',nargs=3,action='append',default=[],
        metavar=('NETWORK','REPORT','INPUTS'),
        help='Use an explicitly named completed CPU report and multipliers for the coverage phase.')
    args = parser.parse_args()
    output = args.output.resolve();output.mkdir(parents=True)
    source, hashes = snapshot(output)
    saved = json.loads((ROOT/'benchmarks/case_study_2/records/2026-11-15-gpu0/measurements.json').read_text())
    networks = {}
    for row in saved['summary']:
        key = (row['kind'], row['network'])
        if key not in networks:
            networks[key] = dict(kind=row['kind'], network=row['network'],
                nodes=row['conductor_rows'] if row['kind'] == 'distribution' else row['buses'],
                status='queued', phases={}, full_batch_target_complete=False)
        elif networks[key]['nodes'] is None:
            networks[key]['nodes'] = row['conductor_rows'] if row['kind'] == 'distribution' else row['buses']
        if row['platform'] == 'cpu' and row['batch_size'] == 1 and row['configuration'] in ('sparse_cpu','klu_cpu'):
            networks[key]['prior_single_process_peak_rss_bytes'] = row['host_lifetime_peak_RSS_bytes']
    rows = sorted([row for row in networks.values()
                   if args.cases is None or row['network'] in args.cases],
                  key=lambda row: row['nodes'])
    for row in rows:
        if row['network'].startswith('ieee8500') and not args.include_compact:
            row['status'] = 'requires_compact_opendss_adapter'
            row['reason'] = 'Compact normalized Y/source blocks need a physical-SI node/source reference adapter; the ABC triplet adapter does not apply.'
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        driver_pid=os.getpid(), cpu_affinity=args.cpu_affinity,
        cpu_logical_count=os.cpu_count(), host_available_bytes=available_memory_bytes(),
        source_sha256=hashes, seed=0, worker_counts=[1,100], cpu_threads_per_worker=1,
        total_catalogue_networks=len(networks), selected_networks=len(rows),
        full_target_batches=[1,10,50,100,300,500,1000],
        phases=({'coverage':[1,100]} if args.coverage_only else
                {'coverage':[1,100], 'extension':[10,50,300,500,1000]}),
        repeats=args.repeats, warmups=1, pool_memory_budget_gib=args.pool_memory_budget_gib,
        validation_only_chunked=args.oracle_batch_size is not None,
        reference_only=args.reference_only,
        reference_start_method=args.reference_start_method,
        memory_policy='Prior whole-process CPU RSS is an initial proxy; high estimates trigger a real one-worker reference-RSS probe. Spawn estimates include an 8 GiB parent reserve. Prepared-fork estimates use measured private worker pages, one shared geometry, the live SAGEflex parent, saved oracle storage, and a 64 GiB transfer/parent reserve. If 100 workers exceed the budget, the separately requested one-worker arm is still measured and the missing 100-worker arm is explicit.',
        timing='Existing parallel.py harness, one network/pool job at a time; no GPU. Different phases use the same seeded per-load scenario prefix.',
        stage='running', networks=rows)

    for name, report_name, inputs_name in args.retain_coverage:
        row = next(row for row in rows if row['network']==name)
        report_path, inputs_path = Path(report_name).resolve(),Path(inputs_name).resolve()
        report = json.loads(report_path.read_text())
        completed = {(point['processes'],point['batch_size'])
                     for point in report['cpu'] if point['matched']}
        assert {(worker,batch) for worker in (1,100) for batch in (1,100)} <= completed
        row['phases']['coverage'] = dict(retained=True,returncode=0,
            report_path=str(report_path),output=str(report_path.parent),
            report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
            input_file=str(inputs_path),input_sha256=hashlib.sha256(inputs_path.read_bytes()).hexdigest(),
            source_scope='Retained report keeps its original executed-source provenance; it was not run by this snapshot.',
            batch_sizes=[1,100],workers=[1,100])
        row['status'] = 'coverage_completed_retained'

    def publish():
        temporary = output/'catalog.json.tmp'
        temporary.write_text(json.dumps(protocol, indent=2)+'\n')
        temporary.replace(output/'catalog.json')
        with (output/'coverage.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=('kind','network','nodes','status','full_batch_target_complete'))
            writer.writeheader()
            writer.writerows({name:row[name] for name in writer.fieldnames} for row in rows)

    environment = os.environ | dict(PYTHONPATH='.:src', JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        SPARSAX_NUM_THREADS='1', NUMBA_NUM_THREADS='1', MPLBACKEND='Agg',
        MPLCONFIGDIR='/tmp/sageflex-pf-catalog-mpl')

    def execute(row, phase, batches, workers, repeats):
        directory = output/phase/row['network']
        directory.parent.mkdir(parents=True, exist_ok=True)
        command = ['taskset','-c',args.cpu_affinity,str(args.python),'-u','-m',
            'benchmarks.case_study_2.parallel',row['kind'],'--case',row['network'],
            '--solver','sparsax_klu','--batch-sizes',*map(str,batches),'--workers',
            *map(str,workers),'--seed','0','--warmups','1','--repeats',str(repeats),
            '--output',str(directory)]
        if args.oracle_batch_size is not None:
            command.extend(['--oracle-batch-size',str(args.oracle_batch_size)])
        if args.reference_only:
            command.append('--reference-only')
        command.extend(['--reference-start-method',args.reference_start_method])
        entry = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=command,
                     batch_sizes=batches, workers=workers, output=str(directory),
                     input_file=str(directory/'inputs.npz'))
        row['phases'][phase] = entry;row['status'] = phase+'_running';publish()
        started = time.monotonic()
        with directory.with_suffix('.log').open('w') as log:
            process = subprocess.Popen(command, cwd=source, env=environment,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            entry['pid'] = process.pid;publish()
            entry['returncode'] = process.wait()
        entry.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                     process_seconds=time.monotonic()-started)
        report_path = directory/'results.json'
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        entry['report_sha256'] = hashlib.sha256(report_path.read_bytes()).hexdigest() if report else None
        row['status'] = phase+'_completed' if entry['returncode'] == 0 else phase+'_failed'
        publish()
        print(json.dumps(dict(network=row['network'],phase=phase,status=row['status'],
            returncode=entry['returncode'],seconds=entry['process_seconds'])),flush=True)
        return report

    publish()
    for phase, batches in protocol['phases'].items():
        for row in rows:
            if row['status'] == 'requires_compact_opendss_adapter':
                continue
            if phase == 'coverage' and row['phases'].get('coverage',{}).get('retained'):
                continue
            if phase == 'extension' and not row['phases'].get('coverage', {}).get('report_sha256'):
                continue
            estimate = 100*row['prior_single_process_peak_rss_bytes']/GIB+8
            limit = min(args.pool_memory_budget_gib, .8*available_memory_bytes()/GIB)
            if estimate > limit or args.reference_start_method == 'prepared-fork':
                probe = execute(row, phase+'_memory_probe', [1], [1], 1)
                if probe is None or not probe['cpu'] or not (
                    probe['cpu'][0]['reference_converged'] and probe['cpu'][0]['reference_voltage_finite']
                    if args.reference_only else probe['cpu'][0]['matched']):
                    row['status'] = 'reference_memory_probe_failed';publish();continue
                sample = probe['cpu'][0]
                if args.reference_start_method == 'prepared-fork':
                    fork = probe['fork_coordinator']
                    worker_pids = set(sample['worker_pids'])
                    private = max(memory['uss_bytes'] for memory in sample['memory_after_batch']
                                  if memory['pid'] in worker_pids)
                    geometry = fork['parent_memory_after_preparation']['rss_bytes']
                    sageflex_parent = fork['sageflex_parent_rss_bytes_before_coordinator']
                    oracle_bytes = max(batches)*row['nodes']*4
                    estimate = (100*private+geometry+sageflex_parent+oracle_bytes)/GIB+64
                    row['prepared_fork_memory_plan'] = dict(worker_uss_bytes=private,
                        shared_geometry_rss_bytes=geometry,sageflex_parent_rss_bytes=sageflex_parent,
                        extra_oracle_bytes=oracle_bytes,transfer_and_parent_reserve_gib=64)
                else:
                    estimate = (100*max(sample['worker_rss_bytes_at_ready'])
                                + sample['parent_rss_bytes_at_ready'])/GIB+8
            row['estimated_pool_plus_parent_gib'] = estimate
            row['memory_budget_gib'] = limit
            workers = [1,100] if estimate <= limit else [1]
            if workers == [1]:
                row.setdefault('unmeasured_workers', {})[phase] = dict(
                    worker_count=100, reason='outside_100_worker_memory_budget',
                    estimated_gib=estimate, budget_gib=limit)
            report = execute(row, phase, batches, workers, args.repeats)
            if report and phase == 'extension' and row['status'] == 'extension_completed':
                import numpy as np
                retained = row['phases']['coverage']
                earlier_path = Path(retained['input_file'])
                earlier = (np.load(earlier_path)['multipliers'] if earlier_path.suffix=='.npz'
                           else np.load(earlier_path))
                extended = np.load(Path(row['phases']['extension']['output'],'inputs.npz'))['multipliers']
                row['coverage_inputs_are_extension_prefix'] = bool(np.array_equal(earlier, extended[:len(earlier)]))
                earlier_path = Path(retained['report_path']) if 'report_path' in retained else Path(retained['output'],'results.json')
                earlier_report = json.loads(earlier_path.read_text())
                valid_points = {(point['processes'], point['batch_size'])
                    for saved in (earlier_report, report) for point in saved['cpu'] if point['matched']}
                required = {(worker,batch) for worker in (1,100)
                            for batch in protocol['full_target_batches']}
                row['full_batch_target_complete'] = (row['coverage_inputs_are_extension_prefix']
                                                     and required <= valid_points)
                if not row['full_batch_target_complete']:
                    row['status'] = 'extension_finished_with_incomplete_valid_coverage'
                publish()
    protocol['stage'] = 'finished_with_per_network_outcomes'
    protocol['finished_utc'] = datetime.now(timezone.utc).isoformat();publish()


if __name__ == '__main__':
    main()
