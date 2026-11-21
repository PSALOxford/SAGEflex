"""Run CS2 points in isolated processes, retaining physical failures and memory scope."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
TRANSMISSION_CASES = ('case4gs', 'case5', 'case6ww', 'case9', 'case14', 'case24_ieee_rts',
    'case30', 'case_ieee30', 'case33bw', 'case39', 'case57', 'case89pegase', 'case118',
    'case145', 'case_illinois200', 'case300', 'case1354pegase', 'case2848rte',
    'case2869pegase', 'case3120sp', 'case9241pegase', 'GBreducednetwork',
    'GBnetwork', 'iceland', 'create_cigre_network_hv')
REPRESENTATIVES = ('ieee13', 'ieee123', 'eulv_reduced', 'ieee8500',
    'ieee8500_multi_10', 'ieee8500_multi_100', 'case14', 'case118', 'case300',
    'GBnetwork', 'case9241pegase')


def experiment_jobs(cases, batches, warmups, repeats, native_tolerance=.01, native_regularization=1e-5,
                    configurations=None):
    jobs = []
    for kind, networks in cases.items():
        for network in networks:
            configs = (('dense_cpu', 'cpu', 'explicit_zbus', 'native_bicgstab'),
                       ('dense_gpu', 'cuda', 'explicit_zbus', 'native_bicgstab'),
                       ('sparse_cpu', 'cpu', 'implicit_zbus', 'sparsax_klu'),
                       ('sparse_gpu', 'cuda', 'implicit_zbus', 'spineax_cudss')) if kind == 'distribution' else (
                       ('klu_cpu', 'cpu', 'newton_raphson', 'sparsax_klu'),
                       ('cudss_gpu', 'cuda', 'newton_raphson', 'spineax_cudss'),
                       ('gmres_gpu', 'cuda', 'newton_raphson', 'native_gmres'),
                       ('bicgstab_gpu', 'cuda', 'newton_raphson', 'native_bicgstab'))
            for batch in batches if network in REPRESENTATIVES else (1,):
                for label, platform, power_flow, solver in configs:
                    jobs.append({'id': f'{kind}_{network}_{label}_b{batch}', 'kind': kind,
                        'network': network, 'configuration': label, 'platform': platform,
                        'power_flow': power_flow, 'solver': solver, 'batch_size': batch,
                        'warmups': warmups, 'repeats': repeats,
                        'native_adjoint_tolerance':native_tolerance,
                        'native_adjoint_regularization':native_regularization})
    return [job for job in jobs if configurations is None or job['configuration'] in configurations]


def snapshot(output):
    source = output / 'source'
    source.mkdir()
    shutil.copytree(ROOT/'src', source/'src', ignore=shutil.ignore_patterns('__pycache__'))
    for relative in ('benchmarks/case_study_2', 'benchmarks/numerics/power_flow', 'benchmarks/pf_benchmark'):
        shutil.copytree(ROOT/relative, source/relative,
                        ignore=shutil.ignore_patterns('results', '__pycache__'))
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copy2(ROOT/name, source/name)
    shutil.copy2(ROOT/'benchmarks/paper_style.py', source/'benchmarks/paper_style.py')
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob('*')) if p.is_file()}
    return source, hashes


def main():
    import pynvml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python', type=Path, default=ROOT/'.venv/bin/python')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--batch-sizes', type=int, nargs='+', default=(1, 10, 30, 100, 300))
    parser.add_argument('--warmups', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--native-adjoint-tolerance', type=float, default=.01)
    parser.add_argument('--native-adjoint-regularization', type=float, default=1e-5)
    parser.add_argument('--timeout', type=float, default=900.)
    parser.add_argument('--dense-matrix-budget-gib', type=float, default=32.)
    parser.add_argument('--cases', nargs='+', help='Explicit subset for a focused pilot.')
    parser.add_argument('--configurations', nargs='+', help='Explicit backend subset for a cloud comparison.')
    parser.add_argument('--gpu-cpus', default='16-31', help='Host CPU affinity for GPU workers.')
    parser.add_argument('--cpu-cpus', default='32-47', help='CPU affinity for CPU workers.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve();args.output.mkdir(parents=True)
    folders = ROOT/'src/sageflex/data/networks'
    abc = sorted({'ieee13', 'ieee123', 'eulv_reduced',
                  *[p.name.removesuffix('_dss') for p in folders.iterdir() if p.name.endswith('_dss')]})
    distribution = [*abc, 'ieee8500', 'ieee8500_multi_10', 'ieee8500_multi_100']
    cases = {'distribution': distribution, 'transmission': list(TRANSMISSION_CASES)}
    if args.cases:
        cases = {kind: [name for name in names if name in args.cases] for kind, names in cases.items()}
    jobs = experiment_jobs(cases, args.batch_sizes, args.warmups, args.repeats,
                           args.native_adjoint_tolerance,args.native_adjoint_regularization,
                           args.configurations)
    source, hashes = snapshot(args.output)
    source_sha = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    pynvml.nvmlInit();device = pynvml.nvmlDeviceGetHandleByIndex(args.gpu)
    memory = pynvml.nvmlDeviceGetMemoryInfo(device)
    metadata = {'created_utc': datetime.now(timezone.utc).isoformat(), 'jobs': jobs,
        'source_sha256': source_sha, 'files': hashes,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'gpu': {'physical_index': args.gpu, 'name': pynvml.nvmlDeviceGetName(device), 'total_bytes': memory.total},
        'protocol': {'batches': list(args.batch_sizes), 'catalog_batch': 1,
            'representatives': list(REPRESENTATIVES), 'warmups': args.warmups, 'repeats': args.repeats,
            'dense_matrix_budget_bytes': int(args.dense_matrix_budget_gib * 1024**3),
            'dense_budget_scope': 'Study budget for one explicit dense matrix on either platform; not proof that a larger CPU allocation is impossible.',
            'GPU_memory': 'NVML per-process usedGpuMemory sampled at0.1s, including CUDA context/external allocations; sampled maximum, not exact peak.',
            'CPU': 'One BLAS/OpenMP/sparsax thread.',
            'cpu_affinity':args.cpu_cpus, 'gpu_host_affinity':args.gpu_cpus,
            'hardware_scope':'Only the GPU recorded in metadata.gpu is measured by this campaign.'}}
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    records = []
    for job in jobs:
        print('Running', job['id'], flush=True)
        if job['configuration'].startswith('dense') and job['network'].startswith('ieee8500_multi_'):
            copies = int(job['network'].split('_')[-1]);nodes = 3 + 8535 * copies
            required = 16 * nodes * nodes
            if required > metadata['protocol']['dense_matrix_budget_bytes']:
                records.append({'job': job, 'status': 'outside_dense_memory_budget',
                    'theoretical_dense_matrix_bytes': required, 'source_sha256': source_sha})
                (args.output/'results.json').write_text(json.dumps(records, indent=2)+'\n')
                continue
        job_path = args.output/(job['id']+'.job.json')
        job_path.write_text(json.dumps(job, indent=2)+'\n')
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(args.gpu) if job['platform']=='cuda' else '',
            'JAX_PLATFORMS': job['platform'], 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
            'JAX_ENABLE_COMPILATION_CACHE': 'false', 'PYTHONPATH': str(source/'src')+os.pathsep+str(source),
            'OPENBLAS_NUM_THREADS':'1', 'OMP_NUM_THREADS':'1', 'MKL_NUM_THREADS':'1',
            'SPARSAX_NUM_THREADS':'1', 'XDG_CACHE_HOME':'/tmp/sageflex-cs2-cache'}
        command = ['taskset','-c',args.gpu_cpus if job['platform']=='cuda' else args.cpu_cpus,
            str(args.python.absolute()),str(source/'benchmarks/case_study_2/worker.py'),str(job_path)]
        peak = 0;samples = 0;start = time.perf_counter();timed_out = False
        with (args.output/(job['id']+'.log')).open('w') as log:
            child = subprocess.Popen(command,cwd=source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                if job['platform']=='cuda':
                    for running in pynvml.nvmlDeviceGetComputeRunningProcesses(device):
                        if running.pid==child.pid:peak=max(peak,int(running.usedGpuMemory));samples+=1
                if time.perf_counter()-start > args.timeout:
                    timed_out=True;os.killpg(child.pid,signal.SIGTERM);child.wait();break
                time.sleep(.1)
        report_path = job_path.with_suffix('.report.json')
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        status = 'time_budget' if timed_out else 'completed' if child.returncode==0 else 'failed'
        records.append({'job':job,'status':status,'return_code':child.returncode,
            'process_seconds':time.perf_counter()-start,'source_sha256':source_sha,
            'sampled_NVML_process_peak_bytes':peak if samples else None,'NVML_samples':samples,
            'report':report,'command':command})
        (args.output/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
        print(status, report['phase'] if report else '', flush=True)
    (args.output/'driver_result.json').write_text(json.dumps({'finished_utc':datetime.now(timezone.utc).isoformat(),
        'points':len(records),'failed_points':sum(r['status']=='failed' for r in records)},indent=2)+'\n')


if __name__=='__main__':
    main()
