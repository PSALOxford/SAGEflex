"""Run separately sourced, matched forward-GPU points for the external PF catalogue."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import zipfile

from benchmarks.case_study_2.gpu_forward import (
    cpu_lineage, file_sha256, multiplier_checks, paired_cpu_timings, pairing_context, save_document,
)


def summarize_saved_pairs(output, cpu_catalog_path):
    """Join later CPU outcomes to saved GPU measurements without rerunning either solver."""
    import numpy as np

    catalogue=json.loads((output/'catalog.json').read_text())
    cpu_bytes=cpu_catalog_path.read_bytes()
    cpu_catalog=json.loads(cpu_bytes)
    (output/'comparison-cpu-catalog.json').write_bytes(cpu_bytes)
    rows=[]
    for network in catalogue['networks']:
        cpu_network=next(row for row in cpu_catalog['networks']
            if row['kind']==network['kind'] and row['network']==network['network'])
        for label,entry in network['jobs'].items():
            if not label.startswith('gpu-'):
                continue
            directory=Path(entry['output']);path=directory/'result.json'
            if not path.exists():
                continue
            report=json.loads(path.read_text())
            row=dict(kind=network['kind'],network=network['network'],phase=report['phase'],
                batch_size=report['invocation']['batch_sizes'][0],
                report_sha256=file_sha256(path),report=str(path),
                gpu_seconds=report.get('median_seconds'),gpu_oracle_matched=report.get('matched'),
                solver_converged_and_finite=report.get('solver_converged_and_finite'),cpu=[])
            if report['phase']=='complete':
                directories=list(report['invocation']['cpu_phase_directories'])
                for phase in cpu_network.get('phases',{}).values():
                    if phase.get('output') and phase['output'] not in directories:
                        directories.append(phase['output'])
                try:
                    with np.load(directory/'inputs.npz') as archive:
                        multipliers=archive['multipliers']
                    context=pairing_context(report['runtime'],report['invocation'])
                    row['cpu_pairing_context']=context
                    row['cpu_input_checks']=multiplier_checks(multipliers,directories)
                    row['cpu_provenance_checks']=cpu_lineage(report['runtime'],directories,
                        context=context,input_checks=row['cpu_input_checks'],source_root=output/'source',
                        canonical_directory=report['invocation'].get('prepared_oracle_directory'))
                    row['cpu']=paired_cpu_timings(row['cpu_provenance_checks'],row['batch_size'],
                        row['gpu_seconds'],matched=row['gpu_oracle_matched'],context=context)
                except ValueError as error:
                    row['pairing_failure']=str(error)
            rows.append(row)
    save_document(output/'comparison.json',dict(
        scope='Saved-data pairing only; no solver execution and no nominal-GPU/heterogeneous-CPU pairing.',
        cpu_catalog=str(cpu_catalog_path),
        cpu_catalog_sha256=file_sha256(output/'comparison-cpu-catalog.json'),rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--python', type=Path, default=Path(__file__).resolve().parents[2]/'.venv/bin/python')
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--host-cpus', default='100-110')
    parser.add_argument('--expected-cpu-model',
        help='Declared CPU reference host model; defaults to the actual GPU host CPU model.')
    parser.add_argument('--reference',choices=['prepared','public'],default='prepared',
        help='Declared pandapower reference arm; incompatible saved CPU arms are not paired.')
    parser.add_argument('--batch-sizes', nargs='+', type=int, default=[1,100])
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--prepared-oracle',action='append',nargs=2,
        metavar=('CASE','DIRECTORY'),default=[],
        help='Explicit clean compact canonical dataset with a saved CPU-KLU oracle.')
    parser.add_argument('--source-base-commit',help='Explicit base revision if no saved CPU runtime records one.')
    parser.add_argument('--oracle-chunk-size', type=int, default=1)
    parser.add_argument('--comparison-chunk-size', type=int, default=8)
    parser.add_argument('--warmups', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--gpu-timeout', type=float, default=900.)
    parser.add_argument('--oracle-timeout', type=float, default=3600.)
    parser.add_argument('--disable-constant-folding', action='store_true',
        help='Explicit compiler variant, recorded separately from default-compiler measurements.')
    parser.add_argument('--summarize-only',action='store_true',
        help='Pair completed or later CPU records with existing GPU outputs; execute no solver.')
    args = parser.parse_args()
    prepared_oracles={case:Path(directory).resolve() for case,directory in args.prepared_oracle}
    output = args.output.resolve()
    cpu_catalog_path = args.cpu_catalog.resolve()
    if args.summarize_only:
        summarize_saved_pairs(output,cpu_catalog_path)
        return
    output.mkdir(parents=True)
    cpu_catalog_bytes = cpu_catalog_path.read_bytes()
    cpu_catalog = json.loads(cpu_catalog_bytes)
    frozen_catalog_path = output/'cpu-catalog-at-launch.json'
    frozen_catalog_path.write_bytes(cpu_catalog_bytes)
    original = cpu_catalog_path.parent/'source'
    source = output/'source'
    shutil.copytree(original, source, ignore=shutil.ignore_patterns('__pycache__'))
    original_hashes = {name: file_sha256(source/name) for name in cpu_catalog['source_sha256']}
    if original_hashes != cpu_catalog['source_sha256']:
        raise ValueError('The CPU frozen source does not match its declared catalogue.')
    # These modules were not used by the original CPU workload. Never replace
    # the frozen network code or its three case/reference/measurement modules.
    additions = {}
    for name in ('gpu_forward.py','gpu_catalog.py','oracle.py','compact_opendss.py'):
        current = Path(__file__).with_name(name)
        if name=='compact_opendss.py' and prepared_oracles:
            factories=[directory/'source/compact_opendss.py' for directory in prepared_oracles.values()]
            current=factories[0]
            if any(file_sha256(path)!=file_sha256(current) for path in factories):
                raise ValueError('Prepared compact datasets use different factory sources; run them separately.')
        target = source/'benchmarks/case_study_2'/name
        if target.exists():
            preserve_dependency=name=='oracle.py' or (name=='compact_opendss.py' and not prepared_oracles)
            if not preserve_dependency and file_sha256(target) != file_sha256(current):
                raise ValueError(f'Appended module already exists with different bytes: {target}')
        else:
            shutil.copy2(current,target)
        additions[str(target.relative_to(source))] = file_sha256(target)
    rows = [dict(kind=row['kind'],network=row['network'],nodes=row['nodes'],status='queued',jobs={})
            for row in cpu_catalog['networks']
            if args.cases is None or row['network'] in args.cases]
    base_commit=args.source_base_commit
    commit_evidence=None
    if base_commit is None:
        for row in cpu_catalog['networks']:
            for phase in row.get('phases',{}).values():
                path=Path(phase['output'])/'results.json'
                if path.exists():
                    recorded=json.loads(path.read_text())['runtime'].get('git_commit')
                    if recorded is not None:
                        base_commit=recorded
                        commit_evidence=dict(path=str(path),sha256=file_sha256(path))
                        break
            if base_commit is not None:
                break
    if base_commit is None and prepared_oracles:
        path=next(iter(prepared_oracles.values()))/'provenance.json'
        base_commit=json.loads(path.read_text())['git_base_commit']
        commit_evidence=dict(path=str(path),sha256=file_sha256(path))
    if base_commit is None:
        raise ValueError('Supply --source-base-commit when the source dataset has no recorded base revision.')
    save_document(source/'GPU-SOURCE-MANIFEST.json',dict(
        parent_files_sha256=original_hashes,appended_files_sha256=additions,
        base_commit=base_commit,base_commit_evidence=commit_evidence))
    archive_path=output/'gpu-source.zip'
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(source.rglob('*')):
            if path.is_file():
                bundle.write(path,path.relative_to(source).as_posix())
    archive_sha256=file_sha256(archive_path)
    document = dict(created_utc=datetime.now(timezone.utc).isoformat(), driver_pid=os.getpid(),
        scope='Forward-GPU measurements plus separate CPU-KLU validation; no new external CPU pools.',
        cpu_catalog=str(cpu_catalog_path), cpu_catalog_sha256=file_sha256(frozen_catalog_path),
        frozen_cpu_catalog=frozen_catalog_path.name,
        source_parent_sha256=original_hashes, appended_source_sha256=additions,
        source_archive=archive_path.name,source_archive_sha256=archive_sha256,
        source_base_commit=base_commit,source_base_commit_evidence=commit_evidence,
        gpu=args.gpu, host_cpu_affinity=args.host_cpus, seed=0, batch_sizes=args.batch_sizes,
        expected_cpu_model=args.expected_cpu_model,reference_mode=args.reference,
        repeats=args.repeats,warmups=args.warmups, oracle_chunk_size=args.oracle_chunk_size,
        oracle_scope='Complete independent networks in bounded CPU validation chunks, outside GPU timing; not CPU-KLU performance.',
        compiler_flags='--xla_disable_hlo_passes=constant_folding' if args.disable_constant_folding else None,
        stage='running', networks=rows)
    state_path = output/'catalog.json'

    def publish():
        save_document(state_path, document)

    base_environment = os.environ | dict(PYTHONPATH='.:src',OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',SPARSAX_NUM_THREADS='1',NUMBA_NUM_THREADS='1',
        JAX_ENABLE_COMPILATION_CACHE='false',XLA_PYTHON_CLIENT_PREALLOCATE='false',
        SAGEFLEX_SOURCE_ARCHIVE_SHA256=archive_sha256,SAGEFLEX_SOURCE_BASE_COMMIT=base_commit)
    # Make compiler settings explicit; do not inherit unrelated interactive flags.
    base_environment.pop('XLA_FLAGS',None)
    base_environment.pop('JAX_DEFAULT_MATMUL_PRECISION',None)
    if args.disable_constant_folding:
        base_environment['XLA_FLAGS']='--xla_disable_hlo_passes=constant_folding'

    def execute(row, label, job, timeout):
        path = output/'jobs'/f'{row["network"]}-{label}.json'
        path.parent.mkdir(parents=True,exist_ok=True)
        save_document(path,job)
        environment = base_environment | dict(JAX_PLATFORMS='cuda' if job['mode']=='gpu' else 'cpu',
            CUDA_VISIBLE_DEVICES=str(args.gpu) if job['mode']=='gpu' else '')
        command = ['taskset','-c',args.host_cpus,str(args.python),'-u','-m',
                   'benchmarks.case_study_2.gpu_forward',str(path)]
        entry = dict(command=command,job_sha256=file_sha256(path),output=job['output'],
            started_utc=datetime.now(timezone.utc).isoformat(),status='running')
        row['jobs'][label]=entry;row['status']=label+'_running';publish()
        started=time.monotonic()
        with path.with_suffix('.log').open('w') as stream:
            process=subprocess.Popen(command,cwd=source,env=environment,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            entry['pid']=process.pid;publish()
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                process.wait()
                entry['status']='time_budget'
        result_path=Path(job['output'])/'result.json'
        report=json.loads(result_path.read_text()) if result_path.exists() else None
        entry.update(returncode=process.returncode,process_seconds=time.monotonic()-started,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            report_sha256=file_sha256(result_path) if report else None)
        if entry['status']!='time_budget':
            entry['status']='completed' if process.returncode==0 else 'failed'
        if report is not None:
            entry['phase']=report['phase']
            if job['mode']=='gpu':
                entry['matched']=report.get('matched')
                entry['solver_converged_and_finite']=report.get('solver_converged_and_finite')
        row['status']=label+'_'+entry['status'];publish()
        print(json.dumps(dict(network=row['network'],label=label,status=entry['status'],
            phase=entry.get('phase'),matched=entry.get('matched'))),flush=True)
        return report

    publish()
    for row in rows:
        cpu_row=next(previous for previous in cpu_catalog['networks']
                     if previous['kind']==row['kind'] and previous['network']==row['network'])
        if (row['network'].startswith('ieee8500') and row['network'] not in prepared_oracles
                and cpu_row['status']=='requires_compact_opendss_adapter'):
            row['status']='requires_explicit_compact_canonical_dataset';publish()
            continue
        phase_directories=[str(Path(cpu_catalog_path.parent)/phase/row['network'])
                           for phase in ('coverage','extension')]
        for phase in cpu_row.get('phases',{}).values():
            if phase.get('output') and phase['output'] not in phase_directories:
                phase_directories.append(phase['output'])
        oracle_directory=output/'oracle'/row['network']
        common=dict(kind=row['kind'],case=row['network'],seed=0,reference=args.reference,
            expected_cpu_model=args.expected_cpu_model,
            power_flow='implicit_zbus',max_iterations=100,tolerance=1e-8,
            voltage_tolerance=2e-5,cpu_phase_directories=phase_directories,
            oracle_chunk_size=args.oracle_chunk_size,comparison_chunk_size=args.comparison_chunk_size,
            warmups=args.warmups,repeats=args.repeats)
        if row['network'] in prepared_oracles:
            common['prepared_oracle_directory']=str(prepared_oracles[row['network']])
        oracle_job=dict(common,mode='oracle',batch_sizes=args.batch_sizes,
                        output=str(oracle_directory))
        if row['network'] in prepared_oracles:
            oracle_job.update(mode='saved_oracle',
                prepared_oracle_directory=str(prepared_oracles[row['network']]))
        execute(row,'oracle',oracle_job,args.oracle_timeout)
        # A failed oracle is preserved. Unaffected GPU arms still report their
        # own convergence/timings, with matched=None and no asserted speedup.
        for size in args.batch_sizes:
            execute(row,f'gpu-b{size}',dict(common,mode='gpu',batch_sizes=[size],
                oracle_directory=str(oracle_directory),
                output=str(output/'gpu'/row['network']/f'b{size}')),args.gpu_timeout)
        outcomes=[entry for label,entry in row['jobs'].items() if label.startswith('gpu-')]
        row['all_requested_gpu_points_matched']=all(entry.get('matched') is True for entry in outcomes)
        row['status']='completed' if row['all_requested_gpu_points_matched'] else 'finished_with_per_point_outcomes'
        publish()
    document.update(stage='finished_with_per_point_outcomes',finished_utc=datetime.now(timezone.utc).isoformat())
    publish()
    summarize_saved_pairs(output,cpu_catalog_path)


if __name__=='__main__':
    main()
