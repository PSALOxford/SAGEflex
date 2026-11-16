"""One separately sourced oracle or matched GPU forward-PF measurement."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import pickle
from types import SimpleNamespace
import time

import numpy as np


def save_document(path, document):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def multiplier_checks(multipliers, phase_directories):
    """Verify the actual saved CPU inputs, including shorter coverage prefixes."""
    checks = []
    for directory in phase_directories:
        path = Path(directory) / 'inputs.npz'
        if not path.exists():
            continue
        with np.load(path) as archive:
            expected = archive['multipliers']
        count = min(len(expected), len(multipliers))
        matched = bool(np.array_equal(expected[:count], multipliers[:count]))
        checks.append(dict(path=str(path), file_sha256=file_sha256(path),
            checked_scenarios=count, input_shape=list(expected.shape), matched=matched))
        if not matched:
            raise ValueError(f'Saved CPU input prefix differs: {path}')
    return checks


def voltage_differences(voltage, reference, rows, *, chunk_size):
    """Keep active-node and all-node discrepancies outside the timed GPU call."""
    active_error, full_error = 0., 0.
    finite = True
    for begin in range(0, len(voltage), chunk_size):
        end = min(begin + chunk_size, len(voltage))
        observed = voltage[begin:end]
        expected = reference[begin:end]
        finite = finite and bool(np.isfinite(observed).all() and np.isfinite(expected).all())
        full_error = np.maximum(full_error, np.max(np.abs(observed - expected)))
        active_error = np.maximum(active_error,
            np.max(np.abs(observed[:, rows] - expected[:, rows])))
    return float(active_error), float(full_error), finite


def scientific_source_record(runtime, source_root):
    """Retain the frozen builders and the appended measurement/oracle modules."""
    paths = [Path(__file__), Path(__file__).with_name('batch_cases.py'),
        Path(__file__).with_name('batch_references.py'),
        Path(__file__).with_name('parallel.py'), Path(__file__).with_name('oracle.py')]
    compact = Path(__file__).with_name('compact_opendss.py')
    if compact.exists():
        paths.append(compact)
    runtime['source_sha256'].update({str(path.relative_to(source_root)): file_sha256(path)
                                  for path in paths})
    return runtime


def compact_runtime_record(runtime, directory, source_root):
    """Record the actual packages and data keys named by the compact canonical run."""
    from importlib import metadata as package_metadata

    provenance=json.loads((Path(directory)/'provenance.json').read_text())
    for name in provenance['versions']:
        try:
            runtime['versions'][name]=package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            runtime['versions'][name]=None
    for name in provenance['source_sha256']:
        if name.startswith('src/sageflex/data/networks/'):
            runtime['network_files_sha256'][name]=file_sha256(Path(source_root)/name)
    return runtime


def compact_canonical_checks(runtime, saved, directory, report_path):
    """Check the executed compact factory/core, keeping CPU wrapper provenance separate."""
    directory=Path(directory)
    metadata=json.loads((directory/'metadata.json').read_text())
    provenance=json.loads((directory/'provenance.json').read_text())
    previous=saved['runtime']
    factory='benchmarks/case_study_2/compact_opendss.py'
    core_checks={f'{origin}:{name}':runtime['source_sha256'].get(name)==digest
        for origin,source in [('cpu',previous['source_sha256']),('canonical',provenance['source_sha256'])]
        for name,digest in source.items() if name.startswith('src/sageflex/networks/')}
    factory_checks=dict(metadata=runtime['source_sha256'].get(factory)==metadata['source_sha256'],
        cpu=runtime['source_sha256'].get(factory)==previous['source_sha256'].get(factory),
        canonical=runtime['source_sha256'].get(factory)==provenance['source_sha256'].get(factory))
    data_checks={f'cpu:{name}':runtime['network_files_sha256'].get(name)==digest
        for name,digest in previous['network_files_sha256'].items()}
    data_checks.update({f'canonical:{name}':runtime['network_files_sha256'].get(name)==digest
        for name,digest in provenance['source_sha256'].items()
        if name.startswith('src/sageflex/data/networks/')})
    version_checks={f'{origin}:{name}':runtime['versions'].get(name)==version
        for origin,source in [('cpu',previous['versions']),('canonical',provenance['versions'])]
        for name,version in source.items()}
    if 'actual_cpu_report_sha256' in provenance:
        origin_matched=file_sha256(report_path)==provenance['actual_cpu_report_sha256']
    else:
        recorded=saved.get('normalization',{}).get('original_provenance_sha256')
        origin_matched=None if recorded is None else recorded==file_sha256(directory/'provenance.json')
    return dict(core_checks=core_checks,factory_checks=factory_checks,data_checks=data_checks,
        version_checks=version_checks,canonical_cpu_origin_matched=origin_matched,
        canonical_provenance_sha256=file_sha256(directory/'provenance.json'),
        cpu_wrapper_source_sha256={name:digest for name,digest in previous['source_sha256'].items()
            if not name.startswith('src/sageflex/networks/') and name!=factory},
        wrapper_scope='CPU execution provenance; these CPU wrappers are not executed by the compact GPU factory.')


def pairing_context(runtime, job):
    """Declare the CPU host/reference arm paired with this actual GPU experiment."""
    expected_cpu_model=job.get('expected_cpu_model')
    if expected_cpu_model is None:
        expected_cpu_model=runtime.get('cpu_model')
    return dict(case=job['case'],kind=job['kind'],expected_cpu_model=expected_cpu_model,
        expected_cpu_model_origin='gpu_host' if job.get('expected_cpu_model') is None else 'explicit',
        reference_mode=job.get('reference') if job['kind']=='transmission' else 'admittance_equivalent',
        gpu_device_kind=runtime.get('device_kind'),gpu_host_cpu_model=runtime.get('cpu_model'),
        gpu_host_affinity=runtime.get('cpu_affinity'))


def reference_start_method(saved, source_root):
    """Use recorded modes; infer only the verified old unconditional spawn implementation."""
    recorded=saved['protocol'].get('reference_start_method')
    if recorded is not None:
        return recorded,dict(kind='recorded_protocol',field='reference_start_method')
    if saved['case'].startswith('ieee8500') or source_root is None:
        return None,dict(kind='unavailable')
    relative='benchmarks/case_study_2/parallel.py'
    path=Path(source_root)/relative
    expected=saved['runtime']['source_sha256'].get(relative)
    if not path.exists() or file_sha256(path)!=expected:
        return None,dict(kind='unavailable')
    tree=ast.parse(path.read_text())
    context_calls=[node for node in ast.walk(tree)
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
        and node.func.attr=='get_context']
    contexts=[node.args[0].value for node in context_calls
        if node.args and isinstance(node.args[0],ast.Constant)]
    selectable=any(isinstance(node,ast.Constant) and node.value=='--reference-start-method'
                   for node in ast.walk(tree))
    if contexts and len(contexts)==len(context_calls) and all(mode=='spawn' for mode in contexts) and not selectable:
        return 'spawn',dict(kind='source_declared',source_path=relative,
            source_sha256=expected,declaration="mp.get_context('spawn')")
    return None,dict(kind='unavailable')


def cpu_lineage(runtime, phase_directories, *, context, input_checks, source_root,
                canonical_directory=None):
    """Compare original scientific files and network data without using old timings as an oracle."""
    checks = []
    for directory in phase_directories:
        path = Path(directory) / 'results.json'
        if not path.exists():
            continue
        saved = json.loads(path.read_text())
        previous = saved['runtime']
        protocol=saved['protocol']
        compact=None
        if context['case'].startswith('ieee8500') and canonical_directory is not None:
            compact=compact_canonical_checks(runtime,saved,canonical_directory,path)
            source_checks=compact['core_checks']|{
                f'compact_factory:{name}':matched for name,matched in compact['factory_checks'].items()}
            network_files_match=all(compact['data_checks'].values())
            versions_match=all(compact['version_checks'].values())
        else:
            source_checks = {name: runtime['source_sha256'].get(name) == digest
                for name, digest in previous['source_sha256'].items()
                if name.startswith('src/sageflex/networks/') or name in (
                    'benchmarks/case_study_2/batch_cases.py',
                    'benchmarks/case_study_2/batch_references.py',
                    'benchmarks/case_study_2/parallel.py')}
            network_files_match=runtime['network_files_sha256']==previous['network_files_sha256']
            versions_match=runtime['versions']==previous['versions']
        mode=protocol.get('reference_mode') if saved['kind']=='transmission' else 'admittance_equivalent'
        expected_reference=(None if context['reference_mode'] is None else
            f"pandapower {context['reference_mode']}" if context['kind']=='transmission'
            else 'OpenDSS equivalent')
        protocol_checks=dict(case=saved['case']==context['case'],kind=saved['kind']==context['kind'],
            cpu_model=None if previous.get('cpu_model') is None or context['expected_cpu_model'] is None
                else previous['cpu_model']==context['expected_cpu_model'],
            reference_mode=None if mode is None or context['reference_mode'] is None
                else mode==context['reference_mode'],
            reference_label=None if saved.get('reference') is None or expected_reference is None
                else saved['reference']==expected_reference)
        matched = (all(source_checks.values()) and not any(check is False for check in protocol_checks.values()) and
                   network_files_match and versions_match)
        if not matched:
            raise ValueError(f'Saved CPU scientific or pairing identity differs: {path}')
        start_method,start_method_origin=reference_start_method(saved,source_root)
        identity=dict(cpu_model=previous.get('cpu_model'),cpu_platform=previous.get('platform'),
            cpu_affinity=previous.get('cpu_affinity'),reference=saved.get('reference'),
            reference_mode=mode,worker_start_method=start_method,
            gpu_device_kind=context['gpu_device_kind'],gpu_host_cpu_model=context['gpu_host_cpu_model'],
            gpu_host_affinity=context['gpu_host_affinity'])
        input_path=(Path(directory)/'inputs.npz').resolve()
        input_check=next((row for row in input_checks if Path(row['path']).resolve()==input_path),None)
        complete_identity=all(value is not None for value in identity.values())
        checks.append(dict(path=str(path), report_sha256=file_sha256(path),
            source_checks=source_checks,
            network_files_match=network_files_match,versions_match=versions_match,
            compact_canonical_checks=compact,protocol_checks=protocol_checks,
            matched=matched,context=context,identity=identity,start_method_origin=start_method_origin,
            input_check=input_check,eligible_for_speedup=complete_identity and all(protocol_checks.values())
                and (compact is None or compact['canonical_cpu_origin_matched'] is True)
                and input_check is not None
                and input_check['matched']))
    return checks


def paired_cpu_timings(checked_lineage, batch_size, gpu_seconds, *, matched, context):
    """Only measured, independently matched CPU points may produce a speedup."""
    comparisons = []
    observed_sources=set()
    for lineage in checked_lineage:
        path=Path(lineage['path'])
        if lineage['context']!=context:
            raise ValueError('CPU lineage belongs to a different declared GPU pairing.')
        if file_sha256(path)!=lineage['report_sha256']:
            raise ValueError('CPU report changed after lineage validation.')
        input_check=lineage['input_check']
        if input_check is not None and file_sha256(input_check['path'])!=input_check['file_sha256']:
            raise ValueError('CPU inputs changed after lineage validation.')
        saved = json.loads(path.read_text())
        for point in saved['cpu']:
            if point['batch_size'] != batch_size:
                continue
            source=(str(path.resolve()),lineage['report_sha256'],point['processes'],batch_size)
            if source in observed_sources:
                continue
            observed_sources.add(source)
            validated = (matched is True and point['matched'] is True and lineage['matched']
                and lineage['eligible_for_speedup'] and input_check['checked_scenarios']>=batch_size)
            identity=dict(lineage['identity'],processes=point['processes'])
            series_key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
            comparisons.append(dict(processes=point['processes'], batch_size=batch_size,
                identity=identity,series_key=series_key,
                identity_qualified=lineage['eligible_for_speedup'],
                series_label=(f"{identity['reference']} | {identity['cpu_model']} "
                    f"CPUs={identity['cpu_affinity']} | {identity['worker_start_method']} "
                    f"W={point['processes']} | {identity['gpu_device_kind']} "
                    f"host CPUs={identity['gpu_host_affinity']}"),
                start_method_origin=lineage['start_method_origin'],
                cpu_seconds=point['median_seconds'],
                cpu_reference_matched=point['matched'], gpu_oracle_matched=matched,
                speedup_cpu_over_gpu=point['median_seconds']/gpu_seconds if validated else None,
                source_report=str(path), source_report_sha256=file_sha256(path)))
    return comparisons


def build_scenarios(job, solver):
    parameters = SimpleNamespace(kind=job['kind'], case=job['case'], solver=solver,
        power_flow=job.get('power_flow', 'implicit_zbus'), reference=job.get('reference', 'prepared'),
        batch_sizes=job['batch_sizes'], max_iterations=job.get('max_iterations', 100),
        tolerance=job.get('tolerance', 1e-8))
    if job['case'].startswith('ieee8500'):
        from .compact_opendss import compact_distribution_case
        factory = compact_distribution_case
    else:
        from .batch_cases import distribution_case, transmission_case

        factory = distribution_case if job['kind'] == 'distribution' else transmission_case
    return factory(parameters, np.random.default_rng(job.get('seed', 0)))


def copy_prepared_oracle(job, output, report):
    """Reuse the clean, separately validated compact input; never use a jittered resource pilot."""
    directory = Path(job['prepared_oracle_directory'])
    metadata = json.loads((directory/'metadata.json').read_text())
    validation = json.loads((directory/'oracle.json').read_text())
    provenance = json.loads((directory/'provenance.json').read_text())
    if metadata['case'] != job['case'] or metadata['seed'] != job.get('seed', 0):
        raise ValueError('Prepared oracle names a different declared experiment.')
    if not validation['all_converged'] or validation['converged_count'] != validation['rows']:
        raise ValueError('The prepared CPU oracle has not converged for every saved scenario.')
    count = max(job['batch_sizes'])
    if count > metadata['batch_size']:
        raise ValueError('The prepared oracle does not cover the requested batch.')
    module = Path(__file__).with_name('compact_opendss.py')
    if file_sha256(module) != metadata['source_sha256']:
        raise ValueError('Prepared compact factory differs from the frozen GPU factory.')
    with (directory/'setup.pkl').open('rb') as stream:
        setup = pickle.load(stream)
    multipliers = np.load(directory/'multipliers.npy',mmap_mode='r')[:count]
    voltage = np.load(directory/'oracle-voltage.npy',mmap_mode='r')[:count]
    np.savez_compressed(output/'inputs.npz',multipliers=multipliers)
    np.save(output/'oracle-voltage.npy',voltage)
    np.save(output/'voltage-rows.npy',np.asarray(metadata['voltage_rows'],dtype=np.int64))
    np.save(output/'nominal-load.npy',np.asarray(setup['nominal_load_kVA']))
    report.update(phase='complete',seed=metadata['seed'],
        multipliers_sha256=hashlib.sha256(multipliers.tobytes()).hexdigest(),
        multiplier_shape=list(multipliers.shape),
        nominal_load_sha256=file_sha256(output/'nominal-load.npy'),
        canonical_provenance=provenance,
        canonical_factory_sha256=metadata['source_sha256'],
        canonical_files_sha256={name:file_sha256(directory/name) for name in
            ('setup.pkl','multipliers.npy','metadata.json','oracle-voltage.npy','oracle.json','provenance.json')},
        canonical_scope=metadata['scope'],
        validation=dict(mode='saved_cpu_klu_validation_only',
            timing_scope='Reused saved numerical validation; no KLU timing or speedup.',
            oracle_voltage_path='oracle-voltage.npy',
            oracle_voltage_sha256=file_sha256(output/'oracle-voltage.npy'),
            oracle_voltage_shape=list(voltage.shape),oracle_voltage_dtype=str(voltage.dtype)),
        batch_statuses=[dict(batch_size=size,converged_count=size,median_seconds=None,
                            seconds=None,solves_per_second=None) for size in job['batch_sizes']],
        all_requested_prefixes_converged=True)
    save_document(output/'result.json',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    output = Path(job['output']); output.mkdir(parents=True, exist_ok=True)
    result_path = output / 'result.json'
    report = dict(mode=job['mode'], case=job['case'], kind=job['kind'], phase='construction',
        scope='Forward power flow only; no training or gradient measurement.',
        job_sha256=file_sha256(args.job), invocation=job)
    save_document(result_path, report)
    try:
        if job['mode']=='saved_oracle':
            copy_prepared_oracle(job,output,report)
            return
        import jax
        import jax.numpy as jnp
        from benchmarks.numerics.power_flow.measure import diagnostic_number, runtime_record

        jax.config.update('jax_enable_x64', True)
        started = time.perf_counter()
        solver = 'sparsax_klu' if job['mode'] == 'oracle' else 'spineax_cudss'
        network, solve, powers, multipliers, setup, contract = build_scenarios(job, solver)
        np.savez_compressed(output / 'inputs.npz', multipliers=multipliers)
        np.save(output/'nominal-load.npy',np.asarray(setup['nominal_load_kVA']))
        rows = np.asarray(contract['voltage_rows'], dtype=np.int64)
        np.save(output / 'voltage-rows.npy', rows)
        source_root = Path(__file__).resolve().parents[2]
        runtime = scientific_source_record(runtime_record(), source_root)
        canonical_directory=job.get('prepared_oracle_directory')
        if job['case'].startswith('ieee8500') and canonical_directory is not None:
            runtime=compact_runtime_record(runtime,canonical_directory,source_root)
        context=pairing_context(runtime,job)
        input_checks=multiplier_checks(multipliers,job.get('cpu_phase_directories',[]))
        try:
            lineage=cpu_lineage(runtime,job.get('cpu_phase_directories',[]),
                context=context,input_checks=input_checks,source_root=source_root,
                canonical_directory=canonical_directory)
        except ValueError as error:
            lineage=[]
            report['cpu_pairing_failure']=str(error)
        report.update(setup_seconds=time.perf_counter() - started,
            protocol={key: value for key, value in contract.items() if key != 'voltage_rows'},
            seed=job.get('seed', 0), multipliers_sha256=hashlib.sha256(multipliers.tobytes()).hexdigest(),
            multiplier_shape=list(multipliers.shape), runtime=runtime,
            nominal_load_sha256=file_sha256(output/'nominal-load.npy'),
            voltage_rows_sha256=file_sha256(output / 'voltage-rows.npy'),
            voltage_rows_count=len(rows),
            cpu_pairing_context=context,cpu_input_prefix_checks=input_checks,
            cpu_provenance_checks=lineage)
        save_document(result_path, report)

        if job['mode'] == 'oracle':
            from .oracle import validate_scenario_chunks

            report.update(phase='validation_only_chunked',
                timing_scope='CPU-KLU numerical validation only; no KLU performance or CPU/GPU ratio.')
            save_document(result_path, report)
            statuses, _, validation = validate_scenario_chunks(network, solve, powers,
                batch_sizes=job['batch_sizes'], chunk_size=job['oracle_chunk_size'], output=output)
            report.update(phase='complete', batch_statuses=statuses, validation=validation,
                all_requested_prefixes_converged=all(
                    point['converged_count'] == point['batch_size'] for point in statuses))
            save_document(result_path, report)
            return

        batch_size = job['batch_sizes'][0]
        oracle_directory = Path(job['oracle_directory'])
        oracle_path = oracle_directory / 'result.json'
        oracle = json.loads(oracle_path.read_text()) if oracle_path.exists() else None
        reference = None
        oracle_converged = None
        if oracle is not None and oracle['phase'] == 'complete':
            with np.load(oracle_directory / 'inputs.npz') as archive:
                expected = archive['multipliers']
            if not np.array_equal(multipliers, expected[:batch_size]):
                raise ValueError('GPU multipliers differ from the declared CPU oracle.')
            if not np.array_equal(rows, np.load(oracle_directory / 'voltage-rows.npy')):
                raise ValueError('GPU node ordering differs from the declared CPU oracle.')
            if report['nominal_load_sha256'] != oracle['nominal_load_sha256']:
                raise ValueError('GPU nominal powers differ from the declared CPU oracle.')
            if 'canonical_provenance' in oracle:
                previous=oracle['canonical_provenance']
                source_checks={name:file_sha256(source_root/name)==digest
                    for name,digest in previous['source_sha256'].items() if name.startswith('src/')}
                version_checks={name:runtime['versions'].get(name)==version
                    for name,version in previous['versions'].items()}
                factory='benchmarks/case_study_2/compact_opendss.py'
                factory_match=runtime['source_sha256'][factory]==oracle['canonical_factory_sha256']
                if not all(source_checks.values()) or not all(version_checks.values()) or not factory_match:
                    raise ValueError('GPU scientific source/data/packages differ from the prepared oracle.')
                report['canonical_source_checks']=source_checks
                report['canonical_version_checks']=version_checks
                report['canonical_factory_match']=factory_match
            voltage_path = oracle_directory / oracle['validation']['oracle_voltage_path']
            if file_sha256(voltage_path) != oracle['validation']['oracle_voltage_sha256']:
                raise ValueError('Declared oracle voltage checksum differs.')
            reference = np.load(voltage_path, mmap_mode='r')[:batch_size]
            status = next(row for row in oracle['batch_statuses'] if row['batch_size'] == batch_size)
            oracle_converged = status['converged_count'] == batch_size
            report.update(oracle_report_sha256=file_sha256(oracle_path),
                oracle_source='CPU-KLU validation-only chunks', oracle_converged=oracle_converged)
        else:
            report.update(oracle_source=None, oracle_converged=None,
                oracle_unavailable_reason='The separately recorded oracle did not complete.')

        report['phase'] = 'input_transfer'; save_document(result_path, report)
        started = time.perf_counter()
        batch = jax.block_until_ready(jax.device_put(powers))
        input_transfer_seconds = time.perf_counter() - started
        states = jax.block_until_ready(jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (batch_size, *leaf.shape)),
            network.initial_solver_state()))
        solve_batch = jax.jit(jax.vmap(solve))
        report['phase'] = 'lower_and_compile'; save_document(result_path, report)
        started = time.perf_counter()
        compiled = solve_batch.lower(batch, states).compile()
        lower_compile_seconds = time.perf_counter() - started
        report['phase'] = 'first_execution'; save_document(result_path, report)
        started = time.perf_counter()
        solved = jax.block_until_ready(compiled(batch, states))
        first_execute_seconds = time.perf_counter() - started
        warmup_seconds = []
        for _ in range(job['warmups']):
            started = time.perf_counter()
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
            warmup_seconds.append(time.perf_counter() - started)
        report.update(phase='timing', input_transfer_seconds=input_transfer_seconds,
            lower_compile_seconds=lower_compile_seconds, first_execute_seconds=first_execute_seconds,
            warmup_seconds=warmup_seconds)
        save_document(result_path, report)
        durations, transfer_seconds, checks = [], [], []
        for index in range(job['repeats']):
            started = time.perf_counter()
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
            durations.append(time.perf_counter() - started)
            started = time.perf_counter()
            voltage = np.asarray(solved.measurements.bus_voltage_pu).copy()
            transfer_seconds.append(time.perf_counter() - started)
            status = jax.device_get(solved.status)
            output_finite = all(bool(jax.device_get(jnp.all(jnp.isfinite(leaf))))
                for leaf in jax.tree.leaves(solved) if jnp.issubdtype(leaf.dtype, jnp.inexact))
            active_error, full_error, finite_pair = (None, None, None)
            if reference is not None:
                active_error, full_error, finite_pair = voltage_differences(
                    voltage, reference, rows, chunk_size=job['comparison_chunk_size'])
            checks.append(dict(repetition=index, converged_count=int(np.asarray(status.converged).sum()),
                voltage_finite=bool(np.isfinite(voltage).all()), full_output_finite=output_finite,
                max_residual=diagnostic_number(np.max(status.residual)),
                max_voltage_error_pu=diagnostic_number(active_error) if active_error is not None else None,
                max_voltage_error_all_nodes_pu=diagnostic_number(full_error) if full_error is not None else None,
                compared_voltage_finite=finite_pair,
                iterations_min=int(np.min(status.iterations)), iterations_max=int(np.max(status.iterations))))
            report.update(seconds=durations, repetitions=checks)
            save_document(result_path, report)
        np.save(output / 'last-voltage.npy', voltage)
        solver_valid = all(row['converged_count'] == batch_size and row['voltage_finite']
                           and row['full_output_finite'] for row in checks)
        matched = None if reference is None else bool(solver_valid and oracle_converged and all(
            row['compared_voltage_finite'] and row['max_voltage_error_pu'] <= job['voltage_tolerance']
            for row in checks))
        median = float(np.median(durations))
        report.update(phase='complete', solver_converged_and_finite=solver_valid, matched=matched,
            batch_size=batch_size, median_seconds=median, solves_per_second=batch_size / median,
            voltage_transfer_seconds=transfer_seconds, last_voltage_sha256=file_sha256(output / 'last-voltage.npy'),
            numerical_check_scope='All scenarios in all timed calls; errors and finite checks outside timed execution.',
            cpu_reference_comparisons=paired_cpu_timings(lineage,
                batch_size, median, matched=matched,context=context),
            timing_scope='Device-resident inputs and retained factor state; complete PowerFlowOutput synchronized. No CPU-pool, compilation, warm-up or transfer time included.')
        save_document(result_path, report)
        if not solver_valid or matched is False:
            raise SystemExit(1)
    except Exception as error:
        report.update(failed_stage=report['phase'], phase='failed',
            exception_type=type(error).__name__, exception=str(error))
        save_document(result_path, report)
        raise


if __name__ == '__main__':
    main()
