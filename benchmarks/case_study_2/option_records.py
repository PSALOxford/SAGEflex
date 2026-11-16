"""Join saved native-GPU and CPU-direct observations without running solvers."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import zipfile


ROOT = Path(__file__).resolve().parents[2]
COMPACT_NETWORKS = {'ieee8500', 'ieee8500_multi_10', 'ieee8500_multi_100'}
TERMINAL_JOB_STATUSES = {'completed', 'failed', 'time_budget', 'outside_dense_memory_budget'}


def sha256(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def completed_timing(point, *, requires_repetitions):
    """A partial timing prefix never becomes a completed five-call measurement."""
    seconds = point.get('seconds')
    return ((not requires_repetitions or point.get('phase') == 'complete')
            and seconds is not None and len(seconds) == 5
            and (not requires_repetitions or len(point['repetitions']) == 5))


def build_records(primary_path, reused_path, raw_root):
    """Keep 292 declared rows, including missing and unsuccessful observations.

    CPU points already measured in the primary campaign use only the frozen
    reuse package. Compact IEEE8500 cases use only the corrected v2 factory.
    The remaining new points use v1; case9241pegase B100 has one predeclared
    fresh-process source using that same archive. The compact CPU x100 B100
    point similarly uses its declared fresh v2 process. Metadata describes
    earlier completed/failed jobs; interrupted measurement directories and
    incorrect-factory compact attempts are never selected.
    """
    source_files = {}

    def read(path, archived_path):
        path = path.resolve()
        content = path.read_bytes()
        source_files[str(path)] = dict(sha256=hashlib.sha256(content).hexdigest(),
            archived_path=archived_path)
        return json.loads(content)

    primary = read(primary_path, 'metadata/primary-measurements.json')
    primary_manifest = read(primary_path.parent / 'MANIFEST.json', 'metadata/primary-MANIFEST.json')
    assert source_files[str(primary_path.resolve())]['sha256'] == primary_manifest['files']['measurements.json']
    reused = read(reused_path, 'metadata/reused-cpu-summary.json')
    networks = {entry['network']: entry['kind'] for entry in primary['cpu']}
    primary_cpu = {entry['network']: entry for entry in primary['cpu']}
    primary_gpu = {(entry['measurement']['case'], entry['measurement']['batch_size']): entry['measurement']
                   for entry in primary['gpu']}
    input_metadata = {}
    for network, entry in primary_cpu.items():
        relative = f"manifests/{entry['manifest_sha256']}.json"
        path = primary_path.parent / relative
        metadata = read(path, 'metadata/primary-' + relative)
        assert source_files[str(path.resolve())]['sha256'] == primary_manifest['files'][relative]
        input_metadata[network] = metadata['inputs']
    reused_points = {(point['network'], point['batch_size']): point for point in reused['points']}
    assert len(networks) == 73 and len(reused_points) == 138
    generations = {'v1': raw_root, 'v2': raw_root / 'compact-extension'}
    generation_metadata = {}
    controllers = {}
    for generation, directory in generations.items():
        manifest_path = directory / 'source-manifest.json'
        manifest = read(manifest_path, f'metadata/{generation}/source-manifest.json')
        generation_metadata[generation] = dict(root=str(directory.resolve()),
            source_manifest_sha256=source_files[str(manifest_path.resolve())]['sha256'],
            measurement_source_sha256=manifest['files']['benchmarks/case_study_2/option_worker.py'],
            source_archive=str((directory / 'source.zip').resolve()),
            source_archive_sha256=sha256(directory / 'source.zip'))
        for option in ('cpu_direct', 'native_gpu'):
            jobs = {}
            # A naturally finished job can precede the controller's later stop.
            # Only completed/failed/time-budget jobs from that audit are usable.
            for filename, archived in ((f'campaign-{option}-stopped.json', True),
                                       (f'campaign-{option}-budget900.json', True),
                                       (f'campaign-{option}.json', False)):
                path = directory / filename
                if not path.exists():
                    continue
                campaign = read(path, f'metadata/{generation}/{filename}')
                assert campaign['source_archive_sha256'] == generation_metadata[generation]['source_archive_sha256']
                for index, job in enumerate(campaign['jobs']):
                    if archived and job['status'] not in TERMINAL_JOB_STATUSES:
                        continue
                    jobs[job['network']] = dict(status=job['status'], returncode=job.get('returncode'),
                        raw_report=str(path.resolve()), source_sha256=source_files[str(path.resolve())]['sha256'],
                        selector=f'/jobs/{index}')
            controllers[(generation, option)] = jobs

    isolated_sources = {}
    for network, option, generation, relative in (
        ('case9241pegase', 'native_gpu', 'v1', 'isolated-gpu/case9241pegase'),
        ('ieee8500_multi_100', 'cpu_direct', 'v2', 'isolated-cpu/ieee8500_multi_100'),
    ):
        directory = generations[generation] / relative
        controller_path = generations[generation] / f'campaign-{option}-isolated.json'
        campaign = read(controller_path, f'metadata/{generation}/campaign-{option}-isolated.json')
        assert campaign['source_archive_sha256'] == generation_metadata[generation]['source_archive_sha256']
        job = read(directory / 'job.json', f'metadata/{generation}/{relative}/job.json')
        assert job['execution_scope'] == 'fresh_process_B100'
        operator_path = (directory / 'execute.py').resolve()
        source_files[str(operator_path)] = dict(sha256=sha256(operator_path),
            archived_path=f'metadata/{generation}/{relative}/execute.py')
        assert len(campaign['jobs']) == 1
        status = campaign['jobs'][0]
        assert status['network'] == network
        assert status['operator_source_sha256'] == source_files[str(operator_path)]['sha256']
        isolated_sources[(network, option)] = dict(directory=directory, relative=relative, job=job,
            controller=dict(status=status['status'], returncode=status.get('returncode'),
                raw_report=str(controller_path.resolve()),
                source_sha256=source_files[str(controller_path.resolve())]['sha256'], selector='/jobs/0'))
    cpu_directory = generations['v2'] / 'isolated-cpu/ieee8500_multi_100'
    read(cpu_directory / 'host-launch.json', 'metadata/v2/isolated-cpu/ieee8500_multi_100/host-launch.json')
    interrupted_path = generations['v2'] / 'cpu-direct-extended-exit143.json'
    interrupted = read(interrupted_path, 'metadata/v2/cpu-direct-extended-exit143.json')
    assert interrupted['classification'] == interrupted['job']['status'] == 'execution_interrupted'
    controllers[('v2', 'cpu_direct')]['ieee8500_multi_100'] = dict(
        status=interrupted['job']['status'], returncode=interrupted['job']['returncode'],
        raw_report=str(interrupted_path.resolve()),
        source_sha256=source_files[str(interrupted_path.resolve())]['sha256'], selector='/job')
    # These closed logs retain the original error and the reason for the
    # declared independent GPU process. They never supply measurements.
    for option, network in (('cpu_direct', 'case145'), ('native_gpu', 'case9241pegase')):
        log = (raw_root / option / network / 'run.log').resolve()
        source_files[str(log)] = dict(sha256=sha256(log),
            archived_path=f'logs/v1/{option}/{network}/run.log')

    points = []
    for network, kind in sorted(networks.items()):
        for option in ('native_gpu', 'cpu_direct'):
            generation = 'v2' if network in COMPACT_NETWORKS else 'v1'
            report_path = generations[generation] / option / network / 'result.json'
            reused_network = option == 'cpu_direct' and (network, 1) in reused_points
            if reused_network:
                reference = reused_points[(network, 1)]
                report_path = reused_path.parent / reference['archived_report']
                archived_report = f'reports/reused_cpu/{network}/results.json'
            else:
                archived_report = f'reports/{generation}/{option}/{network}/result.json'
            report = read(report_path, archived_report) if report_path.exists() else None
            report_digest = source_files[str(report_path.resolve())]['sha256'] if report is not None else None
            controller = controllers[(generation, option)].get(network)
            if report is not None and not reused_network and 'measurement_source_sha256' in report:
                assert report['measurement_source_sha256'] == generation_metadata[generation]['measurement_source_sha256']
                assert report['option'] == option and report['case'] == network and report['kind'] == kind
            if report is not None and 'multipliers_sha256' in report:
                assert report['multipliers_sha256'] == input_metadata[network]['multipliers_sha256']
            for batch in (1, 100):
                isolated = batch == 100 and (network, option) in isolated_sources
                if isolated:
                    # This predeclared independent B100 run is the sole source,
                    # including when it has no result yet or fails to finish.
                    selected_source = isolated_sources[(network, option)]
                    report_path = selected_source['directory'] / 'result.json'
                    archived_report = f"reports/{generation}/{selected_source['relative']}/result.json"
                    report = read(report_path, archived_report) if report_path.exists() else None
                    report_digest = source_files[str(report_path.resolve())]['sha256'] if report is not None else None
                    controller = selected_source['controller']
                    if report is not None:
                        assert report['measurement_source_sha256'] == generation_metadata[generation]['measurement_source_sha256']
                        assert report['case'] == network and report['option'] == option
                        assert report['job'] == selected_source['job']
                        if 'multipliers_sha256' in report:
                            assert report['multipliers_sha256'] == input_metadata[network]['multipliers_sha256']
                point = None
                selector = None
                if reused_network:
                    reference = reused_points[(network, batch)]
                    assert report_digest == reference['source_report_sha256']
                    selected = [(index, observation) for index, observation in enumerate(report['sageflex'])
                                if observation['batch_size'] == batch]
                    assert len(selected) == 1
                    index, point = selected[0]
                    assert point == reference['original_measurement']
                    assert reference['prefix_multipliers_sha256'] == primary_gpu[(network, batch)]['multipliers_sha256']
                    selector = f'/sageflex/{index}'
                    complete = completed_timing(point, requires_repetitions=False)
                    status = 'complete' if complete else 'incomplete_timing'
                    source_generation = 'reused_cpu'
                    job_status = None
                else:
                    source_generation = generation
                    selected = [] if report is None else [
                        (index, observation) for index, observation in enumerate(report.get('points', []))
                        if observation['label'] == f'b{batch}']
                    assert len(selected) <= 1
                    if selected:
                        index, point = selected[0]
                        assert point['original_batch_size'] == batch and point['indices'] == list(range(batch))
                        selector = f'/points/{index}'
                    complete = point is not None and completed_timing(point, requires_repetitions=True)
                    job_status = controller['status'] if controller is not None else None
                    if complete:
                        status = 'complete'
                    elif report is not None and report.get('status') == 'outside_dense_memory_budget':
                        status = 'outside_dense_memory_budget'
                        selector = ''
                    elif job_status in ('failed', 'time_budget', 'execution_interrupted'):
                        status = job_status
                    elif point is not None:
                        status = point['phase'] if point['phase'] != 'complete' else 'incomplete_timing'
                    elif report is not None:
                        status = report.get('phase', report.get('status', 'not_started'))
                    else:
                        status = 'not_started'
                median = point['median_seconds'] if complete else None
                if complete:
                    assert median == statistics.median(point['seconds'])
                points.append(dict(network=network, kind=kind, batch_size=batch, option=option,
                    effective_power_flow=('newton_raphson' if kind == 'transmission'
                                          else 'explicit_zbus' if option == 'native_gpu'
                                          else 'implicit_zbus'),
                    seconds=median,
                    converged_count=point.get('converged_count') if point is not None else None,
                    matched=point.get('matched') if point is not None else None,
                    status=status, source_generation=source_generation,
                    execution_scope='fresh_process_B100' if isolated else None,
                    raw_report=str(report_path.resolve()), source_sha256=report_digest,
                    archived_report=archived_report if report is not None else None, selector=selector,
                    measurement=point, point_phase=point.get('phase', 'complete') if point is not None else None,
                    primary_inputs=input_metadata[network],
                    prefix_multipliers_sha256=primary_gpu[(network, batch)]['multipliers_sha256'],
                    job_status=job_status,
                    controller=controller if not reused_network else None,
                    measurement_source_sha256=(report.get('measurement_source_sha256')
                                               if report is not None and not reused_network else None),
                    source_manifest_sha256=(generation_metadata[generation]['source_manifest_sha256']
                                            if not reused_network else None)))
    assert len(points) == 292
    terminal = {'complete', 'failed', 'time_budget', 'execution_interrupted', 'outside_dense_memory_budget', 'empty_subset'}
    campaign_complete = all(point['status'] in terminal for point in points)
    return dict(format='cs2-native-direct-options-v1', campaign_complete=campaign_complete,
        counts=dict(networks=73, points=292, status=dict(Counter(point['status'] for point in points)),
            options={option:dict(Counter(point['status'] for point in points if point['option'] == option))
                     for option in ('cpu_direct', 'native_gpu')}),
        points=points, source_files=source_files, source_generations=generation_metadata,
        field_definitions=dict(seconds='Median of exactly five original timed calls; null until the point is complete.',
            effective_power_flow='Transmission uses Newton-Raphson; distribution native GPU uses explicit Z-bus and CPU direct uses implicit Z-bus. '
                'The original raw power_flow field is retained unchanged: it is a distribution parameter unused by the transmission factory.',
            source_sha256='SHA256 of raw_report bytes; selector is an RFC6901 JSON pointer into that report.',
            converged_count='Only an explicitly stored count; never inferred from absence, totals or masks.',
            matched='Only the original boolean/null measurement flag.',
            execution_scope='The predeclared case9241pegase native-GPU B100 and IEEE8500x100 CPU-direct B100 points use only their fresh-process observations with the same v1/v2 archives, respectively. Their B1 points remain from the original case processes; no timing prefixes or fastest attempts are combined.',
            status='Point completion takes precedence over a later whole-job failure; failed/budget/pending rows retain null timing.',
            measurement='Unchanged original point object, including original timing prefix and any saved per-scenario diagnostics.'),
        scope='Saved-data aggregation only. No speedup or common-convergence mask is computed. '
              'Compact points select corrected v2 only; old ABC-factory compact attempts and interrupted measurement directories are excluded.',
        exporter_sha256=sha256(Path(__file__)))


def write_records(document, output, *, preview):
    """Preview is replaceable; a final manifest closes an immutable export."""
    output.mkdir(parents=True, exist_ok=True)
    assert not (output / 'MANIFEST.json').exists()
    document['is_preview'] = preview
    if not preview:
        assert document['campaign_complete'], 'Wait for all declared jobs to reach a terminal state.'
        for source, metadata in document['source_files'].items():
            path = Path(source)
            assert sha256(path) == metadata['sha256']
            destination = output / metadata['archived_path']
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            assert sha256(destination) == metadata['sha256']
        for generation, metadata in document['source_generations'].items():
            archive = Path(metadata['source_archive'])
            assert sha256(archive) == metadata['source_archive_sha256']
            manifest_path = Path(metadata['root']) / 'source-manifest.json'
            manifest = json.loads(manifest_path.read_text())
            with zipfile.ZipFile(archive) as saved_source:
                assert set(saved_source.namelist()) == set(manifest['files'])
                assert all(hashlib.sha256(saved_source.read(name)).hexdigest() == digest
                           for name, digest in manifest['files'].items())
            destination = output / f'sources/{generation}/source.zip'
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archive, destination)
            assert sha256(destination) == metadata['source_archive_sha256']
        shutil.copyfile(Path(__file__), output / 'option_records.py')
    (output / 'summary.json').write_text(json.dumps(document, indent=2, allow_nan=False) + '\n')
    if not preview:
        files = {str(path.relative_to(output)):dict(bytes=path.stat().st_size, sha256=sha256(path))
                 for path in sorted(output.rglob('*')) if path.is_file()}
        (output / 'MANIFEST.json').write_text(json.dumps(dict(files=files), indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path,
        default=ROOT / 'benchmarks/case_study_2/records/2026-11-16-primary-matched/measurements.json')
    parser.add_argument('--reused-cpu-direct', type=Path,
        default=ROOT / 'benchmarks/case_study_2/records/2026-11-16-native-direct/reused_cpu_direct/summary.json')
    parser.add_argument('--raw-root', type=Path,
        default=ROOT / 'benchmarks/case_study_2/results/2026-11-16-native-direct')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    document = build_records(args.primary, args.reused_cpu_direct, args.raw_root)
    write_records(document, args.output, preview=args.preview)
    print(json.dumps(dict(output=str(args.output), is_preview=args.preview,
        campaign_complete=document['campaign_complete'], counts=document['counts']), indent=2))


if __name__ == '__main__':
    main()
