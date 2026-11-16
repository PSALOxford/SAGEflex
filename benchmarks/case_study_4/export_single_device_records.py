"""Export the completed single-feeder results without policy or optimizer weights."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

from flax.serialization import msgpack_restore
import numpy as np


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in rows)


def export_records(job, summary, snapshot, output):
    """Keep every recorded day, batch and physical series with its source hashes."""
    output.mkdir(parents=True)
    read = lambda path: json.loads(path.read_text())
    read_rows = lambda path: [json.loads(line) for line in path.read_text().splitlines()]
    training = read(job/'gradmap/result.json')
    paired = read(job/'paired-naive/result.json')
    dispatch = read(job/'dispatch-training-day120/result.json')
    assert training['phase'] == paired['phase'] == dispatch['phase'] == 'complete'
    copies = ['config.py', 'workflow.json']
    copies += ['gradmap/'+name for name in ('result.json', 'protocol.json', 'metrics.jsonl',
               'learner-final.json', 'normalization.npz', 'final-test.json')]
    copies += ['naive/'+name for name in ('result.json', 'controls.json', 'final-test.json')]
    copies += ['paired-naive/'+name for name in ('result.json', 'workflow.json',
               'updates.jsonl', 'episodes.jsonl')]
    copies += [f'naive-training-day-{day}.npz' for day in (0, 60, 120, 180, 240, 300, 364)]
    copies += ['dispatch-training-day120/result.json',
               'dispatch-training-day120/control-display-order.npy']
    for method in ('naive', 'gradmap'):
        copies += [f'dispatch-training-day120/{method}/'+name for name in
                   ('timeseries.json', 'heatmap.npz', 'control-net-power-fraction.npy')]
    for relative in copies:
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(job/relative, target)
        assert file_sha256(target) == file_sha256(job/relative)
    for source, target in (
        ('paired-audit.json', 'paired-audit.json'),
        ('figures/gradmap-training.json', 'derived/training.json'),
        ('figures/final-test-comparison.json', 'derived/final-test-comparison.json'),
        ('figures/dispatch/dispatch-timeseries.csv', 'derived/dispatch-timeseries.csv'),
        ('figures/dispatch/dispatch-figure-verification.json', 'derived/dispatch-figures.json'),
    ):
        destination = output/target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary/source, destination)

    metrics = read_rows(job/'gradmap/metrics.jsonl')
    baselines = read_rows(job/'paired-naive/updates.jsonl')
    curve = read(summary/'figures/gradmap-training.json')
    rows = []
    for index, (metric, baseline) in enumerate(zip(metrics, baselines, strict=True)):
        assert metric['update'] == baseline['update'] == index+1
        assert metric['source_block_ids'] == baseline['source_block_ids']
        row = dict(update=index+1, source_block_ids=metric['source_block_ids'],
            environment_steps=curve['committed_environment_steps'][index],
            cumulative_learner_update_seconds=curve['cumulative_update_seconds'][index],
            naive_cost_gbp_per_day=baseline['naive_cost'],
            gradmap_cost_gbp_per_day=baseline['gradmap_cost'],
            cost_difference_gbp_per_day=baseline['cost_difference'],
            learner_update_count=metric['learner_update_count'], adam_steps=metric['adam_steps'])
        row.update(zip(training['metric_names'], metric['metric_values'], strict=True))
        rows.append(row)
    write_csv(output/'training.csv', rows)

    final_tests = {name: read(job/f'{folder}/final-test.json')['evaluation']
                   for name, folder in (('GradMAP', 'gradmap'), ('Naive', 'naive'))}
    test_rows, constraint_rows = [], []
    for name, evaluation in final_tests.items():
        days = evaluation['per_seed'][0]['episodes']
        assert [day['source_block_id'] for day in days] == list(range(365, 396))
        for day in days:
            test_rows.append(dict(method=name, source_block_id=day['source_block_id'],
                timeline_start=day['timeline_start'], timeline_end=day['timeline_end'],
                evaluation_seed=day['evaluation_seed'], economic_cost_gbp=day['economic_cost'],
                normalized_constraint_violation=day['normalized_constraint_violation']))
            for scope in ('agent_constraints', 'global_constraints'):
                for family, values in day[scope].items():
                    constraint_rows.append(dict(method=name, source_block_id=day['source_block_id'],
                        scope=scope, family=family, **values))
    write_csv(output/'test-days.csv', test_rows)
    write_csv(output/'test-constraint-families.csv', constraint_rows)
    workflow = read(job/'workflow.json')
    write_csv(output/'seasonal-stress.csv', workflow['debug_days'])

    checkpoint = msgpack_restore((job/'gradmap/learner-final.msgpack').read_bytes())
    excluded = {name: dict(bytes=(job/'gradmap'/name).stat().st_size,
                          sha256=file_sha256(job/'gradmap'/name))
                for name in ('learner-final.msgpack', 'final-policy.msgpack')}
    state = dict(update_count=int(checkpoint['update_count']),
        adam_steps=int(checkpoint['opt_state']['1']['0']['count']),
        rng=np.asarray(checkpoint['rng']).tolist(),
        constraint_multipliers=np.asarray(checkpoint['constraint_multipliers']).tolist(),
        proximal_coefficient=float(checkpoint['proximal_coefficient']),
        checkpoint_sha256=excluded['learner-final.msgpack']['sha256'],
        scope='Exact non-weight terminal learner state. Policy parameters and optimizer moment arrays are excluded.')
    (output/'learner-state.json').write_text(json.dumps(state, indent=2)+'\n')

    source_manifest = read(snapshot.parent/'source-manifest.json')
    with zipfile.ZipFile(output/'post-run-source-reference.zip', 'w',
                         compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, description in source_manifest['files'].items():
            source = snapshot/relative
            assert file_sha256(source) == description['sha256']
            archive.write(source, relative)
    observed = dict(workflow['source_sha256'], **training['benchmark_source_sha256'])
    observed['paired_training.py'] = paired['helper_sha256']
    observed['train_naive.py'] = paired['rollout_source_sha256']
    observed['dispatch.py'] = dispatch['dispatch_source_sha256']
    for name, expected in observed.items():
        assert file_sha256(snapshot/'benchmarks/case_study_4'/name) == expected
    shutil.copyfile(snapshot.parent/'source-manifest.json', output/'source-snapshot-manifest.json')
    with zipfile.ZipFile(output/'derivation-source.zip', 'w',
                         compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('plots.py', 'dispatch_plots.py', 'export_single_device_records.py'):
            archive.write(Path(__file__).with_name(name), name)
    dataset = Path('data/cs4_ieee8500_single_device_20261116')
    for name in ('manifest.json', 'data-plan.json', 'verification.json', 'encoding.json'):
        target = output/'dataset'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset/name, target)

    model = next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                 if line.startswith('model name'))
    hardware = dict(controller_observation=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        cpu_model=model, cpu_affinity=sorted(os.sched_getaffinity(0)),
        scope='Controller observation after the measurements, not a retroactive per-run CPU capture.'),
        recorded_training_runtime=training['runtime'], recorded_naive_training_runtime=paired['runtime'],
        recorded_dispatch_runtime=dispatch['runtime'])
    (output/'hardware.json').write_text(json.dumps(hardware, indent=2)+'\n')
    provenance = dict(scope='Completed single IEEE8500/8500 one-device agents/B5/seed42. This is separate from the unfinished120-feeder experiment.',
        training_updates=200, training_day_rows=1000, training_environment_steps=96000,
        test_days_per_method=31, constraint_family_rows=len(constraint_rows), seasonal_days=7,
        cost_difference='GradMAP minus naive in GBP/day; lower is better.',
        voltage_curve='Only public training metric vio_voltage, an accumulated normalized magnitude averaged over the full batch; not event frequency or device-family aggregate.',
        dispatch_scope=dispatch['day_selection']+' This is an illustration on a training day, not held-out performance.',
        source_scope='The single-feeder run did not capture all137 source/resources before startup: only its workflow and training/helper fingerprints were recorded. The source ZIP is a later post-run reference snapshot, originally frozen for the coordinated120-feeder run. It is not proof of the full source bytes at singlev4 execution. All source hashes actually recorded by the single-feeder workflow, training, paired baseline and dispatch match this reference exactly.',
        copied_snapshot_manifest_sha256=file_sha256(snapshot.parent/'source-manifest.json'),
        original_run_source_hashes_verified=observed, excluded_weight_files=excluded,
        dataset_scope='Original six CSVs remain outside this small bundle, with exact hashes in verification.json and encoding.json; training-only365-day source encoding is unchanged. Per-agent provider statistics are retained in gradmap/normalization.npz.',
        full_control_matrices='Both complete96x8500 physical-order control matrices are included. Heatmap bins and display permutation do not partition execution.',
        original_job=str(job.resolve()), original_summary=str(summary.resolve()))
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    manifest = {str(path.relative_to(output)): dict(bytes=path.stat().st_size, sha256=file_sha256(path))
                for path in sorted(output.rglob('*')) if path.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps(dict(files=manifest), indent=2)+'\n')
    return dict(payload_files=len(manifest), payload_bytes=sum(row['bytes'] for row in manifest.values()),
        manifest_sha256=file_sha256(output/'MANIFEST.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_records(args.job, args.summary, args.snapshot, args.output)))


if __name__ == '__main__':
    main()
