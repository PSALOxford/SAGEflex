"""Archive the completed corrected F120 scalar results and compact provenance."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile

import jax
import numpy as np

from benchmarks.case_study_4.dispatch_plots import trace_arrays


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, observations):
    fields = list(dict.fromkeys(key for row in observations for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                         for key, value in row.items()} for row in observations)


def audit_training(run):
    """Check the saved schedule, all keys, float32 costs and signed differences."""
    training = read_json(run/'gradmap/result.json')
    baseline = read_json(run/'paired-naive/result.json')
    metrics = rows(run/'gradmap/metrics.jsonl')
    updates = rows(run/'paired-naive/updates.jsonl')
    episodes = rows(run/'paired-naive/episodes.jsonl')
    assert training['phase'] == baseline['phase'] == 'complete'
    assert len(metrics) == len(updates) == len(episodes) == 370
    assert training['agents'] == 1_020_000 and training['global_batch'] == 1
    assert training['completed_updates'] == 370 and training['adam_steps'] == 29600
    assert baseline['execution_groups'] == 1 and baseline['dataset'] == training['dataset']
    for name, digest in baseline['source_sha256'].items():
        assert sha256(run/'gradmap'/name) == digest
    for name, digest in baseline['output_sha256'].items():
        assert sha256(run/'paired-naive'/name) == digest
    protocol = read_json(run/'gradmap/protocol.json')
    assert protocol['split_episode_ids']['train'] == list(range(365))
    assert protocol['split_episode_ids']['test'] == list(range(365, 396))
    order = np.arange(365)
    np.random.default_rng(4242).shuffle(order)
    expected_days = np.resize(order, 370)
    rng = jax.random.split(jax.random.PRNGKey(42), 2)[0]
    cost_index = training['metric_names'].index('cost')
    mean_errors = []
    for index, (metric, update, episode) in enumerate(zip(metrics, updates, episodes, strict=True)):
        assert metric['update'] == update['update'] == episode['update'] == index+1
        assert metric['source_block_ids'] == update['source_block_ids'] == [int(expected_days[index])]
        assert episode['source_block_id'] == int(expected_days[index]) and episode['environment_index'] == 0
        assert metric['learner_update_count'] == index+1 and metric['adam_steps'] == 80*(index+1)
        rng, reset_rng, step_rng, _ = jax.random.split(rng, 4)
        reset_keys = jax.random.split(reset_rng, 1)
        step_keys = jax.random.split(step_rng, (96, 1))
        np.testing.assert_array_equal(update['reset_keys'], reset_keys)
        np.testing.assert_array_equal(episode['reset_key'], reset_keys[0])
        np.testing.assert_array_equal(update['retained_next_rng'], rng)
        assert update['time_major_step_keys_sha256'] == hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest()
        assert episode['step_keys_sha256'] == hashlib.sha256(np.asarray(step_keys[:, 0]).tobytes()).hexdigest()
        assert episode['timeline_start'] == int(expected_days[index])*96
        assert episode['timeline_end'] == int(expected_days[index])*96+95
        assert update['gradmap_cost'] == metric['metric_values'][cost_index]
        assert update['cost_difference'] == update['gradmap_cost']-update['naive_cost']
        assert update['per_environment_naive_cost'] == [episode['naive_cost']]
        mean_errors.append(update['naive_cost']-episode['naive_cost'])
        assert episode['active_steps'] == 96
        assert episode['solver_failure_count'] == episode['nonfinite_residual_count'] == 0
    np.testing.assert_array_equal(baseline['retained_next_rng'], rng)
    schedule = read_json(run/'gradmap/learner-final.json')['episode_schedule']
    assert schedule['order'] == order.tolist() and schedule['cursor'] == 5 and schedule['repeat_count'] == 1
    return dict(updates=370, episodes=370, distinct_training_days=365, environment_steps=35520,
        all_source_ids_and_reset_and_step_keys_match=True, all_signed_cost_differences_match=True,
        retained_final_rng=np.asarray(rng).tolist(), final_schedule_matches=True,
        batch_mean_max_difference_from_its_single_episode=max(map(abs, mean_errors)),
        checkpoint_scope='Saved checkpoint metadata and its recorded digest retained. The large NN/optimizer checkpoint is not decoded or copied by this exporter.',
        metric_sha256=sha256(run/'gradmap/metrics.jsonl'),
        paired_update_sha256=sha256(run/'paired-naive/updates.jsonl'),
        paired_episode_sha256=sha256(run/'paired-naive/episodes.jsonl'))


def export_records(run, summary, output):
    """Copy completed raw observations and compact exact repeated-profile inputs."""
    workflow = read_json(run/'workflow.json')
    dispatch = read_json(run/'dispatch/result.json')
    assert workflow['phase'] == dispatch['phase'] == 'complete'
    training = read_json(run/'gradmap/result.json')
    baseline = read_json(run/'paired-naive/result.json')
    audit = audit_training(run)
    output.mkdir(parents=True)
    copies = ['config.py', 'base-config.py', 'workflow.json', 'launch-plan.json',
              'source-manifest.json', 'physical-comparison.json',
              'single-feeder-stress.npz', 'repeated-feeder-stress.npz',
              'profiles/repeated-profiles.json']
    copies += ['gradmap/'+name for name in (
        'result.json', 'protocol.json', 'metrics.jsonl', 'learner-final.json', 'final-test.json')]
    copies += ['naive/'+name for name in ('result.json', 'controls.json', 'final-test.json')]
    copies += ['paired-naive/'+name for name in (
        'result.json', 'workflow.json', 'updates.jsonl', 'episodes.jsonl')
        if (run/'paired-naive'/name).is_file()]
    copies += ['dispatch/result.json']
    for method in ('naive', 'gradmap'):
        copies += [f'dispatch/{method}/'+name for name in ('timeseries.json', 'heatmap.npz')]
    for relative in copies:
        destination = output/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run/relative, destination)
        assert sha256(run/relative) == sha256(destination)
    for source, target in (
        ('figures/gradmap-training.json', 'derived/training.json'),
        ('figures/final-test-comparison.json', 'derived/test-comparison.json'),
        ('figures/dispatch/dispatch-timeseries.csv', 'derived/dispatch-timeseries.csv'),
        ('figures/dispatch-public-verification.json', 'derived/dispatch-public-verification.json'),
    ):
        destination = output/target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(summary/source, destination)
    (output/'paired-training-audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    source_manifest = read_json(run/'source-manifest.json')
    assert sha256(run/'source-manifest.json') == read_json(run/'launch-plan.json')['source_manifest_sha256']
    with zipfile.ZipFile(output/'prelaunch-source.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for relative, description in source_manifest['files'].items():
            original = run/'source'/relative
            assert sha256(original) == description['sha256']
            archive.write(original, relative)
    with zipfile.ZipFile(output/'derivation-source.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('plots.py', 'dispatch_plots.py', 'render_repeated_results.py', 'export_repeated_results.py'):
            archive.write(Path(__file__).with_name(name), name)

    excluded = []
    for method in ('naive', 'gradmap'):
        path = run/f'dispatch/{method}/control-net-power-fraction.npy'
        matrix = np.load(path, mmap_mode='r')
        assert matrix.shape == (96, 1_020_000) and matrix.dtype == np.float32
        digest = sha256(path)
        assert digest == dispatch['methods'][method.capitalize() if method == 'naive' else 'GradMAP']['source_sha256'][path.name]
        excluded.append(dict(kind='full_control_matrix', method=method, path=str(path.resolve()),
            shape=list(matrix.shape), dtype=str(matrix.dtype), bytes=path.stat().st_size, sha256=digest))
    for name in ('learner-final.msgpack', 'final-policy.msgpack'):
        path = run/'gradmap'/name
        excluded.append(dict(kind='NN_or_optimizer_weights', path=str(path.resolve()),
            bytes=path.stat().st_size, sha256=sha256(path)))
    assert excluded[-1]['sha256'] == training['final_policy_sha256'] == dispatch['policy_sha256']
    assert excluded[-2]['sha256'] == read_json(run/'gradmap/learner-final.json')['checkpoint_sha256']

    profiles = output/'profiles'
    original_mapping = run/'profiles/repeated-profile-mapping.npz'
    with np.load(original_mapping) as archive:
        base_arrays = {name: archive[name] for name in archive.files if name.startswith('base_')}
    np.savez_compressed(profiles/'base-profile-mapping.npz', **base_arrays)
    full_normalization = run/'gradmap/normalization.npz'
    base_statistics = {}
    normalization_description = {}
    with np.load(full_normalization) as archive:
        for name in archive.files:
            full = archive[name]
            repeated = full.reshape(120, -1)
            first = repeated[0].copy()
            assert np.array_equal(repeated, np.broadcast_to(first, repeated.shape))
            base_statistics[name] = first
            normalization_description[name] = dict(dtype=str(full.dtype), shape=list(full.shape),
                full_array_sha256=hashlib.sha256(full.tobytes()).hexdigest())
    np.savez_compressed(profiles/'base-training-normalization.npz', **base_statistics)
    order_path = run/'dispatch/control-display-order.npy'
    display_order = np.load(order_path)
    assert display_order.shape == (1_020_000,)
    np.savez_compressed(output/'dispatch/control-display-order.npz', display_order=display_order)
    for name, path in (('effective_profile_mapping', original_mapping), ('full_training_normalization', full_normalization)):
        excluded.append(dict(kind=name, path=str(path.resolve()), bytes=path.stat().st_size, sha256=sha256(path)))
    compact_scope = dict(base_agents=8500, feeders=120,
        mapping_scope='Only the exact base_* arrays are compacted here. The frozen repeated_profiles.py and full target configuration reconstruct the effective arrays; their original whole-file and per-array hashes remain in the source record.',
        normalization_scope='Every full statistic is verified bitwise equal to120copies of the saved base statistic. No normalization is refitted by this export.',
        full_normalization_fields=normalization_description,
        original_display_order_sha256=sha256(order_path),
        display_scope='The complete physical-to-typewise display permutation is losslessly compressed. No agent execution is partitioned.')
    (profiles/'compact-source-scope.json').write_text(json.dumps(compact_scope, indent=2)+'\n')
    dataset = Path('data/cs4_ieee8500_single_device_20261116')
    for name in ('manifest.json', 'data-plan.json', 'verification.json', 'encoding.json'):
        destination = output/'dataset'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dataset/name, destination)

    metrics = rows(run/'gradmap/metrics.jsonl')
    paired = rows(run/'paired-naive/updates.jsonl')
    cumulative = 0.
    observations = []
    for metric, reference in zip(metrics, paired, strict=True):
        cumulative += metric['seconds']
        observation = dict(update=metric['update'], source_day=metric['source_block_ids'][0],
            environment_steps=metric['update']*96, cumulative_learner_update_seconds=cumulative,
            naive_cost_gbp_per_day=reference['naive_cost'],
            cost_difference_gbp_per_day=reference['cost_difference'])
        observation.update(zip(training['metric_names'], metric['metric_values'], strict=True))
        observations.append(observation)
    write_csv(output/'training.csv', observations)
    test_days, family_rows = [], []
    for method, folder in (('Naive', 'naive'), ('GradMAP', 'gradmap')):
        evaluation = read_json(run/f'{folder}/final-test.json')['evaluation']
        for day in evaluation['per_seed'][0]['episodes']:
            test_days.append(dict(method=method, source_day=day['source_block_id'],
                economic_cost_gbp_per_day=day['economic_cost'],
                normalized_constraint_violation=day['normalized_constraint_violation']))
            for scope in ('agent_constraints', 'global_constraints'):
                for family, values in day[scope].items():
                    family_rows.append(dict(method=method, source_day=day['source_block_id'],
                        family=family, scope=scope, **values))
    write_csv(output/'test-days.csv', test_days)
    write_csv(output/'test-constraint-families.csv', family_rows)
    inventory = dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
        cpu_model=next(line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                       if line.startswith('model name')),
        scope='Controller-host CPU inventory, not a retroactive per-run CPU-model capture.',
        export_cpu_affinity=sorted(os.sched_getaffinity(0)),
        actual_training_runtime=training['runtime'], actual_dispatch_runtime=dispatch['runtime'])
    (output/'hardware.json').write_text(json.dumps(inventory, indent=2)+'\n')
    provenance = dict(scope='Actual corrected120-feeder run:1,020,000agents and physical devices,1,024,206nodes,B1,370fresh/K80,seed42.',
        all_runtime_phases_complete=True, source_scope=source_manifest['scope'],
        prelaunch_source_manifest_sha256=sha256(run/'source-manifest.json'),
        original_run=str(run.resolve()), excluded_large_files=excluded,
        compact_profile_and_normalization_scope=compact_scope,
        cost_difference='GradMAP minus naive GBP/day; lower is better.',
        dispatch_scope='Predeclared training day120 illustration, not held-out performance.',
        dataset_scope='The actual repeated runtime uses the same verified base source package. Its manifest, authoring plan, certificate and train365source encoding are included; the six large original CSVs remain external with exact recorded hashes.',
        sampling_scope='370B1visits all365training days plus5repeats. Not a matched sampling/quality scaling comparison with single8500/200B5.',
        public_figures=['gradmap_training.pdf', 'dispatch_solution.pdf',
                        'final_test_comparison.pdf', 'dispatch_states.pdf'])
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    manifest = {str(path.relative_to(output)):dict(bytes=path.stat().st_size, sha256=sha256(path))
                for path in sorted(output.rglob('*')) if path.is_file()}
    (output/'MANIFEST.json').write_text(json.dumps(dict(files=manifest), indent=2)+'\n')
    result = dict(payload_files=len(manifest), payload_bytes=sum(row['bytes'] for row in manifest.values()),
        manifest_sha256=sha256(output/'MANIFEST.json'), audit=audit)
    (summary/'records-verification.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_records(args.run, args.summary, args.output)))


if __name__ == '__main__':
    main()
