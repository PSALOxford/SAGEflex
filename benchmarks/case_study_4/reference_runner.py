"""Run inherited GradMAP training or an explicit public-runner pipeline pilot."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import time

import jax
import sageflex

from sageflex.algorithm_tools.artifacts import RunBundle
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.evaluation.policy import evaluate_policy
from sageflex.evaluation.runs import load_selected_policy, verify_run_compatibility


def evaluate_final_policy(run_directory, output, max_test_episodes=None):
    """Score chronological held-out days from nominal physical state."""
    bundle = RunBundle.open(run_directory)
    config_path = bundle.path/'config.py'
    config = sageflex.load_config(config_path)
    saved_dataset = json.loads((bundle.path/'dataset.json').read_text())['dataset']
    with sageflex.build_experiment(config, purpose='evaluation', config_path=config_path,
            saved_split_episode_ids=saved_dataset['split_episode_ids']) as runtime:
        verify_run_compatibility(bundle, runtime)
        policy, policy_path, policy_sha = load_selected_policy(bundle, runtime)
        provider = runtime.episode_provider
        test_days_to_score = (provider.get_split_episode_count('test')
                              if max_test_episodes is None else max_test_episodes)

        def test_days():
            for day in range(test_days_to_score):
                yield provider.contiguous(split='test', start=day, count=1)

        evaluation = evaluate_policy(runtime.environment, policy, test_days,
            evaluation_seeds=(config.evaluation_seed,), mode='independent',
            deterministic=True,
            initial_state_arrays=runtime.environment.initial_state_arrays(
                use_random_perturbation=False),
            constraint_mode=config.constraint_mode,
            constraint_penalties=config.constraint_penalties)
        report = dict(evaluation=to_json_value(asdict(evaluation)),
            selected_policy=str(policy_path.relative_to(bundle.path)),
            selected_policy_sha256=policy_sha,
            dataset=to_json_value(asdict(provider.dataset_identity)),
            split_episode_ids=saved_dataset['split_episode_ids'],
            evaluated_test_days=test_days_to_score,
            protocol=f'{test_days_to_score} chronological test days; nominal reset each day; deterministic means',
            historical_difference='The archived test carried physical state across days.',
            runtime=capture_runtime_provenance())
    assert hashlib.sha256(policy_path.read_bytes()).hexdigest() == policy_sha
    (output/'final-test.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agents', type=int, default=1_000_000)
    parser.add_argument('--feeders', type=int, default=120)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--solver', default='spineax_cudss')
    parser.add_argument('--network-name', help='Explicit smaller network for protocol checks.')
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument('--training-device-ids', nargs='+', type=int, default=list(range(8)))
    execution.add_argument('--single-device', action='store_true', help='Protocol check on the default local device.')
    parser.add_argument('--construction-only', action='store_true')
    parser.add_argument('--pilot', action='store_true',
        help='Explicit 10-update pipeline check and first test day; formal runs omit this flag.')
    args = parser.parse_args()
    output = args.output.absolute()
    output.mkdir(parents=True)
    options = {name: getattr(args, name) for name in ('data_path', 'agents', 'feeders',
        'batch', 'seed', 'solver', 'network_name')}
    options.update(runs_directory=str(output/'runs'),
        training_device_ids=None if args.single_device else tuple(args.training_device_ids))
    config_path = output/'config.py'
    config_path.write_text('from benchmarks.case_study_4.gradmap_configuration import gradmap_config\n\n'
        'config = gradmap_config(**'+repr(options)+')\n'
        + ("config.update(dual_updates=1, run_name='cs4_pipeline_pilot')\n" if args.pilot else ''))
    report_path = output/'result.json'
    report = dict(phase='configuration', started_utc=datetime.now(timezone.utc).isoformat(),
        options=options, fresh_updates=10 if args.pilot else 200,
        proximal_updates_per_fresh=80, dual_updates=1 if args.pilot else 20,
        is_pipeline_pilot=args.pilot,
        scope=('Ten-update public-runner pilot and one test day; not formal 200-update learning.'
               if args.pilot else 'Inherited 200-update learning protocol.'))
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    config = sageflex.load_config(config_path)
    if args.construction_only:
        from benchmarks.case_study_4.prototype import construction_probe
        construction_probe(config, config_path, output)
        return
    start = time.perf_counter()
    report.update(phase='training')
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    training = sageflex.train(config, config_path=str(config_path))
    assert training.completed_updates == report['fresh_updates'] and not training.interrupted
    report.update(phase='evaluation', completed_updates=training.completed_updates,
        run_directory=str(training.run_directory), training_workflow_seconds=time.perf_counter()-start)
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    jax.clear_caches()
    gc.collect()
    evaluation = evaluate_final_policy(training.run_directory, output,
        max_test_episodes=1 if args.pilot else None)
    report.update(phase='complete', final_policy_sha256=evaluation['selected_policy_sha256'],
        total_workflow_seconds=time.perf_counter()-start,
        completed_utc=datetime.now(timezone.utc).isoformat())
    report_path.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
