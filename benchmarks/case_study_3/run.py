"""Train one declared CS3 configuration and evaluate its saved selected policy."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import sageflex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--environment', choices=('hems','distnet','coupled'), required=True)
    parser.add_argument('--method', choices=('ippo','gradma','gradmap_k1','gradmap'), required=True)
    parser.add_argument('--network', default='ieee123')
    parser.add_argument('--agents', type=int, default=1000)
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=96)
    parser.add_argument('--updates', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--learning-rate', type=float, required=True)
    parser.add_argument('--solver', default='spineax_cudss')
    parser.add_argument('--capacity-scale', type=float, default=1.)
    parser.add_argument('--data-path', default='policy_gallery')
    parser.add_argument('--no-validation', action='store_true', help='Pilot only; reserve no validation split.')
    parser.add_argument('--max-test-episodes', type=int, help='Explicit pilot evaluation limit; formal runs omit it.')
    parser.add_argument('--training-only', action='store_true',
                        help='Validation-only tuning trial; do not access the test split.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.absolute();args.output.mkdir(parents=True)
    options = {key:getattr(args,key) for key in ('environment','method','network','agents',
        'batch','steps','updates','seed','learning_rate','solver','capacity_scale','data_path')}
    options['runs_directory'] = str(args.output/'runs')
    if args.no_validation:
        options.update(validation_fraction=0.,validation_seeds=())
    config_path = args.output/'config.py'
    config_path.write_text('from benchmarks.case_study_3.configuration import learning_config\n\n'
                          'config = learning_config(**'+repr(options)+')\n')
    config = sageflex.load_config(config_path)
    start = time.perf_counter()
    report = {'started_utc':datetime.now(timezone.utc).isoformat(), 'phase':'training',
              'arguments':vars(args)|{'output':str(args.output)}, 'config':str(config_path)}
    report_path = args.output/'result.json'
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    training = sageflex.train(config,config_path=str(config_path))
    assert training.completed_updates == args.updates and not training.interrupted
    report.update(phase='evaluation', run_directory=str(training.run_directory),
                  completed_updates=training.completed_updates,
                  train_workflow_seconds=time.perf_counter()-start)
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    if not args.training_only:
        # Evaluation reconstructs the environment and reloads the saved policy.
        sageflex.evaluate(training.run_directory, evaluation_seeds=(config.evaluation_seed,),
                          mode='independent', max_episodes=args.max_test_episodes)
    report.update(phase='complete', total_workflow_seconds=time.perf_counter()-start,
                  test_evaluated=not args.training_only,
                  completed_utc=datetime.now(timezone.utc).isoformat())
    report_path.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
