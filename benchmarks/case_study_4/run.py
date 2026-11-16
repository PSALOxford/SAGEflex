"""Run declared CS4 methods with one complete public physical environment."""

import argparse
import json
from pathlib import Path
import time

import sageflex

from benchmarks.case_study_4.learning import train_and_test
from benchmarks.case_study_4.fixed_actions import evaluate_fixed_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agents', type=int, default=1_000_000)
    parser.add_argument('--feeders', type=int, default=120)
    parser.add_argument('--batch', type=int, default=96)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--methods', nargs='+', choices=('gradmap', 'ippo', 'fixed'),
                        default=('gradmap', 'ippo', 'fixed'))
    parser.add_argument('--solver', default='spineax_cudss')
    parser.add_argument('--network-name', help='Explicit smaller network for protocol checks.')
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument('--training-device-ids', nargs='+', type=int, default=list(range(8)))
    execution.add_argument('--single-device', action='store_true')
    parser.add_argument('--pilot', action='store_true',
        help='Explicit 3-update and one-test-day check; formal runs keep 200 updates and 31 days.')
    args = parser.parse_args()
    started = time.perf_counter()
    output = args.output.absolute()
    # Setup logs may already occupy the workflow root; method directories are new.
    output.mkdir(parents=True, exist_ok=True)
    options = {name:getattr(args,name) for name in ('data_path','agents','feeders',
        'batch','seed','solver','network_name')}
    options.update(runs_directory=str(output/'unused-common-runner'),
        training_device_ids=None if args.single_device else tuple(args.training_device_ids))
    configurations = {}
    for method in args.methods:
        directory = output/method
        directory.mkdir()
        factory = 'ippo' if method == 'ippo' else 'gradmap'
        config_path = directory/'config.py'
        config_path.write_text(f'from benchmarks.case_study_4.{factory}_configuration import {factory}_config\n\n'
            f'config = {factory}_config(**'+repr(options)+')\n')
        configurations[method] = (sageflex.load_config(config_path), config_path)
    first_config, first_path = configurations[args.methods[0]]
    configuration_seconds = time.perf_counter()-started
    (output/'workflow.json').write_text(json.dumps(dict(phase='construction',
        methods=args.methods, options=options, is_pilot=args.pilot), indent=2)+'\n')
    with sageflex.build_experiment(first_config, purpose='evaluation', config_path=first_path) as runtime:
        construction_seconds = time.perf_counter()-started-configuration_seconds
        for method in args.methods:
            config, _ = configurations[method]
            if method == 'fixed':
                evaluate_fixed_actions(config, runtime, output/method, pilot=args.pilot)
            else:
                train_and_test(config, runtime, output/method,
                    construction_seconds=construction_seconds,
                    pilot=args.pilot)
    (output/'workflow.json').write_text(json.dumps(dict(phase='complete',
        methods=args.methods, options=options, is_pilot=args.pilot,
        configuration_seconds=configuration_seconds,
        construction_seconds=construction_seconds,
        total_seconds=time.perf_counter()-started), indent=2)+'\n')


if __name__ == '__main__':
    main()
