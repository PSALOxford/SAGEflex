"""Run the declared local validation search or matched CS3 training matrix."""

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ENVIRONMENTS = ('hems', 'distnet', 'coupled')
METHODS = ('ippo', 'gradma', 'gradmap_k1', 'gradmap')
LEARNING_RATES = (1e-4, 5e-4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('tune', 'formal'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tuning', type=Path)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--cpus', default='72-79')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    root = Path(__file__).resolve().parents[2]
    numerical_paths = list((root/'src/sageflex').rglob('*')) + [
        root/'pyproject.toml', root/'uv.lock',
        *(Path(__file__).with_name(name) for name in ('campaign.py', 'configuration.py', 'run.py'))]
    source_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in numerical_paths if path.is_file() and '__pycache__' not in path.parts}
    if args.phase == 'tune':
        trials = [(environment, method, 7, rate) for environment, method, rate in
                  itertools.product(ENVIRONMENTS, METHODS, LEARNING_RATES)]
    else:
        tuning = json.loads((args.tuning/'selection.json').read_text())
        assert tuning['phase'] == 'complete' and tuning['completed_trials'] == 24
        assert tuning['source_sha256'] == source_hashes
        trials = [(environment, method, seed, tuning['learning_rates'][environment][method])
                  for environment, method, seed in itertools.product(ENVIRONMENTS, METHODS, (42, 43, 44))]
    updates = 100 if args.phase == 'tune' else 300
    manifest = dict(phase=args.phase, trial_count=len(trials), agents=96, batch=4, steps=96,
        updates=updates, training_seeds=[7] if args.phase == 'tune' else [42, 43, 44],
        profile_assignment_seed=31415, episode_order_seed=4242, validation_seeds=[101],
        evaluation_seed=12345, validation_days=31, test_days=31,
        validation_selection='Maximize mean validation penalized return; retain earlier checkpoint on ties.',
        learning_rate_selection='Maximize selected validation return; choose1e-4 on ties.',
        test_access='None during tuning; each formal run evaluates its saved selected policy on31test days.',
        source_sha256=source_hashes, gpu=args.gpu, cpu_affinity=args.cpus, trials=trials)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    environment_variables = os.environ | dict(CUDA_VISIBLE_DEVICES=str(args.gpu),
        PYTHONPATH='.:src', JAX_PLATFORMS='cuda', XLA_PYTHON_CLIENT_PREALLOCATE='false',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', SPARSAX_NUM_THREADS='1',
        XDG_CACHE_HOME='/tmp/sageflex-cs3-pilot-cache')
    completed = []
    for environment, method, seed, rate in trials:
        # Stop before mixing different numerical source states in one campaign.
        for relative, expected in source_hashes.items():
            assert hashlib.sha256((root/relative).read_bytes()).hexdigest() == expected, relative
        name = f'{environment}-{method}-s{seed}-lr{rate:g}'
        directory = args.output/name
        command = ['taskset', '-c', args.cpus, sys.executable, '-m', 'benchmarks.case_study_3.run',
            '--environment', environment, '--method', method, '--agents', '96', '--batch', '4',
            '--steps', '96', '--updates', str(updates), '--seed', str(seed),
            '--learning-rate', str(rate), '--output', str(directory)]
        if args.phase == 'tune':
            command.append('--training-only')
        start = time.perf_counter()
        with (args.output/(name+'.log')).open('w') as stream:
            subprocess.run(command, env=environment_variables, stdout=stream,
                           stderr=subprocess.STDOUT, check=True, cwd=root)
        report = json.loads((directory/'result.json').read_text())
        assert report['phase'] == 'complete' and report['completed_updates'] == updates
        selection = json.loads((Path(report['run_directory'])/'selection.json').read_text())
        assert selection['split'] == 'validation' and selection['metric'] == 'episode_return_mean'
        completed.append(dict(environment=environment, method=method, seed=seed,
            learning_rate=rate, selection=selection, directory=str(directory),
            seconds=time.perf_counter()-start))
        (args.output/'completed.json').write_text(json.dumps(completed, indent=2)+'\n')
        print(json.dumps(completed[-1]), flush=True)
    if args.phase == 'tune':
        rates = {}
        for environment in ENVIRONMENTS:
            rates[environment] = {}
            for method in METHODS:
                candidates = [trial for trial in completed
                              if trial['environment'] == environment and trial['method'] == method]
                best = min(candidates, key=lambda trial: (-trial['selection']['score'], trial['learning_rate']))
                rates[environment][method] = best['learning_rate']
        (args.output/'selection.json').write_text(json.dumps(dict(phase='complete',
            completed_trials=len(completed), learning_rates=rates,
            source_sha256=source_hashes), indent=2)+'\n')


if __name__ == '__main__':
    main()
