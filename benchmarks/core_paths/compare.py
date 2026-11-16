"""Check matched core-path measurements and report qualified timing ratios."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(before: Path, after: Path) -> dict:
    original = json.loads((before / 'result.json').read_text())
    updated = json.loads((after / 'result.json').read_text())
    assert original['script_sha256'] == updated['script_sha256']
    assert original['config_sha256'] == updated['config_sha256']
    assert original['agents'] == updated['agents']
    assert original['physical_devices'] == updated['physical_devices']
    assert original['dataset_identity'] == updated['dataset_identity']
    assert original['runtime']['jax'] == updated['runtime']['jax']
    checks = {}
    for filename in ('metadata.npz', 'trajectory.npz', 'updated-parameters.npz'):
        if not (before / filename).exists():
            continue
        with np.load(before / filename) as first, np.load(after / filename) as second:
            assert first.files == second.files
            maximum = 0.0
            for name in first.files:
                left, right = first[name], second[name]
                assert left.shape == right.shape and left.dtype == right.dtype
                assert np.isfinite(left).all() and np.isfinite(right).all()
                if filename == 'metadata.npz' or left.dtype.kind in 'biu':
                    np.testing.assert_array_equal(left, right)
                elif filename == 'trajectory.npz':
                    np.testing.assert_allclose(left, right, atol=4e-5, rtol=2e-6)
                if left.size:
                    maximum = max(maximum, float(np.max(np.abs(left.astype(float) - right.astype(float)))))
            checks[filename] = dict(leaves=len(first.files), max_absolute_difference=maximum)
    if (before / 'action-gradient.npy').exists():
        left = np.load(before / 'action-gradient.npy')
        right = np.load(after / 'action-gradient.npy')
        assert np.isfinite(left).all() and np.isfinite(right).all()
        np.testing.assert_allclose(left, right, atol=1e-7, rtol=2e-6)
        checks['action_gradient_max_absolute_difference'] = float(np.max(np.abs(left - right)))
    if 'evaluation' in original:
        with (before / 'policy.msgpack').open('rb') as stream:
            assert updated['evaluation_policy_sha256'] == hashlib.file_digest(stream, 'sha256').hexdigest()
        first, second = original['evaluation'], updated['evaluation']
        for name in ('episode_count', 'step_count', 'terminated_count', 'truncated_count'):
            assert first[name] == second[name]
        for family in ('agent_constraints', 'global_constraints', 'solvers'):
            assert first[family].keys() == second[family].keys()
            for name, metrics in first[family].items():
                for metric, value in metrics.items():
                    actual = second[family][name][metric]
                    if value is None or isinstance(value, int):
                        assert value == actual, (family, name, metric)
                    elif family == 'solvers' and metric.startswith('residual_'):
                        # Iterative solves may stop at different residuals for
                        # the same converged root. Compare physical outputs,
                        # convergence and finite counts, not iteration history.
                        assert np.isfinite(value) and np.isfinite(actual)
                        checks[f'{name}_{metric}_absolute_difference'] = abs(value - actual)
                    else:
                        np.testing.assert_allclose(value, actual, rtol=2e-6, atol=1e-7)
        for name in ('economic_cost_total', 'economic_cost_mean', 'episode_return_mean',
                     'normalized_constraint_violation_mean'):
            if first[name] is not None:
                np.testing.assert_allclose(first[name], second[name], rtol=2e-6, atol=1e-7)
        checks['same_policy_kpis'] = 'passed'
    timings = {}
    if original['cache_hit'] == updated['cache_hit']:
        timings['construction_seconds'] = [original['construction_seconds'], updated['construction_seconds']]
    for name in ('update_seconds', 'evaluation_seconds'):
        if name in original:
            start = 1 if name == 'evaluation_seconds' else 0
            timings[name] = [float(np.median(original[name][start:])), float(np.median(updated[name][start:]))]
    return dict(before=str(before), after=str(after), checks=checks,
                source_sha256=[original['source_tree_sha256'], updated['source_tree_sha256']],
                timings=timings, speedups={name: values[0] / values[1] for name, values in timings.items()},
                note='Updated weights are diagnostic: GPU updates need not be bitwise identical. Evaluation uses identical frozen weights.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('before', type=Path)
    parser.add_argument('after', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.before, args.after)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
