"""Compare complete single-device and environment-parallel GradMAP states."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import jax
import numpy as np
import sageflex

from sageflex.algorithm_tools.provenance import capture_runtime_provenance


def compare_updates(reference, observed):
    """Use the existing multi-device regression tolerances and retain differences."""
    differences = []
    reference_paths = jax.tree.leaves_with_path(reference)
    observed_leaves = jax.tree.leaves(observed)
    for (path, expected), actual in zip(reference_paths, observed_leaves, strict=True):
        expected = np.asarray(expected)
        actual = np.asarray(actual)
        difference = np.abs(actual.astype(np.float64)-expected.astype(np.float64))
        matches = bool(np.allclose(actual, expected, rtol=8e-5, atol=8e-6))
        differences.append(dict(path=jax.tree_util.keystr(path),
            maximum_absolute_difference=float(np.max(difference)), matches=matches))
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True,
        help='Use a small-population config for the equivalence gate.')
    parser.add_argument('--devices', type=int, nargs='+', required=True)
    parser.add_argument('--updates', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report_path = args.output/'result.json'
    report = dict(phase='construction', started_utc=datetime.now(timezone.utc).isoformat(),
        scope='Complete-state partition equivalence; no large-population capacity claim.',
        runtime=capture_runtime_provenance(), selected_devices=args.devices,
        requested_updates=args.updates, tolerance=dict(relative=8e-5, absolute=8e-6))

    def save():
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

    save()
    config = replace(sageflex.load_config(args.config), training_device_ids=None)
    with sageflex.build_experiment(config, purpose='training', config_path=args.config) as runtime:
        serial = runtime.learner
        parallel = config.algorithm.build_learner(
            replace(config, training_device_ids=tuple(args.devices)), runtime.environment)
        iterator = runtime.episode_provider.batches(split='train',
            batch_size=config.num_parallel_envs, seed=config.training_episode_order_seed,
            shuffle=False, repeat=False)
        batch = next(iterator).profiles
        iterator.close()
        expected = serial.initialize(jax.random.PRNGKey(config.seed))
        actual = parallel.initialize(jax.random.PRNGKey(config.seed))
        initial_params = expected.params
        report.update(phase='compilation', agents=config.num_agents,
            batch=config.num_parallel_envs, steps=config.steps_per_environment_per_update,
            proximal_updates=config.proximal_updates,
            source_data_sha256=runtime.episode_provider.dataset_identity.content_sha256)
        save()
        compile_start = time.perf_counter()
        serial_update = jax.jit(serial.update).lower(expected, batch).compile()
        parallel_update = jax.jit(parallel.update).lower(actual, batch).compile()
        report.update(phase='execution', compile_seconds=time.perf_counter()-compile_start,
            updates=[])
        save()
        for update_index in range(args.updates):
            expected, expected_metrics = jax.block_until_ready(serial_update(expected, batch))
            actual, actual_metrics = jax.block_until_ready(parallel_update(actual, batch))
            differences = compare_updates((expected, expected_metrics), (actual, actual_metrics))
            metrics = dict(zip(parallel.metric_names, map(float, actual_metrics.metric_values), strict=True))
            report['updates'].append(dict(update=update_index+1,
                leaf_differences=differences, parallel_metrics=metrics))
            save()
            assert all(difference['matches'] for difference in differences)
            assert metrics['invalid_environment_gradient_fraction'] == 0
            assert metrics['rejected_environment_gradient_fraction'] == 0
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(actual))
        change = max(float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
            for a, b in zip(jax.tree.leaves(actual.params), jax.tree.leaves(initial_params), strict=True))
        assert change > 0
        assert int(actual.update_count) == args.updates
        assert all(leaf.sharding.is_fully_replicated
            and len(leaf.addressable_shards) == len(args.devices)
            for leaf in jax.tree.leaves(actual))
        report.update(phase='complete', complete_state_equivalent=True,
            learner_updates=int(actual.update_count), maximum_parameter_change=change,
            fully_replicated_state=True,
            runtime_after_updates=capture_runtime_provenance())
        save()
    print(json.dumps({name: report[name] for name in ('phase', 'complete_state_equivalent',
        'learner_updates', 'maximum_parameter_change')}))


if __name__ == '__main__':
    main()
