"""Check partitioned updates from common inputs, including a nonzero dual state."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.algorithm_tools.provenance import capture_runtime_provenance
from sageflex.algorithms.gradmap import GradMAPLearner
from sageflex.algorithms.primal_dual import reward_penalties


def arrays_sha256(arrays):
    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(arrays):
        array = np.asarray(leaf)
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def compare_states(reference, observed):
    differences = []
    for (path, expected), actual in zip(jax.tree.leaves_with_path(reference),
                                        jax.tree.leaves(observed), strict=True):
        expected, actual = np.asarray(expected), np.asarray(actual)
        is_float = np.issubdtype(expected.dtype, np.inexact)
        matches = (np.allclose(actual, expected, rtol=8e-5, atol=8e-6)
                   if is_float else np.array_equal(actual, expected))
        differences.append(dict(path=jax.tree_util.keystr(path), dtype=str(expected.dtype),
            maximum_absolute_difference=float(np.max(np.abs(
                actual.astype(np.float64)-expected.astype(np.float64)))), matches=bool(matches)))
    return differences


def trajectory_counts(learner, state, batch):
    """Inspect the owner's exact rollout and forward replay before its update."""
    _, reset_rng, step_rng, noise_rng = jax.random.split(state.rng, 4)
    reset_keys = jax.random.split(reset_rng, learner.config.num_parallel_envs)
    step_keys = jax.random.split(step_rng, (learner.env.episode_length,
                                           learner.config.num_parallel_envs))
    trajectory = learner._collect_policy_trajectory(state.params, batch,
        reset_keys, step_keys, learner._noise_by_group(noise_rng))
    _, metrics = learner._environment_objective(trajectory.raw_actions, batch,
        reset_keys, step_keys, reward_penalties(learner.constraint_schedule,
                                              state.constraint_multipliers))
    return trajectory.valid.sum(axis=0), metrics.all_network_steps_converged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--devices', type=int, nargs='+', required=True)
    parser.add_argument('--updates', type=int, default=11)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    path = args.output/'result.json'
    report = dict(phase='construction', runtime=capture_runtime_provenance(),
        scope='Same-input complete-update agreement, not autonomous training-chain equality or population capacity.',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        selected_devices=args.devices, requested_updates=args.updates,
        tolerance=dict(floating_relative=8e-5, floating_absolute=8e-6, integer_and_bool='exact'))

    def save():
        path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')

    save()
    config = replace(sageflex.load_config(args.config), training_device_ids=None)
    with sageflex.build_experiment(config, purpose='training', config_path=args.config) as runtime:
        serial = GradMAPLearner(config, runtime.environment)
        parallel = GradMAPLearner(replace(config, training_device_ids=tuple(args.devices)),
                                 runtime.environment)
        iterator = runtime.episode_provider.batches(split='train', batch_size=config.num_parallel_envs,
            seed=config.training_episode_order_seed, shuffle=False, repeat=False)
        batch = next(iterator).profiles
        iterator.close()
        common = serial.initialize(jax.random.PRNGKey(config.seed))
        package = Path(sageflex.__file__).parent
        report.update(phase='compilation', agents=config.num_agents,
            batch=config.num_parallel_envs, steps=config.steps_per_environment_per_update,
            proximal_updates=config.proximal_updates, updates=[],
            batch_sha256=arrays_sha256(batch), initial_state_sha256=arrays_sha256(common),
            dataset_sha256=runtime.episode_provider.dataset_identity.content_sha256,
            numerical_source_sha256={str(source.relative_to(package)):
                hashlib.sha256(source.read_bytes()).hexdigest()
                for source in sorted(package.rglob('*'))
                if source.is_file() and '__pycache__' not in source.parts and source.suffix != '.pyc'},
            project_local_source_sha256=dict(config._loaded_source_hashes))
        save()
        # Public learner updates already own their compilation boundary. An
        # extra JIT cannot discharge cuDSS's mutable solver cache on JAX0.11.
        serial_update = serial.update
        parallel_update = parallel.update
        serial_counts = jax.jit(lambda state: trajectory_counts(serial, state, batch))
        parallel_counts = jax.jit(lambda state: trajectory_counts(parallel, state, batch))
        has_nonzero_dual_input = False
        for index in range(args.updates):
            input_duals = np.asarray(common.constraint_multipliers)
            has_nonzero_dual_input |= bool(np.any(input_duals > 0))
            expected, expected_metrics = jax.block_until_ready(serial_update(common, batch))
            actual, actual_metrics = jax.block_until_ready(parallel_update(common, batch))
            differences = compare_states((expected, expected_metrics), (actual, actual_metrics))
            counts_s, converged_s = jax.block_until_ready(serial_counts(common))
            counts_p, converged_p = jax.block_until_ready(parallel_counts(common))
            metrics = dict(zip(parallel.metric_names, map(float, actual_metrics.metric_values), strict=True))
            report['updates'].append(dict(update=index+1, input_multipliers=input_duals.tolist(),
                serial_update_count=int(expected.update_count),
                parallel_update_count=int(actual.update_count),
                serial_adam_steps=int(expected.opt_state[1][0].count),
                parallel_adam_steps=int(actual.opt_state[1][0].count),
                leaf_differences=differences,
                serial_active_steps_per_environment=np.asarray(counts_s).tolist(),
                parallel_active_steps_per_environment=np.asarray(counts_p).tolist(),
                serial_forward_converged=np.asarray(converged_s).tolist(),
                parallel_forward_converged=np.asarray(converged_p).tolist(), metrics=metrics))
            report['phase'] = 'execution'
            save()
            assert all(difference['matches'] for difference in differences)
            assert int(actual.update_count) == index+1
            assert int(actual.opt_state[1][0].count) == (index+1)*config.proximal_updates
            assert np.all(np.asarray(counts_s) == config.steps_per_environment_per_update)
            assert np.all(np.asarray(counts_p) == config.steps_per_environment_per_update)
            assert np.all(converged_s) and np.all(converged_p)
            assert metrics['invalid_environment_gradient_fraction'] == 0
            assert metrics['rejected_environment_gradient_fraction'] == 0
            assert all(bool(jnp.isfinite(leaf).all()) for leaf in jax.tree.leaves(actual))
            assert all(leaf.sharding.is_fully_replicated
                and len(leaf.addressable_shards) == len(args.devices)
                for leaf in jax.tree.leaves(actual))
            common = expected
        assert has_nonzero_dual_input
        report.update(phase='complete', same_input_updates_match=True,
            nonzero_dual_input_checked=True, runtime_after_updates=capture_runtime_provenance())
        save()
    print(json.dumps({name: report[name] for name in ('phase', 'same_input_updates_match',
        'nonzero_dual_input_checked')}))


if __name__ == '__main__':
    main()
