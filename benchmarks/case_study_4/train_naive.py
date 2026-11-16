"""Measure zero controls on the exact days and reset streams used in training."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from sageflex.agents.batching import build_execution_groups
from sageflex.algorithm_tools.artifacts import write_json_document
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.algorithm_tools.rollout import episode_next_time_indices, slice_episode_step


def training_keys(seed, group_count, updates, episode_length):
    """Replay GradMAP's retained RNG, excluding its discarded warm-up update."""
    rng = jax.random.split(jax.random.PRNGKey(seed), group_count + 1)[0]
    keys = []
    for _ in range(updates):
        rng, reset_rng, step_rng, _ = jax.random.split(rng, 4)
        reset_key = jax.random.split(reset_rng, 1)[0]
        step_keys = jax.random.split(step_rng, (episode_length, 1))[:, 0]
        keys.append((reset_key, step_keys))
    return keys


def naive_training_rollout(env):
    """Apply all agents' zero controls using the learner's reset and step keys."""
    next_indices = episode_next_time_indices(
        num_steps=env.episode_length, episode_length=env.episode_length)
    actions = jnp.zeros((env.num_agents,), dtype=jnp.float32)

    @jax.jit
    def rollout(profiles, reset_key, step_keys):
        state, _ = env.reset_env(reset_key, slice_episode_step(profiles, 0))

        def step(carry, inputs):
            current, active = carry
            next_index, step_key = inputs
            candidate, time_step, telemetry = env.step_arrays_with_telemetry(
                step_key, current, actions, slice_episode_step(profiles, next_index))
            next_state = jax.tree.map(lambda new, old: jnp.where(active, new, old),
                                      candidate, current)
            raw_cost = jnp.sum(time_step.costs.raw_agent) + time_step.costs.raw_global_extra
            continuing = active & ~(time_step.terminated | time_step.truncated)
            record = dict(cost=raw_cost * active.astype(jnp.float32), active=active,
                converged=telemetry['network_solver_converged'], residual=telemetry['network_solver_residual'],
                terminated=time_step.terminated, truncated=time_step.truncated)
            return (next_state, continuing), record

        _, records = jax.lax.scan(step, (state, jnp.bool_(True)), (next_indices, step_keys))
        # The learner reports a float32 JAX sum over the complete trajectory.
        return jnp.sum(records['cost']).astype(jnp.float32), records

    return rollout


def measure_training_naive(config, runtime, training_directory, output):
    """Replay each retained training episode without accessing held-out data."""
    training_directory = Path(training_directory)
    source_rows = [json.loads(line) for line in
                   (training_directory / 'metrics.jsonl').read_text().splitlines()]
    source_report = json.loads((training_directory / 'result.json').read_text())
    assert source_report['phase'] == 'complete'
    assert config.num_parallel_envs == 1
    env = runtime.environment
    provider = runtime.episode_provider
    groups = build_execution_groups(runtime.environment_metadata,
        tuple(None for _ in runtime.environment_metadata.agent_names))
    keys = training_keys(config.seed, len(groups), len(source_rows), env.episode_length)
    train_ids = list(map(int, provider.get_split_episode_ids('train')))
    train_positions = {source_id: index for index, source_id in enumerate(train_ids)}
    rollout = naive_training_rollout(env)
    report = dict(phase='training_naive', completed_episodes=0,
        requested_episodes=len(source_rows), agents=env.num_agents,
        global_batch=1, seed=config.seed, episode_length=env.episode_length,
        execution_groups=len(groups), controls={'battery': 0., 'heat_pump': 0., 'gen': 0.},
        reset_scope='Exact GradMAP RNG recurrence and random reset; no nominal-state replacement.',
        cost_scope='Float32 JAX trajectory sum, matching the training metric.',
        dataset=to_json_value(asdict(provider.dataset_identity)),
        runtime=capture_runtime_provenance(),
        training_metric_sha256=hashlib.sha256((training_directory / 'metrics.jsonl').read_bytes()).hexdigest(),
        training_result_sha256=hashlib.sha256((training_directory / 'result.json').read_bytes()).hexdigest(),
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write_json_document(output / 'result.json', report)
    started = time.perf_counter()
    with (output / 'episodes.jsonl').open('w') as stream:
        for row, (reset_key, step_keys) in zip(source_rows, keys, strict=True):
            source_id, = row['source_block_ids']
            episode = provider.get_episode(split='train', index=train_positions[source_id])
            assert episode.metadata.source_block_id == source_id
            begin = time.perf_counter()
            cost, records = jax.block_until_ready(rollout(episode.profiles, reset_key, step_keys))
            records = jax.device_get(records)
            active = np.asarray(records['active'], dtype=bool)
            residuals = np.asarray(records['residual'])[active]
            observation = dict(update=row['update'], source_block_id=source_id,
                timeline_start=episode.metadata.timeline_start,
                timeline_end=episode.metadata.timeline_end,
                reset_key=np.asarray(reset_key).tolist(),
                step_keys_sha256=hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest(),
                naive_cost=float(cost),
                float64_cost_sum=float(np.sum(np.asarray(records['cost'])[active], dtype=np.float64)),
                active_steps=int(active.sum()),
                solver_failure_count=int((~np.asarray(records['converged'])[active]).sum()),
                nonfinite_residual_count=int((~np.isfinite(residuals)).sum()),
                residual_max=float(residuals.max()),
                seconds=time.perf_counter()-begin)
            assert observation['active_steps'] == env.episode_length
            assert observation['solver_failure_count'] == 0
            assert observation['nonfinite_residual_count'] == 0
            assert np.isfinite(observation['naive_cost'])
            stream.write(json.dumps(observation, allow_nan=False) + '\n')
            stream.flush()
            report['completed_episodes'] += 1
            report['elapsed_seconds'] = time.perf_counter()-started
            write_json_document(output / 'result.json', report)
            print(json.dumps(dict(phase='training_naive', update=row['update'],
                source_block_id=source_id, naive_cost=observation['naive_cost'])), flush=True)
    report.update(phase='complete', elapsed_seconds=time.perf_counter()-started,
        episodes_sha256=hashlib.sha256((output / 'episodes.jsonl').read_bytes()).hexdigest())
    write_json_document(output / 'result.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--training-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dispatch-policy', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = sageflex.load_config(args.config)
    started = time.perf_counter()
    write_json_document(args.output / 'workflow.json', dict(phase='construction',
        config=str(args.config), training_directory=str(args.training_directory)))
    with sageflex.build_experiment(config, purpose='evaluation', config_path=args.config) as runtime:
        construction_seconds = time.perf_counter()-started
        measure_training_naive(config, runtime, args.training_directory, args.output)
        if args.dispatch_policy is not None:
            from benchmarks.case_study_4.dispatch import evaluate_dispatch
            evaluate_dispatch(runtime, config, args.dispatch_policy,
                args.output / 'dispatch', day_index=0)
    write_json_document(args.output / 'workflow.json', dict(phase='complete',
        construction_seconds=construction_seconds, total_seconds=time.perf_counter()-started))


if __name__ == '__main__':
    main()
