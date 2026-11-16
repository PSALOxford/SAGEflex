"""Replay each complete training batch with the same keys and zero controls."""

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

from benchmarks.case_study_4.train_naive import naive_training_rollout


def training_batch_keys(seed, group_count, updates, episode_length, batch):
    """Keep GradMAP's retained update stream and its time-major batch keys."""
    rng = jax.random.split(jax.random.PRNGKey(seed), group_count + 1)[0]
    keys = []
    for _ in range(updates):
        rng, reset_rng, step_rng, _ = jax.random.split(rng, 4)
        reset_keys = jax.random.split(reset_rng, batch)
        step_keys = jax.random.split(step_rng, (episode_length, batch))
        keys.append((rng, reset_keys, step_keys))
    return keys


def batch_naive_rollout(env):
    """Run all environments together, then use the learner's float32 batch mean."""
    rollout = jax.vmap(naive_training_rollout(env), in_axes=(0, 0, 1))

    @jax.jit
    def run(profiles, reset_keys, step_keys):
        costs, records = rollout(profiles, reset_keys, step_keys)
        return jnp.mean(costs, dtype=jnp.float32), costs, records

    return run


def measure_paired_training(config, runtime, training_directory, output):
    """Join saved training rows with a replay of every environment in each row."""
    training_directory = Path(training_directory)
    output = Path(output)
    source_rows = [json.loads(line) for line in
                   (training_directory/'metrics.jsonl').read_text().splitlines()]
    source_report = json.loads((training_directory/'result.json').read_text())
    assert source_report['phase'] == 'complete'
    env, provider = runtime.environment, runtime.episode_provider
    batch = config.num_parallel_envs
    assert source_report['global_batch'] == batch
    assert source_report['dataset'] == to_json_value(asdict(provider.dataset_identity))
    groups = build_execution_groups(runtime.environment_metadata,
        tuple(None for _ in runtime.environment_metadata.agent_names))
    keys = training_batch_keys(config.seed, len(groups), len(source_rows),
        env.episode_length, batch)
    train_positions = {int(source_id): index for index, source_id in
        enumerate(provider.get_split_episode_ids('train'))}
    cost_index = source_report['metric_names'].index('cost')
    rollout = batch_naive_rollout(env)
    report = dict(format='cs4-paired-training-v1', phase='training_naive',
        completed_updates=0, completed_episodes=0, requested_updates=len(source_rows),
        requested_episodes=len(source_rows)*batch, global_batch=batch,
        agents=env.num_agents, seed=config.seed, episode_length=env.episode_length,
        execution_groups=len(groups), controls={'battery': 0., 'heat_pump': 0., 'gen': 0.},
        cost_scope='Each environment uses the float32 JAX trajectory sum, then the complete batch uses the float32 JAX mean, matching the GradMAP metric. Cost difference is GradMAP minus naive in GBP/day; lower is better.',
        reset_scope='Exact retained GradMAP RNG: initialization split by execution groups, then split4 per committed update, reset split(B), step split((T,B)). Discarded warm-up does not advance the retained RNG. All B environments run together; no agent or environment microbatches.',
        dataset=to_json_value(asdict(provider.dataset_identity)),
        runtime=capture_runtime_provenance(),
        source_sha256={name: hashlib.sha256((training_directory/name).read_bytes()).hexdigest()
            for name in ('result.json', 'metrics.jsonl')},
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        rollout_source_sha256=hashlib.sha256(Path(__file__).with_name('train_naive.py').read_bytes()).hexdigest())
    write_json_document(output/'result.json', report)
    started = time.perf_counter()
    with (output/'updates.jsonl').open('w') as updates, (output/'episodes.jsonl').open('w') as days:
        for index, (row, (next_rng, reset_keys, step_keys)) in enumerate(zip(source_rows, keys, strict=True)):
            assert row['update'] == index+1
            source_ids = row['source_block_ids']
            assert len(source_ids) == batch
            episodes = [provider.get_episode(split='train', index=train_positions[source_id])
                        for source_id in source_ids]
            assert [episode.metadata.source_block_id for episode in episodes] == source_ids
            profiles = jax.tree.map(lambda *values: jnp.stack(values),
                *(episode.profiles for episode in episodes))
            begin = time.perf_counter()
            mean_cost, costs, records = jax.block_until_ready(rollout(profiles, reset_keys, step_keys))
            costs, records = jax.device_get((costs, records))
            gradmap_cost = row['metric_values'][cost_index]
            paired = dict(update=row['update'], source_block_ids=source_ids,
                gradmap_cost=gradmap_cost, naive_cost=float(mean_cost),
                cost_difference=gradmap_cost-float(mean_cost),
                per_environment_naive_cost=np.asarray(costs).tolist(),
                retained_next_rng=np.asarray(next_rng).tolist(),
                reset_keys=np.asarray(reset_keys).tolist(),
                time_major_step_keys_sha256=hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest(),
                seconds=time.perf_counter()-begin)
            for position, episode in enumerate(episodes):
                active = np.asarray(records['active'][position], dtype=bool)
                residuals = np.asarray(records['residual'][position])[active]
                observation = dict(update=row['update'], environment_index=position,
                    source_block_id=source_ids[position],
                    timeline_start=episode.metadata.timeline_start,
                    timeline_end=episode.metadata.timeline_end,
                    reset_key=np.asarray(reset_keys[position]).tolist(),
                    step_keys_sha256=hashlib.sha256(np.asarray(step_keys[:, position]).tobytes()).hexdigest(),
                    naive_cost=float(costs[position]),
                    float64_cost_sum=float(np.sum(np.asarray(records['cost'][position])[active], dtype=np.float64)),
                    active_steps=int(active.sum()),
                    solver_failure_count=int((~np.asarray(records['converged'][position])[active]).sum()),
                    nonfinite_residual_count=int((~np.isfinite(residuals)).sum()),
                    residual_max=float(residuals.max()))
                assert observation['active_steps'] == env.episode_length
                assert observation['solver_failure_count'] == 0
                assert observation['nonfinite_residual_count'] == 0
                assert np.isfinite(observation['naive_cost'])
                days.write(json.dumps(observation, allow_nan=False)+'\n')
            assert np.isfinite(paired['naive_cost'])
            updates.write(json.dumps(paired, allow_nan=False)+'\n')
            days.flush()
            updates.flush()
            report.update(completed_updates=index+1, completed_episodes=(index+1)*batch,
                retained_next_rng=paired['retained_next_rng'], elapsed_seconds=time.perf_counter()-started)
            write_json_document(output/'result.json', report)
            print(json.dumps(dict(update=row['update'], source_block_ids=source_ids,
                naive_cost=paired['naive_cost'], cost_difference=paired['cost_difference'])), flush=True)
    report.update(phase='complete', elapsed_seconds=time.perf_counter()-started,
        output_sha256={name:hashlib.sha256((output/name).read_bytes()).hexdigest()
            for name in ('updates.jsonl', 'episodes.jsonl')})
    write_json_document(output/'result.json', report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--training-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = sageflex.load_config(args.config)
    started = time.perf_counter()
    workflow = dict(phase='construction', config=str(args.config),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        training_directory=str(args.training_directory))
    write_json_document(args.output/'workflow.json', workflow)
    with sageflex.build_experiment(config, purpose='evaluation', config_path=args.config) as runtime:
        construction_seconds = time.perf_counter()-started
        measure_paired_training(config, runtime, args.training_directory, args.output)
    workflow.update(phase='complete', construction_seconds=construction_seconds,
        total_seconds=time.perf_counter()-started)
    write_json_document(args.output/'workflow.json', workflow)


if __name__ == '__main__':
    main()
