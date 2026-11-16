"""Train and reload a saved policy while retaining one public environment."""
from dataclasses import asdict
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import numpy as np
from sageflex.algorithm_tools.artifacts import (
    environment_metadata_document, load_policy_artifact, save_policy_artifact,
    write_json_document,
)
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from benchmarks.case_study_4.evaluation import evaluate_cs4_policy


def train_and_test(config, runtime, output, *, construction_seconds, pilot=False):
    """Train then reload a saved policy while retaining the same public provider."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    workflow_start = time.perf_counter()
    report = dict(phase='configuration', process_id=os.getpid(), is_pipeline_pilot=pilot,
        committed_update_budget=3 if pilot else None,
        scope='Public learner, one retained environment, complete saved-state and policy reload.')

    def save():
        write_json_document(output/'result.json', report)

    save()
    report.update(phase='construction', construction_seconds=construction_seconds,
        benchmark_source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ('learning.py', 'run.py', 'environment.py', 'gradmap_configuration.py',
                         'evaluation.py', 'ippo_configuration.py')})
    save()
    env = runtime.environment
    provider = runtime.episode_provider
    algorithm = config.algorithm
    learner = algorithm.build_learner(config, env)
    updates = 3 if pilot else learner.total_updates
    report.update(phase='initialization', committed_update_budget=updates,
        agents=env.num_agents, physical_devices=env.num_devices,
        controllable_devices=len(env.mapping.controllable_device_indices),
        global_batch=config.num_parallel_envs, training_device_ids=config.training_device_ids,
        cache_hit=provider.profile_cache_hit, cache_key=provider.cache_key,
        dataset=to_json_value(asdict(provider.dataset_identity)), runtime=capture_runtime_provenance())
    save()
    split_ids = {name: list(map(int, provider.get_split_episode_ids(name)))
                 for name in ('train', 'test')}
    write_json_document(output / 'protocol.json', {
        'format': 'cs4-benchmark-local-v1', 'is_pilot': pilot,
        'updates': updates, 'formal_updates': learner.total_updates,
        'test_days': 1 if pilot else 31, 'split_episode_ids': split_ids,
        'dataset': to_json_value(asdict(provider.dataset_identity)),
        'training_seed': config.seed,
        'episode_order_seed': config.training_episode_order_seed,
        'evaluation_seed': config.evaluation_seed,
        'runtime': capture_runtime_provenance(),
        'scope': 'Public learner and saved-policy evaluation; not a common-runner RunBundle.',
    })
    # Evaluation construction uses B=1 only for its default iterator/report.
    # The explicit training schedule and learner both use the formal global B.
    iterator = provider.batches(split='train', batch_size=config.num_parallel_envs,
        seed=config.training_episode_order_seed, shuffle=True, repeat=True)
    state = jax.device_put(learner.initialize(jax.random.PRNGKey(config.seed)))
    report['initial_state_explicit_device_placement'] = True
    jax.block_until_ready(state)
    initial_parameters = jax.device_get(state.params)
    report.update(phase='compile_and_warmup',
        parameter_count=sum(leaf.size for leaf in jax.tree.leaves(state.params)),
        parameter_sets=sum(jax.tree.leaves(parameters)[0].shape[0]
            for parameters in state.params.values()),
        jax_memory_after_initialization=[device.memory_stats() for device in jax.local_devices()])
    save()
    # Match the public runner's discarded compile/warm-up and restore schedule.
    initial_schedule = iterator.snapshot()
    warm_batch = next(iterator)
    started = time.perf_counter()
    warm_state, warm_metrics = jax.block_until_ready(learner.update(state, warm_batch.profiles))
    compile_and_warm_seconds = time.perf_counter() - started
    del warm_state, warm_metrics, warm_batch
    iterator.close()
    iterator = provider.restore_batches(initial_schedule)
    report.update(phase='training', compile_and_warm_seconds=compile_and_warm_seconds,
                  metric_names=list(learner.metric_names), update_seconds=[])
    save()
    try:
        with (output / 'metrics.jsonl').open('w') as stream:
            for index in range(updates):
                batch = next(iterator)
                started = time.perf_counter()
                state, metrics = jax.block_until_ready(learner.update(state, batch.profiles))
                row = dict(update=index + 1, seconds=time.perf_counter() - started,
                    source_block_ids=[m.source_block_id for m in batch.metadata],
                    metric_values=np.asarray(metrics.metric_values).tolist(),
                    learner_update_count=int(state.update_count),
                    adam_steps=int(state.opt_state[1][0].count))
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                assert int(state.update_count) == index+1
                named_metrics = dict(zip(learner.metric_names, row['metric_values'], strict=True))
                for diagnostic in ('invalid_environment_gradient_fraction',
                                   'rejected_environment_gradient_fraction'):
                    if diagnostic in named_metrics:
                        assert named_metrics[diagnostic] == 0
                report['completed_updates'] = index+1
                report['update_seconds'].append(row['seconds'])
                save()
        schedule = iterator.snapshot()
    finally:
        iterator.close()
    assert int(state.update_count) == updates
    host_state = jax.device_get(state)
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(host_state))
    maximum_change = max(float(np.max(np.abs(after-before))) for after, before in
        zip(jax.tree.leaves(host_state.params), jax.tree.leaves(initial_parameters), strict=True))
    assert maximum_change > 0
    report.update(phase='checkpoint', full_state_finite=True,
        maximum_parameter_change=maximum_change,
        adam_steps=int(state.opt_state[1][0].count),
        median_update_seconds=float(np.median(report['update_seconds'])),
        jax_memory_after_training=[device.memory_stats() for device in jax.local_devices()])
    save()
    checkpoint_path = output / 'learner-final.msgpack'
    temporary_checkpoint = output / 'learner-final.tmp'
    temporary_checkpoint.write_bytes(learner.serialize_state(host_state))
    temporary_checkpoint.replace(checkpoint_path)
    restored = learner.restore_state(host_state, checkpoint_path.read_bytes())
    for before, after in zip(jax.tree.leaves(host_state), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(np.asarray(before), np.asarray(after))
    write_json_document(output / 'learner-final.json', {
        'format': 'cs4-benchmark-local-state-v1', 'completed_updates': updates,
        'episode_schedule': asdict(schedule),
        'checkpoint_sha256': file_sha256(checkpoint_path),
        'metric_names': list(learner.metric_names),
        'compile_and_warm_seconds': compile_and_warm_seconds,
        'warm_up_is_not_a_committed_update': True,
    })
    np.savez(output / 'normalization.npz', **{
        name: np.asarray(value) for name, value in provider.get_normalization_stats('train').items()})
    metadata_document = environment_metadata_document(runtime.environment_metadata)
    artifact = learner.export_policy(restored, runtime.environment_metadata)
    policy_path = output / 'final-policy.msgpack'
    save_policy_artifact(policy_path, artifact, environment_metadata=metadata_document)
    # Release training arrays/compiled references, retain the single env/provider.
    del artifact, restored, host_state, state, metrics, batch, learner, iterator, initial_parameters
    jax.clear_caches()
    gc.collect()
    stored = load_policy_artifact(policy_path, expected_algorithm=algorithm.name,
        expected_environment_metadata=metadata_document,
        decode_policy_config=algorithm.decode_policy_config)
    policy = algorithm.load_policy(stored.policy, runtime.environment_metadata)
    policy_sha = stored.artifact_sha256
    del stored, metadata_document
    test_count = 1 if pilot else provider.get_split_episode_count('test')
    assert pilot or test_count == 31
    report.update(phase='evaluation', checkpoint_roundtrip_equal=True,
        final_policy_sha256=policy_sha, test_days=test_count)
    save()

    evaluation = evaluate_cs4_policy(env, policy, provider,
        evaluation_seed=config.evaluation_seed, test_days=test_count,
        constraint_mode=config.constraint_mode,
        constraint_penalties=config.constraint_penalties)
    assert file_sha256(policy_path) == policy_sha
    write_json_document(output / 'final-test.json', {
        'evaluation': to_json_value(asdict(evaluation)),
        'policy_sha256': policy_sha, 'test_days': test_count,
        'protocol': 'Chronological held-out days, each reset to nominal state; deterministic policy.',
        'is_pilot': pilot,
    })
    assert evaluation.aggregate.step_count == test_count*config.episode_length
    assert all(solver.failure_count == 0 for solver in evaluation.aggregate.solvers.values())
    report.update(phase='complete', total_workflow_seconds=time.perf_counter()-workflow_start,
        evaluated_test_days=test_count, evaluated_steps=evaluation.aggregate.step_count)
    save()
    print(json.dumps({name:report[name] for name in ('phase', 'completed_updates',
        'median_update_seconds', 'evaluated_test_days', 'parameter_sets')}))


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
