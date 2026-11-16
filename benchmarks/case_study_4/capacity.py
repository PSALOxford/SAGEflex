"""Measure one complete public learner update at the declared environment batch."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import jax
import numpy as np
import sageflex

from sageflex.algorithm_tools.artifacts import write_json_document
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--start-update-file', type=Path,
        help='Retain the constructed environment until this file permits GPU learner initialization.')
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    report = dict(scope='One complete-update capacity measurement; not completed formal training.',
        phase='configuration', source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        configuration_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())

    def save():
        write_json_document(args.output/'result.json', to_json_value(report))

    save()
    started = time.perf_counter()
    config = sageflex.load_config(args.config)
    report.update(phase='construction', configuration_seconds=time.perf_counter()-started,
                  global_batch=config.num_parallel_envs, training_device_ids=config.training_device_ids)
    save()
    try:
        with sageflex.build_experiment(config, purpose='evaluation', config_path=args.config) as runtime:
            report.update(phase='initialization',
                construction_seconds=time.perf_counter()-started-report['configuration_seconds'],
                agents=runtime.environment.num_agents, physical_devices=runtime.environment.num_devices)
            save()
            if args.start_update_file is not None:
                report.update(phase='ready_for_update')
                save()
                while not args.start_update_file.exists():
                    time.sleep(2)
            learner = config.algorithm.build_learner(config, runtime.environment)
            state = jax.block_until_ready(learner.initialize(jax.random.PRNGKey(config.seed)))
            report.update(phase='profile_loading', formal_update_budget=learner.total_updates,
                parameter_sets=sum(jax.tree.leaves(group)[0].shape[0]
                    for group in state.params.values()), runtime=capture_runtime_provenance(),
                jax_memory_after_initialization=[device.memory_stats() for device in jax.local_devices()])
            save()
            iterator = runtime.episode_provider.batches(split='train',
                batch_size=config.num_parallel_envs, seed=config.training_episode_order_seed,
                shuffle=True, repeat=False)
            try:
                batch = next(iterator)
                report.update(phase='compile_and_first_update',
                    source_block_ids=[m.source_block_id for m in batch.metadata])
                save()
                update_started = time.perf_counter()
                state, metrics = jax.block_until_ready(learner.update(state, batch.profiles))
                seconds = time.perf_counter()-update_started
            finally:
                iterator.close()
            host_state = jax.device_get(state)
            host_metrics = np.asarray(metrics.metric_values)
            np.save(args.output/'metric-values.npy', host_metrics)
            named_metrics = dict(zip(learner.metric_names,
                host_metrics.tolist(), strict=True))
            state_finite = all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(host_state))
            adam_steps = int(state.opt_state[1][0].count)
            valid_update = (int(state.update_count) == 1 and state_finite
                and bool(np.isfinite(host_metrics).all())
                and adam_steps == config.proximal_updates
                and named_metrics['invalid_environment_gradient_fraction'] == 0
                and named_metrics['rejected_environment_gradient_fraction'] == 0)
            report.update(phase='complete' if valid_update else 'failed',
                compile_and_first_update_seconds=seconds,
                committed_updates=int(state.update_count),
                valid_complete_update=valid_update, full_state_finite=state_finite,
                adam_steps=adam_steps,
                metric_names=list(learner.metric_names),
                metric_values=[float(metric) if np.isfinite(metric) else str(float(metric))
                               for metric in host_metrics],
                raw_metric_arrays='metric-values.npy preserves original dtype and nonfinite values.',
                jax_memory_after_update=[device.memory_stats() for device in jax.local_devices()],
                total_seconds=time.perf_counter()-started)
            save()
    except Exception as error:
        report.update(phase='failed', exception_type=type(error).__name__, exception=str(error))
        save()
        raise


if __name__ == '__main__':
    main()
