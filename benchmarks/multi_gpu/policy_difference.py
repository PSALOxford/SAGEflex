"""Compare saved policies on identical real observations and action noise."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex
from sageflex.algorithm_tools.rollout import episode_gradient_keys

from sageflex.algorithms.gradmap import _apply_independent_policy
from benchmarks.multi_gpu.probe import write_report


def error_statistics(reference, observed):
    delta = np.asarray(observed, dtype=np.float64) - np.asarray(reference, dtype=np.float64)
    return {"elements": delta.size, "maximum_absolute_difference": float(np.max(np.abs(delta))),
            "rms_absolute_difference": float(np.sqrt(np.mean(delta ** 2))),
            "p99_absolute_difference": float(np.quantile(np.abs(delta), .99)),
            "fraction_above_1e_4": float(np.mean(np.abs(delta) > 1e-4))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--numerical", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = replace(sageflex.load_config(args.config), training_device_ids=None)
    numerical = json.loads(args.numerical.read_text())
    config_digest = hashlib.sha256(args.config.read_bytes()).hexdigest()
    assert config_digest == numerical["configuration_sha256"]
    report = {"phase": "construction", "scope": __doc__, "policies": [],
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "numerical_report_sha256": hashlib.sha256(args.numerical.read_bytes()).hexdigest(),
              "configuration_sha256": config_digest,
              "observation_scope": "Saved common initial policy's first real training rollout; both saved policies evaluated by the same single-GPU program."}
    output = args.output / "policy-difference.json"
    write_report(output, report)
    with sageflex.build_experiment(config, purpose="training", config_path=args.config) as runtime:
        learner = runtime.learner
        owner = learner.update.__self__
        template = learner.initialize(jax.random.PRNGKey(config.seed))
        tree = jax.tree.structure(template)
        leaf_count = len(jax.tree.leaves(template))
        first_update = numerical["runs"][0]["updates"][0]
        assert [jax.tree_util.keystr(p) for p, _ in jax.tree.leaves_with_path(template)] == first_update["leaf_paths"]
        initial_archive = args.numerical.parent / first_update["arrays"]
        with np.load(initial_archive) as arrays:
            initial = jax.tree.unflatten(tree, [arrays[f"initial_{i}"] for i in range(leaf_count)])
        initial = jax.device_put(initial, jax.local_devices()[0])
        iterator = runtime.episode_provider.batches(split="train",
            batch_size=config.episode_batch_size or config.num_parallel_envs,
            seed=config.training_episode_order_seed, shuffle=True, repeat=True)
        batch = next(iterator)
        iterator.close()
        source_ids = [m.source_block_id for m in batch.metadata]
        assert source_ids == first_update["source_block_ids"]
        report["source_block_ids"] = source_ids
        with initial_archive.open('rb') as stream:
            report["initial_state_archive_sha256"] = hashlib.file_digest(stream, 'sha256').hexdigest()

        def record(state, profiles):
            _, resets, steps, noise = episode_gradient_keys(
                state.rng, owner.episode_batch_size, owner.env.episode_length)
            return owner._collect_policy_trajectory(state.params, profiles,
                resets, steps,
                owner._noise_by_group(noise))

        recorded = jax.block_until_ready(jax.jit(record)(initial, batch.profiles))
        assert bool(np.asarray(recorded.valid).all())

        @jax.jit
        def responses(params, observations, noise):
            predictions = {}
            for group, network in zip(owner.execution_groups, owner.networks, strict=True):
                mean, log_std = _apply_independent_policy(network, params[group.key],
                    jnp.swapaxes(observations[group.key], 0, 1))
                mean = jnp.swapaxes(mean, 0, 1)
                std = jnp.exp(jnp.swapaxes(log_std, 0, 1))
                predictions[group.key] = {"mean": mean, "std": std,
                                          "raw_action": mean + std * noise[group.key]}
            return predictions

        for run in numerical["runs"]:
            for update in run["updates"]:
                archive = args.numerical.parent / update["arrays"]
                with np.load(archive) as arrays:
                    expected = jax.tree.unflatten(tree, [arrays[f"serial_{i}"] for i in range(leaf_count)])
                    observed = jax.tree.unflatten(tree, [arrays[f"parallel_{i}"] for i in range(leaf_count)])
                expected_params = jax.device_put(expected.params, jax.local_devices()[0])
                observed_params = jax.device_put(observed.params, jax.local_devices()[0])
                expected_response = jax.device_get(jax.block_until_ready(
                    responses(expected_params, recorded.observations, recorded.action_noise)))
                observed_response = jax.device_get(jax.block_until_ready(
                    responses(observed_params, recorded.observations, recorded.action_noise)))
                errors = {group: {name: error_statistics(expected_response[group][name],
                    observed_response[group][name]) for name in expected_response[group]}
                    for group in expected_response}
                with archive.open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                report["policies"].append({"proximal_updates": run["proximal_updates"],
                    "learner_update": update["update"], "errors": errors,
                    "state_archive_sha256": digest, "state_archive": str(archive)})
                report["phase"] = "evaluation"
                write_report(output, report)
        report["phase"] = "complete"
        write_report(output, report)


if __name__ == "__main__":
    main()
