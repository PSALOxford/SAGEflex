"""Measure parameter AD/FD with one frozen GradMAP physical-gradient cache."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sageflex

from benchmarks.case_study_3.trajectory import EPSILONS
from sageflex.algorithm_tools.provenance import capture_runtime_provenance, to_json_value
from sageflex.algorithm_tools.rollout import episode_gradient_keys
from sageflex.algorithms.gradmap import GradMAPLearner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    config = sageflex.load_config(args.config)
    with closing(sageflex.build_episode_provider(
        config, purpose='training', config_path=args.config,
    )) as provider:
        env = sageflex.build_environment(config, data_split='train', episode_provider=provider)
        # The diagnostic targets the implementation's fixed-cache loss.
        learner = GradMAPLearner(config, env)
        state = learner.initialize(jax.random.PRNGKey(config.seed))
        iterator = provider.batches(split='train',
            batch_size=config.num_parallel_envs, seed=config.training_episode_order_seed,
            shuffle=True, repeat=False)
        try:
            batch = next(iterator)
        finally:
            iterator.close()
        _, reset_keys, step_keys, noise_rng = episode_gradient_keys(
            state.rng, config.num_parallel_envs, env.episode_length,
        )
        noise = learner._noise_by_group(noise_rng)
        trajectory = jax.block_until_ready(jax.jit(learner._collect_policy_trajectory)(
            state.params, batch.profiles, reset_keys, step_keys, noise))
        # This fixed-penalty audit keeps the raw physical derivative and probe.
        weights = jnp.asarray([config.constraint_penalties[name]
            for name in learner.all_constraint_names], dtype=jnp.float32)
        ((physical_loss, physical_metrics), (cached_gradient, anomaly)) = jax.block_until_ready(
            jax.jit(jax.value_and_grad(learner._environment_objective,
                argnums=(0, 5), has_aux=True))(trajectory.raw_actions, batch.profiles,
                reset_keys, step_keys, weights, jnp.float32(0.)))
        valid_environment = physical_metrics.all_network_steps_converged
        raw_gradient_finite = all(np.isfinite(leaf).all()
            for leaf in jax.tree.leaves(cached_gradient))

        def surrogate(parameters):
            return learner._proximal_surrogate_loss(parameters, trajectory,
                cached_gradient, valid_environment, state.proximal_coefficient)[0]

        random = np.random.default_rng(620)
        leaves, structure = jax.tree.flatten(state.params)

        def direction():
            samples = [random.normal(size=leaf.shape).astype(np.float32) for leaf in leaves]
            norm = np.sqrt(sum(np.sum(sample.astype(np.float64)**2) for sample in samples))
            return jax.tree.unflatten(structure,
                [jnp.asarray(sample / norm, dtype=leaf.dtype)
                 for sample, leaf in zip(samples, leaves, strict=True)])

        displacement = direction()
        parameters = jax.tree.map(lambda anchor, delta: anchor+jnp.float32(.01)*delta,
                                  state.params, displacement)
        nominal, gradient = jax.block_until_ready(jax.jit(jax.value_and_grad(surrogate))(parameters))
        forward = jax.jit(surrogate)
        directions = [direction() for _ in range(3)]
        rows = []
        for index, tangent in enumerate(directions):
            ad = sum(float(np.sum(np.asarray(g, dtype=np.float64)
                * np.asarray(d, dtype=np.float64)))
                for g, d in zip(jax.tree.leaves(gradient), jax.tree.leaves(tangent), strict=True))
            for epsilon in EPSILONS:
                plus = jax.tree.map(lambda parameter, delta: parameter+jnp.float32(epsilon)*delta,
                                    parameters, tangent)
                minus = jax.tree.map(lambda parameter, delta: parameter-jnp.float32(epsilon)*delta,
                                     parameters, tangent)
                positive, negative = jax.block_until_ready((forward(plus), forward(minus)))
                fd = (float(positive)-float(negative))/(2*epsilon)
                def perturbation_norm(perturbed):
                    return np.sqrt(sum(np.sum((np.asarray(after, dtype=np.float64)
                        - np.asarray(before, dtype=np.float64))**2)
                        for after, before in zip(jax.tree.leaves(perturbed),
                                                 jax.tree.leaves(parameters), strict=True)))
                rows.append(dict(direction=index, epsilon=epsilon, AD=ad, FD=fd,
                    signed_difference=ad-fd, absolute_difference=abs(ad-fd),
                    relative_difference=abs(ad-fd)/max(abs(ad), abs(fd)) if ad or fd else 0.,
                    nominal=float(nominal), positive=float(positive), negative=float(negative),
                    actual_positive_perturbation_norm=float(perturbation_norm(plus)),
                    actual_negative_perturbation_norm=float(perturbation_norm(minus))))
        frozen = (state.params, parameters, trajectory, cached_gradient, gradient,
                  directions, reset_keys, step_keys, batch.profiles)
        leaves_with_paths, _ = jax.tree_util.tree_flatten_with_path(frozen)
        np.savez(args.output/'arrays.npz', **{
            f'frozen_{index}': np.asarray(leaf)
            for index, (_, leaf) in enumerate(leaves_with_paths)})
        report = dict(scope='Fixed-cache GradMAP surrogate parameter derivative; not a closed-loop physical-gradient certificate.',
            physical_loss=float(physical_loss), raw_environment_gradient_finite=raw_gradient_finite,
            nominal_network_steps_converged=bool(np.all(valid_environment)),
            adjoint_probe_cotangent=float(anomaly),
            surrogate_gradient_finite=all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(gradient)),
            anchor_displacement_norm=.01, valid_agent_steps=int(np.sum(trajectory.valid))*learner.num_agents,
            frozen_contents='Anchor, displaced parameters, trajectory, raw physical derivative, surrogate derivative, directions, RNG keys and profiles; numbered JAX tree leaves.',
            frozen_leaves=[dict(key=f'frozen_{index}', path=jax.tree_util.keystr(path),
                shape=list(leaf.shape), dtype=str(leaf.dtype))
                for index, (path, leaf) in enumerate(leaves_with_paths)],
            source_block_ids=[m.source_block_id for m in batch.metadata],
            arithmetic='Production float32 parameters and loss; float64 host directional dot and central subtraction.',
            configuration_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
            benchmark_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            project_local_source_sha256=dict(config._loaded_source_hashes),
            arrays_sha256=hashlib.sha256((args.output/'arrays.npz').read_bytes()).hexdigest(),
            runtime=capture_runtime_provenance(), rows=rows)
        (args.output/'result.json').write_text(json.dumps(to_json_value(report), indent=2,
                                                       allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
