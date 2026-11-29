"""Global learner updates must not depend on the environment partition."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.gradmap import PRDL_GRADMAP, PrimalDualTrainingConfig
from sageflex.algorithms.ippo import IPPO, TrainingConfig
from sageflex.envs import HEMS
from sageflex.envs.hems import EnvironmentParameters
from envs.test_env_base import _provider_for


pytestmark = pytest.mark.skipif(
    len(jax.local_devices()) < 2, reason="Requires two local devices.",
)


class UnequalEpisodeHEMS(HEMS):
    """Use an input-dependent stop time to exercise unequal valid-row counts."""

    def termination(self, previous_state, next_state, rewards, costs, constraints,
                    power_flow_output):
        stop_time = jnp.rint(next_state.profile_values["agent"]["import_price"][0] * 10)
        return next_state.t >= stop_time


def _environment(environment=HEMS, action_type="continuous"):
    agents = [
        dict(agent_name="battery_0", devices=[dict(type="battery", device_name="battery")]),
        dict(agent_name="generator", devices=[dict(type="gen", device_name="gen")]),
        dict(agent_name="pair", devices=[
            dict(type="battery", device_name="first"),
            dict(type="battery", device_name="second"),
        ]),
        dict(agent_name="battery_1", devices=[dict(type="battery", device_name="battery")]),
    ]
    provider = _provider_for(agents, episode_length=4)
    provider.num_parallel_envs = 4
    provider._batch = jax.tree.map(lambda signal: signal.repeat(4, axis=0), provider._batch)
    # The two device partitions contain two and six valid environment steps.
    prices = jnp.asarray([0.1, 0.1, 0.3, 0.3], dtype=jnp.float32)
    provider._batch["agent"]["import_price"] = jnp.broadcast_to(prices[:, None, None], (4, 4, 4))
    env = environment(
        agent_configs=agents, hours=4, dt=1.0, episode_provider=provider,
        action_type=action_type,
        environment_parameters=EnvironmentParameters(
            substation_import_limit=0.01, substation_export_limit=0.01,
        ),
    )
    return env, provider, agents


def _assert_matching_updates(expected, actual):
    for reference, observed in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(observed, reference, rtol=8e-5, atol=8e-6)


@pytest.mark.parametrize("checkpoint", (False, True))
def test_parallel_gradmap_preserves_unequal_episode_updates(checkpoint):
    env, provider, agents = _environment(UnequalEpisodeHEMS)
    config = PrimalDualTrainingConfig(
        algorithm=PRDL_GRADMAP, environment=UnequalEpisodeHEMS,
        agent_configs=agents, hours=4, dt=1.0, num_parallel_envs=4,
        steps_per_environment_per_update=4, hidden_dims=(8,), proximal_updates=3,
        dual_updates=3, policy_updates_per_dual_update=1,
        dual_learning_rates={"substation": 1.0},
        initial_proximal_coefficient=100.0,
        checkpoint_environment_step=checkpoint,
    )
    serial = PRDL_GRADMAP.build_learner(config, env)
    parallel = PRDL_GRADMAP.build_learner(replace(config, training_device_ids=(0, 1)), env)
    expected = serial.initialize(jax.random.PRNGKey(13))
    actual = parallel.initialize(jax.random.PRNGKey(13))
    initial_params = expected.params
    for _ in range(3):
        expected, expected_metrics = serial.update(expected, next(provider))
        actual, actual_metrics = parallel.update(actual, next(provider))
        _assert_matching_updates((expected, expected_metrics), (actual, actual_metrics))
    assert np.any(np.asarray(actual.constraint_multipliers) > 0)
    assert float(actual.proximal_coefficient) != config.initial_proximal_coefficient
    assert any(
        not np.array_equal(before, after)
        for before, after in zip(jax.tree.leaves(initial_params), jax.tree.leaves(actual.params), strict=True)
    )
    assert all(
        leaf.sharding.is_fully_replicated and len(leaf.addressable_shards) == 2
        for leaf in jax.tree.leaves(actual)
    )
    provider.close()


def test_seed_vmap_preserves_partial_sharing_across_environment_devices():
    env, provider, agents = _environment(action_type="discrete")
    config = TrainingConfig(
        algorithm=IPPO, environment=HEMS, agent_configs=agents,
        hours=4, dt=1.0, num_parallel_envs=4,
        steps_per_environment_per_update=4, training_updates=1,
        hidden_dims=(8,), ppo_epochs=2, num_minibatches=1,
        action_type="discrete", training_device_ids=(0, 1),
        agent_parameter_groups={"battery_0": "shared", "battery_1": "shared"},
    )
    learner = IPPO.build_learner(config, env)
    initial_states = jax.vmap(learner.initialize)(jax.random.split(jax.random.PRNGKey(7), 2))
    batches = jax.tree.map(lambda signal: jnp.stack((signal, signal * 0.8)), next(provider))
    actual = jax.vmap(learner.update)(initial_states, batches)
    for index in range(2):
        expected = learner.update(
            jax.tree.map(lambda leaf: leaf[index], initial_states),
            jax.tree.map(lambda leaf: leaf[index], batches),
        )
        _assert_matching_updates(expected, jax.tree.map(lambda leaf: leaf[index], actual))
    provider.close()


def test_device_local_caches_preserve_sharded_reverse_scan():
    """Retain two numerical Refs per device without replaying or sharing them."""
    from jax.ref import new_ref
    from sageflex.env_tools.parallel import environment_batch_functions
    from sageflex.networks.linear_solvers import bind_cudss_factor_cache
    from sageflex.networks.implicit import attach_implicit_vjp

    def residual(root, parameter, context):
        return root - parameter

    def diagnostic_solve(apply, cotangent, root, parameter, context, solver_context):
        return cotangent.at[0].set(jnp.where(parameter[0] > 1., jnp.inf, cotangent[0]))

    @jax.custom_batching.custom_vmap
    def record_backward(ref, gradient):
        ref.addupdate(jnp.asarray([1, 0], jnp.int32))
        return gradient

    @record_backward.def_vmap
    def record_batch(axis_size, in_batched, ref, gradient):
        return record_backward(ref, gradient), in_batched[1]

    @jax.custom_vjp
    def square(voltage, ref):
        return voltage**2

    def square_forward(voltage, ref):
        return voltage**2, (voltage, ref)

    def square_backward(saved, cotangent):
        voltage, ref = saved
        return record_backward(ref, 2 * voltage * cotangent), None

    square.defvjp(square_forward, square_backward)

    class CachedNetwork:
        def __init__(self):
            self.caches = tuple(new_ref(jnp.zeros(2, jnp.int32), kind="no_grad_no_remat") for _ in range(2))

        def to_device(self, device):
            with jax.default_device(device):
                return CachedNetwork()

    class CacheEnvironment:
        def __init__(self):
            self.network = CachedNetwork()

        def reset_env(self, voltage):
            return voltage

        def step_arrays(self, voltage, diagnostic=None):
            for ref in self.network.caches:
                voltage = square(bind_cudss_factor_cache(ref, voltage), ref)
            if diagnostic is not None:
                voltage = attach_implicit_vjp(residual, diagnostic_solve,
                    voltage, voltage, (), (), True, diagnostic)
            return voltage

    env = CacheEnvironment()
    _, step, _ = environment_batch_functions(env, (0, 1))
    multipliers = jnp.linspace(.95, 1.05, 12, dtype=jnp.float32)

    def cost(voltage):
        def advance(total, multiplier):
            return total + jax.checkpoint(step)(voltage * multiplier).sum(), None
        return jax.lax.scan(advance, jnp.float32(0.), multipliers)[0]

    derivative = jax.jit(jax.grad(cost))
    for batch in (4, 8, 4):
        voltage = jnp.linspace(.5, 1.5, batch * 2, dtype=jnp.float32).reshape(batch, 2)
        expected = 4 * voltage**3 * jnp.sum(multipliers**4)
        np.testing.assert_allclose(derivative(voltage), expected, rtol=2e-5)
        np.testing.assert_allclose(derivative(voltage), expected, rtol=2e-5)
    seeded = jnp.stack((voltage, voltage * .8))
    actual = jax.jit(jax.vmap(jax.grad(cost)))(seeded)
    np.testing.assert_allclose(actual, 4 * seeded**3 * jnp.sum(multipliers**4), rtol=2e-5)

    def diagnosed_cost(voltage, diagnostic):
        def advance(total, unused):
            return total + jax.checkpoint(step)(voltage, diagnostic).sum(), None
        return jax.lax.scan(advance, jnp.float32(0.), None, length=2)[0]

    probes = jnp.zeros(seeded.shape[:2], dtype=jnp.float32)
    gradients, anomalies = jax.jit(jax.vmap(jax.grad(diagnosed_cost, argnums=(0, 1))))(seeded, probes)
    np.testing.assert_array_equal(anomalies, 2 * (seeded[:, :, 0]**4 > 1.))
    assert np.all(np.isfinite(gradients))
