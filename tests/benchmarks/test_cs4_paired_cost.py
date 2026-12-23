"""Protect full-batch random streams and the learner's cost arithmetic."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from demonstration_projects.case_study_4.scripts.learning_curves import naive_batch
from sageflex.algorithm_tools.rollout import episode_gradient_keys


class CostState(NamedTuple):
    time: jax.Array
    cost: jax.Array


class Costs(NamedTuple):
    raw_agent: jax.Array
    raw_global_extra: jax.Array


class CostTimeStep(NamedTuple):
    costs: Costs
    terminated: jax.Array
    truncated: jax.Array
    observations: jax.Array = jnp.zeros(1, dtype=jnp.float32)
    global_observation: jax.Array = jnp.zeros(1, dtype=jnp.float32)

    def replace(self, **fields):
        return self._replace(**fields)


class CostEnvironment:
    """One cost signal exercises the real scan, vmap and sentinel boundaries."""

    episode_length = 4
    num_agents = 1
    num_action_components = 1

    def reset_env(self, key, profiles):
        return (CostState(jnp.int32(0), profiles['cost']['raw']),
                CostTimeStep(Costs(profiles['cost']['raw'], jnp.float32(0)),
                             jnp.bool_(False), jnp.bool_(False)))

    def step_arrays_with_telemetry(self, key, state, actions, next_profile):
        next_state = CostState(state.time+1, next_profile['cost']['raw'])
        step = CostTimeStep(Costs(state.cost, jnp.float32(0)), jnp.bool_(False),
                            next_state.time == self.episode_length)
        return next_state, step, {
            'network_solver_converged': jnp.bool_(True),
            'network_solver_residual': jnp.float32(0),
        }


@pytest.mark.parametrize('parallel_envs', [1, 5])
def test_full_batch_rollout_uses_float32_trajectory_sums_then_mean(parallel_envs):
    step_costs = jnp.asarray([
        [2**24, 1, -(2**24), 1], [3, 4, 5, 6], [.1, .2, .3, .4],
        [-100, 3, 4, 5], [10000, .001, .001, .001]], dtype=jnp.float32)
    _, reset_keys, step_keys, _ = episode_gradient_keys(jax.random.PRNGKey(42), 5, 4)
    replay = jax.jit(partial(naive_batch, env=CostEnvironment(), parallel_envs=parallel_envs))
    mean_cost, per_environment, records = replay(
        {'cost': {'raw': step_costs[:, None, :]}}, reset_keys, step_keys)
    # GradMAP's time-major reduction and lax.map can use different sum trees.
    expected_costs, expected_mean = jax.jit(lambda raw: (
        jnp.sum(raw, axis=0), jnp.mean(jnp.sum(raw, axis=0))))(step_costs.T)
    np.testing.assert_array_equal(records['cost'], step_costs)
    exact = np.asarray(step_costs, dtype=np.float64)
    unit_roundoff = np.finfo(np.float32).eps / 2
    # Standard summation bound, gamma_(T-1) * sum(abs(x)), permits reassociation
    # of the cancellation case without changing the mathematical reference.
    additions = step_costs.shape[1] - 1
    gamma = additions * unit_roundoff / (1 - additions * unit_roundoff)
    roundoff = gamma * np.abs(exact).sum(axis=1)
    for totals in (per_environment, expected_costs):
        assert np.all(np.abs(np.asarray(totals, dtype=np.float64) - exact.sum(axis=1)) <= roundoff)
    batch_size = step_costs.shape[0]
    mean_gamma = batch_size * unit_roundoff / (1 - batch_size * unit_roundoff)
    mean_roundoff = roundoff.mean() + mean_gamma * (np.abs(exact.sum(axis=1)) + roundoff).mean()
    np.testing.assert_allclose([mean_cost, expected_mean], exact.sum(axis=1).mean(), rtol=0, atol=mean_roundoff)
    assert per_environment.dtype == mean_cost.dtype == jnp.float32
    assert records['active'].shape == (5, 4)
    assert np.asarray(records['active']).all()
    # Ordinary fractional costs must keep their fractional batch mean.
    ordinary = jnp.arange(20, dtype=jnp.float32).reshape(5, 4) / 8
    mean, episodes, _ = replay({'cost': {'raw': ordinary[:, None, :]}}, reset_keys, step_keys)
    np.testing.assert_array_equal(episodes, ordinary.sum(axis=1))
    np.testing.assert_allclose(mean, 4.75, rtol=1e-7)
