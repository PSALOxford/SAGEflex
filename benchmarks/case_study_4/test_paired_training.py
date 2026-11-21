"""Protect full-batch random streams and the learner's cost arithmetic."""

import hashlib
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from benchmarks.case_study_4.paired_training import batch_naive_rollout, training_batch_keys


def test_training_batch_keys_keep_five_rows_and_discard_warmup():
    keys = training_batch_keys(42, 2, 2, 4, 5)
    np.testing.assert_array_equal(keys[0][1], [
        [2829437526, 3258650986], [2451885785, 2215112154],
        [4179084902, 2188378661], [435435197, 103253076],
        [2907409616, 1437230654]])
    np.testing.assert_array_equal(keys[1][0], [1773327481, 1441649378])
    assert [hashlib.sha256(np.asarray(step_keys).tobytes()).hexdigest()
            for _, _, step_keys in keys] == [
        'c2be13aa937fa4855f3322d24f0fc537e7db467596e6548f85f019c798c5ead3',
        'dd2e890cc2da74f29887e7227d5b403a343f17deecb70d33b2fe6d1bd9fa7c0c']
    # This retained RNG is also recorded by the completed 200-update seed42 run.
    final_rng = training_batch_keys(42, 1, 200, 4, 5)[-1][0]
    np.testing.assert_array_equal(final_rng, [3956680399, 364104025])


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
    _, reset_keys, step_keys = training_batch_keys(42, 1, 1, 4, 5)[0]
    replay = batch_naive_rollout(CostEnvironment(), parallel_envs=parallel_envs)
    mean_cost, per_environment, records = replay(
        {'cost': {'raw': step_costs[:, None, :]}}, reset_keys, step_keys)
    # The readable reference uses GradMAP's time-major (T,B) reductions.
    expected_costs, expected_mean = jax.jit(lambda raw: (
        jnp.sum(raw, axis=0), jnp.mean(jnp.sum(raw, axis=0))))(step_costs.T)
    np.testing.assert_array_equal(records['cost'], step_costs)
    np.testing.assert_array_equal(per_environment, expected_costs)
    # XLA can reassociate this deliberately cancellation-heavy float32 sum
    # across scan/vmap boundaries; bound roundoff instead of compiler layout.
    roundoff = np.finfo(np.float32).eps * np.abs(np.asarray(step_costs, dtype=np.float64)).sum() / 5
    np.testing.assert_allclose(mean_cost, expected_mean, rtol=0, atol=roundoff)
    assert per_environment.dtype == mean_cost.dtype == jnp.float32
    assert records['active'].shape == (5, 4)
    assert np.asarray(records['active']).all()
    assert float(mean_cost) != np.asarray(step_costs, dtype=np.float64).sum(axis=1).mean()
    # Ordinary fractional costs must keep their fractional batch mean.
    ordinary = jnp.arange(20, dtype=jnp.float32).reshape(5, 4) / 8
    mean, episodes, _ = replay({'cost': {'raw': ordinary[:, None, :]}}, reset_keys, step_keys)
    np.testing.assert_array_equal(episodes, ordinary.sum(axis=1))
    np.testing.assert_allclose(mean, 4.75, rtol=1e-7)
