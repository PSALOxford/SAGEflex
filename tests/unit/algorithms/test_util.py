import numpy as np

import jax
import jax.numpy as jnp

import pytest

from sageflex.algorithms.tools.rollout import (
    episode_next_time_indices,
    gae,
    masked_mean,
    select_environment_rows,
)
from sageflex.algorithms.tools.rollout import Transition


def test_episode_next_time_indices_align_partial_rollout_profiles() -> None:
    """A partial rollout ends at a real next profile for value bootstrapping."""
    profiles = jnp.asarray([10.0, 20.0, 30.0, 40.0, 50.0], dtype=jnp.float32)

    indices = episode_next_time_indices(num_steps=3, episode_length=5)

    assert indices.shape == (3,)
    assert indices.dtype == jnp.int32
    np.testing.assert_array_equal(indices, np.asarray([1, 2, 3], dtype=np.int32))
    np.testing.assert_array_equal(
        profiles[indices],
        np.asarray([20.0, 30.0, 40.0], dtype=np.float32),
    )


def test_episode_next_time_indices_use_one_full_episode_sentinel() -> None:
    indices = episode_next_time_indices(num_steps=5, episode_length=5)

    assert indices.shape == (5,)
    assert indices.dtype == jnp.int32
    np.testing.assert_array_equal(
        indices,
        np.asarray([1, 2, 3, 4, 4], dtype=np.int32),
    )


def test_episode_next_time_indices_support_single_sample_episode() -> None:
    np.testing.assert_array_equal(
        episode_next_time_indices(num_steps=1, episode_length=1),
        np.asarray([0], dtype=np.int32),
    )


@pytest.mark.parametrize(
    ("argument", "value"),
    [
        ("num_steps", True),
        ("num_steps", np.int32(2)),
        ("num_steps", jnp.asarray(2, dtype=jnp.int32)),
        ("episode_length", False),
        ("episode_length", np.int64(5)),
        ("episode_length", jnp.asarray(5, dtype=jnp.int32)),
    ],
)
def test_episode_next_time_indices_require_python_ints(argument, value) -> None:
    kwargs = {"num_steps": 2, "episode_length": 5}
    kwargs[argument] = value

    with pytest.raises(TypeError, match=rf"{argument} must be a Python int"):
        episode_next_time_indices(**kwargs)


@pytest.mark.parametrize(
    ("num_steps", "episode_length", "message"),
    [
        (0, 5, "num_steps must be positive"),
        (-1, 5, "num_steps must be positive"),
        (1, 0, "episode_length must be positive"),
        (1, -1, "episode_length must be positive"),
        (6, 5, "num_steps must not exceed episode_length"),
    ],
)
def test_episode_next_time_indices_reject_invalid_ranges(
    num_steps: int,
    episode_length: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        episode_next_time_indices(
            num_steps=num_steps,
            episode_length=episode_length,
        )


def test_gae():
    gamma = 0.9
    gae_lambda = 0.95

    T = 3  # number of timesteps

    discount = jnp.array([1.0, 1.0, 0.0], dtype=jnp.float32)
    valid = jnp.ones((T,), dtype=jnp.bool_)
    value = jnp.array([0.5, 0.5, 0.5], dtype=jnp.float32)
    reward = jnp.array([1.0, 1.0, 1.0], dtype=jnp.float32)

    # Placeholder arrays for the other fields; shapes must be time-major.
    action = jnp.zeros((T, 1), dtype=jnp.float32)
    log_prob = jnp.zeros((T,), dtype=jnp.float32)
    # obs: (T, obs_dim=3)
    obs = jnp.zeros((T, 3), dtype=jnp.float32)
    info = jnp.zeros((T,), dtype=jnp.float32)

    traj = Transition(
        discount=discount,
        valid=valid,
        action=action,
        value=value,
        reward=reward,
        log_prob=log_prob,
        obs=obs,
        info=info,
    )

    bootstrap_value = jnp.array(0.0, dtype=jnp.float32)

    advantages, targets = gae(
        traj,
        bootstrap_value,
        gamma=jnp.asarray(gamma, jnp.float32),
        gae_lambda=jnp.asarray(gae_lambda, jnp.float32),
    )

    # t=2 (discount=0):
    #   delta2 = r2 + gamma*discount2*nextV - V2 = 1 + 0 - 0.5 = 0.5
    #   gae2 = delta2 + gamma * gae_lambda * discount2 * gae_next = 0.5
    #
    # t=1 (discount=1), nextV = V2 = 0.5:
    #   delta1 = 1 + 0.9*0.5 - 0.5 = 0.95
    #   gae1   = 0.95 + 0.9*0.95*gae2 = 0.95 + 0.855*0.5 = 1.3775
    #
    # t=0 (discount=1), nextV = V1 = 0.5:
    #   delta0 = 1 + 0.9*0.5 - 0.5 = 0.95
    #   gae0   = 0.95 + 0.9*0.95*gae1 = 0.95 + 0.855*1.3775 = 2.1272625
    expected_adv = np.array([2.1277625, 1.3775, 0.5], dtype=np.float32)
    expected_tgt = expected_adv + np.array([0.5, 0.5, 0.5], dtype=np.float32)

    assert advantages.shape == (T,)
    assert targets.shape == (T,)

    np.testing.assert_allclose(
        np.asarray(advantages), expected_adv, rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(np.asarray(targets), expected_tgt, rtol=1e-6, atol=1e-6)


def _transition(
    *,
    discount: jax.Array,
    valid: jax.Array,
    value: jax.Array,
    reward: jax.Array,
) -> Transition:
    """Build one time-major scalar trajectory for focused GAE tests."""
    num_steps = reward.shape[0]
    return Transition(
        discount=discount,
        valid=valid,
        action=jnp.zeros((num_steps, 1), dtype=jnp.float32),
        value=value,
        reward=reward,
        log_prob=jnp.zeros((num_steps,), dtype=jnp.float32),
        obs=jnp.zeros((num_steps, 1), dtype=jnp.float32),
        info=jnp.zeros((num_steps,), dtype=jnp.float32),
    )


def test_gae_bootstraps_partial_rollout_when_discount_is_one() -> None:
    trajectory = _transition(
        discount=jnp.ones((2,), dtype=jnp.float32),
        valid=jnp.ones((2,), dtype=jnp.bool_),
        value=jnp.asarray([0.5, 0.75], dtype=jnp.float32),
        reward=jnp.asarray([1.0, 2.0], dtype=jnp.float32),
    )

    advantages, _ = gae(
        trajectory,
        bootstrap_value=jnp.asarray(4.0, dtype=jnp.float32),
        gamma=jnp.asarray(0.9, dtype=jnp.float32),
        gae_lambda=jnp.asarray(0.8, dtype=jnp.float32),
    )

    # Last delta includes the value of the real state after a partial rollout.
    last_advantage = 2.0 + 0.9 * 4.0 - 0.75
    first_advantage = 1.0 + 0.9 * 0.75 - 0.5 + 0.9 * 0.8 * last_advantage
    np.testing.assert_allclose(
        advantages,
        np.asarray([first_advantage, last_advantage], dtype=np.float32),
    )


def test_gae_ignores_fixed_length_filler_after_early_termination() -> None:
    real_trajectory = _transition(
        discount=jnp.asarray([1.0, 0.0], dtype=jnp.float32),
        valid=jnp.ones((2,), dtype=jnp.bool_),
        value=jnp.asarray([0.5, 0.75], dtype=jnp.float32),
        reward=jnp.asarray([1.0, 2.0], dtype=jnp.float32),
    )
    padded_trajectory = _transition(
        discount=jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        valid=jnp.asarray([True, True, False, False], dtype=jnp.bool_),
        value=jnp.asarray([0.5, 0.75, jnp.nan, jnp.nan], dtype=jnp.float32),
        reward=jnp.asarray([1.0, 2.0, jnp.nan, jnp.nan], dtype=jnp.float32),
    )
    gamma = jnp.asarray(0.9, dtype=jnp.float32)
    gae_lambda = jnp.asarray(0.8, dtype=jnp.float32)

    real_advantages, real_targets = gae(
        real_trajectory,
        bootstrap_value=jnp.asarray(3.0, dtype=jnp.float32),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )
    padded_advantages, padded_targets = gae(
        padded_trajectory,
        bootstrap_value=jnp.asarray(jnp.nan, dtype=jnp.float32),
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    np.testing.assert_array_equal(padded_advantages[2:], 0.0)
    np.testing.assert_array_equal(padded_targets[2:], 0.0)
    np.testing.assert_allclose(padded_advantages[:2], real_advantages)
    np.testing.assert_allclose(padded_targets[:2], real_targets)


def test_masked_mean_excludes_filler_and_handles_empty_batches() -> None:
    values = jnp.asarray(
        [[1.0, 3.0], [100.0, 200.0]], dtype=jnp.float32
    )

    assert float(masked_mean(values, jnp.asarray([True, False]))) == 2.0
    assert float(masked_mean(values, jnp.asarray([False, False]))) == 0.0


def test_select_env_rows_freezes_inactive_pytree_rows() -> None:
    active = jnp.asarray([True, False], dtype=jnp.bool_)
    old_tree = {
        "vector": jnp.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32),
        "scalar": jnp.asarray([5, 6], dtype=jnp.int32),
    }
    new_tree = {
        "vector": jnp.asarray([[10.0, 20.0], [30.0, 40.0]], dtype=jnp.float32),
        "scalar": jnp.asarray([50, 60], dtype=jnp.int32),
    }

    selected = select_environment_rows(active, new_tree, old_tree)

    np.testing.assert_array_equal(selected["vector"], [[10.0, 20.0], [3.0, 4.0]])
    np.testing.assert_array_equal(selected["scalar"], [50, 6])
