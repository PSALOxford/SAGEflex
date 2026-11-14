"""Generalized advantage estimation with explicit boundary and validity arrays.

References
----------
Schulman et al. (2015), Generalized Advantage Estimation:
https://arxiv.org/abs/1506.02438.
"""

import jax
import jax.numpy as jnp


def gae(
    reward: jax.Array,
    value: jax.Array,
    discount: jax.Array,
    valid: jax.Array,
    bootstrap_value: jax.Array,
    gamma: jax.Array,
    gae_lambda: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute GAE using environment discounts and fixed-rollout validity.

    Parameters
    ----------
    reward, value, discount, valid
        Time-major arrays with matching shape ``(T, ...)``. Rewards and value
        estimates use the same scale. Discounts control bootstrapping;
        boolean validity excludes fixed-length filler after termination.
    bootstrap_value
        Value estimate after the final rollout transition, shape ``(...)``.
    gamma
        Discount factor for future rewards, scalar (0-D) array
    gae_lambda
        Hyperparameter that controls the trade-off between bias
        and variance in the advantage estimate, scalar (0-D) array

    Returns
    -------
    tuple[jax.Array, jax.Array]
        Advantages and value targets with shape ``(T, ...)`` and the input
        value dtype (float32 in built-in PPO learners). Invalid
        fixed-length filler is exactly zero in both outputs.
    """

    def scan_advantages(carry, transition):
        accumulated_advantage, next_value = carry
        discount, valid, value, reward = transition
        # Select non-bootstrapping branches before arithmetic: multiplying a
        # terminal zero discount by a non-finite candidate value is still NaN.
        safe_discount = jnp.where(valid, discount, jnp.zeros_like(discount))
        continuing = jnp.logical_and(valid, safe_discount != 0.0)
        next_value_for_delta = jnp.where(
            continuing, next_value, jnp.zeros_like(next_value)
        )
        next_advantage = jnp.where(
            continuing,
            accumulated_advantage,
            jnp.zeros_like(accumulated_advantage),
        )
        safe_value = jnp.where(valid, value, jnp.zeros_like(value))
        safe_reward = jnp.where(valid, reward, jnp.zeros_like(reward))
        delta = safe_reward + gamma * safe_discount * next_value_for_delta - safe_value
        accumulated_advantage = jnp.where(
            valid,
            delta + gamma * gae_lambda * safe_discount * next_advantage,
            jnp.zeros_like(delta),
        )
        return (accumulated_advantage, safe_value), accumulated_advantage

    _, advantages = jax.lax.scan(
        scan_advantages,
        (jnp.zeros_like(bootstrap_value), bootstrap_value),
        (discount, valid, value, reward),
        reverse=True,
        unroll=8,
    )
    safe_values = jnp.where(
        valid,
        value,
        jnp.zeros_like(value),
    )
    targets = jnp.where(
        valid,
        advantages + safe_values,
        jnp.zeros_like(advantages),
    )
    return advantages, targets
