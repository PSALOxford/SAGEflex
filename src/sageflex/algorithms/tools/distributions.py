"""Diagonal-Gaussian sampling and statistics for continuous policies."""

import jax
import jax.numpy as jnp


def gaussian_log_prob(
    action: jax.Array,
    mean: jax.Array,
    log_std: jax.Array,
) -> jax.Array:
    """Diagonal-Gaussian log-probability, summed over the last (action) axis."""
    action = jnp.asarray(action, dtype=jnp.float32)
    mean = jnp.asarray(mean, dtype=jnp.float32)
    log_std = jnp.asarray(log_std, dtype=jnp.float32)
    log_two_pi = jnp.asarray(1.8378770664093453, dtype=jnp.float32)
    return -0.5 * jnp.sum(
        ((action - mean) / jnp.exp(log_std)) ** 2
        + log_two_pi
        + 2.0 * log_std,
        axis=-1,
    )


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    """Differential entropy of a diagonal Gaussian, summed over the last axis."""
    log_std = jnp.asarray(log_std, dtype=jnp.float32)
    entropy_constant = jnp.asarray(1.4189385332046727, dtype=jnp.float32)
    return jnp.sum(log_std + entropy_constant, axis=-1)


def sample_gaussian(mean: jax.Array, log_std: jax.Array, key: jax.Array):
    """Sample from a diagonal Gaussian and return (action, log_prob).

    Sums over the last (action) axis so the function works correctly whether
    ``mean`` is a 1-D vector (double-vmap) or a 2-D batch (single-vmap over agents).
    """
    mean = jnp.asarray(mean, dtype=jnp.float32)
    log_std = jnp.asarray(log_std, dtype=jnp.float32)
    std = jnp.exp(log_std)
    noise = jax.random.normal(
        key,
        shape=mean.shape,
        dtype=jnp.float32,
    )
    action = mean + std * noise
    return action, gaussian_log_prob(action, mean, log_std)
