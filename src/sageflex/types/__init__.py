"""Shared algorithm value types."""

from typing import Mapping, NamedTuple

import jax.numpy as jnp


class Transition(NamedTuple):
    """One time-major PPO rollout transition.

    Collection produces time-major leaves ``(T, A, B, ...)``. Preparation
    converts them to agent-major ``(A, T * B, ...)``; one PPO minibatch is
    ``(A, M, ...)`` before the per-agent loss vmap. ``discount`` is float32 and
    ``valid`` is bool with the corresponding leading axes. Discount controls
    bootstrapping at real boundaries, while valid removes fixed-length filler
    after an early task termination.
    """

    discount: jnp.ndarray
    valid: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: Mapping[str, jnp.ndarray] | jnp.ndarray
