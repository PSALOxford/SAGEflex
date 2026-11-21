"""Time slicing, agent observation assembly, and fixed-shape rollout masks."""

import jax
import jax.numpy as jnp


def episode_gradient_keys(
    key: jax.Array, episode_batch_size: int, episode_length: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return next-update, reset, time-major step and noise keys for GradMA/P.

    Sample across the complete effective episode batch before splitting it
    for accumulation or sharding. Paired baselines use this same rule.
    """
    next_key, reset_key, step_key, noise_key = jax.random.split(key, 4)
    return (
        next_key,
        jax.random.split(reset_key, episode_batch_size),
        jax.random.split(step_key, (episode_length, episode_batch_size)),
        noise_key,
    )


#: Update diagnostics shared by the clipped-surrogate learners.
PPO_DIAGNOSTIC_METRICS = (
    "actor_loss",
    "critic_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
)


# ---------------------------------------------------------------------------
# Shared agent-dict helpers
# ---------------------------------------------------------------------------


def stack_agent_observations(
    observations_by_agent: dict,
    agent_names,
) -> jax.Array:
    """Stack per-agent observations from a dict into a single array (agents, obs_dim)."""
    return jnp.stack(
        [
            jnp.asarray(observations_by_agent[name], dtype=jnp.float32)
            for name in agent_names
        ]
    )


def unstack_agent_actions(agent_names, actions: jax.Array) -> dict:
    """Convert a stacked actions array (agents, action_dim) back to an agent-keyed dict."""
    return {name: actions[i] for i, name in enumerate(agent_names)}


def slice_episode_step(episode_batch: dict, time_index: jax.Array | int) -> dict:
    """Read one compact timestep from ``type -> signal -> (..., P, T)`` arrays."""
    return jax.tree.map(
        lambda values: jax.lax.dynamic_index_in_dim(
            values,
            time_index,
            axis=-1,
            keepdims=False,
        ),
        episode_batch,
    )


def masked_mean(values: jax.Array, valid: jax.Array) -> jax.Array:
    """Return the mean over valid leading rows, or zero when none are valid.

    ``valid`` has shape ``(B, ...)`` and may omit trailing feature dimensions
    present in ``values``. The mask excludes filler after early termination.
    If no rows are valid, the result is zero, including inside compiled updates.
    """
    values = jnp.asarray(values)
    valid = jnp.asarray(valid, dtype=jnp.bool_)
    valid = valid.reshape(valid.shape + (1,) * (values.ndim - valid.ndim))
    valid = jnp.broadcast_to(valid, values.shape)
    numerator = jnp.sum(jnp.where(valid, values, jnp.zeros_like(values)))
    denominator = jnp.maximum(jnp.sum(valid), 1)
    return numerator / denominator


def select_environment_rows(active: jax.Array, new_tree, old_tree):
    """Select candidate values for active environments in a batched PyTree.

    ``active`` is bool ``(B,)`` and every PyTree leaf starts with the same
    environment axis ``B``. Inactive rows retain their previous state exactly.
    """
    return jax.tree.map(
        lambda new, old: jnp.where(
            active.reshape((active.shape[0],) + (1,) * (new.ndim - 1)),
            new,
            old,
        ),
        new_tree,
        old_tree,
    )


def zero_inactive_rows(
    values: jax.Array,
    active: jax.Array,
    *,
    env_axis: int = 0,
) -> jax.Array:
    """Zero rows whose environment is inactive along one explicit axis."""
    mask_shape = [1] * values.ndim
    mask_shape[env_axis] = active.shape[0]
    return jnp.where(
        active.reshape(mask_shape),
        values,
        jnp.zeros_like(values),
    )


def episode_next_time_indices(
    *,
    num_steps: int,
    episode_length: int,
) -> jax.Array:
    """Return int32 ``(num_steps,)`` indices for transition input profiles.

    Transition ``t`` applies ``action_t`` to state/profile ``x_t`` and records
    its reward at ``t``. The returned index selects the profile used to build
    the next state and observation. A partial rollout therefore selects
    ``[x_1, ..., x_num_steps]`` so its final state can be bootstrapped. A full
    ``T``-step episode selects ``[x_1, ..., x_{T-1}, x_{T-1}]``: the repeated
    final sample is the single explicit no-bootstrap sentinel.
    """
    if num_steps < episode_length:
        return jnp.arange(1, num_steps + 1, dtype=jnp.int32)

    return jnp.concatenate(
        (
            jnp.arange(1, episode_length, dtype=jnp.int32),
            jnp.asarray([episode_length - 1], dtype=jnp.int32),
        )
    )
