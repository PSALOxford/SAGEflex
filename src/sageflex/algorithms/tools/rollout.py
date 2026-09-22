"""JAX rollout, masking, GAE, and policy-distribution support."""

import jax
import jax.numpy as jnp


#: Update diagnostics shared by the clipped-surrogate learners.
PPO_DIAGNOSTIC_METRICS = (
    "actor_loss",
    "critic_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
)


def gae(
    rollout,
    bootstrap_value,
    gamma: jax.Array,
    gae_lambda: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute GAE using environment discounts and fixed-rollout validity.

    Parameters
    ----------
    rollout
        Trajectory to compute GAE on
    bootstrap_value
        Value estimate after the final rollout transition
    gamma
        Discount factor for future rewards, scalar (0-D) array
    gae_lambda
        Hyperparameter that controls the trade-off between bias
        and variance in the advantage estimate, scalar (0-D) array

    Returns
    -------
    tuple[chex.Array, chex.Array]
        Float32 advantages and value targets with shape ``(T, ...)``. Invalid
        fixed-length filler is exactly zero in both outputs.
    """

    def scan_advantages(carry, transition):
        accumulated_advantage, next_value = carry
        discount, valid, value, reward = (
            transition.discount,
            transition.valid,
            transition.value,
            transition.reward,
        )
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
        delta = (
            safe_reward
            + gamma * safe_discount * next_value_for_delta
            - safe_value
        )
        accumulated_advantage = jnp.where(
            valid,
            delta + gamma * gae_lambda * safe_discount * next_advantage,
            jnp.zeros_like(delta),
        )
        return (accumulated_advantage, safe_value), accumulated_advantage

    _, advantages = jax.lax.scan(
        scan_advantages,
        (jnp.zeros_like(bootstrap_value), bootstrap_value),
        rollout,
        reverse=True,
        unroll=8,
    )
    safe_values = jnp.where(
        rollout.valid,
        rollout.value,
        jnp.zeros_like(rollout.value),
    )
    targets = jnp.where(
        rollout.valid,
        advantages + safe_values,
        jnp.zeros_like(advantages),
    )
    return advantages, targets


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
    present in ``values``. The explicit validity mask keeps this helper safe
    for empty early-termination filler batches inside JIT-compiled PPO updates.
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


def step_active_environments(
    step_with_solver_status,
    active: jax.Array,
    keys: jax.Array,
    states,
    actions,
    episode_steps,
    reset_time_steps,
):
    """Step active rows without differentiating post-terminal transitions.

    Complete batches retain the vectorized path. After early termination,
    scalar conditionals inside ``lax.map`` skip ended rows: vmapping those
    conditionals would instead evaluate both branches and could propagate
    undefined post-terminal derivatives. Reset timesteps supply zero signals
    for filler while the terminal physical state remains frozen.
    """
    step_inputs = (keys, states, actions, episode_steps)

    def step_remaining(_):
        def step_one(inputs):
            is_active, key, state, action, episode_step, reset_time_step = inputs
            return jax.lax.cond(
                is_active,
                lambda _: step_with_solver_status(key, state, action, episode_step),
                lambda _: (state, reset_time_step, jnp.asarray(True)),
                operand=None,
            )

        return jax.lax.map(
            step_one,
            (active, *step_inputs, reset_time_steps),
        )

    return jax.lax.cond(
        jnp.all(active),
        lambda _: jax.vmap(step_with_solver_status)(*step_inputs),
        step_remaining,
        operand=None,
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
    if type(num_steps) is not int:
        raise TypeError("num_steps must be a Python int")
    if type(episode_length) is not int:
        raise TypeError("episode_length must be a Python int")
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if episode_length <= 0:
        raise ValueError("episode_length must be positive")
    if num_steps > episode_length:
        raise ValueError("num_steps must not exceed episode_length")

    if num_steps < episode_length:
        return jnp.arange(1, num_steps + 1, dtype=jnp.int32)

    return jnp.concatenate(
        (
            jnp.arange(1, episode_length, dtype=jnp.int32),
            jnp.asarray([episode_length - 1], dtype=jnp.int32),
        )
    )


# ---------------------------------------------------------------------------
# Gaussian policy helpers
# ---------------------------------------------------------------------------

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
