"""Common functions for sageflex.algorithms"""

import jax
import jax.numpy as jnp
import chex
from optax import Schedule


def pad(z: jnp.ndarray, length: int) -> jnp.ndarray:
    return jnp.concatenate(
        [z, jnp.zeros(z.shape[:-1] + (length - z.shape[-1],))],  # type: ignore
        -1,
    )


def batchify(x: dict[str, jax.Array], agent_list: list[str], num_actors: int):
    max_dim = max([x[a].shape[-1] for a in agent_list])  # type: ignore
    arr = jnp.stack(
        [x[a] if x[a].shape[-1] == max_dim else pad(x[a], max_dim) for a in agent_list]
    )
    return arr.reshape((num_actors, -1))


def unbatchify(
    x: jax.Array, agent_list: list[str], num_envs: int, num_agents: int
) -> dict[str, jax.Array]:
    x = x.reshape((num_agents, num_envs, -1))
    return {a: x[i] for i, a in enumerate(agent_list)}


def gae(
    traj_batch, last_val, gamma: jax.Array, lam: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Generalised Advantage Estimate computation

    Parameters
    ----------
    traj_batch
        Trajectory to compute GAE on
    last_val
        Last value
    gamma
        Discount factor for future awards, scalar (0-D) array
    lam
        Hyperparameter that controls the trade-off between bias
        and variance in the advantage estimate, scalar (0-D) array

    Returns
    -------
    tuple[chex.Array, chex.Array]
        Tuple of advantages and targets
    """

    def _get_advantages(gae_and_next_value, transition):
        gae, next_value = gae_and_next_value
        done, value, reward = (
            transition.done,
            transition.value,
            transition.reward,
        )
        delta = reward + gamma * next_value * (1 - done) - value
        gae = delta + gamma * lam * (1 - done) * gae
        return (gae, value), gae

    _, advantages = jax.lax.scan(
        _get_advantages,
        (jnp.zeros_like(last_val), last_val),
        traj_batch,
        reverse=True,
        unroll=8,
    )
    return advantages, advantages + traj_batch.value  # advantages, targets


def linear_schedule(config: dict) -> Schedule:
    def lr(count: chex.Numeric) -> chex.Numeric:
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac

    return lr


# ---------------------------------------------------------------------------
# Shared agent-dict helpers
# ---------------------------------------------------------------------------

def stack_agent_obs(obs_dict: dict, agent_names) -> jax.Array:
    """Stack per-agent observations from a dict into a single array (agents, obs_dim)."""
    return jnp.stack([jnp.asarray(obs_dict[name], dtype=jnp.float32) for name in agent_names])


def actions_to_env_dict(agent_names, actions: jax.Array) -> dict:
    """Convert a stacked actions array (agents, action_dim) back to an agent-keyed dict."""
    return {name: actions[i] for i, name in enumerate(agent_names)}


def slice_episode_step(episode_data: dict, time_index: jax.Array | int) -> dict:
    """Read one compact timestep from ``type -> signal -> (..., P, T)`` arrays."""
    return jax.tree.map(
        lambda values: jax.lax.dynamic_index_in_dim(
            values,
            time_index,
            axis=-1,
            keepdims=False,
        ),
        episode_data,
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

def gaussian_log_prob(action: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    """Diagonal-Gaussian log-probability, summed over the last (action) axis."""
    return -0.5 * jnp.sum(
        ((action - mean) / jnp.exp(log_std)) ** 2 + jnp.log(2.0 * jnp.pi) + 2.0 * log_std,
        axis=-1,
    )


def gaussian_entropy(log_std: jax.Array) -> jax.Array:
    """Differential entropy of a diagonal Gaussian, summed over the last axis."""
    return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)


def sample_gaussian(mean: jax.Array, log_std: jax.Array, key: jax.Array):
    """Sample from a diagonal Gaussian and return (action, log_prob).

    Sums over the last (action) axis so the function works correctly whether
    ``mean`` is a 1-D vector (double-vmap) or a 2-D batch (single-vmap over agents).
    """
    std = jnp.exp(log_std)
    action = mean + std * jax.random.normal(key, shape=mean.shape)
    log_prob = -0.5 * jnp.sum(
        ((action - mean) / std) ** 2 + jnp.log(2.0 * jnp.pi) + 2.0 * log_std,
        axis=-1,
    )
    return action, log_prob
