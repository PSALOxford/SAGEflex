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
