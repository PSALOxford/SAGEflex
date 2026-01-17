"""Common functions for sageflex.algorithms"""

import jax
import jax.numpy as jnp
import chex
from optax import Schedule
from typing import Mapping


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


def linear_schedule(config: dict) -> Schedule:
    def lr(count: chex.Numeric) -> chex.Numeric:
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["NUM_UPDATES"]
        )
        return config["LR"] * frac
    return lr
