"""Types for SAGEFlex"""

from typing import NamedTuple, Mapping

import chex
import jax.numpy as jnp
from flax import struct

class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: Mapping[str, jnp.ndarray] | jnp.ndarray


@struct.dataclass
class State:
    "Base class for reinforcement learning state"

    t: int
    "The current time step"


class RLStep(NamedTuple):
    obs: dict[str, chex.Array]
    state: State
    rewards: Mapping[str, float | chex.Array]
    dones: dict[str, bool]
    infos: dict
