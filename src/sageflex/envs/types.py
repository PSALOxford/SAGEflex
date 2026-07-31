"""Typed values for the SAGEflex environment protocol.

These dataclasses contain only fixed-shape JAX values. Python-side builders
are responsible for validating dimensions and constructing canonical dtypes
before values enter a compiled reset or step function.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chex
from flax import struct
import jax
import numpy as np


@struct.dataclass
class EnvState:
    """Minimal dynamic state shared by SAGEflex grid environments.

    ``A`` is the number of agents and ``D`` is the number of physical devices.
    Network backends inherit this class only when they need additional dynamic
    leaves. Static horizon, penalty, and solver parameters belong to the bound
    environment or backend, not to every vmapped state instance.
    """

    # int32 scalar: completed actions; current profile row is min(t, T - 1).
    t: chex.Array
    soc: chex.Array  # float32 (D,): battery state of charge
    indoor_temp: chex.Array  # float32 (D,): indoor temperature
    gen_p_prev: chex.Array  # float32 (D,): previous generator power
    outdoor_temp: chex.Array  # float32 (D,): current outdoor temperature
    demand: chex.Array  # float32 (D,): current passive demand
    solar: chex.Array  # float32 (D,): current passive solar production
    p_imp: chex.Array  # float32 (A,): current import tariff
    p_exp: chex.Array  # float32 (A,): current export tariff
    user_state: Any  # fixed-structure experiment-specific PyTree


@struct.dataclass
class StepCosts:
    """Training and physical-unit costs for one environment step."""

    normalised_agent: chex.Array  # float32 (A,)
    original_agent: chex.Array  # float32 (A,)
    normalised_global_extra: chex.Array  # float32 scalar
    original_global_extra: chex.Array  # float32 scalar


@struct.dataclass
class ConstraintValues:
    """Named local and global constraint outputs for one step.

    Every agent dictionary leaf is shaped ``(A,)``. Every global dictionary
    leaf is scalar. Violation and margin leaves are float32; applicability
    leaves are bool. Signed margins are positive when violated and non-positive
    when feasible.
    """

    normalised_agent_violations: dict[str, chex.Array]
    raw_agent_violations: dict[str, chex.Array]
    normalised_global_violations: dict[str, chex.Array]
    raw_global_violations: dict[str, chex.Array]
    normalised_agent_margins: dict[str, chex.Array]
    raw_agent_margins: dict[str, chex.Array]
    normalised_global_margins: dict[str, chex.Array]
    raw_global_margins: dict[str, chex.Array]
    agent_applicability: dict[str, chex.Array]
    global_applicability: dict[str, chex.Array]


@struct.dataclass
class TimeStep:
    """Public output of one reset or step call.

    Per-agent observations may have different one-dimensional lengths. The
    CTDE input is stored once as ``global_observation`` rather than copied into
    every agent observation.
    """

    observations: dict[str, chex.Array]  # each float32 (O_agent,)
    global_observation: chex.Array  # float32 (S,), stored once
    rewards: dict[str, chex.Array]  # each float32 scalar
    first: chex.Array  # bool scalar
    terminated: chex.Array  # bool scalar
    truncated: chex.Array  # bool scalar
    discount: chex.Array  # float32 scalar
    costs: StepCosts
    constraints: ConstraintValues


@dataclass(frozen=True, slots=True)
class ArraySpec:
    """Static shape and dtype metadata for one array leaf."""

    shape: tuple[int, ...]
    dtype: np.dtype[Any]


def array_spec(array: chex.Array) -> ArraySpec:
    """Return the static specification of one array without copying its data."""

    return ArraySpec(shape=tuple(array.shape), dtype=np.dtype(array.dtype))


def tree_specs(tree: Any) -> Any:
    """Recursively replace every array leaf in a PyTree with its specification."""

    return jax.tree.map(array_spec, tree)
