"""Typed values for the SAGEflex environment protocol.

These dataclasses contain fixed-shape JAX values. Before a compiled reset or
step call, Python builders validate dimensions and create arrays with the
required dtypes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple, TypeAlias

import chex
from flax import struct
from flax.core import FrozenDict
import jax
import jax.numpy as jnp
import numpy as np


EpisodeStep: TypeAlias = dict[str, dict[str, chex.Array]]
BlockLeafSignature: TypeAlias = tuple[tuple[int, ...], str]
DeviceActionSignature: TypeAlias = tuple[str, int, tuple[int, ...]]
BlockBatchSignature: TypeAlias = tuple[
    Any,
    tuple[BlockLeafSignature, ...],
    DeviceActionSignature,
]

ProfileValues: TypeAlias = FrozenDict[
    str,
    FrozenDict[str, chex.Array],
]


class StepBuffers(NamedTuple):
    """Per-device workspace accumulated before agent aggregation."""

    net_load_contributions: jnp.ndarray  # float32 (D,)
    actual_power: jnp.ndarray  # float32 (D,), zero for passive devices
    local_raw_cost: jnp.ndarray  # float32 (D,)
    raw_constraints: jnp.ndarray  # float32 (D, K)
    normalised_constraints: jnp.ndarray  # float32 (D, K)
    # Use -inf for missing device/constraint pairs. Then take the maximum
    # margin across each agent's devices.
    raw_constraint_margins: jnp.ndarray  # float32 (D, K)
    normalised_constraint_margins: jnp.ndarray  # float32 (D, K)


class AgentStepMetrics(NamedTuple):
    """Agent-level workspace produced by one device aggregation."""

    net_load: jnp.ndarray  # float32 (A,)
    raw_cost: jnp.ndarray  # float32 (A,)
    raw_constraints: jnp.ndarray  # float32 (A, K)
    normalised_constraints: jnp.ndarray  # float32 (A, K)
    raw_constraint_margins: jnp.ndarray  # float32 (A, K)
    normalised_constraint_margins: jnp.ndarray  # float32 (A, K)
    constraint_applicability: jnp.ndarray  # bool (A, K)


class DeviceOutput(NamedTuple):
    """Updated physical-state arrays and per-device accounting buffers."""

    state_updates: dict[str, jnp.ndarray]  # each float32 (D,)
    buffers: StepBuffers


@struct.dataclass
class EnvState:
    """Minimal dynamic state shared by SAGEflex grid environments.

    ``D`` is the number of physical devices. ``profile_values`` is an immutable
    tree with names from the profile schema. Each signal leaf has dtype float32
    and shape ``(N_target,)``. ``N_target`` is the number of configured consumers
    for that profile group.

    Environment subclasses add network summaries and dynamic network state
    when required. The horizon, mappings, penalties, and solver parameters are
    static. Store them on the environment or network, not in each vmapped state.
    """

    # int32 scalar: completed actions; current profile row is min(t, T - 1).
    t: chex.Array
    stored_energy_kWh: chex.Array  # float32 (D,): battery energy, not a fraction
    indoor_temperature_degC: (
        chex.Array
    )  # float32 (D,): indoor temperature in degrees Celsius
    previous_generator_power_kW: chex.Array  # float32 (D,): positive generation
    profile_values: ProfileValues
    user_state: Any  # fixed-structure experiment-specific PyTree


@struct.dataclass
class StepCosts:
    """Training and physical-unit costs for one environment step."""

    normalised_agent: chex.Array  # float32 (A,)
    raw_agent: chex.Array  # float32 (A,)
    normalised_global_extra: chex.Array  # float32 scalar
    raw_global_extra: chex.Array  # float32 scalar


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
class ArrayTimeStep:
    """Numerical timestep with unpadded, flat agent-order values.

    JAX PyTree used by numerical reset and step. Only observations and rewards
    differ in layout from public ``TimeStep``; all other fields have the same
    physical meaning, dtypes and episode-boundary semantics.
    """

    observations: chex.Array  # float32 (sum(O_agent),)
    global_observation: chex.Array  # float32 (S,)
    rewards: chex.Array  # float32 (A,)
    first: chex.Array  # bool scalar
    terminated: chex.Array  # bool scalar
    truncated: chex.Array  # bool scalar
    discount: chex.Array  # float32 scalar
    costs: StepCosts
    constraints: ConstraintValues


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
