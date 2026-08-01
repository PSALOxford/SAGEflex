"""Typed values for the SAGEflex environment protocol.

These dataclasses contain only fixed-shape JAX values. Python-side builders
are responsible for validating dimensions and constructing canonical dtypes
before values enter a compiled reset or step function.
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
BlockBatchSignature: TypeAlias = tuple[Any, tuple[BlockLeafSignature, ...]]

ProfileValues: TypeAlias = FrozenDict[
    str,
    FrozenDict[str, chex.Array],
]


@struct.dataclass
class EnvParams:
    """Base environment parameters for direct ``SAGEflexBase`` construction."""


class StepBuffers(NamedTuple):
    """Per-device workspace accumulated before agent aggregation."""

    net_load_contribs: jnp.ndarray  # float32 (D,)
    actual_power: jnp.ndarray  # float32 (D,), zero for passive devices
    local_raw_cost: jnp.ndarray  # float32 (D,)
    raw_constraints: jnp.ndarray  # float32 (D, K)
    normalised_constraints: jnp.ndarray  # float32 (D, K)
    # Missing device/constraint pairs use -inf until owner-wise max reduction.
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


class DeviceStep(NamedTuple):
    """Updated physical-state arrays and per-device accounting buffers."""

    state_updates: dict[str, jnp.ndarray]  # each float32 (D,)
    buffers: StepBuffers


@struct.dataclass
class EnvState:
    """Minimal dynamic state shared by SAGEflex grid environments.

    ``D`` is the number of physical devices. ``profile_values`` is an immutable
    schema-named tree; every signal leaf is ``float32 (N_target,)``, where
    ``N_target`` is exactly the number of configured consumers for that profile
    group. Environment specialisations add typed network summaries and the
    backend's dynamic-state PyTree when required. Static horizon, mappings,
    penalty, and solver parameters belong to the bound environment or backend,
    not to every vmapped state.
    """

    # int32 scalar: completed actions; current profile row is min(t, T - 1).
    t: chex.Array
    soc: chex.Array  # float32 (D,): battery state of charge
    indoor_temp: chex.Array  # float32 (D,): indoor temperature
    gen_p_prev: chex.Array  # float32 (D,): previous generator power
    profile_values: ProfileValues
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
