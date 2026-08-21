"""Typed values shared by environment transitions and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import chex
import jax.numpy as jnp

from ..networks.api import NetworkStep
from ..types import ConstraintValues, StepCosts


class NetworkStateUpdate(NamedTuple):
    """Network state written after one transition; every leaf is scalar float32."""

    substation_power: jnp.ndarray
    v_min_A: jnp.ndarray
    v_max_A: jnp.ndarray
    v_min_B: jnp.ndarray
    v_max_B: jnp.ndarray
    v_min_C: jnp.ndarray
    v_max_C: jnp.ndarray
    max_line_loading: jnp.ndarray


class NetworkOutput(NamedTuple):
    """Environment interpretation of one typed network step."""

    network_step: NetworkStep
    state_update: NetworkStateUpdate
    voltage_observation: jnp.ndarray  # float32 (D,)
    normalised_constraints: dict[str, jnp.ndarray]
    raw_constraints: dict[str, jnp.ndarray]
    # Positive signed margins are violated. Normalised values are
    # learner-facing scales and need not share one physical unit.
    normalised_constraint_margins: dict[str, jnp.ndarray]
    raw_constraint_margins: dict[str, jnp.ndarray]
    constraint_applicability: dict[str, jnp.ndarray]
    telemetry: dict[str, jnp.ndarray]


class TransitionContext(NamedTuple):
    """Physical intermediates retained only for telemetry."""

    key: chex.PRNGKey
    previous_state: Any
    actions: dict[str, chex.Array]
    device_step: Any
    agent_metrics: Any
    network_output: NetworkOutput
    next_profile_values: Any


class CoreTransition(NamedTuple):
    """Transition result before the base class applies the episode boundary."""

    next_state: Any
    observations: dict[str, chex.Array]
    rewards: dict[str, chex.Array]
    costs: StepCosts
    constraints: ConstraintValues
    terminated: chex.Array  # bool scalar: task termination only
    telemetry_context: Any


@dataclass(frozen=True, slots=True)
class TelemetryField:
    """One named telemetry leaf with a fixed axis contract and physical unit."""

    name: str
    shape: tuple[int | str, ...]
    unit: str
    dtype: str = "float32"
