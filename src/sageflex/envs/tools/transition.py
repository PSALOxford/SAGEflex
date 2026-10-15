"""Typed values shared by environment transitions and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import chex

from ..networks.api import NetworkStep
from ..types import ConstraintValues, StepCosts


class TransitionContext(NamedTuple):
    """Physical intermediates retained only for telemetry."""

    key: chex.PRNGKey
    previous_state: Any
    actions: dict[str, chex.Array]
    device_step: Any
    agent_metrics: Any
    network_step: NetworkStep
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
