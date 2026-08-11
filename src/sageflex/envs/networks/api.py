"""Typed values and the small interface shared by every network block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import chex
from flax import struct
import numpy as np

from ...data.profile_schema import ProfileRequirement
from ..types import ProfileValues


@struct.dataclass
class StatelessNetworkState:
    """Empty PyTree used by networks without inter-step dynamic state."""


@struct.dataclass
class SolverStatus:
    """Numerical status for one network solve; all fields are JAX scalars."""

    converged: chex.Array  # bool scalar
    residual: chex.Array  # float32 scalar
    iterations: chex.Array  # int32 scalar


@struct.dataclass
class NetworkStep:
    """Common network result with network-specific typed measurements."""

    state: Any  # fixed-structure network state PyTree
    substation_p_kW: chex.Array  # float32 scalar, positive means import
    substation_q_kVAr: chex.Array  # float32 scalar, positive means import
    status: SolverStatus
    measurements: Any  # network-specific fixed-shape typed PyTree


@dataclass(frozen=True, slots=True)
class NetworkNumericBounds:
    """Exact np.float32 scalar bounds for successful network outputs."""

    substation_p_abs_kW: np.float32  # scalar, absolute active power
    substation_q_abs_kVAr: np.float32  # scalar, absolute reactive power
    voltage_abs_pu: np.float32  # scalar, every bus/meter voltage magnitude
    line_current_abs_A: np.float32  # scalar, every line-current component
    line_flow_abs_MVA: np.float32  # scalar, every transmission line flow


@dataclass(frozen=True, slots=True)
class NetworkNumericPrecision:
    """Declared dtypes at one network block's public and solver boundaries."""

    boundary_input_dtype: str
    solver_real_dtype: str
    solver_complex_dtype: str | None
    boundary_output_dtype: str
    requires_jax_x64: bool


class NetworkBlock(Protocol):
    """Build-time-selected pure network model used inside compiled steps."""

    meter_to_bus: chex.Array  # int32 (A,): meter row -> network bus/location
    # Largest finite absolute P/Q value supported at every meter and aggregate.
    injection_component_abs_limit: np.float32
    profile_requirements: tuple[ProfileRequirement, ...]

    def initial_state(self) -> Any:
        """Return the network's fixed-shape initial dynamic state."""

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """Bound successful aggregate and measurement outputs."""

    def step(
        self,
        state: Any,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        profile_values: ProfileValues | None = None,
    ) -> NetworkStep:
        """Solve meter injections and exact-size network-owned profiles."""
