"""Small numerical contract shared by every network backend."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
import operator
from typing import Any, Protocol

import chex
from flax import struct
import jax.numpy as jnp
import numpy as np


def require_positive_integer(value: object, name: str) -> int:
    """Require a genuine positive integer and reject bool coercion."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool.")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(
            f"{name} must be an integer; received {value!r}."
        ) from error
    if integer <= 0:
        raise ValueError(f"{name} must be positive.")
    return int(integer)


def require_non_negative_integer(value: object, name: str) -> int:
    """Require a genuine non-negative integer and reject bool coercion."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool.")
    try:
        integer = operator.index(value)
    except TypeError as error:
        raise TypeError(
            f"{name} must be an integer; received {value!r}."
        ) from error
    if integer < 0:
        raise ValueError(f"{name} must be non-negative.")
    return int(integer)


def require_non_negative_float(value: object, name: str) -> float:
    """Require a finite non-negative real scalar and reject bool coercion."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a finite numeric scalar; received {value!r}."
        )
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    if scalar < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    with np.errstate(over="ignore", under="ignore"):
        runtime_scalar = np.float32(scalar)
    if not np.isfinite(runtime_scalar):
        raise ValueError(f"{name} must remain finite in float32.")
    return float(runtime_scalar)


def require_positive_float(value: object, name: str) -> float:
    """Require a finite positive real scalar and reject bool coercion."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(
            f"{name} must be a finite numeric scalar; received {value!r}."
        )
    scalar = float(value)
    if not math.isfinite(scalar) or scalar <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    with np.errstate(over="ignore", under="ignore"):
        runtime_scalar = np.float32(scalar)
    if not np.isfinite(runtime_scalar) or runtime_scalar <= 0.0:
        raise ValueError(f"{name} must remain finite and positive in float32.")
    return float(runtime_scalar)


def require_normal_float32(value: object, name: str) -> np.float32:
    """Require a finite normal positive float32 derived denominator."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite numeric scalar.")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scalar = np.float32(float(value))
    if not np.isfinite(scalar) or scalar < np.finfo(np.float32).tiny:
        raise ValueError(f"{name} must remain a normal positive float32 value.")
    return scalar


def require_voltage_bounds(
    v_min: object,
    v_max: object,
    name: str,
) -> tuple[float, float]:
    """Require finite float32 voltage bounds with ``0 < v_min < v_max``."""
    lower = require_positive_float(v_min, f"{name}.v_min")
    upper = require_positive_float(v_max, f"{name}.v_max")
    if lower >= upper:
        raise ValueError(f"{name} requires 0 < v_min < v_max.")
    return lower, upper


def validate_meter_injections(
    p_kW: chex.Array,
    q_kVAr: chex.Array,
    num_meters: int,
) -> tuple[chex.Array, chex.Array]:
    """Require native float32 import-positive arrays with shape ``(A,)``."""
    expected_shape = (int(num_meters),)
    for name, values in (("p_kW", p_kW), ("q_kVAr", q_kVAr)):
        dtype = getattr(values, "dtype", None)
        shape = getattr(values, "shape", None)
        if dtype != jnp.float32 or shape != expected_shape:
            raise ValueError(
                f"{name} must be float32 with shape {expected_shape}; "
                f"received {dtype} {shape}."
            )
    return p_kW, q_kVAr


@struct.dataclass
class StatelessNetworkState:
    """Empty PyTree used by backends without inter-step dynamic state."""


@struct.dataclass
class SolverStatus:
    """Numerical status for one network solve; all fields are JAX scalars."""

    converged: chex.Array  # bool scalar
    residual: chex.Array  # float32 scalar
    iterations: chex.Array  # int32 scalar


@struct.dataclass
class NetworkStep:
    """Common network result with backend-specific typed measurements."""

    state: Any  # fixed-structure backend state PyTree
    substation_p_kW: chex.Array  # float32 scalar, positive means import
    substation_q_kVAr: chex.Array  # float32 scalar, positive means import
    status: SolverStatus
    measurements: Any  # backend-specific fixed-shape typed PyTree


@dataclass(frozen=True, slots=True)
class NetworkNumericBounds:
    """Exact np.float32 scalar bounds for successful backend outputs."""

    substation_p_abs_kW: np.float32  # scalar, absolute active power
    substation_q_abs_kVAr: np.float32  # scalar, absolute reactive power
    voltage_abs_pu: np.float32  # scalar, every bus/meter voltage magnitude
    line_current_abs_A: np.float32  # scalar, every line-current component
    line_flow_abs_MVA: np.float32  # scalar, every transmission line flow


class NetworkBackend(Protocol):
    """Build-time-selected pure network model used inside compiled steps."""

    meter_to_bus: chex.Array  # int32 (A,): meter row -> backend bus/location
    # Largest finite absolute P/Q value supported at every meter and aggregate.
    injection_component_abs_limit: np.float32

    def initial_state(self) -> Any:
        """Return the backend's fixed-shape initial dynamic state."""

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
    ) -> NetworkStep:
        """Solve import-positive float32 meter injections with shape ``(A,)``."""
