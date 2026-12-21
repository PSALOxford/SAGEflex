"""Typed values and the small interface shared by every network block."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import chex
import jax.numpy as jnp
from flax import struct
import numpy as np

from sageflex.data.profile_schema import ProfileRequirement


@struct.dataclass
class SolverStatus:
    """Numerical status for one network solve; all fields are JAX scalars."""

    converged: chex.Array  # bool scalar
    residual: chex.Array  # float32 scalar
    iterations: chex.Array  # int32 scalar


@struct.dataclass
class PowerFlowOutput:
    """Power-flow measurements and numerical state returned by a network.

    Attributes
    ----------
    solver_state : PyTree
        Numerical factor state for the next solve; stateless models use ``()``.
        This is not environment state or a previous voltage solution.
    slack_p_kW, slack_q_kVAr : float32 array, scalar
        Active and reactive slack injection in kW and kVAr. The copper plate
        sums meter imports at the PCC. Distribution sums slack phases and
        transmission sums net injections at slack buses. Coupled networks
        sum the distribution imports before applying the coupling scales.
    status : SolverStatus
        Scalar convergence flag, residual and iteration count. Residual units
        depend on the selected physical solver.
    measurements : PyTree
        Model-specific fixed-shape voltage, current and branch-flow arrays.
        Refer to the model's ``solve_pf`` return documentation for shapes.

    Notes
    -----
    Immutable Flax PyTree compatible with JAX transforms. Failed solves retain
    their current arrays and status; they do not reuse stale successful physics.
    """

    solver_state: Any  # fixed-structure numerical state, not RL state
    slack_p_kW: chex.Array  # float32 scalar, positive means import
    slack_q_kVAr: chex.Array  # float32 scalar, positive means import
    status: SolverStatus
    measurements: Any  # network-specific fixed-shape typed PyTree


@dataclass(frozen=True, slots=True)
class NetworkNumericBounds:
    """Exact np.float32 scalar bounds for successful network outputs."""

    slack_p_abs_kW: np.float32  # scalar, absolute active power
    slack_q_abs_kVAr: np.float32  # scalar, absolute reactive power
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

    def initial_solver_state(self) -> Any:
        """Return persistent factor state; stateless solvers return ()."""

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """Bound successful aggregate and measurement outputs."""

    def solve_pf(
        self,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        *,
        solver_state: Any = None,
    ) -> PowerFlowOutput:
        """Solve import-positive meter powers with shape (num_meters,).

        Models may expose extra keyword arguments for physical loads and
        numerical state. Environments select those arguments explicitly.
        """

    def to_device(self, device) -> "NetworkBlock":
        """Bind a network replica's foreign solver resources to one device.

        Run on the host before tracing. Pure-JAX models can return themselves;
        JAX places their numerical constants with the compiled computation.
        """


def validate_network_power(
    power_flow_output: PowerFlowOutput, bounds: NetworkNumericBounds
) -> PowerFlowOutput:
    """Mark out-of-domain slack power as a failed network solve."""
    output_domain_valid = jnp.logical_and(
        jnp.abs(power_flow_output.slack_p_kW) <= bounds.slack_p_abs_kW,
        jnp.abs(power_flow_output.slack_q_kVAr) <= bounds.slack_q_abs_kVAr,
    )
    return power_flow_output.replace(
        status=power_flow_output.status.replace(
            converged=jnp.logical_and(
                power_flow_output.status.converged, output_domain_valid
            )
        )
    )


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
