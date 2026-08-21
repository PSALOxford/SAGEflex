"""Typed coupled transmission-distribution network."""

from __future__ import annotations

from typing import Any

import chex
from flax import struct
import jax.numpy as jnp
import numpy as np

from .api import (
    NetworkNumericBounds,
    NetworkNumericPrecision,
    NetworkStep,
    SolverStatus,
)
from ..tools.network_validation import (
    require_positive_float,
    require_positive_integer,
    require_voltage_bounds,
)
from .distribution import (
    DistributionNetwork,
    DistributionMeasurements,
    _SUCCESSFUL_COMPONENT_ABS_LIMIT,
)
from .transmission_core import TransmissionNetworkCore
from .profiles import (
    TRANSMISSION_DEMAND_GROUP,
    transmission_profile_requirement_from_indices,
)
from ..types import ProfileValues


_COUPLED_NUMERIC_PRECISION = NetworkNumericPrecision(
    boundary_input_dtype="float32",
    solver_real_dtype="float64",
    solver_complex_dtype="complex128",
    boundary_output_dtype="float32",
    requires_jax_x64=True,
)


@struct.dataclass
class TransmissionMeasurements:
    """Physical transmission outputs from the fixed-iteration NR solve."""

    bus_voltage_pu: chex.Array  # float32 (N_bus,)
    bus_angle_rad: chex.Array  # float32 (N_bus,)
    line_flow_MVA: chex.Array  # float32 (N_line,)


@struct.dataclass
class TransmissionDistributionMeasurements:
    """Exact typed outputs of the two coupled network solvers."""

    distribution: DistributionMeasurements
    transmission: TransmissionMeasurements
    distribution_status: SolverStatus
    transmission_status: SolverStatus


@struct.dataclass
class TransmissionDistributionState:
    """Fixed coupled state retaining each inner network's dynamic state."""

    distribution: Any
    transmission: Any


@struct.dataclass
class TransmissionDistributionNetwork:
    """Feeder active power embedded one-way at a transmission PV-type bus."""

    distribution: DistributionNetwork
    transmission: TransmissionNetworkCore
    transmission_iterations: int = struct.field(pytree_node=False)
    transmission_tolerance: float = struct.field(pytree_node=False)
    profile_requirements: tuple = struct.field(pytree_node=False, default=())

    @property
    def numeric_precision(self) -> NetworkNumericPrecision:
        """Declare x64 coupled solvers and the float32 public boundary."""
        return _COUPLED_NUMERIC_PRECISION

    @classmethod
    def create(
        cls,
        *,
        distribution_kwargs: dict,
        transmission_case: str,
        transmission_connection_bus: int,
        transmission_iterations: int,
        transmission_power_scale: float | None,
        transmission_v_min: float,
        transmission_v_max: float,
        transmission_line_mva_limit: float | None,
        transmission_tolerance: float,
        transmission_linear_solver: str = "native_gmres",
    ) -> "TransmissionDistributionNetwork":
        transmission_connection_bus = require_positive_integer(
            transmission_connection_bus,
            "transmission_connection_bus",
        )
        transmission_iterations = require_positive_integer(
            transmission_iterations,
            "transmission_iterations",
        )
        transmission_tolerance = require_positive_float(
            transmission_tolerance,
            "transmission_tolerance",
        )
        if transmission_power_scale is not None:
            transmission_power_scale = require_positive_float(
                transmission_power_scale,
                "transmission_power_scale",
            )
        transmission_v_min, transmission_v_max = require_voltage_bounds(
            transmission_v_min,
            transmission_v_max,
            "transmission voltage bounds",
        )
        if transmission_line_mva_limit is not None:
            transmission_line_mva_limit = require_positive_float(
                transmission_line_mva_limit,
                "transmission_line_mva_limit",
            )
        distribution = DistributionNetwork.create(**distribution_kwargs)
        zeros = jnp.zeros(
            (int(distribution.feeder.agent_net_indices.shape[0]),),
            dtype=jnp.float32,
        )
        baseline = distribution.feeder.step(
            zeros.astype(jnp.complex64),
            jnp.ones(
                (int(distribution.feeder.fixed_demand_indices.shape[0]),),
                dtype=jnp.float32,
            ),
            distribution_derivative=distribution.distribution_derivative,
        )
        # With no explicit transmission scale, this scaled feeder baseline
        # calibrates the coupling gain used by the transmission core.
        transmission = TransmissionNetworkCore.create(
            case_name=transmission_case,
            connection_bus=transmission_connection_bus,
            distribution_base_p_mw=float(baseline.slack_p_kW) / 1000.0,
            distribution_power_scale=transmission_power_scale,
            v_min=transmission_v_min,
            v_max=transmission_v_max,
            line_mva_limit=transmission_line_mva_limit,
            transmission_linear_solver=transmission_linear_solver,
        )
        return cls(
            distribution=distribution,
            transmission=transmission,
            transmission_iterations=transmission_iterations,
            transmission_tolerance=transmission_tolerance,
            profile_requirements=(
                *distribution.profile_requirements,
                transmission_profile_requirement_from_indices(
                    tuple(
                        int(index)
                        for index in np.asarray(
                            transmission.fixed_demand_indices
                        )
                    )
                ),
            ),
        )

    def initial_state(self) -> TransmissionDistributionState:
        return TransmissionDistributionState(
            distribution=self.distribution.initial_state(),
            transmission=self.transmission.initial_state(),
        )

    @property
    def meter_to_bus(self) -> chex.Array:
        return self.distribution.meter_to_bus

    @property
    def injection_component_abs_limit(self) -> np.float32:
        """Use the distribution block's complex64 input limit."""
        return self.distribution.injection_component_abs_limit

    def numeric_bounds(
        self,
        aggregate_p_abs_kW: np.float32,
        aggregate_q_abs_kVAr: np.float32,
    ) -> NetworkNumericBounds:
        """Use the distribution slack-output domain at the public boundary."""
        distribution_bounds = self.distribution.numeric_bounds(
            aggregate_p_abs_kW,
            aggregate_q_abs_kVAr,
        )
        return NetworkNumericBounds(
            substation_p_abs_kW=distribution_bounds.substation_p_abs_kW,
            substation_q_abs_kVAr=distribution_bounds.substation_q_abs_kVAr,
            voltage_abs_pu=max(
                distribution_bounds.voltage_abs_pu,
                _SUCCESSFUL_COMPONENT_ABS_LIMIT,
            ),
            line_current_abs_A=distribution_bounds.line_current_abs_A,
            line_flow_abs_MVA=_SUCCESSFUL_COMPONENT_ABS_LIMIT,
        )

    def step(
        self,
        state: TransmissionDistributionState,
        p_kW: chex.Array,
        q_kVAr: chex.Array,
        profile_values: ProfileValues | None = None,
    ) -> NetworkStep:
        distribution_step = self.distribution.step(
            state.distribution,
            p_kW,
            q_kVAr,
            profile_values,
        )
        expected_shape = (
            int(self.transmission.fixed_demand_indices.shape[0]),
        )
        transmission_demand = (
            jnp.ones(expected_shape, dtype=jnp.float32)
            if profile_values is None
            else profile_values[TRANSMISSION_DEMAND_GROUP]["demand"]
        )
        if (
            getattr(transmission_demand, "dtype", None) != jnp.float32
            or getattr(transmission_demand, "shape", None) != expected_shape
        ):
            raise ValueError(
                f"{TRANSMISSION_DEMAND_GROUP}.demand must be float32 with "
                f"shape {expected_shape}."
            )
        transmission_result = self.transmission.step(
            distribution_slack_p_kW=distribution_step.substation_p_kW,
            fixed_demand_scale=transmission_demand,
            solver_state=state.transmission,
            num_iterations=self.transmission_iterations,
            convergence_tolerance=self.transmission_tolerance,
        )
        transmission = TransmissionMeasurements(
            bus_voltage_pu=transmission_result.bus_voltage_pu,
            bus_angle_rad=transmission_result.bus_angle_rad,
            line_flow_MVA=transmission_result.line_flow_MVA,
        )
        transmission_residual = transmission_result.residual
        transmission_finite = jnp.all(
            jnp.stack(
                (
                    jnp.all(jnp.isfinite(transmission.bus_voltage_pu)),
                    jnp.all(jnp.isfinite(transmission.bus_angle_rad)),
                    jnp.all(jnp.isfinite(transmission.line_flow_MVA)),
                    jnp.all(
                        jnp.abs(transmission.bus_voltage_pu)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(transmission.bus_angle_rad)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.all(
                        jnp.abs(transmission.line_flow_MVA)
                        <= _SUCCESSFUL_COMPONENT_ABS_LIMIT
                    ),
                    jnp.isfinite(transmission_residual),
                )
            )
        )
        transmission_converged = jnp.logical_and(
            transmission_finite,
            transmission_residual <= self.transmission_tolerance,
        )
        transmission_status = SolverStatus(
            converged=transmission_converged,
            residual=transmission_residual,
            iterations=jnp.asarray(
                self.transmission_iterations, dtype=jnp.int32
            ),
        )
        status = SolverStatus(
            converged=jnp.logical_and(
                distribution_step.status.converged,
                transmission_converged,
            ),
            residual=jnp.maximum(
                distribution_step.status.residual,
                transmission_residual,
            ).astype(jnp.float32),
            iterations=(
                distribution_step.status.iterations
                + jnp.asarray(self.transmission_iterations, dtype=jnp.int32)
            ),
        )
        return NetworkStep(
            state=state.replace(
                distribution=distribution_step.state,
                transmission=transmission_result.solver_state,
            ),
            substation_p_kW=distribution_step.substation_p_kW,
            substation_q_kVAr=distribution_step.substation_q_kVAr,
            status=status,
            measurements=TransmissionDistributionMeasurements(
                distribution=distribution_step.measurements,
                transmission=transmission,
                distribution_status=distribution_step.status,
                transmission_status=transmission_status,
            ),
        )
