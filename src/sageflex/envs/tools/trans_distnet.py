"""Construction and validation support for ``TransDistNetEnv``.

This module keeps parameter checks, float32 safety checks, and typed solver
payload validation out of the researcher-facing environment formulation.
"""

from __future__ import annotations

from sageflex.envs.tools import env_validation

from typing import TYPE_CHECKING, NamedTuple, Protocol, Self

import chex
import jax.numpy as jnp
import numpy as np

from .feeder import (
    ValidatedFeederStep,
    require_distribution_network,
    validate_feeder_measurements,
)
from ..networks.api import (
    NetworkBlock,
    NetworkStep,
    SolverStatus,
)
from .network_validation import (
    require_normal_float32,
    require_positive_float,
    require_positive_integer,
    require_voltage_bounds,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..grid_env import GridEnv
    from ..networks.transmission_core import TransmissionNetworkCore
    from ..networks.transmission_distribution import (
        TransmissionDistributionNetwork,
        TransmissionMeasurements,
    )


class TransmissionEnvironmentParameters(Protocol):
    """Parameter fields required by coupled-network construction checks."""

    feeder_base_load_scale: float
    distribution_derivative: str
    distribution_power_flow: str
    distribution_linear_solver: str
    transmission_v_min: float
    transmission_v_max: float
    transmission_line_mva_limit: float | None
    transmission_line_constraint: str
    transmission_line_current_limits_A: tuple | None
    transmission_linear_solver: str

    def replace(self, **updates: object) -> Self: ...


class ResolvedTransmissionSetup(NamedTuple):
    """Validated construction inputs retained by the coupled environment."""

    environment_parameters: TransmissionEnvironmentParameters
    transmission_connection_bus: int
    transmission_max_iterations: int
    transmission_power_scale: float | None
    transmission_tolerance: float


class ValidatedCoupledStep(NamedTuple):
    """Typed coupled measurements after network-domain validation."""

    network_step: NetworkStep
    feeder: ValidatedFeederStep
    transmission_measurements: TransmissionMeasurements
    distribution_status: SolverStatus
    transmission_status: SolverStatus


def resolve_transmission_setup(
    environment_parameters: TransmissionEnvironmentParameters,
    *,
    connection_bus: int,
    max_iterations: int,
    power_scale: float | None,
    tolerance: float,
) -> ResolvedTransmissionSetup:
    """Validate transmission construction inputs before environment build."""
    from ...numerics.linear_solvers import require_sparse_linear_solver

    connection_bus = require_positive_integer(
        connection_bus,
        "transmission_connection_bus",
    )
    max_iterations = require_positive_integer(
        max_iterations,
        "transmission_max_iterations",
    )
    tolerance = require_positive_float(
        tolerance,
        "transmission_tolerance",
    )
    if power_scale is not None:
        power_scale = require_positive_float(
            power_scale,
            "transmission_power_scale",
        )
    transmission_v_min, transmission_v_max = require_voltage_bounds(
        environment_parameters.transmission_v_min,
        environment_parameters.transmission_v_max,
        "transmission voltage bounds",
    )
    line_mva_limit = environment_parameters.transmission_line_mva_limit
    if line_mva_limit is not None:
        line_mva_limit = require_positive_float(
            line_mva_limit,
            "transmission_line_mva_limit",
        )
    environment_parameters = environment_parameters.replace(
        transmission_v_min=transmission_v_min,
        transmission_v_max=transmission_v_max,
        transmission_line_mva_limit=line_mva_limit,
        transmission_linear_solver=require_sparse_linear_solver(
            environment_parameters.transmission_linear_solver,
            "transmission_linear_solver",
        ),
    )
    return ResolvedTransmissionSetup(
        environment_parameters=environment_parameters,
        transmission_connection_bus=connection_bus,
        transmission_max_iterations=max_iterations,
        transmission_power_scale=power_scale,
        transmission_tolerance=tolerance,
    )


def require_transmission_distribution_network(
    network: NetworkBlock | None,
    environment_parameters: TransmissionEnvironmentParameters,
) -> TransmissionDistributionNetwork:
    """Require the coupled network and its feeder to match experiment intent."""
    from ..networks.transmission_distribution import (
        TransmissionDistributionNetwork,
    )

    if not isinstance(network, TransmissionDistributionNetwork):
        raise TypeError(
            "TransDistNetEnv requires a TransmissionDistributionNetwork."
        )
    for distribution in network.distributions:
        require_distribution_network(distribution, environment_parameters)
    if network.transmission.line_constraint != environment_parameters.transmission_line_constraint:
        raise ValueError(
            "Injected network must match environment_parameters.transmission_line_constraint."
        )
    if network.transmission.line_constraint == "current":
        expected_limits = environment_parameters.transmission_line_current_limits_A
        if expected_limits is None:
            limits_match = network.transmission.current_limit_source == "case_RATE_A_at_base_kV"
        else:
            expected_limits = np.asarray(expected_limits, dtype=np.float32)
            if expected_limits.ndim == 1:
                expected_limits = np.repeat(expected_limits[:, None], 2, axis=1)
            limits_match = np.array_equal(
                expected_limits, np.asarray(network.transmission.line_current_limits_A)
            )
        if not limits_match:
            raise ValueError(
                "Injected network current limits must match "
                "environment_parameters.transmission_line_current_limits_A."
            )
    if (
        network.transmission.transmission_linear_solver
        != environment_parameters.transmission_linear_solver
    ):
        raise ValueError(
            "Injected TransmissionDistributionNetwork transmission solver "
            "must match environment_parameters.transmission_linear_solver."
        )
    return network


def transmission_constraint_scales(
    env: GridEnv,
    transmission: TransmissionNetworkCore,
) -> tuple[chex.Array, chex.Array]:
    """Validate and return transmission voltage and line-flow scales."""
    voltage_scale = require_normal_float32(
        (transmission.v_max - transmission.v_min) / 2.0 * env.episode_length,
        "transmission voltage constraint normalisation",
    )
    line_scale = require_normal_float32(
        (env.episode_length if transmission.line_constraint == "current"
         else max(transmission.line_mva_limit * env.episode_length, 1.0e-6)),
        "transmission line constraint normalisation",
    )
    try:
        one_sided_voltage_margin_bound = _float32_reduction_bound(
            np.asarray(
                [
                    env.network_numeric_bounds.voltage_abs_pu,
                    max(abs(transmission.v_min), abs(transmission.v_max)),
                ],
                dtype=np.float32,
            ),
            "Maximum one-sided transmission voltage margin",
        )
        voltage_margin_bound = _float32_reduction_bound(
            np.asarray(
                [
                    one_sided_voltage_margin_bound,
                    one_sided_voltage_margin_bound,
                ],
                dtype=np.float32,
            ),
            "Maximum two-sided transmission voltage violation",
        )
        line_margin_bound = _float32_reduction_bound(
            np.asarray(
                [
                    env.network_numeric_bounds.line_flow_abs_MVA,
                    transmission.line_mva_limit,
                ],
                dtype=np.float32,
            ),
            "Maximum transmission line-flow margin",
        )
        _float32_division_upper_bound(
            float(voltage_margin_bound),
            float(voltage_scale),
            "Maximum normalised transmission voltage margin",
        )
        if transmission.line_constraint == "current":
            minimum_limit = float(np.min(np.asarray(transmission.line_current_limits_A)))
            _float32_division_upper_bound(
                float(env.network_numeric_bounds.line_current_abs_A),
                minimum_limit,
                "Maximum transmission relative current loading",
            )
        if transmission.line_mva_limit > 0.0:
            _float32_division_upper_bound(
                float(line_margin_bound),
                float(line_scale),
                "Maximum normalised transmission line-flow margin",
            )
    except ValueError as exc:
        raise ValueError(
            "Transmission constraints must remain finite in float32 over "
            "the network output domain; check voltage bands and line limits."
        ) from exc
    return (
        jnp.asarray(voltage_scale, dtype=jnp.float32),
        jnp.asarray(line_scale, dtype=jnp.float32),
    )


def validate_coupled_step(
    env: GridEnv,
    network_step: NetworkStep,
    network: TransmissionDistributionNetwork,
) -> ValidatedCoupledStep:
    """Validate typed feeder/transmission measurements and solver domains."""
    from ..networks.transmission_distribution import (
        TransmissionDistributionMeasurements,
        TransmissionMeasurements,
    )

    measurements = network_step.measurements
    if not isinstance(measurements, TransmissionDistributionMeasurements):
        raise TypeError(
            "TransDistNet default logic requires "
            "TransmissionDistributionMeasurements."
        )
    if not isinstance(measurements.distribution_status, SolverStatus):
        raise TypeError(
            "TransmissionDistributionMeasurements.distribution_status "
            "must be SolverStatus."
        )
    if not isinstance(measurements.transmission_status, SolverStatus):
        raise TypeError(
            "TransmissionDistributionMeasurements.transmission_status "
            "must be SolverStatus."
        )

    distribution_step = network_step.replace(
        measurements=measurements.distribution,
        status=measurements.distribution_status,
    )
    phase_offset = 0
    energised_indices = []
    for distribution in network.distributions:
        energised_indices.append(distribution.feeder.energised_phase_indices + phase_offset)
        phase_offset += int(distribution.feeder.base_sl.shape[0])
    feeder = validate_feeder_measurements(
        env, distribution_step,
        num_phases=phase_offset,
        num_lines=sum(
            int(distribution.feeder.pf_model.line_Yseries.shape[0])
            for distribution in network.distributions
        ),
        energised_phase_indices=jnp.concatenate(energised_indices),
    )

    transmission_measurements = measurements.transmission
    if not isinstance(transmission_measurements, TransmissionMeasurements):
        raise TypeError(
            "TransmissionDistributionMeasurements.transmission must be "
            "TransmissionMeasurements."
        )
    transmission = network.transmission
    num_buses = int(transmission.p_inj_base.shape[0])
    num_lines = int(transmission.branch_from.shape[0])
    env_validation.require_float32_shape(
        transmission_measurements.bus_voltage_pu,
        "transmission bus_voltage_pu",
        (num_buses,),
    )
    env_validation.require_float32_shape(
        transmission_measurements.bus_angle_rad,
        "transmission bus_angle_rad",
        (num_buses,),
    )
    env_validation.require_float32_shape(
        transmission_measurements.line_flow_MVA,
        "transmission line_flow_MVA",
        (num_lines,),
    )
    transmission_domain_valid = jnp.logical_and(
        jnp.all(
            jnp.abs(transmission_measurements.bus_voltage_pu)
            <= env.network_numeric_bounds.voltage_abs_pu
        ),
        jnp.all(
            jnp.abs(transmission_measurements.line_flow_MVA)
            <= env.network_numeric_bounds.line_flow_abs_MVA
        ),
    )
    if transmission.line_constraint == "current":
        env_validation.require_float32_shape(
            transmission_measurements.line_current_A, "transmission line_current_A", (num_lines, 2)
        )
        transmission_domain_valid &= jnp.all(
            jnp.abs(transmission_measurements.line_current_A)
            <= env.network_numeric_bounds.line_current_abs_A
        )
    distribution_status = feeder.network_step.status
    transmission_status = measurements.transmission_status.replace(
        converged=jnp.logical_and(
            measurements.transmission_status.converged,
            transmission_domain_valid,
        )
    )
    measurements = measurements.replace(
        distribution_status=distribution_status,
        transmission_status=transmission_status,
    )
    return ValidatedCoupledStep(
        network_step=network_step.replace(measurements=measurements),
        feeder=feeder,
        transmission_measurements=transmission_measurements,
        distribution_status=distribution_status,
        transmission_status=transmission_status,
    )
