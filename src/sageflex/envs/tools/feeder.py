"""Build-time checks and typed measurement support for feeder environments.

The scientific state, observation, and constraint equations stay in the
concrete environment modules. This file owns repeated parameter validation,
float32 bounds, and typed feeder measurement checks.
"""

from __future__ import annotations

from sageflex.envs.tools import env_validation

from typing import TYPE_CHECKING, Any, NamedTuple

import chex
import jax.numpy as jnp
import numpy as np

from ..networks.api import NetworkStep
from .grid_validation import validate_grid_parameters
from .network_validation import (
    require_non_negative_float,
    require_normal_float32,
    require_positive_float,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)


if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..grid_env import GridEnv
    from ..networks.distribution import (
        DistributionNetwork,
        DistributionMeasurements,
    )


AUTO_CAPACITY_SCALERS = {
    ("ieee13", 0.97, "default"): 60,
    ("ieee13", 0.95, "default"): 80,
    ("eulv_reduced", 0.97, "default"): 0.40,
    ("eulv_reduced", 0.95, "default"): 0.60,
    ("eulv_reduced", 0.95, "1000_plus"): 0.09,
    ("ieee123", 0.95, "default"): 15,
    ("ieee123", 0.95, "1000_plus"): 1.5,
}


def resolve_capacity_scale(
    environment_parameters: Any,
    network_name: str,
    num_controllable_devices: int,
) -> Any:
    """Select a tested feeder scale unless the config provides one."""
    capacity_scale = environment_parameters.capacity_scale
    if capacity_scale is None:
        voltage_key = round(float(environment_parameters.v_min), 2)
        device_group = (
            "1000_plus" if num_controllable_devices >= 1000 else "default"
        )
        capacity_scale = AUTO_CAPACITY_SCALERS.get(
            (network_name, voltage_key, device_group)
        )
        if capacity_scale is None:
            capacity_scale = AUTO_CAPACITY_SCALERS.get(
                (network_name, voltage_key, "default")
            )
        if capacity_scale is None:
            raise ValueError(
                "No automatic capacity_scale for "
                f"network_name={network_name!r}, "
                f"v_min={float(environment_parameters.v_min):.3f}, "
                f"num_devices={num_controllable_devices}. Set "
                "EnvironmentParameters(capacity_scale=...) explicitly."
            )
    return environment_parameters.replace(
        capacity_scale=require_positive_float(
            capacity_scale,
            "capacity_scale",
        )
    )


def resolve_distribution_parameters(
    env: GridEnv,
    environment_parameters: Any,
    network_name: str,
) -> Any:
    """Validate and resolve distribution parameters before device build."""
    from ..networks.distribution import (
        require_distribution_solver_configuration,
    )

    environment_parameters = validate_grid_parameters(environment_parameters)
    (
        distribution_power_flow,
        distribution_linear_solver,
        distribution_derivative,
    ) = require_distribution_solver_configuration(
        environment_parameters.distribution_power_flow,
        environment_parameters.distribution_linear_solver,
        environment_parameters.distribution_derivative,
    )
    environment_parameters = environment_parameters.replace(
        feeder_base_load_scale=require_non_negative_float(
            environment_parameters.feeder_base_load_scale,
            "feeder_base_load_scale",
        ),
        distribution_derivative=distribution_derivative,
        distribution_power_flow=distribution_power_flow,
        distribution_linear_solver=distribution_linear_solver,
    )
    return resolve_capacity_scale(
        environment_parameters,
        network_name,
        env.num_controllable_devices,
    )


def require_distribution_network(
    network: Any,
    environment_parameters: Any,
) -> DistributionNetwork:
    """Require an injected feeder to match recorded experiment parameters."""
    from ..networks.distribution import DistributionNetwork

    if not isinstance(network, DistributionNetwork):
        raise TypeError(
            "Distribution environments require a DistributionNetwork."
        )
    if (
        network.feeder.feeder_base_load_scale
        != environment_parameters.feeder_base_load_scale
    ):
        raise ValueError(
            "Injected DistributionNetwork feeder_base_load_scale must match "
            "the environment parameters."
        )
    if (
        network.distribution_derivative
        != environment_parameters.distribution_derivative
    ):
        raise ValueError(
            "Injected DistributionNetwork distribution_derivative must match "
            "the environment parameters."
        )
    if (
        network.distribution_power_flow
        != environment_parameters.distribution_power_flow
    ):
        raise ValueError(
            "Injected DistributionNetwork distribution_power_flow must match "
            "the environment parameters."
        )
    if (
        network.distribution_linear_solver
        != environment_parameters.distribution_linear_solver
    ):
        raise ValueError(
            "Injected DistributionNetwork distribution_linear_solver must "
            "match the environment parameters."
        )
    return network


def voltage_constraint_scale(
    env: GridEnv,
    network: DistributionNetwork,
) -> chex.Array:
    """Return the finite float32 scale used by the feeder voltage constraint."""
    network = network.feeder
    normalisation = require_normal_float32(
        (network.v_max - network.v_min) / 2.0 * env.episode_length,
        "distribution voltage constraint normalisation",
    )
    try:
        voltage_bound = env.network_numeric_bounds.voltage_abs_pu
        voltage_reference = np.float32(
            max(abs(network.v_min), abs(network.v_max), 1.0)
        )
        one_sided_margin_bound = _float32_reduction_bound(
            np.asarray([voltage_bound, voltage_reference], dtype=np.float32),
            "Maximum one-sided distribution voltage margin",
        )
        margin_bound = _float32_reduction_bound(
            np.asarray(
                [one_sided_margin_bound, one_sided_margin_bound],
                dtype=np.float32,
            ),
            "Maximum two-sided distribution voltage violation",
        )
        observation_denominator = require_normal_float32(
            max((env.environment_parameters.v_max - env.environment_parameters.v_min) / 2.0, 1.0e-6),
            "distribution voltage observation normalisation",
        )
        observation_numerator = _float32_reduction_bound(
            np.asarray([voltage_bound, 1.0], dtype=np.float32),
            "Maximum distribution voltage observation numerator",
        )
        _float32_division_upper_bound(
            float(margin_bound),
            float(normalisation),
            "Maximum normalised distribution voltage margin",
        )
        _float32_division_upper_bound(
            float(observation_numerator),
            float(observation_denominator),
            "Maximum normalised distribution voltage observation",
        )
    except ValueError as exc:
        raise ValueError(
            "Distribution voltage constraints and observations must remain "
            "finite in float32 over the network output domain."
        ) from exc
    return jnp.asarray(normalisation, dtype=jnp.float32)


class ValidatedFeederStep(NamedTuple):
    """Checked physical arrays consumed by concrete environment equations."""

    network_step: NetworkStep
    measurements: DistributionMeasurements
    valid_bus_voltage_pu: chex.Array  # float32 (N_energised,)
    phase_a_voltage_pu: chex.Array
    phase_b_voltage_pu: chex.Array
    phase_c_voltage_pu: chex.Array


def validate_feeder_step(
    env: GridEnv,
    network_step: NetworkStep,
    network: DistributionNetwork,
) -> ValidatedFeederStep:
    """Validate feeder measurements and extract shared physical state."""
    feeder = network.feeder
    return validate_feeder_measurements(
        env, network_step,
        num_phases=int(feeder.base_sl.shape[0]),
        num_lines=int(feeder.pf_model.line_Yseries.shape[0]),
        energised_phase_indices=feeder.energised_phase_indices,
    )


def validate_feeder_measurements(
    env: GridEnv,
    network_step: NetworkStep,
    *,
    num_phases: int,
    num_lines: int,
    energised_phase_indices: chex.Array,
) -> ValidatedFeederStep:
    """Check one feeder or the exact concatenation of several feeders."""
    from ..networks.distribution import DistributionMeasurements

    measurements = network_step.measurements
    if not isinstance(measurements, DistributionMeasurements):
        raise TypeError(
            "Distribution feeder logic requires DistributionMeasurements."
        )
    env_validation.require_float32_shape(
        measurements.bus_voltage_pu,
        "distribution bus_voltage_pu",
        (num_phases,),
    )
    env_validation.require_float32_shape(
        measurements.line_current_A,
        "distribution line_current_A",
        (num_lines, 3),
    )
    env_validation.require_float32_shape(
        measurements.meter_voltage_pu,
        "distribution meter_voltage_pu",
        (env.num_agents,),
    )
    measurement_domain_valid = jnp.all(
        jnp.stack(
            (
                jnp.all(
                    jnp.abs(measurements.bus_voltage_pu)
                    <= env.network_numeric_bounds.voltage_abs_pu
                ),
                jnp.all(
                    jnp.abs(measurements.meter_voltage_pu)
                    <= env.network_numeric_bounds.voltage_abs_pu
                ),
                jnp.all(
                    jnp.abs(measurements.line_current_A)
                    <= env.network_numeric_bounds.line_current_abs_A
                ),
            )
        )
    )
    network_step = network_step.replace(
        status=network_step.status.replace(
            converged=jnp.logical_and(
                network_step.status.converged,
                measurement_domain_valid,
            )
        )
    )
    bus_voltage = measurements.bus_voltage_pu
    # Restrict summaries to valid phases; absent phases are ignored by NaN
    # reductions exactly as in the original feeder implementation.
    valid_bus_voltage = bus_voltage[energised_phase_indices]
    phase_a_voltage = jnp.where(
        energised_phase_indices % 3 == 0,
        valid_bus_voltage,
        jnp.nan,
    )
    phase_b_voltage = jnp.where(
        energised_phase_indices % 3 == 1,
        valid_bus_voltage,
        jnp.nan,
    )
    phase_c_voltage = jnp.where(
        energised_phase_indices % 3 == 2,
        valid_bus_voltage,
        jnp.nan,
    )
    return ValidatedFeederStep(
        network_step=network_step,
        measurements=measurements,
        valid_bus_voltage_pu=valid_bus_voltage,
        phase_a_voltage_pu=phase_a_voltage,
        phase_b_voltage_pu=phase_b_voltage,
        phase_c_voltage_pu=phase_c_voltage,
    )
