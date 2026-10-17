"""Shared feeder configuration, voltage reductions and solver status."""

from __future__ import annotations


from typing import TYPE_CHECKING, Any

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.networks.api import NetworkStep


if TYPE_CHECKING:  # pragma: no cover - typing only
    from sageflex.envs.grid_env import GridEnv
    from sageflex.networks.distribution import (
        DistributionNetwork,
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
        device_group = "1000_plus" if num_controllable_devices >= 1000 else "default"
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
        capacity_scale=float(np.float32(float(capacity_scale)))
    )


def resolve_distribution_parameters(
    env: GridEnv,
    environment_parameters: Any,
    network_name: str,
) -> Any:
    """Validate and resolve distribution parameters before device build."""
    from sageflex.networks.distribution import (
        require_distribution_solver_configuration,
    )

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
        solver_failure_penalty=float(
            np.float32(float(environment_parameters.solver_failure_penalty))
        ),
        v_min=float(np.float32(float(environment_parameters.v_min))),
        v_max=float(np.float32(float(environment_parameters.v_max))),
        line_amp_limit=float(np.float32(float(environment_parameters.line_amp_limit))),
        feeder_base_load_scale=float(
            np.float32(float(environment_parameters.feeder_base_load_scale))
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


def voltage_constraint_scale(
    env: GridEnv,
    network: DistributionNetwork,
) -> chex.Array:
    """Return the finite float32 scale used by the feeder voltage constraint."""
    network = network.feeder
    normalisation = np.float32(
        float((network.v_max - network.v_min) / 2.0 * env.episode_length)
    )
    return jnp.asarray(normalisation, dtype=jnp.float32)


def phase_voltage_ranges(bus_voltage_pu, energised_phase_indices):
    """Return (minimum, maximum) pu voltage for phases A, B and C.

    Ignore absent phases with the same NaN reductions used by the feeder model.
    """
    voltage_pu = bus_voltage_pu[energised_phase_indices]
    ranges = []
    for phase in (0, 1, 2):
        phase_voltage = jnp.where(
            energised_phase_indices % 3 == phase, voltage_pu, jnp.nan
        )
        ranges.append(
            (
                jnp.nanmin(phase_voltage).astype(jnp.float32),
                jnp.nanmax(phase_voltage).astype(jnp.float32),
            )
        )
    return tuple(ranges)


def validate_feeder_measurements(
    env: GridEnv,
    network_step: NetworkStep,
) -> NetworkStep:
    """Check one feeder or the exact concatenation of several feeders."""
    measurements = network_step.measurements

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
    return network_step
