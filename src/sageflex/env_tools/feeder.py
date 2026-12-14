"""Shared feeder configuration, voltage reductions and solver status."""

from __future__ import annotations


from typing import TYPE_CHECKING, Any

import chex
import jax.numpy as jnp
import numpy as np

from sageflex.networks.api import PowerFlowOutput


if TYPE_CHECKING:  # pragma: no cover - typing only
    from sageflex.envs.grid_env import GridEnv
    from sageflex.networks.distribution import (
        DistributionNetwork,
    )
    from sageflex.networks.feeder_config import DistributionFeeder
    from sageflex.networks.transmission_distribution import (
        TransmissionDistributionNetwork,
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


def phase_voltage_ranges(bus_voltage_pu, energised_phase_indices, phase_ids):
    """Return (minimum, maximum) pu voltage for phases A, B and C.

    Use the feeder's explicit primary-phase labels, including compact service
    conductors. Ignore absent phases with the same NaN reductions as before.
    """
    voltage_pu = bus_voltage_pu[energised_phase_indices]
    ranges = []
    for phase in (0, 1, 2):
        phase_voltage = jnp.where(
            phase_ids[energised_phase_indices] == phase, voltage_pu, jnp.nan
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
    power_flow_output: PowerFlowOutput,
) -> PowerFlowOutput:
    """Check one feeder or the exact concatenation of several feeders."""
    measurements = power_flow_output.measurements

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
    power_flow_output = power_flow_output.replace(
        status=power_flow_output.status.replace(
            converged=jnp.logical_and(
                power_flow_output.status.converged,
                measurement_domain_valid,
            )
        )
    )
    return power_flow_output


def build_distribution_feeders(
    distribution_kwargs, distribution_feeders, agent_names, *, legacy_single=False
):
    """Yield each feeder and its meter rows in the global agent order."""
    from sageflex.networks.distribution import DistributionNetwork

    solver_models = {}
    feeder_seed = distribution_kwargs["seed"]
    for definition in distribution_feeders:
        indices = (
            tuple(range(distribution_kwargs["num_meters"]))
            if legacy_single
            else tuple(agent_names.index(name) for name in definition.agents)
        )
        kwargs = {
            **distribution_kwargs,
            "network_name": definition.network_name,
            "num_meters": len(indices),
            "seed": feeder_seed,
            "meter_to_bus": [distribution_kwargs["meter_to_bus"][i] for i in indices],
        }
        distribution = DistributionNetwork.create(**kwargs)
        # Validate the original seed unchanged; wrap only derived seeds
        # so a valid uint32 seed also works with multiple feeders.
        feeder_seed = (int(feeder_seed) + 1) % (2**32)
        # These feeders were built with the same numerical configuration.
        model = solver_models.setdefault(
            definition.network_name, distribution.feeder.pf_model
        )
        distribution = distribution.replace(
            feeder=distribution.feeder.replace(pf_model=model)
        )
        yield distribution, indices


def build_coupled_network(
    *,
    distribution_kwargs: dict,
    transmission_case: str,
    transmission_connection_bus: int,
    transmission_max_iterations: int,
    transmission_power_scale: float | None,
    transmission_v_min: float,
    transmission_v_max: float,
    transmission_line_mva_limit: float | None,
    transmission_tolerance: float,
    native_adjoint_tolerance: float,
    native_adjoint_regularization: float,
    transmission_linear_solver: str = "native_lu",
    distribution_feeders: tuple[DistributionFeeder, ...] | None = None,
    agent_names: tuple[str, ...] = (),
    transmission_line_constraint: str = "mva",
    transmission_line_current_limits_A: tuple | None = None,
) -> "TransmissionDistributionNetwork":
    """Resolve environment agent names to physical feeder ports on the host."""
    from sageflex.networks.feeder_config import DistributionFeeder
    from sageflex.networks.transmission import TransmissionNetwork
    from sageflex.networks.transmission_distribution import (
        TransmissionDistributionNetwork,
    )

    transmission_connection_bus = int(transmission_connection_bus)
    transmission_max_iterations = int(transmission_max_iterations)
    transmission_tolerance = float(np.float32(float(transmission_tolerance)))
    if transmission_power_scale is not None:
        transmission_power_scale = float(np.float32(float(transmission_power_scale)))
    transmission_v_min, transmission_v_max = (
        float(np.float32(float(transmission_v_min))),
        float(np.float32(float(transmission_v_max))),
    )
    if transmission_line_mva_limit is not None:
        transmission_line_mva_limit = float(
            np.float32(float(transmission_line_mva_limit))
        )
    legacy_single = distribution_feeders is None
    if legacy_single:
        distribution_feeders = (
            DistributionFeeder(
                name="distribution",
                agents=agent_names,
                transmission_bus=transmission_connection_bus,
                network_name=distribution_kwargs["network_name"],
                power_scale=transmission_power_scale,
            ),
        )
    else:
        names = [feeder.name for feeder in distribution_feeders]
        assigned = [agent for feeder in distribution_feeders for agent in feeder.agents]
        if (
            not names
            or any(not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(
                "distribution_feeders must have non-empty, distinct names."
            )
        if sorted(assigned) != sorted(agent_names) or any(
            not feeder.agents for feeder in distribution_feeders
        ):
            raise ValueError(
                "distribution_feeders must assign each configured agent exactly once."
            )
    distributions, meter_indices, baselines = [], [], []
    feeder_options = dict(
        distribution_kwargs,
        native_adjoint_tolerance=native_adjoint_tolerance,
        native_adjoint_regularization=native_adjoint_regularization,
    )
    for distribution, indices in build_distribution_feeders(
        feeder_options, distribution_feeders, agent_names, legacy_single=legacy_single
    ):
        distributions.append(distribution)
        meter_indices.append(jnp.asarray(indices, dtype=jnp.int32))
        zero_power = jnp.zeros((len(indices),), dtype=jnp.float32)
        baseline = distribution.solve_pf(zero_power, zero_power)
        baselines.append(float(baseline.substation_p_kW) / 1000.0)
    # With no explicit transmission scale, this scaled feeder baseline
    # calibrates the coupling gain used by the transmission core.
    transmission = TransmissionNetwork.create(
        case_name=transmission_case,
        connection_bus=(
            transmission_connection_bus
            if legacy_single
            else tuple(feeder.transmission_bus for feeder in distribution_feeders)
        ),
        distribution_base_p_mw=tuple(baselines),
        distribution_power_scale=tuple(
            feeder.power_scale for feeder in distribution_feeders
        ),
        v_min=transmission_v_min,
        v_max=transmission_v_max,
        line_mva_limit=transmission_line_mva_limit,
        transmission_linear_solver=transmission_linear_solver,
        native_adjoint_tolerance=native_adjoint_tolerance,
        native_adjoint_regularization=native_adjoint_regularization,
        line_constraint=transmission_line_constraint,
        line_current_limits_A=transmission_line_current_limits_A,
    )
    return TransmissionDistributionNetwork.create(
        distributions=tuple(distributions),
        transmission=transmission,
        meter_indices=tuple(meter_indices),
        feeder_names=(
            None
            if legacy_single
            else tuple(feeder.name for feeder in distribution_feeders)
        ),
        transmission_max_iterations=transmission_max_iterations,
        transmission_tolerance=transmission_tolerance,
    )
