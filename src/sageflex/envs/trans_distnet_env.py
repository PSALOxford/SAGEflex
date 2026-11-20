"""Hierarchical transmission + distribution environment.

The distribution feeder is treated as a PV bus in the transmission network:
only the feeder slack real power is injected into the transmission PF, while
transmission-side Q at the connection bus is solved by the NR system.

This environment is a **sibling** of
:class:`~sageflex.envs.distnet_env.DistNetEnv`, not a subclass. Shared feeder
validation lives in :mod:`sageflex.env_tools`; the coupled scientific
equations remain visible here.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement
from sageflex.env_tools.feeder import (
    phase_voltage_ranges,
    validate_feeder_measurements,
    resolve_distribution_parameters,
    voltage_constraint_scale,
)
from sageflex.networks.api import validate_network_power
from sageflex.networks.implicit import (
    DEFAULT_NATIVE_ADJOINT_REGULARIZATION, DEFAULT_NATIVE_ADJOINT_TOLERANCE,
)
from .grid_env import GridEnv, State
from sageflex.env_tools.telemetry import (
    TelemetryField,
)
from sageflex.networks.api import (
    NetworkBlock,
    PowerFlowOutput,
)
from sageflex.networks.feeder_config import DistributionFeeder


__all__ = ("TransDistNetEnv", "EnvironmentParameters", "DistributionFeeder", "State")


@struct.dataclass
class EnvironmentParameters:
    """Distribution and transmission limits, scales, and solver settings."""

    line_amp_limit: float = 300.0  # A; available to custom logic, not constrained
    v_min: float = 0.95  # pu; distribution lower voltage bound
    v_max: float = 1.05  # pu; distribution upper voltage bound
    feeder_base_load_scale: float = 0.2  # multiplier on fixed feeder injections
    distribution_derivative: str = struct.field(
        pytree_node=False,
        default="implicit",
    )
    distribution_power_flow: str = struct.field(
        pytree_node=False,
        default="explicit_zbus",
    )
    distribution_linear_solver: str = struct.field(
        pytree_node=False,
        default="native_bicgstab",
    )
    capacity_scale: float | None = None  # multiplier on controllable devices
    solver_failure_penalty: float = 0.0
    transmission_v_min: float = 0.94  # pu; PQ-bus lower voltage bound
    transmission_v_max: float = 1.06  # pu; PQ-bus upper voltage bound
    transmission_line_mva_limit: float | None = None  # MVA; None disables it
    transmission_line_constraint: str = struct.field(pytree_node=False, default="mva")
    # Current mode: per-branch A, optionally separate (from, to) limits.
    # None derives them from case RATE_A at nominal base kV; +inf is unrated.
    transmission_line_current_limits_A: tuple | None = struct.field(
        pytree_node=False, default=None
    )
    transmission_linear_solver: str = struct.field(
        pytree_node=False,
        default="native_gmres",
    )
    # Static native-backward settings shared by both network levels.
    native_adjoint_tolerance: float = struct.field(
        pytree_node=False, default=DEFAULT_NATIVE_ADJOINT_TOLERANCE,
    )
    native_adjoint_regularization: float = struct.field(
        pytree_node=False, default=DEFAULT_NATIVE_ADJOINT_REGULARIZATION,
    )


class TransDistNetEnv(GridEnv):
    """Distribution-first environment with one-way PV-bus embedding.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines the feeder solve
    followed by the active-power-driven AC transmission solve.
    """

    @classmethod
    def network_profile_requirements(
        cls, config: Any
    ) -> tuple[ProfileRequirement, ...]:
        """Declare distribution and transmission fixed-demand profiles."""
        from sageflex.networks.profiles import (
            combine_distribution_requirements,
            distribution_profile_requirement,
            transmission_profile_requirement,
        )

        del cls
        case_name = config.environment_options.get("transmission_case", "case14")
        connection_bus = config.environment_options.get(
            "transmission_connection_bus", 10
        )
        feeders = config.environment_options.get("distribution_feeders")
        if feeders is not None:
            requirements = (
                combine_distribution_requirements(
                    tuple(
                        distribution_profile_requirement(feeder.network_name)
                        for feeder in feeders
                    ),
                    tuple(feeder.name for feeder in feeders),
                ),
                transmission_profile_requirement(
                    case_name, tuple(feeder.transmission_bus for feeder in feeders)
                ),
            )
        else:
            requirements = (
                distribution_profile_requirement(config.network_name),
                transmission_profile_requirement(case_name, connection_bus),
            )
        return tuple(
            requirement for requirement in requirements if requirement is not None
        )

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        data_split: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        environment_parameters: EnvironmentParameters = EnvironmentParameters(),
        action_type: str = "continuous",
        discrete_action_bins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        transmission_case: str = "case14",
        transmission_connection_bus: int = 10,
        transmission_max_iterations: int = 100,
        transmission_power_scale: float | None = None,
        transmission_tolerance: float = 1e-5,
        distribution_feeders: tuple[DistributionFeeder, ...] | None = None,
        network: NetworkBlock | None = None,
    ):
        """Build the grouped device layout and one-way coupled network."""
        self.distribution_feeders = distribution_feeders
        if distribution_feeders is not None and transmission_power_scale is not None:
            raise ValueError(
                "Set power_scale on each DistributionFeeder, not transmission_power_scale."
            )
        from sageflex.networks.linear_solvers import (
            TRANSMISSION_LINEAR_SOLVERS,
            require_sparse_linear_solver,
        )

        line_limit = environment_parameters.transmission_line_mva_limit
        environment_parameters = environment_parameters.replace(
            transmission_v_min=float(
                np.float32(float(environment_parameters.transmission_v_min))
            ),
            transmission_v_max=float(
                np.float32(float(environment_parameters.transmission_v_max))
            ),
            transmission_line_mva_limit=(
                None if line_limit is None else float(np.float32(float(line_limit)))
            ),
            transmission_linear_solver=require_sparse_linear_solver(
                environment_parameters.transmission_linear_solver,
                "transmission_linear_solver",
                TRANSMISSION_LINEAR_SOLVERS,
            ),
        )
        self.transmission_case = transmission_case
        self.transmission_connection_bus = int(transmission_connection_bus)
        self.transmission_max_iterations = int(transmission_max_iterations)
        self.transmission_power_scale = (
            None
            if transmission_power_scale is None
            else float(np.float32(float(transmission_power_scale)))
        )
        self.transmission_tolerance = float(np.float32(float(transmission_tolerance)))
        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            data_split=data_split,
            network_seed=network_seed,
            network_name=network_name,
            environment_parameters=environment_parameters,
            action_type=action_type,
            discrete_action_bins=discrete_action_bins,
            episode_provider=episode_provider,
            network=network,
        )
        network = self.network
        self.transmission_connection_bus = network.transmission.connection_bus
        self.transmission_max_iterations = network.transmission_max_iterations
        self.transmission_tolerance = network.transmission_tolerance
        # Runtime voltage arrays flatten all feeders. Config placements remain
        # feeder-local so the resolved agent configs can build the same grid.
        for distribution, agent_indices in zip(
            network.distributions,
            network.meter_indices,
            strict=True,
        ):
            for agent_index, local_bus in zip(
                agent_indices,
                distribution.meter_to_bus,
                strict=True,
            ):
                for device in self.agent_configs[int(agent_index)]["devices"]:
                    device["net_index"] = int(local_bus)

    def _resolve_environment_parameters(
        self,
        environment_parameters: EnvironmentParameters,
        network_name: str,
    ) -> EnvironmentParameters:
        """Resolve static feeder parameters before device construction."""
        return resolve_distribution_parameters(
            self, environment_parameters, network_name
        )

    # Network construction -------------------------------------------------
    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        environment_parameters: EnvironmentParameters,
        network: NetworkBlock | None,
    ) -> None:
        """Build the coupled grid and its three continuous constraints."""
        from sageflex.networks.transmission_distribution import (
            TransmissionDistributionNetwork,
        )

        current_mode = environment_parameters.transmission_line_constraint == "current"
        self.transmission_line_constraint_name = (
            "transmission_current" if current_mode else "transmission_lineflow"
        )
        self.transmission_line_raw_name = (
            "transmission_current_A" if current_mode else "transmission_lineflow_mva"
        )
        self.global_constraint_names = [
            "distribution_voltage",
            "transmission_voltage",
            self.transmission_line_constraint_name,
        ]
        self.global_constraint_raw_names = {
            "distribution_voltage": "distribution_voltage_pu",
            "transmission_voltage": "transmission_voltage_pu",
            self.transmission_line_constraint_name: self.transmission_line_raw_name,
        }
        if network is None:
            from sageflex.env_tools.feeder import build_coupled_network

            network = build_coupled_network(
                distribution_kwargs={
                    "network_name": network_name,
                    "num_meters": self.num_agents,
                    "seed": network_seed,
                    "v_min": environment_parameters.v_min,
                    "v_max": environment_parameters.v_max,
                    "i_limit": environment_parameters.line_amp_limit,
                    "feeder_base_load_scale": (
                        environment_parameters.feeder_base_load_scale
                    ),
                    "meter_to_bus": self.meter_bus_indices,
                    "distribution_derivative": (
                        environment_parameters.distribution_derivative
                    ),
                    "distribution_power_flow": (
                        environment_parameters.distribution_power_flow
                    ),
                    "distribution_linear_solver": (
                        environment_parameters.distribution_linear_solver
                    ),
                },
                transmission_case=self.transmission_case,
                transmission_connection_bus=self.transmission_connection_bus,
                transmission_max_iterations=self.transmission_max_iterations,
                transmission_power_scale=self.transmission_power_scale,
                transmission_v_min=environment_parameters.transmission_v_min,
                transmission_v_max=environment_parameters.transmission_v_max,
                transmission_line_mva_limit=(
                    environment_parameters.transmission_line_mva_limit
                ),
                transmission_tolerance=self.transmission_tolerance,
                transmission_linear_solver=(
                    environment_parameters.transmission_linear_solver
                ),
                native_adjoint_tolerance=environment_parameters.native_adjoint_tolerance,
                native_adjoint_regularization=environment_parameters.native_adjoint_regularization,
                distribution_feeders=self.distribution_feeders,
                agent_names=tuple(self.agents),
                transmission_line_constraint=environment_parameters.transmission_line_constraint,
                transmission_line_current_limits_A=environment_parameters.transmission_line_current_limits_A,
            )
        coupled_grid = network
        self.set_network(coupled_grid)
        self.distribution_voltage_normalisation = jnp.stack(
            [
                voltage_constraint_scale(self, block)
                for block in coupled_grid.distributions
            ]
        )
        transmission = coupled_grid.transmission
        self.transmission_voltage_normalisation = jnp.asarray(
            np.float32(
                float(
                    (transmission.v_max - transmission.v_min)
                    / 2.0
                    * self.episode_length
                )
            ),
            dtype=jnp.float32,
        )
        self.transmission_line_normalisation = jnp.asarray(
            np.float32(
                float(
                    self.episode_length
                    if transmission.line_constraint == "current"
                    else max(transmission.line_mva_limit * self.episode_length, 1e-06)
                )
            ),
            dtype=jnp.float32,
        )

    # Measurements -> RL signals ------------------------------------------
    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
        """Solve the network and update its state fields; do not advance time.

        Return the updated environment state, physical PowerFlowOutput, and float32
        device voltages of shape (num_devices,) used by get_obs.
        """
        power_flow_output = self.network.solve_pf(
            meter_p_kW,
            meter_q_kVAr,
            solver_state=state.network_state,
            fixed_demand_scale=state.profile_values["distribution_demand"]["demand"],
            **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
            transmission_demand_scale=(
                state.profile_values["transmission_demand"]["demand"]
                if self.network.transmission.fixed_demand_indices.shape[0]
                else None
            ),
        )
        power_flow_output = validate_network_power(power_flow_output, self.network_numeric_bounds)
        measurements = power_flow_output.measurements

        distribution_power_flow_output = power_flow_output.replace(
            measurements=measurements.distribution,
            status=measurements.distribution_status,
        )
        distribution_power_flow_output = validate_feeder_measurements(
            self,
            distribution_power_flow_output,
        )

        transmission_measurements = measurements.transmission

        transmission = self.network.transmission
        transmission_domain_valid = jnp.logical_and(
            jnp.all(
                jnp.abs(transmission_measurements.bus_voltage_pu)
                <= self.network_numeric_bounds.voltage_abs_pu
            ),
            jnp.all(
                jnp.abs(transmission_measurements.line_flow_MVA)
                <= self.network_numeric_bounds.line_flow_abs_MVA
            ),
        )
        if transmission.line_constraint == "current":
            transmission_domain_valid &= jnp.all(
                jnp.abs(transmission_measurements.line_current_A)
                <= self.network_numeric_bounds.line_current_abs_A
            )
        distribution_status = distribution_power_flow_output.status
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
        overall_converged = jnp.all(
            jnp.stack(
                (
                    power_flow_output.status.converged,
                    distribution_status.converged,
                    transmission_status.converged,
                )
            )
        )
        power_flow_output = power_flow_output.replace(
            measurements=measurements,
            status=power_flow_output.status.replace(converged=overall_converged),
        )
        feeder_measurements = power_flow_output.measurements.distribution
        phase_offset = 0
        energised_indices = []
        phase_ids = []
        for distribution in self.network.distributions:
            feeder = distribution.feeder
            energised_indices.append(feeder.energised_phase_indices + phase_offset)
            phase_ids.append(feeder.phase_ids)
            phase_offset += int(feeder.base_sl.shape[0])
        phase_a, phase_b, phase_c = phase_voltage_ranges(
            feeder_measurements.bus_voltage_pu, jnp.concatenate(energised_indices),
            jnp.concatenate(phase_ids),
        )

        next_state = state.replace(
            network_state=power_flow_output.solver_state,
            substation_p_kW=power_flow_output.substation_p_kW,
            v_min_A=phase_a[0],
            v_max_A=phase_a[1],
            v_min_B=phase_b[0],
            v_max_B=phase_b[1],
            v_min_C=phase_c[0],
            v_max_C=phase_c[1],
            max_line_loading=jnp.max(feeder_measurements.line_current_A).astype(
                jnp.float32
            ),
        )
        voltage_observation = feeder_measurements.meter_voltage_pu[
            self.device_to_agent
        ].astype(jnp.float32)
        return next_state, power_flow_output, voltage_observation

    def constraints(
        self,
        previous_state,
        actions,
        device_output,
        agent_metrics,
        power_flow_output,
        next_state,
    ):
        """Return device constraints and this network's physical violations."""
        device_constraints = super().constraints(
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        )
        feeder_measurements = power_flow_output.measurements.distribution
        feeder_lower_margins, feeder_upper_margins = [], []
        phase_offset = 0
        for block in self.network.distributions:
            distribution = block.feeder
            voltage = feeder_measurements.bus_voltage_pu[
                distribution.energised_phase_indices + phase_offset
            ]
            minimum_voltage, maximum_voltage = jnp.min(voltage), jnp.max(voltage)
            feeder_lower_margins.append(distribution.v_min - minimum_voltage)
            feeder_upper_margins.append(maximum_voltage - distribution.v_max)
            phase_offset += int(distribution.base_sl.shape[0])
        lower_margins = jnp.stack(feeder_lower_margins)
        upper_margins = jnp.stack(feeder_upper_margins)
        # Keep simultaneous under/over-voltage even when they occur on
        # different feeders. Each feeder's own band defines its learner scale.
        (
            distribution_voltage_violation,
            distribution_voltage_margin,
        ) = self._two_sided_constraint(jnp.max(lower_margins), jnp.max(upper_margins))
        (
            normalised_distribution_voltage_violation,
            normalised_distribution_voltage_margin,
        ) = self._two_sided_constraint(
            jnp.max(lower_margins / self.distribution_voltage_normalisation),
            jnp.max(upper_margins / self.distribution_voltage_normalisation),
        )

        transmission = self.network.transmission
        transmission_measurements = power_flow_output.measurements.transmission
        constraint_voltage = transmission_measurements.bus_voltage_pu[
            transmission.voltage_constraint_indices
        ]
        transmission_lower_margin = jnp.max(transmission.v_min - constraint_voltage)
        transmission_upper_margin = jnp.max(constraint_voltage - transmission.v_max)
        (
            transmission_voltage_violation,
            transmission_voltage_margin,
        ) = self._two_sided_constraint(
            transmission_lower_margin,
            transmission_upper_margin,
        )
        transmission_voltage_scale = self.transmission_voltage_normalisation

        max_line_mva = jnp.max(transmission_measurements.line_flow_MVA)
        transmission_line_scale = self.transmission_line_normalisation
        if transmission.line_constraint == "current":
            current = transmission_measurements.line_current_A
            limits = transmission.line_current_limits_A
            loading = current / limits
            # The worst end of the worst branch determines the global signal.
            # Dividing by the horizon gives mean relative overload per episode.
            line_flow_margin = jnp.max(loading - 1.0)
            line_flow_violation = jax.nn.relu(line_flow_margin)
            raw_line_margin = jnp.max(current - limits)
            raw_line_violation = jax.nn.relu(raw_line_margin)
            line_enabled = True
        else:
            # Apparent-power mode uses MVA for both the margin and raw signal.
            line_flow_margin = max_line_mva - transmission.line_mva_limit
            line_enabled = transmission.line_mva_limit > 0.0
            line_flow_violation = jnp.where(
                line_enabled,
                jax.nn.relu(line_flow_margin),
                0.0,
            ).astype(jnp.float32)
            line_flow_margin = jnp.where(
                line_enabled,
                line_flow_margin,
                0.0,
            ).astype(jnp.float32)
            raw_line_margin = line_flow_margin
            raw_line_violation = line_flow_violation

        return device_constraints.replace(
            normalised_global_violations={
                "distribution_voltage": (
                    normalised_distribution_voltage_violation
                ).astype(jnp.float32),
                "transmission_voltage": (
                    transmission_voltage_violation / transmission_voltage_scale
                ).astype(jnp.float32),
                self.transmission_line_constraint_name: (
                    line_flow_violation / transmission_line_scale
                ).astype(jnp.float32),
            },
            raw_global_violations={
                "distribution_voltage_pu": (
                    distribution_voltage_violation.astype(jnp.float32)
                ),
                "transmission_voltage_pu": (
                    transmission_voltage_violation.astype(jnp.float32)
                ),
                self.transmission_line_raw_name: raw_line_violation,
            },
            normalised_global_margins={
                "distribution_voltage": (normalised_distribution_voltage_margin).astype(
                    jnp.float32
                ),
                "transmission_voltage": (
                    transmission_voltage_margin / transmission_voltage_scale
                ).astype(jnp.float32),
                self.transmission_line_constraint_name: (
                    line_flow_margin / transmission_line_scale
                ).astype(jnp.float32),
            },
            raw_global_margins={
                "distribution_voltage_pu": (
                    distribution_voltage_margin.astype(jnp.float32)
                ),
                "transmission_voltage_pu": (
                    transmission_voltage_margin.astype(jnp.float32)
                ),
                self.transmission_line_raw_name: raw_line_margin,
            },
            global_applicability={
                "distribution_voltage": (
                    power_flow_output.measurements.distribution_status.converged
                ),
                "transmission_voltage": power_flow_output.measurements.transmission_status.converged,
                self.transmission_line_constraint_name: jnp.asarray(
                    jnp.logical_and(
                        line_enabled,
                        power_flow_output.measurements.transmission_status.converged,
                    ),
                    dtype=jnp.bool_,
                ),
            },
        )

    def network_telemetry(self, power_flow_output: PowerFlowOutput):
        """Report the completed physical solve without recomputing constraints."""
        measurements = power_flow_output.measurements
        feeder_min, feeder_max = [], []
        phase_offset = 0
        for block in self.network.distributions:
            distribution = block.feeder
            voltage = measurements.distribution.bus_voltage_pu[
                distribution.energised_phase_indices + phase_offset
            ]
            feeder_min.append(jnp.min(voltage))
            feeder_max.append(jnp.max(voltage))
            phase_offset += int(distribution.base_sl.shape[0])

        transmission = self.network.transmission
        transmission_measurements = measurements.transmission
        constraint_voltage = transmission_measurements.bus_voltage_pu[
            transmission.voltage_constraint_indices
        ]
        current_telemetry = {}
        if transmission.line_constraint == "current":
            current = transmission_measurements.line_current_A
            current_telemetry = {
                "transmission_line_current_A": current,
                "transmission_line_loading": current
                / transmission.line_current_limits_A,
            }
        return {
            **current_telemetry,
            "feeder_p_kW": measurements.feeder_p_kW,
            "feeder_converged": measurements.feeder_status.converged,
            "feeder_voltage_min_pu": jnp.stack(feeder_min),
            "feeder_voltage_max_pu": jnp.stack(feeder_max),
            "distribution_slack_p_kW": power_flow_output.substation_p_kW,
            "distribution_power_flow_converged": measurements.distribution_status.converged,
            "distribution_power_flow_residual": measurements.distribution_status.residual,
            "distribution_power_flow_iterations": measurements.distribution_status.iterations,
            "transmission_solver_converged": measurements.transmission_status.converged,
            "transmission_solver_residual": measurements.transmission_status.residual,
            "transmission_solver_iterations": measurements.transmission_status.iterations,
            "transmission_lineflow_actual_MVA": jnp.max(
                transmission_measurements.line_flow_MVA
            ),
            "transmission_constraint_voltage_min_pu": jnp.asarray(
                jnp.min(constraint_voltage), dtype=jnp.float32
            ),
            "transmission_constraint_voltage_max_pu": jnp.asarray(
                jnp.max(constraint_voltage), dtype=jnp.float32
            ),
        }

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Declare transmission diagnostics kept out of training TimeSteps."""
        current_fields = ()
        if self.network.transmission.line_constraint == "current":
            shape = (int(self.network.transmission.branch_from.shape[0]), 2)
            current_fields = (
                TelemetryField("transmission_line_current_A", shape, "A"),
                TelemetryField("transmission_line_loading", shape, "ratio"),
            )
        feeder_shape = (len(self.network.distributions),)
        return (
            *current_fields,
            TelemetryField("feeder_p_kW", feeder_shape, "kW"),
            TelemetryField("feeder_converged", feeder_shape, "bool", "bool"),
            TelemetryField("feeder_voltage_min_pu", feeder_shape, "pu"),
            TelemetryField("feeder_voltage_max_pu", feeder_shape, "pu"),
            TelemetryField("distribution_slack_p_kW", (), "kW"),
            TelemetryField("distribution_power_flow_converged", (), "bool", "bool"),
            TelemetryField("distribution_power_flow_residual", (), "solver residual"),
            TelemetryField("distribution_power_flow_iterations", (), "count", "int32"),
            TelemetryField("transmission_solver_converged", (), "bool", "bool"),
            TelemetryField("transmission_solver_residual", (), "solver residual"),
            TelemetryField("transmission_solver_iterations", (), "count", "int32"),
            TelemetryField("transmission_lineflow_actual_MVA", (), "MVA"),
            TelemetryField("transmission_constraint_voltage_min_pu", (), "pu"),
            TelemetryField("transmission_constraint_voltage_max_pu", (), "pu"),
        )
