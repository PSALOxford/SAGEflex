"""Multi-agent control of devices on a three-phase distribution feeder."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement
from sageflex.env_tools.feeder import (
    resolve_distribution_parameters,
    validate_feeder_measurements,
    phase_voltage_ranges,
    voltage_constraint_scale,
)
from sageflex.networks.api import validate_network_power
from sageflex.networks.implicit import (
    DEFAULT_NATIVE_ADJOINT_REGULARIZATION, DEFAULT_NATIVE_ADJOINT_TOLERANCE,
)
from .grid_env import GridEnv, State
from sageflex.networks.api import NetworkBlock


__all__ = ("DistNetEnv", "EnvironmentParameters", "State")


@struct.dataclass
class EnvironmentParameters:
    """Feeder limits, physical scales, and solver settings."""

    line_amp_limit: float = 300.0  # A; available to custom logic, not constrained
    v_min: float = 0.95  # pu; built-in lower voltage bound
    v_max: float = 1.05  # pu; built-in upper voltage bound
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
    # Static native-backward settings; direct/unrolled and forward PF ignore them.
    native_adjoint_tolerance: float = struct.field(
        pytree_node=False, default=DEFAULT_NATIVE_ADJOINT_TOLERANCE,
    )
    native_adjoint_regularization: float = struct.field(
        pytree_node=False, default=DEFAULT_NATIVE_ADJOINT_REGULARIZATION,
    )


class DistNetEnv(GridEnv):
    """Grouped agents controlling typed devices on a distribution feeder.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines feeder physics.
    """

    @classmethod
    def network_profile_requirements(
        cls, config: Any
    ) -> tuple[ProfileRequirement, ...]:
        """Declare the configured feeder's fixed-demand profile group."""
        from sageflex.networks.profiles import distribution_profile_requirement

        del cls
        return (distribution_profile_requirement(config.network_name),)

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
        network: NetworkBlock | None = None,
    ):
        """Build the grouped device layout, typed batches, and feeder."""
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
        """Build the feeder and its voltage constraint."""
        from sageflex.networks.distribution import DistributionNetwork

        self.global_constraint_names = ["voltage"]
        self.global_constraint_raw_names = {
            "voltage": "voltage_pu",
        }
        if network is None:
            network = DistributionNetwork.create(
                network_name=network_name,
                num_meters=self.num_agents,
                seed=network_seed,
                v_min=environment_parameters.v_min,
                v_max=environment_parameters.v_max,
                i_limit=environment_parameters.line_amp_limit,
                feeder_base_load_scale=environment_parameters.feeder_base_load_scale,
                meter_to_bus=self.meter_bus_indices,
                distribution_derivative=(
                    environment_parameters.distribution_derivative
                ),
                distribution_power_flow=(
                    environment_parameters.distribution_power_flow
                ),
                distribution_linear_solver=(
                    environment_parameters.distribution_linear_solver
                ),
                native_adjoint_tolerance=environment_parameters.native_adjoint_tolerance,
                native_adjoint_regularization=environment_parameters.native_adjoint_regularization,
            )
        feeder = network
        self.set_network(feeder)
        self.distribution_voltage_normalisation = voltage_constraint_scale(self, feeder)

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
        )
        power_flow_output = validate_network_power(power_flow_output, self.network_numeric_bounds)
        network = self.network.feeder
        power_flow_output = validate_feeder_measurements(
            self,
            power_flow_output,
        )
        feeder_measurements = power_flow_output.measurements
        phase_a, phase_b, phase_c = phase_voltage_ranges(
            feeder_measurements.bus_voltage_pu, network.energised_phase_indices,
            network.phase_ids,
        )
        dtype = jnp.float32
        next_state = state.replace(
            network_state=power_flow_output.solver_state,
            substation_p_kW=power_flow_output.substation_p_kW,
            v_min_A=phase_a[0],
            v_max_A=phase_a[1],
            v_min_B=phase_b[0],
            v_max_B=phase_b[1],
            v_min_C=phase_c[0],
            v_max_C=phase_c[1],
            max_line_loading=jnp.max(feeder_measurements.line_current_A).astype(dtype),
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
        network = self.network.feeder
        dtype = jnp.float32
        valid_bus_voltage = power_flow_output.measurements.bus_voltage_pu[
            network.energised_phase_indices
        ]
        lower_voltage_margin = jnp.max(network.v_min - valid_bus_voltage)
        upper_voltage_margin = jnp.max(valid_bus_voltage - network.v_max)
        voltage_violation, voltage_margin = self._two_sided_constraint(
            lower_voltage_margin,
            upper_voltage_margin,
        )

        converged = power_flow_output.status.converged
        voltage_scale = self.distribution_voltage_normalisation

        return device_constraints.replace(
            normalised_global_violations={
                "voltage": (voltage_violation / voltage_scale).astype(dtype),
            },
            raw_global_violations={
                "voltage_pu": voltage_violation.astype(dtype),
            },
            normalised_global_margins={
                "voltage": (voltage_margin / voltage_scale).astype(dtype),
            },
            raw_global_margins={
                "voltage_pu": voltage_margin.astype(dtype),
            },
            global_applicability={
                "voltage": converged,
            },
        )
