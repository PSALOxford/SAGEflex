"""Grouped-agent distribution-network environment.

``GridEnv`` owns the shared grid-control formulation, while ``GridEnv``
owns execution machinery. This module supplies the three-phase feeder physics.

Parameter and measurement checks live in :mod:`sageflex.envs.tools.feeder`;
the scientific state, observation, and constraint equations remain visible
here.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement
from .tools.feeder import (
    require_distribution_network,
    resolve_distribution_parameters,
    validate_feeder_step,
    voltage_constraint_scale,
)
from .tools import env_validation
from .grid_env import GridEnv, State
from .tools.grid_validation import meter_bus_assignments
from .networks.api import NetworkBlock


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
        from .networks.profiles import distribution_profile_requirement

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
        from .networks.distribution import DistributionNetwork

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
                episode_length=int(round(hours / dt)),
                feeder_base_load_scale=environment_parameters.feeder_base_load_scale,
                meter_to_bus=meter_bus_assignments(self),
                distribution_derivative=(
                    environment_parameters.distribution_derivative
                ),
                distribution_power_flow=(
                    environment_parameters.distribution_power_flow
                ),
                distribution_linear_solver=(
                    environment_parameters.distribution_linear_solver
                ),
            )
        feeder = require_distribution_network(network, environment_parameters)
        self.set_network(feeder)
        self.distribution_voltage_normalisation = voltage_constraint_scale(self, feeder)

    # Measurements -> RL signals ------------------------------------------
    def network_step(self, state, meter_p_kW, meter_q_kVAr):
        """Solve the network and update its state fields; do not advance time.

        Return the updated environment state, physical NetworkStep, and float32
        device voltages of shape (num_devices,) used by get_obs.
        """
        network_step = self.network.step(
            state.network_state,
            meter_p_kW,
            meter_q_kVAr,
            state.profile_values,
        )
        network_step = env_validation.validate_network_result(
            self,
            state.network_state,
            network_step,
        )
        feeder = validate_feeder_step(
            self,
            network_step,
            self.network,
        )
        network = self.network.feeder

        feeder_measurements = feeder.measurements
        dtype = jnp.float32

        network_step = feeder.network_step
        next_state = state.replace(
            network_state=network_step.state,
            substation_power=feeder.network_step.substation_p_kW,
            v_min_A=jnp.nanmin(feeder.phase_a_voltage_pu).astype(dtype),
            v_max_A=jnp.nanmax(feeder.phase_a_voltage_pu).astype(dtype),
            v_min_B=jnp.nanmin(feeder.phase_b_voltage_pu).astype(dtype),
            v_max_B=jnp.nanmax(feeder.phase_b_voltage_pu).astype(dtype),
            v_min_C=jnp.nanmin(feeder.phase_c_voltage_pu).astype(dtype),
            v_max_C=jnp.nanmax(feeder.phase_c_voltage_pu).astype(dtype),
            max_line_loading=jnp.max(feeder_measurements.line_current_A).astype(dtype),
        )
        voltage_observation = feeder_measurements.meter_voltage_pu[
            self.device_to_agent
        ].astype(jnp.float32)
        return next_state, network_step, voltage_observation

    def constraints(
        self,
        previous_state,
        actions,
        device_step,
        agent_metrics,
        network_step,
        next_state,
    ):
        """Return device constraints and this network's physical violations."""
        device_constraints = super().constraints(
            previous_state,
            actions,
            device_step,
            agent_metrics,
            network_step,
            next_state,
        )
        network = self.network.feeder
        dtype = jnp.float32
        valid_bus_voltage = network_step.measurements.bus_voltage_pu[
            network.energised_phase_indices
        ]
        lower_voltage_margin = jnp.max(network.v_min - valid_bus_voltage)
        upper_voltage_margin = jnp.max(valid_bus_voltage - network.v_max)
        voltage_violation, voltage_margin = self._two_sided_constraint(
            lower_voltage_margin,
            upper_voltage_margin,
        )

        converged = network_step.status.converged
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
