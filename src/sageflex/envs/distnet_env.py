"""Grouped-agent distribution-network environment.

``GridEnv`` owns the shared grid-control formulation, while ``SAGEflexBase``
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
from .tools.differentiability import distnet_differentiability_signature
from .tools.feeder import (
    require_distribution_network,
    resolve_distribution_parameters,
    validate_feeder_step,
    voltage_constraint_scale,
)
from .grid_env import GridEnv, State
from .tools.logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    NetworkStateUpdate,
)
from .networks.api import NetworkBlock, NetworkStep


__all__ = ("DistNetEnv", "EnvironmentParameters", "State")


@struct.dataclass
class EnvironmentParameters:
    """Network-side knobs most users tweak when changing feeder limits."""

    line_amp_limit: float = 300.0  # A; available to custom logic, not constrained
    v_min: float = 0.95  # pu; built-in lower voltage bound
    v_max: float = 1.05  # pu; built-in upper voltage bound
    feeder_base_load_scale: float = 0.2  # multiplier on fixed feeder injections
    distribution_pf_mode: str = struct.field(
        pytree_node=False,
        default="forward",
    )
    capacity_scale: float | None = None  # multiplier on controllable devices
    solver_failure_penalty: float = 1.0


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
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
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
            env_logic=env_logic,
            network=network,
        )
        self.differentiability_signature = distnet_differentiability_signature(
            self,
            expected_environment_type=DistNetEnv,
        )

    def _resolve_environment_parameters(
        self,
        environment_parameters: EnvironmentParameters,
        network_name: str,
    ) -> EnvironmentParameters:
        """Resolve static feeder parameters before device construction."""
        return resolve_distribution_parameters(self, environment_parameters, network_name)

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
        """Build the feeder and its voltage/failure constraints."""
        from .networks.distribution import DistributionNetwork

        self.global_constraint_names = ["voltage", "network_failure"]
        self.global_constraint_raw_names = {
            "voltage": "voltage_pu",
            "network_failure": "network_failure_flag",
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
                meter_to_bus=self._meter_bus_assignments(),
                distribution_pf_mode=environment_parameters.distribution_pf_mode,
            )
        feeder = require_distribution_network(network, environment_parameters)
        self.set_network(feeder)
        self.distribution_voltage_normalisation = voltage_constraint_scale(
            self, feeder
        )

    # Measurements -> RL signals ------------------------------------------
    def interpret_network_step(
        self,
        network_step: NetworkStep,
    ) -> NetworkOutput:
        """Map physical feeder outputs into the DistNet RL formulation."""
        feeder = validate_feeder_step(
            self,
            network_step,
            self.network,
        )
        network = self.network.feeder

        feeder_measurements = feeder.measurements
        dtype = jnp.float32
        network_state = NetworkStateUpdate(
            substation_power=feeder.network_step.substation_p_kW,
            v_min_A=jnp.nanmin(feeder.phase_a_voltage_pu).astype(dtype),
            v_max_A=jnp.nanmax(feeder.phase_a_voltage_pu).astype(dtype),
            v_min_B=jnp.nanmin(feeder.phase_b_voltage_pu).astype(dtype),
            v_max_B=jnp.nanmax(feeder.phase_b_voltage_pu).astype(dtype),
            v_min_C=jnp.nanmin(feeder.phase_c_voltage_pu).astype(dtype),
            v_max_C=jnp.nanmax(feeder.phase_c_voltage_pu).astype(dtype),
            max_line_loading=jnp.max(
                feeder_measurements.line_current_A
            ).astype(dtype),
        )
        voltage_observation = feeder_measurements.meter_voltage_pu[
            self.device_to_agent
        ].astype(dtype)

        lower_voltage_margin = jnp.max(
            network.v_min - feeder.valid_bus_voltage_pu
        )
        upper_voltage_margin = jnp.max(
            feeder.valid_bus_voltage_pu - network.v_max
        )
        voltage_violation, voltage_margin = self._two_sided_constraint(
            lower_voltage_margin,
            upper_voltage_margin,
        )

        converged = feeder.network_step.status.converged
        failure_violation, failure_margin = self._solver_failure_constraint(
            converged
        )
        voltage_scale = self.distribution_voltage_normalisation

        return NetworkOutput(
            network_step=feeder.network_step,
            state_update=network_state,
            voltage_observation=voltage_observation,
            normalised_constraints={
                "voltage": (voltage_violation / voltage_scale).astype(dtype),
                "network_failure": failure_violation,
            },
            raw_constraints={
                "voltage_pu": voltage_violation.astype(dtype),
                "network_failure_flag": failure_violation,
            },
            normalised_constraint_margins={
                "voltage": (voltage_margin / voltage_scale).astype(dtype),
                "network_failure": failure_margin,
            },
            raw_constraint_margins={
                "voltage_pu": voltage_margin.astype(dtype),
                "network_failure_flag": failure_margin,
            },
            constraint_applicability={
                "voltage": converged,
                "network_failure": jnp.asarray(True, dtype=jnp.bool_),
            },
            telemetry={},
        )
