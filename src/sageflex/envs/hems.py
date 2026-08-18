"""Grouped-agent HEMS environment.

HEMS is a **sibling** of the distribution and coupled environments, not a
specialisation of either. All three inherit the readable RL formulation from
:class:`~sageflex.envs.grid_env.GridEnv` and define their own network model.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement
from .tools.differentiability import hems_differentiability_signature
from .tools.hems import copper_plate_constraint_scale, resolve_hems_parameters
from .tools.logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    NetworkStateUpdate,
)
from .grid_env import GridEnv, State
from .networks.api import NetworkBlock, NetworkStep


__all__ = ("HEMS", "EnvironmentParameters", "State")


@struct.dataclass
class EnvironmentParameters:
    """Simple-network parameters most users change in HEMS experiments."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scale: float | None = 1.0
    substation_import_limit: float = 10.0
    substation_export_limit: float = 8.0
    solver_failure_penalty: float = 1.0


class HEMS(GridEnv):
    """Grouped-agent HEMS with simple aggregate network constraints.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines HEMS physics.

    Most users only need to touch:
    - ``agent_configs`` to decide which devices each home owns
    - ``environment_parameters.substation_import_limit`` and ``substation_export_limit``
    - ``data_split`` to choose the provider's train or test split
    """

    @classmethod
    def network_profile_requirements(
        cls, config: Any
    ) -> tuple[ProfileRequirement, ...]:
        """HEMS has no network-owned exogenous profile group."""
        del cls, config
        return ()

    def _resolve_environment_parameters(
        self,
        environment_parameters: EnvironmentParameters,
        network_name: str,
    ) -> EnvironmentParameters:
        """Resolve device scaling before the typed device batches are built."""
        del network_name
        return resolve_hems_parameters(environment_parameters)

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        data_split: str = "train",
        network_seed: int = 42,
        network_name: str = "hems",
        environment_parameters: EnvironmentParameters = EnvironmentParameters(),
        action_type: str = "continuous",
        discrete_action_bins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
        network: NetworkBlock | None = None,
    ):
        """Build the grouped-agent HEMS variant."""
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
        self.differentiability_signature = hems_differentiability_signature(
            self,
            expected_environment_type=HEMS,
        )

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
        """Build the copper plate and its two explicit global constraints."""
        from .networks.copper_plate import CopperPlateNetwork

        del network_name, network_seed, hours, dt
        self.global_constraint_names = ["substation", "network_failure"]
        self.global_constraint_raw_names = {
            "substation": "substation_kW",
            "network_failure": "network_failure_flag",
        }
        if network is None:
            network = CopperPlateNetwork.create(
                num_meters=self.num_agents,
                substation_import_limit_kW=(
                    environment_parameters.substation_import_limit * environment_parameters.capacity_scale
                ),
                substation_export_limit_kW=(
                    environment_parameters.substation_export_limit
                    * environment_parameters.capacity_scale
                ),
            )
        self.set_network(network)
        self.substation_constraint_normalisation = (
            copper_plate_constraint_scale(self, network)
        )

    def interpret_network_step(
        self,
        network_step: NetworkStep,
    ) -> NetworkOutput:
        """Apply the HEMS capacity constraint to a copper-plate solve."""
        from .networks.copper_plate import CopperPlateMeasurements

        if not isinstance(network_step.measurements, CopperPlateMeasurements):
            raise TypeError(
                "HEMS default logic requires CopperPlateMeasurements."
            )
        network = self.network
        substation_power = network_step.substation_p_kW
        import_margin = substation_power - network.substation_import_limit_kW
        export_margin = -substation_power - network.substation_export_limit_kW
        raw_violation = jax.nn.relu(import_margin) + jax.nn.relu(export_margin)
        raw_margin = jnp.where(
            raw_violation > 0.0,
            raw_violation,
            jnp.maximum(import_margin, export_margin),
        ).astype(jnp.float32)
        normalisation = self.substation_constraint_normalisation
        converged = network_step.status.converged
        failure_violation, failure_margin = self._solver_failure_constraint(
            converged
        )
        dtype = jnp.float32
        v_const = jnp.asarray(1.0, dtype=dtype)
        return NetworkOutput(
            network_step=network_step,
            state_update=NetworkStateUpdate(
                substation_power=jnp.asarray(substation_power, dtype=dtype),
                v_min_A=v_const,
                v_max_A=v_const,
                v_min_B=v_const,
                v_max_B=v_const,
                v_min_C=v_const,
                v_max_C=v_const,
                max_line_loading=jnp.asarray(
                    jnp.abs(substation_power), dtype=dtype
                ),
            ),
            voltage_observation=jnp.ones((self.num_devices,), dtype=dtype),
            normalised_constraints={
                "substation": jnp.asarray(
                    raw_violation / normalisation, dtype=dtype
                ),
                "network_failure": failure_violation,
            },
            raw_constraints={
                "substation_kW": jnp.asarray(raw_violation, dtype=dtype),
                "network_failure_flag": failure_violation,
            },
            normalised_constraint_margins={
                "substation": jnp.asarray(
                    raw_margin / normalisation, dtype=dtype
                ),
                "network_failure": failure_margin,
            },
            raw_constraint_margins={
                "substation_kW": jnp.asarray(raw_margin, dtype=dtype),
                "network_failure_flag": failure_margin,
            },
            constraint_applicability={
                "substation": converged,
                "network_failure": jnp.asarray(True, dtype=jnp.bool_),
            },
            telemetry={},
        )
