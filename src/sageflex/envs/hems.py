"""Grouped-agent HEMS environment.

HEMS is a **sibling** of the distribution and coupled environments, not a
specialisation of either. All three inherit the readable RL formulation from
:class:`~sageflex.envs.grid_env.GridEnv` and define their own network model.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import ProfileRequirement
from sageflex.networks.api import validate_network_power
from .grid_env import GridEnv, State
from sageflex.networks.api import NetworkBlock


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
    solver_failure_penalty: float = 0.0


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
        capacity_scale = (
            1.0
            if environment_parameters.capacity_scale is None
            else float(np.float32(float(environment_parameters.capacity_scale)))
        )
        return environment_parameters.replace(
            solver_failure_penalty=float(
                np.float32(float(environment_parameters.solver_failure_penalty))
            ),
            v_min=float(np.float32(float(environment_parameters.v_min))),
            v_max=float(np.float32(float(environment_parameters.v_max))),
            line_amp_limit=float(
                np.float32(float(environment_parameters.line_amp_limit))
            ),
            capacity_scale=capacity_scale,
            substation_import_limit=float(
                np.float32(float(environment_parameters.substation_import_limit))
            ),
            substation_export_limit=float(
                np.float32(float(environment_parameters.substation_export_limit))
            ),
        )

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
            network=network,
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
        """Build the copper plate and its substation constraint."""
        from sageflex.networks.copper_plate import CopperPlateNetwork

        del network_name, network_seed, hours, dt
        self.global_constraint_names = ["substation"]
        self.global_constraint_raw_names = {
            "substation": "substation_kW",
        }
        if network is None:
            network = CopperPlateNetwork.create(
                num_meters=self.num_agents,
                substation_import_limit_kW=(
                    environment_parameters.substation_import_limit
                    * environment_parameters.capacity_scale
                ),
                substation_export_limit_kW=(
                    environment_parameters.substation_export_limit
                    * environment_parameters.capacity_scale
                ),
            )
        self.set_network(network)
        constraint_scale = max(
            network.substation_import_limit_kW,
            network.substation_export_limit_kW,
            1.0e-6,
        )
        self.substation_constraint_normalisation = jnp.asarray(
            np.float32(float(constraint_scale * self.episode_length)),
            dtype=jnp.float32,
        )

    def network_step(self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None):
        """Solve the network and update its state fields; do not advance time.

        Return the updated environment state, physical PowerFlowOutput, and float32
        device voltages of shape (num_devices,) used by get_obs.
        """
        power_flow_output = self.network.solve_pf(
            meter_p_kW,
            meter_q_kVAr,
            solver_state=state.network_state,
            **({} if adjoint_diagnostic is None else {"adjoint_diagnostic": adjoint_diagnostic}),
        )
        power_flow_output = validate_network_power(power_flow_output, self.network_numeric_bounds)

        substation_p_kW = power_flow_output.substation_p_kW
        dtype = jnp.float32
        v_const = jnp.asarray(1.0, dtype=dtype)
        next_state = state.replace(
            network_state=power_flow_output.solver_state,
            substation_p_kW=jnp.asarray(substation_p_kW, dtype=dtype),
            v_min_A=v_const,
            v_max_A=v_const,
            v_min_B=v_const,
            v_max_B=v_const,
            v_min_C=v_const,
            v_max_C=v_const,
            max_line_loading=jnp.asarray(jnp.abs(substation_p_kW), dtype=dtype),
        )
        voltage_observation = jnp.ones((self.num_devices,), dtype=dtype)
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
        network = self.network
        substation_p_kW = power_flow_output.substation_p_kW
        import_margin = substation_p_kW - network.substation_import_limit_kW
        export_margin = -substation_p_kW - network.substation_export_limit_kW
        raw_violation = jax.nn.relu(import_margin) + jax.nn.relu(export_margin)
        raw_margin = jnp.where(
            raw_violation > 0.0,
            raw_violation,
            jnp.maximum(import_margin, export_margin),
        ).astype(jnp.float32)
        normalisation = self.substation_constraint_normalisation
        converged = power_flow_output.status.converged
        dtype = jnp.float32
        return device_constraints.replace(
            normalised_global_violations={
                "substation": jnp.asarray(raw_violation / normalisation, dtype=dtype),
            },
            raw_global_violations={
                "substation_kW": jnp.asarray(raw_violation, dtype=dtype),
            },
            normalised_global_margins={
                "substation": jnp.asarray(raw_margin / normalisation, dtype=dtype),
            },
            raw_global_margins={
                "substation_kW": jnp.asarray(raw_margin, dtype=dtype),
            },
            global_applicability={
                "substation": converged,
            },
        )
