"""Grouped-agent distribution-network environment.

``GridEnv`` owns the shared grid-control formulation, while ``SAGEflexBase``
owns execution machinery. This module supplies the three-phase feeder physics.

Shared feeder interpretation lives in :mod:`sageflex.envs.feeder` as plain
functions so the coupled transmission-distribution environment can reuse them
without inheriting from this class.
"""

from __future__ import annotations

from typing import Any

from flax import struct

from ..data.providers import BaseEpisodeProvider
from .differentiability import DISTNET_V0_DIFFERENTIABILITY
from .feeder import (
    interpret_feeder_step,
    resolve_capacity_scaler,
    voltage_constraint_scale,
)
from .grid_env import GridEnv, State
from .logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
)
from .networks.api import NetworkBackend, NetworkStep


__all__ = ("DistNetEnv", "EnvParams", "State")


@struct.dataclass
class EnvParams:
    """Network-side knobs most users tweak when changing feeder limits."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = None
    solver_failure_penalty: float = 1.0


class DistNetEnv(GridEnv):
    """Grouped agents controlling typed devices on a distribution feeder.

    ``GridEnv`` exposes the shared state, actions, observation, costs,
    constraints, rewards, and transition. This class defines feeder physics.
    """

    def _resolve_env_params(
        self,
        env_params: EnvParams,
        network_name: str,
    ) -> EnvParams:
        """Resolve feeder scaling before the typed device batches are built."""
        env_params = self._validate_grid_params(env_params)
        return resolve_capacity_scaler(
            env_params,
            network_name,
            self.num_controllable_devices,
        )

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "ieee13",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
        network_backend: NetworkBackend | None = None,
    ):
        """Build the grouped device layout, typed batches, and feeder."""
        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            mode=mode,
            network_seed=network_seed,
            network_name=network_name,
            env_params=env_params,
            action_type=action_type,
            action_nbins=action_nbins,
            episode_provider=episode_provider,
            env_logic=env_logic,
            network_backend=network_backend,
        )
        self.differentiability_signature = DISTNET_V0_DIFFERENTIABILITY

    def build_network(
        self,
        *,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
        network_backend: NetworkBackend | None,
    ) -> None:
        """Build the feeder and its voltage/failure constraints."""
        from .networks.distribution import DistributionBackend

        self.global_constraint_names = ["voltage", "network_failure"]
        self.global_constraint_original_names = {
            "voltage": "voltage_pu",
            "network_failure": "network_failure_flag",
        }
        if network_backend is None:
            network_backend = DistributionBackend.create(
                network_name=network_name,
                num_meters=self.num_agents,
                seed=network_seed,
                v_min=env_params.v_min,
                v_max=env_params.v_max,
                i_limit=env_params.line_amp_limit,
                episode_length=int(round(hours / dt)),
                meter_to_bus=self._meter_bus_assignments(),
                pf_method=self.pf_method,
            )
        if not isinstance(network_backend, DistributionBackend):
            raise TypeError(
                "DistNetEnv requires a DistributionBackend-compatible "
                "feeder model."
            )
        self.set_network_backend(network_backend)
        self.distribution_voltage_normalisation = voltage_constraint_scale(
            self, network_backend
        )

    def interpret_network_step(
        self,
        backend_step: NetworkStep,
    ) -> NetworkOutput:
        """Interpret typed feeder measurements for the default DistNet task."""
        return interpret_feeder_step(
            self,
            backend_step,
            self.network_backend,
            self.distribution_voltage_normalisation,
        )
