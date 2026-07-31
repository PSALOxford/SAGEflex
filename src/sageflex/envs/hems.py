"""
Grouped-agent HEMS environment.

This is the lightweight specialisation of ``DistNetEnv``.
Most grouped-agent plumbing is inherited unchanged; HEMS mainly customizes:
- the network block (simple substation-capacity physics)
- the global constraint namespace (``substation`` instead of ``voltage``)
- the network/accounting part of ``step``
"""

from typing import Any

import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from .distnet_env import DistNetEnv, State
from .env_base import AgentStepMetrics, DeviceStep
from .env_blocks import BlockNetworkSimple
from .logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkStateUpdate,
    NetworkStep,
)
from .differentiability import hems_differentiability_signature


@struct.dataclass
class EnvParams:
    """Simple-network knobs most users tweak for HEMS experiments."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = 1.0
    substation_cap: float = 10.0
    substation_cap_reverse: float = 8.0
    overflow_penalty_coeff: float = 1.0


class HEMS(DistNetEnv):
    """
    Grouped-agent HEMS with simple aggregate network constraints.

    If you already understand ``DistNetEnv``, read this file as the delta:
    it keeps the same grouped-agent device execution path and mainly swaps in a
    simpler network model and a different global constraint name.
    """

    # --- HEMS-specific configuration hooks ----------------------------------

    @staticmethod
    def _resolve_capacity_scaler(
        env_params: EnvParams,
        network_name: str,
        num_devices: int,
    ) -> EnvParams:
        del network_name, num_devices
        if env_params.capacity_scaler is not None:
            return env_params
        return env_params.replace(capacity_scaler=1.0)

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 0.25,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "hems",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
        env_logic: EnvLogic = DEFAULT_ENV_LOGIC,
    ):
        """
        Build the grouped-agent HEMS variant.

        Most users only need to touch:
        - ``agent_configs`` to decide which devices each home owns
        - ``env_params.substation_cap`` and ``substation_cap_reverse``
        - ``mode`` to choose the provider's train or test split
        """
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
        )
        self.differentiability_signature = hems_differentiability_signature(self)

    def _network_definition(
        self,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
    ) -> tuple[type[BlockNetworkSimple], dict[str, float]]:
        """Define the aggregate HEMS network used by the shared initializer."""
        del network_name, network_seed
        network_kwargs = {
            "substation_cap": float(
                env_params.substation_cap * env_params.capacity_scaler
            ),
            "substation_cap_reverse": float(
                env_params.substation_cap_reverse * env_params.capacity_scaler
            ),
            "episode_length": float(int(round(hours / dt))),
            "overflow_penalty_coeff": float(
                env_params.overflow_penalty_coeff
            ),
        }
        return BlockNetworkSimple, network_kwargs

    def _network_device_indices(self) -> jnp.ndarray:
        """Map each HEMS device to its requested or default local meter index."""
        resolved_indices = [
            device_idx if net_idx is None else int(net_idx)
            for device_idx, net_idx in enumerate(self.requested_device_net_indices)
        ]
        return jnp.asarray(resolved_indices, dtype=jnp.int32)

    def _configure_global_constraint_interface(self) -> None:
        """Publish the HEMS-specific aggregate-capacity constraint names."""
        self.global_constraint_names = ["substation"]
        self.global_constraint_original_names = {"substation": "substation_kW"}

    def _step_network(
        self,
        state: State,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkStep:
        """Run the aggregate substation model for the common transition."""
        del state, device_step
        res_network = self.network.step(agent_metrics.net_load)
        substation_power, _, _ = res_network.next_phys_state
        dtype = jnp.float32
        v_const = jnp.asarray(1.0, dtype=dtype)
        return NetworkStep(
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
            voltage_observation=jnp.ones(
                (self.num_devices,), dtype=dtype
            ),
            normalised_constraints={
                "substation": jnp.asarray(
                    res_network.normalised_substation_power_vio, dtype=dtype
                )
            },
            raw_constraints={
                "substation_kW": jnp.asarray(
                    res_network.raw_substation_power_vio, dtype=dtype
                )
            },
            normalised_constraint_margins={
                "substation": jnp.asarray(
                    res_network.normalised_substation_power_margin,
                    dtype=dtype,
                )
            },
            raw_constraint_margins={
                "substation_kW": jnp.asarray(
                    res_network.raw_substation_power_margin,
                    dtype=dtype,
                )
            },
            constraint_applicability={
                "substation": jnp.asarray(True, dtype=jnp.bool_)
            },
            telemetry={},
        )
