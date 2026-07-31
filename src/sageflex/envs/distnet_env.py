"""Grouped-agent distribution-network environment.

``SAGEflexBase`` owns grouped-agent layout, typed device execution, profile
expansion, reset, and observations. This module adds the three-phase feeder
state and the distribution-network part of the step protocol.
"""

from typing import Any

import chex
from flax import struct
import jax.numpy as jnp

from ..data.providers import BaseEpisodeProvider
from .env_base import AgentStepMetrics, DeviceStep, SAGEflexBase
from .env_blocks import BlockNetwork
from .environment_definition import (
    DEFAULT_ENVIRONMENT_DEFINITION,
    EnvironmentDefinition,
    NetworkStateUpdate,
    NetworkStep,
)
from .registry import register_env


@struct.dataclass
class EnvParams:
    """Network-side knobs most users tweak when changing feeder limits."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = None


_AUTO_CAPACITY_SCALER_RULES = {
    ("ieee13", 0.97, "default"): 60,
    ("ieee13", 0.95, "default"): 80,
    ("eulv_reduced", 0.97, "default"): 0.40,
    ("eulv_reduced", 0.95, "default"): 0.60,
    ("eulv_reduced", 0.95, "1000_plus"): 0.09,
    ("ieee123", 0.95, "default"): 15,
    ("ieee123", 0.95, "1000_plus"): 1.5,
}


@struct.dataclass
class State:
    """Global distribution state.

    Physical device and exogenous arrays use float32 shape ``(D,)``. Tariff
    arrays use float32 shape ``(A,)``. Network summaries are float32 scalars.
    """

    t: int
    step_count: int
    soc: chex.Array
    indoor_temp: chex.Array
    gen_p_prev: chex.Array
    outdoor_temp: chex.Array
    substation_power: chex.Array
    v_min_A: float
    v_max_A: float
    v_min_B: float
    v_max_B: float
    v_min_C: float
    v_max_C: float
    max_line_loading: float
    demand: chex.Array
    solar: chex.Array
    p_imp: chex.Array
    p_exp: chex.Array
    episode_length: int
    user_state: Any
    voltage_penalty_coeff: float = 0.0


@register_env("DistNet-v0")
class DistNetEnv(SAGEflexBase):
    """Grouped agents controlling typed devices on a distribution feeder."""

    @staticmethod
    def _resolve_capacity_scaler(
        env_params: EnvParams,
        network_name: str,
        num_devices: int,
    ) -> EnvParams:
        """Select a tested feeder scale unless the config provides one."""
        if env_params.capacity_scaler is not None:
            return env_params

        v_min_key = round(float(env_params.v_min), 2)
        device_bucket = "1000_plus" if int(num_devices) >= 1000 else "default"
        rule_key = (str(network_name), v_min_key, device_bucket)
        fallback_key = (str(network_name), v_min_key, "default")
        capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(rule_key)
        if capacity_scaler is None:
            capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(fallback_key)
        if capacity_scaler is None:
            raise ValueError(
                "No automatic capacity_scaler rule for "
                f"network_name={network_name!r}, v_min={float(env_params.v_min):.3f}, "
                f"num_devices={int(num_devices)}. Set "
                "EnvParams(capacity_scaler=...) explicitly or add a rule."
            )
        return env_params.replace(capacity_scaler=float(capacity_scaler))

    def _network_definition(
        self,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
    ) -> tuple[type[Any], dict[str, Any]]:
        """Return the network class and its explicit construction arguments."""
        return BlockNetwork, {
            "network_name": network_name,
            "num_devices": len(self.device_configs),
            "seed": network_seed,
            "v_min": env_params.v_min,
            "v_max": env_params.v_max,
            "i_limit": env_params.line_amp_limit,
            "episode_length": int(round(hours / dt)),
            "agent_net_indices": self.requested_device_net_indices,
        }

    def _network_device_indices(self) -> chex.Array:
        """Return concrete-device placements resolved by the feeder block."""
        return self.network.agent_net_indices

    def _configure_global_constraint_interface(self) -> None:
        """Publish the feeder constraint names consumed by trainers."""
        self.global_constraint_names = ["voltage"]
        self.global_constraint_original_names = {"voltage": "voltage_pu"}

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
        environment_definition: EnvironmentDefinition = (
            DEFAULT_ENVIRONMENT_DEFINITION
        ),
    ):
        """Build the grouped device layout, typed batches, and feeder."""
        if agent_configs is None:
            raise ValueError(
                "DistNetEnv requires explicit `agent_configs`. Use a Python "
                "config file such as configs/gradmap_agent_mapping_example.py."
            )
        if episode_provider is None:
            raise ValueError(
                "DistNetEnv requires an episode_provider built from the same "
                "agent_configs."
            )

        layout = self._process_agent_configs(
            agent_configs,
            action_type,
            action_nbins,
            environment_definition.device_specs,
        )
        self._validate_provider_structure(episode_provider, layout.agent_configs)
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=layout.mapping.num_controllable_devices,
        )

        self.profile_seed = int(network_seed)
        self._install_agent_device_layout(layout)
        self.network_cls, self.network_kwargs = self._network_definition(
            network_name,
            network_seed,
            hours,
            dt,
            env_params,
        )
        super().__init__(
            agent_configs=self.device_configs,
            hours=hours,
            dt=dt,
            mode=mode,
            network_seed=self.profile_seed,
            network_name=network_name,
            env_params=env_params,
            action_type=action_type,
            episode_provider=episode_provider,
            environment_definition=environment_definition,
        )

        self._publish_grouped_interface(self._network_device_indices())
        self._configure_global_constraint_interface()
        self._validate_constraint_interface()
        self.pf_method = None if self.mode == "train" else "no_grad"

    def _build_state(
        self,
        t,
        step_count,
        soc,
        indoor_temp,
        gen_p,
        outdoor_temp,
        sub_power,
        v_min_A,
        v_max_A,
        v_min_B,
        v_max_B,
        v_min_C,
        v_max_C,
        line_load,
        demand,
        solar,
        p_imp,
        p_exp,
        user_state,
    ) -> State:
        """Build the typed state from float32 ``(D,)`` and ``(A,)`` arrays."""
        dtype = jnp.float32
        return State(
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=dtype),
            indoor_temp=jnp.asarray(indoor_temp, dtype=dtype),
            gen_p_prev=jnp.asarray(gen_p, dtype=dtype),
            outdoor_temp=jnp.asarray(outdoor_temp, dtype=dtype),
            substation_power=jnp.asarray(sub_power, dtype=dtype),
            v_min_A=jnp.asarray(v_min_A, dtype=dtype),
            v_max_A=jnp.asarray(v_max_A, dtype=dtype),
            v_min_B=jnp.asarray(v_min_B, dtype=dtype),
            v_max_B=jnp.asarray(v_max_B, dtype=dtype),
            v_min_C=jnp.asarray(v_min_C, dtype=dtype),
            v_max_C=jnp.asarray(v_max_C, dtype=dtype),
            max_line_loading=jnp.asarray(line_load, dtype=dtype),
            demand=jnp.asarray(demand, dtype=dtype),
            solar=jnp.asarray(solar, dtype=dtype),
            p_imp=jnp.asarray(p_imp, dtype=dtype),
            p_exp=jnp.asarray(p_exp, dtype=dtype),
            episode_length=self.episode_length,
            user_state=user_state,
        )

    def _step_network(
        self,
        state: State,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkStep:
        """Solve the three-phase feeder once for the common transition pipeline."""
        del agent_metrics
        buffers = device_step.buffers

        # Each spec declares its fixed Q/P ratio. This keeps network convention
        # beside the device registration instead of hard-coding every new type.
        device_net_load_contribs_va = (
            buffers.net_load_contribs
            + 1j * self.device_q_over_p * buffers.net_load_contribs
        ).astype(jnp.complex64) * 1000.0
        network_result = self.network.step(
            state, device_net_load_contribs_va, pf_method=self.pf_method
        )
        v_mag, _, v_local_obs = network_result.next_phys_state
        substation_power = network_result.net_load_contrib
        line_load = network_result.actual_power
        # Restrict summaries to valid phases; absent phases are ignored by NaN
        # reductions exactly as in the original feeder implementation.
        v_valid = v_mag[self.network.non_zero_idx]
        v_A = jnp.where(self.network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
        v_B = jnp.where(self.network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
        v_C = jnp.where(self.network.non_zero_idx % 3 == 2, v_valid, jnp.nan)
        dtype = jnp.float32
        return NetworkStep(
            state_update=NetworkStateUpdate(
                substation_power=jnp.asarray(substation_power, dtype=dtype),
                v_min_A=jnp.asarray(jnp.nanmin(v_A), dtype=dtype),
                v_max_A=jnp.asarray(jnp.nanmax(v_A), dtype=dtype),
                v_min_B=jnp.asarray(jnp.nanmin(v_B), dtype=dtype),
                v_max_B=jnp.asarray(jnp.nanmax(v_B), dtype=dtype),
                v_min_C=jnp.asarray(jnp.nanmin(v_C), dtype=dtype),
                v_max_C=jnp.asarray(jnp.nanmax(v_C), dtype=dtype),
                max_line_loading=jnp.asarray(line_load, dtype=dtype),
            ),
            voltage_observation=jnp.asarray(v_local_obs, dtype=dtype),
            normalised_constraints={
                "voltage": jnp.asarray(
                    network_result.normalised_voltage_vio, dtype=dtype
                )
            },
            raw_constraints={
                "voltage_pu": jnp.asarray(
                    network_result.raw_voltage_vio, dtype=dtype
                )
            },
            normalised_constraint_margins={
                "voltage": jnp.asarray(
                    network_result.normalised_voltage_margin,
                    dtype=dtype,
                )
            },
            raw_constraint_margins={
                "voltage_pu": jnp.asarray(
                    network_result.raw_voltage_margin,
                    dtype=dtype,
                )
            },
            constraint_applicability={
                "voltage": jnp.asarray(True, dtype=jnp.bool_)
            },
            telemetry={},
        )


def build_plot_demo_agent_configs() -> list[dict[str, Any]]:
    """Return a small heterogeneous grouped-agent plotting configuration."""
    return [
        {
            "agent_name": "agent_home_0",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_main",
                    "capacity": 9.0,
                    "max_power": 4.0,
                    "end_soc_target": 4.5,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_main",
                    "p_rated": 5.6,
                    "p_rated_ref": 5.6,
                    "c_th": 2.0,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_1",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_aux",
                    "capacity": 10.5,
                    "max_power": 5.0,
                    "end_soc_target": 5.25,
                },
                {
                    "type": "heat_pump",
                    "device_name": "heat_pump_living",
                    "p_rated": 5.2,
                    "p_rated_ref": 5.6,
                    "c_th": 2.1,
                    "r_th": 5.0,
                    "cop": 2.25,
                    "theta_r": 20.0,
                    "end_temp_target": 20.0,
                    "deadband": 1.0,
                    "temp_t_penalty_coeff": 1.0,
                    "temp_end_penalty_coeff": 2.0,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
        {
            "agent_name": "agent_home_2",
            "devices": [
                {
                    "type": "battery",
                    "device_name": "battery_peak",
                    "capacity": 11.0,
                    "max_power": 5.5,
                    "end_soc_target": 5.5,
                },
                {
                    "type": "gen",
                    "device_name": "gen_roof",
                    "p_max": 4.8,
                    "p_min": 0.96,
                    "ramp_up": 0.5,
                    "ramp_down": 0.5,
                },
                {
                    "type": "demand",
                    "device_name": "demand_main",
                    "peak_power_kW": 4.0,
                },
                {
                    "type": "solar",
                    "device_name": "solar_main",
                    "peak_power_kW": 3.0,
                },
            ],
        },
    ]
