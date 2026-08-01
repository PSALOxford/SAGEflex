"""Grouped-agent distribution-network environment.

``SAGEflexBase`` owns grouped-agent layout, typed device execution, profile
expansion, reset, and observations. This module adds the three-phase feeder
state and the distribution-network part of the step protocol.
"""

from __future__ import annotations

from typing import Any

import chex
from flax import struct
import jax
import jax.numpy as jnp
import numpy as np

from ..data.providers import BaseEpisodeProvider
from ..data.profile_schema import require_exact_name
from .env_base import SAGEflexBase
from .logic import (
    DEFAULT_ENV_LOGIC,
    EnvLogic,
    NetworkOutput,
    NetworkStateUpdate,
)
from .networks.api import (
    NetworkBackend,
    NetworkStep,
    require_normal_float32,
    require_non_negative_integer,
    require_non_negative_float,
    require_positive_float,
    require_voltage_bounds,
)
from .numerics import (
    float32_division_upper_bound as _float32_division_upper_bound,
    float32_reduction_upper_bound as _float32_reduction_bound,
)
from .differentiability import DISTNET_V0_DIFFERENTIABILITY
from .types import EnvState


@struct.dataclass
class EnvParams:
    """Network-side knobs most users tweak when changing feeder limits."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = None
    solver_failure_penalty: float = 1.0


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
class State(EnvState):
    """Global distribution state.

    Physical device arrays use float32 shape ``(D,)``. Profile leaves use
    their exact schema target size ``float32 (N_target,)``. Network summaries
    are float32 scalars.
    """

    substation_power: chex.Array  # float32 scalar
    v_min_A: chex.Array  # float32 scalar
    v_max_A: chex.Array  # float32 scalar
    v_min_B: chex.Array  # float32 scalar
    v_max_B: chex.Array  # float32 scalar
    v_min_C: chex.Array  # float32 scalar
    v_max_C: chex.Array  # float32 scalar
    max_line_loading: chex.Array  # float32 scalar
    network_state: Any  # backend-specific fixed-shape PyTree


class DistNetEnv(SAGEflexBase):
    """Grouped agents controlling typed devices on a distribution feeder."""

    @staticmethod
    def _resolve_capacity_scaler(
        env_params: EnvParams,
        network_name: str,
        num_devices: int,
    ) -> EnvParams:
        """Select a tested feeder scale unless the config provides one."""
        capacity_scaler = env_params.capacity_scaler
        if capacity_scaler is None:
            v_min_key = round(float(env_params.v_min), 2)
            device_bucket = (
                "1000_plus" if int(num_devices) >= 1000 else "default"
            )
            rule_key = (str(network_name), v_min_key, device_bucket)
            fallback_key = (str(network_name), v_min_key, "default")
            capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(rule_key)
            if capacity_scaler is None:
                capacity_scaler = _AUTO_CAPACITY_SCALER_RULES.get(fallback_key)
            if capacity_scaler is None:
                raise ValueError(
                    "No automatic capacity_scaler rule for "
                    f"network_name={network_name!r}, "
                    f"v_min={float(env_params.v_min):.3f}, "
                    f"num_devices={int(num_devices)}. Set "
                    "EnvParams(capacity_scaler=...) explicitly or add a rule."
                )
        return env_params.replace(
            capacity_scaler=require_positive_float(
                capacity_scaler,
                "capacity_scaler",
            )
        )

    def _network_definition(
        self,
        network_name: str,
        network_seed: int,
        hours: int,
        dt: float,
        env_params: EnvParams,
    ) -> tuple[type[DistributionBackend], dict[str, Any]]:
        """Return the backend class and its explicit construction arguments."""
        from .networks.distribution import DistributionBackend

        meter_to_bus: list[int | None] = []
        for agent, device_indices in zip(
            self.agents, self.agent_device_indices, strict=True
        ):
            requested = {
                self.requested_device_net_indices[device_idx]
                for device_idx in device_indices
                if self.requested_device_net_indices[device_idx] is not None
            }
            if len(requested) > 1:
                raise ValueError(
                    f"Agent {agent!r} requests several network locations "
                    f"{tuple(sorted(requested))}; one logical meter must map "
                    "to exactly one backend bus."
                )
            meter_to_bus.append(next(iter(requested), None))
        return DistributionBackend, {
            "network_name": network_name,
            "num_meters": self.num_agents,
            "seed": network_seed,
            "v_min": env_params.v_min,
            "v_max": env_params.v_max,
            "i_limit": env_params.line_amp_limit,
            "episode_length": int(round(hours / dt)),
            "meter_to_bus": meter_to_bus,
            "pf_method": self.pf_method,
        }

    def _configure_global_constraint_interface(self) -> None:
        """Publish the feeder constraint names consumed by trainers."""
        self.global_constraint_names = ["voltage", "network_failure"]
        self.global_constraint_original_names = {
            "voltage": "voltage_pu",
            "network_failure": "network_failure_flag",
        }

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
        solver_failure_penalty = require_non_negative_float(
            env_params.solver_failure_penalty,
            "solver_failure_penalty",
        )
        v_min, v_max = require_voltage_bounds(
            env_params.v_min,
            env_params.v_max,
            "distribution voltage bounds",
        )
        line_amp_limit = require_positive_float(
            env_params.line_amp_limit,
            "line_amp_limit",
        )
        env_params = env_params.replace(
            solver_failure_penalty=solver_failure_penalty,
            v_min=v_min,
            v_max=v_max,
            line_amp_limit=line_amp_limit,
        )

        hours, dt, _ = self._validate_horizon(hours, dt)
        network_seed = require_non_negative_integer(
            network_seed, "network_seed"
        )
        network_name = require_exact_name(network_name, "network_name")

        mode = self._validate_mode(mode)
        self.pf_method = None if mode == "train" else "no_grad"
        layout = self._process_agent_configs(
            agent_configs,
            action_type,
            action_nbins,
            env_logic.device_specs,
        )
        self._validate_provider_structure(
            episode_provider,
            layout.agent_configs,
            env_logic.device_specs,
            env_logic.agent_spec,
        )
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=layout.mapping.num_controllable_devices,
        )

        self.profile_seed = network_seed
        self._install_agent_device_layout(layout)
        # Global names are static task metadata. Publish them before block
        # construction so name collisions fail before numerical hook checks.
        self._configure_global_constraint_interface()
        self.network_backend_cls, self.network_backend_kwargs = self._network_definition(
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
            env_logic=env_logic,
            network_backend=network_backend,
        )

        self._publish_grouped_interface(self._network_device_indices())
        self._validate_network_constraint_normalisations()
        self.differentiability_signature = DISTNET_V0_DIFFERENTIABILITY

    def _validate_network_constraint_normalisations(self) -> None:
        """Build the finite scalar used by the feeder voltage constraint."""
        network = self._distribution_physics().network
        normalisation = require_normal_float32(
            (network.v_max - network.v_min)
            / 2.0
            * self.episode_length,
            "distribution voltage constraint normalisation",
        )
        self.distribution_voltage_normalisation = jnp.asarray(
            normalisation,
            dtype=jnp.float32,
        )
        try:
            voltage_bound = self.network_numeric_bounds.voltage_abs_pu
            voltage_reference = np.float32(
                max(abs(network.v_min), abs(network.v_max), 1.0)
            )
            one_sided_margin_bound = _float32_reduction_bound(
                np.asarray(
                    [voltage_bound, voltage_reference],
                    dtype=np.float32,
                ),
                "Maximum one-sided distribution voltage margin",
            )
            margin_bound = _float32_reduction_bound(
                np.asarray(
                    [one_sided_margin_bound, one_sided_margin_bound],
                    dtype=np.float32,
                ),
                "Maximum two-sided distribution voltage violation",
            )
            observation_denominator = require_normal_float32(
                max(
                    (self.env_params.v_max - self.env_params.v_min) / 2.0,
                    1.0e-6,
                ),
                "distribution voltage observation normalisation",
            )
            observation_numerator = _float32_reduction_bound(
                np.asarray([voltage_bound, 1.0], dtype=np.float32),
                "Maximum distribution voltage observation numerator",
            )
            _float32_division_upper_bound(
                float(margin_bound),
                float(normalisation),
                "Maximum normalised distribution voltage margin",
            )
            _float32_division_upper_bound(
                float(observation_numerator),
                float(observation_denominator),
                "Maximum normalised distribution voltage observation",
            )
        except ValueError as exc:
            raise ValueError(
                "Distribution voltage constraints and observations must "
                "remain finite in float32 over the backend output domain."
            ) from exc

    def _distribution_physics(self) -> DistributionBackend:
        """Return the feeder backend used by the default task interpreter."""
        from .networks.distribution import DistributionBackend

        if not isinstance(self.network_backend, DistributionBackend):
            raise TypeError(
                "DistNet default logic requires a DistributionBackend."
            )
        return self.network_backend

    def _build_state(
        self,
        t,
        soc,
        indoor_temp,
        gen_p,
        profile_values,
        sub_power,
        v_min_A,
        v_max_A,
        v_min_B,
        v_max_B,
        v_min_C,
        v_max_C,
        line_load,
        user_state,
        network_state,
    ) -> State:
        """Build the typed state from physical arrays and exact profile leaves."""
        dtype = jnp.float32
        return State(
            t=jnp.asarray(t, dtype=jnp.int32),
            soc=jnp.asarray(soc, dtype=dtype),
            indoor_temp=jnp.asarray(indoor_temp, dtype=dtype),
            gen_p_prev=jnp.asarray(gen_p, dtype=dtype),
            profile_values=profile_values,
            substation_power=jnp.asarray(sub_power, dtype=dtype),
            v_min_A=jnp.asarray(v_min_A, dtype=dtype),
            v_max_A=jnp.asarray(v_max_A, dtype=dtype),
            v_min_B=jnp.asarray(v_min_B, dtype=dtype),
            v_max_B=jnp.asarray(v_max_B, dtype=dtype),
            v_min_C=jnp.asarray(v_min_C, dtype=dtype),
            v_max_C=jnp.asarray(v_max_C, dtype=dtype),
            max_line_loading=jnp.asarray(line_load, dtype=dtype),
            user_state=user_state,
            network_state=network_state,
        )

    def standard_network_output(self, backend_step: NetworkStep) -> NetworkOutput:
        """Interpret typed feeder measurements for the default DistNet task."""
        from .networks.distribution import DistributionMeasurements

        measurements = backend_step.measurements
        if not isinstance(measurements, DistributionMeasurements):
            raise TypeError(
                "DistNet default logic requires DistributionMeasurements."
            )
        network = self._distribution_physics().network
        num_phases = int(network.base_sl.shape[0])
        num_lines = int(network.pf_model.line_Yseries.shape[0])
        self._require_float32_shape(
            measurements.bus_voltage_pu,
            "distribution bus_voltage_pu",
            (num_phases,),
        )
        self._require_float32_shape(
            measurements.line_current_A,
            "distribution line_current_A",
            (num_lines, 3),
        )
        self._require_float32_shape(
            measurements.meter_voltage_pu,
            "distribution meter_voltage_pu",
            (self.num_agents,),
        )
        measurement_domain_valid = jnp.all(
            jnp.stack(
                (
                    jnp.all(
                        jnp.abs(measurements.bus_voltage_pu)
                        <= self.network_numeric_bounds.voltage_abs_pu
                    ),
                    jnp.all(
                        jnp.abs(measurements.meter_voltage_pu)
                        <= self.network_numeric_bounds.voltage_abs_pu
                    ),
                    jnp.all(
                        jnp.abs(measurements.line_current_A)
                        <= self.network_numeric_bounds.line_current_abs_A
                    ),
                )
            )
        )
        backend_step = backend_step.replace(
            status=backend_step.status.replace(
                converged=jnp.logical_and(
                    backend_step.status.converged,
                    measurement_domain_valid,
                )
            )
        )
        v_mag = measurements.bus_voltage_pu
        v_local_obs = measurements.meter_voltage_pu[self.device_to_agent]
        line_load = jnp.max(measurements.line_current_A)
        # Restrict summaries to valid phases; absent phases are ignored by NaN
        # reductions exactly as in the original feeder implementation.
        v_valid = v_mag[network.non_zero_idx]
        v_A = jnp.where(network.non_zero_idx % 3 == 0, v_valid, jnp.nan)
        v_B = jnp.where(network.non_zero_idx % 3 == 1, v_valid, jnp.nan)
        v_C = jnp.where(network.non_zero_idx % 3 == 2, v_valid, jnp.nan)
        lower_margin = jnp.max(network.v_min - v_valid)
        upper_margin = jnp.max(v_valid - network.v_max)
        raw_margin = jnp.where(
            jnp.logical_or(lower_margin > 0.0, upper_margin > 0.0),
            jax.nn.relu(lower_margin) + jax.nn.relu(upper_margin),
            jnp.maximum(lower_margin, upper_margin),
        ).astype(jnp.float32)
        raw_violation = (
            jax.nn.relu(lower_margin) + jax.nn.relu(upper_margin)
        ).astype(jnp.float32)
        converged = backend_step.status.converged
        failure_violation = jnp.logical_not(converged).astype(jnp.float32)
        failure_margin = jnp.where(converged, -1.0, 1.0).astype(jnp.float32)
        normalisation = self.distribution_voltage_normalisation
        dtype = jnp.float32
        return NetworkOutput(
            backend_step=backend_step,
            state_update=NetworkStateUpdate(
                substation_power=backend_step.substation_p_kW,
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
                    raw_violation / normalisation, dtype=dtype
                ),
                "network_failure": failure_violation,
            },
            raw_constraints={
                "voltage_pu": jnp.asarray(
                    raw_violation, dtype=dtype
                ),
                "network_failure_flag": failure_violation,
            },
            normalised_constraint_margins={
                "voltage": jnp.asarray(
                    raw_margin / normalisation,
                    dtype=dtype,
                ),
                "network_failure": failure_margin,
            },
            raw_constraint_margins={
                "voltage_pu": jnp.asarray(
                    raw_margin,
                    dtype=dtype,
                ),
                "network_failure_flag": failure_margin,
            },
            constraint_applicability={
                "voltage": converged,
                "network_failure": jnp.asarray(True, dtype=jnp.bool_),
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
