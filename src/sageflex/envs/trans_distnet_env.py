"""Hierarchical transmission + distribution environment."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from .distnet_env import (
    DistNetEnv,
    EnvParams as DistNetEnvParams,
    State,
)
from .env_base import AgentStepMetrics, DeviceStep
from .env_blocks import BlockTransmissionNetwork
from .environment_definition import (
    DEFAULT_ENVIRONMENT_DEFINITION,
    EnvironmentDefinition,
    NetworkStateUpdate,
    NetworkStep,
    TelemetryField,
)
from .registry import register_env


@struct.dataclass
class EnvParams(DistNetEnvParams):
    """Hierarchical network knobs."""

    transmission_v_min: float = 0.94
    transmission_v_max: float = 1.06
    transmission_line_mva_limit: float | None = None


@register_env("TransDistNet-v0")
@register_env("trans_distnet_env")
@register_env("trans_distnet")
class TransDistNetEnv(DistNetEnv):
    """
    Distribution-first environment with an AC transmission solve.

    The distribution feeder is treated as a PV bus in the transmission network:
    only the feeder slack real power is injected into the transmission PF, while
    transmission-side Q at the connection bus is solved by the NR system.
    """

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
        transmission_case: str = "case14",
        transmission_connection_bus: int = 10,
        transmission_num_iterations: int = 10,
        transmission_power_scale: float | None = None,
        environment_definition: EnvironmentDefinition = (
            DEFAULT_ENVIRONMENT_DEFINITION
        ),
    ):
        # DistNetEnv builds the device blocks, distribution PF block, profiles,
        # and grouped-agent interface. This env then attaches transmission PF.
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
            environment_definition=environment_definition,
        )
        self.distribution_network = self.network
        self.transmission_case = str(transmission_case)
        self.transmission_connection_bus = int(transmission_connection_bus)
        self.transmission_num_iterations = int(transmission_num_iterations)

        # Use the no-action feeder slack import as the reference for automatic
        # transmission scaling when no explicit scale is supplied.
        baseline_dist_p_mw = self._estimate_distribution_baseline_p_mw()
        self.transmission_network = BlockTransmissionNetwork.create(
            case_name=self.transmission_case,
            connection_bus=self.transmission_connection_bus,
            distribution_base_p_mw=baseline_dist_p_mw,
            distribution_power_scale=transmission_power_scale,
            v_min=env_params.transmission_v_min,
            v_max=env_params.transmission_v_max,
            line_mva_limit=env_params.transmission_line_mva_limit,
            episode_length=self.episode_length,
        )

    def _configure_global_constraint_interface(self) -> None:
        """Publish the coupled distribution/transmission constraint names."""
        self.global_constraint_names = [
            "distribution_voltage",
            "transmission_voltage",
            "transmission_lineflow",
        ]
        self.global_constraint_original_names = {
            "distribution_voltage": "distribution_voltage_pu",
            "transmission_voltage": "transmission_voltage_pu",
            "transmission_lineflow": "transmission_lineflow_mva",
        }

    def _estimate_distribution_baseline_p_mw(self) -> float:
        """Estimate feeder baseline import used to scale against transmission load."""
        dummy_state = SimpleNamespace(voltage_penalty_coeff=0.0)
        zero_loads = jnp.zeros((self.num_devices,), dtype=jnp.complex128)
        res_network = self.distribution_network.step(
            dummy_state, zero_loads, pf_method="no_grad"
        )
        return float(res_network.slack_p_kw) / 1000.0

    def _step_network(
        self,
        state: State,
        device_step: DeviceStep,
        agent_metrics: AgentStepMetrics,
    ) -> NetworkStep:
        """Solve distribution and transmission networks in their fixed order."""
        del agent_metrics
        device_net_load_contribs_va = (
            device_step.buffers.net_load_contribs
            + 1j
            * self.device_q_over_p
            * device_step.buffers.net_load_contribs
        ).astype(jnp.complex64) * 1000.0

        res_distribution = self.distribution_network.step(
            state, device_net_load_contribs_va, pf_method=self.pf_method
        )
        v_mag, _, v_local_obs = res_distribution.next_phys_state
        substation_power = res_distribution.net_load_contrib
        line_load = res_distribution.actual_power

        # The distribution feeder is represented by one transmission injection.
        res_transmission = self.transmission_network.step(
            distribution_slack_p_kw=res_distribution.slack_p_kw,
            num_iterations=self.transmission_num_iterations,
        )
        transmission_v_mag, _, transmission_branch_mva = res_transmission.next_phys_state
        transmission_constraint_v_mag = transmission_v_mag[
            self.transmission_network.voltage_constraint_idx
        ]

        non_zero_idx = self.distribution_network.non_zero_idx
        v_valid = v_mag[non_zero_idx]
        v_A = jnp.where(non_zero_idx % 3 == 0, v_valid, jnp.nan)
        v_B = jnp.where(non_zero_idx % 3 == 1, v_valid, jnp.nan)
        v_C = jnp.where(non_zero_idx % 3 == 2, v_valid, jnp.nan)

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
                "distribution_voltage": jnp.asarray(
                    res_distribution.normalised_voltage_vio, dtype=dtype
                ),
                "transmission_voltage": jnp.asarray(
                    res_transmission.normalised_voltage_vio, dtype=dtype
                ),
                "transmission_lineflow": jnp.asarray(
                    res_transmission.normalised_substation_power_vio,
                    dtype=dtype,
                ),
            },
            raw_constraints={
                "distribution_voltage_pu": jnp.asarray(
                    res_distribution.raw_voltage_vio, dtype=dtype
                ),
                "transmission_voltage_pu": jnp.asarray(
                    res_transmission.raw_voltage_vio, dtype=dtype
                ),
                "transmission_lineflow_mva": jnp.asarray(
                    res_transmission.raw_substation_power_vio, dtype=dtype
                ),
            },
            normalised_constraint_margins={
                "distribution_voltage": jnp.asarray(
                    res_distribution.normalised_voltage_margin,
                    dtype=dtype,
                ),
                "transmission_voltage": jnp.asarray(
                    res_transmission.normalised_voltage_margin,
                    dtype=dtype,
                ),
                "transmission_lineflow": jnp.asarray(
                    res_transmission.normalised_substation_power_margin,
                    dtype=dtype,
                ),
            },
            raw_constraint_margins={
                "distribution_voltage_pu": jnp.asarray(
                    res_distribution.raw_voltage_margin,
                    dtype=dtype,
                ),
                "transmission_voltage_pu": jnp.asarray(
                    res_transmission.raw_voltage_margin,
                    dtype=dtype,
                ),
                "transmission_lineflow_mva": jnp.asarray(
                    res_transmission.raw_substation_power_margin,
                    dtype=dtype,
                ),
            },
            constraint_applicability={
                "distribution_voltage": jnp.asarray(True, dtype=jnp.bool_),
                "transmission_voltage": jnp.asarray(True, dtype=jnp.bool_),
                "transmission_lineflow": jnp.asarray(
                    self.transmission_network.line_mva_limit > 0,
                    dtype=jnp.bool_,
                ),
            },
            telemetry={
                "distribution_slack_p_kW": jnp.asarray(
                    res_distribution.slack_p_kw, dtype=dtype
                ),
                "transmission_lineflow_actual_MVA": jnp.asarray(
                    jnp.max(transmission_branch_mva), dtype=dtype
                ),
                "transmission_constraint_voltage_min_pu": jnp.asarray(
                    jnp.min(transmission_constraint_v_mag), dtype=dtype
                ),
                "transmission_constraint_voltage_max_pu": jnp.asarray(
                    jnp.max(transmission_constraint_v_mag), dtype=dtype
                ),
            },
        )

    def _network_telemetry_schema(self) -> tuple[TelemetryField, ...]:
        """Declare transmission diagnostics kept out of trainer infos."""
        return (
            TelemetryField("distribution_slack_p_kW", (), "kW"),
            TelemetryField("transmission_lineflow_actual_MVA", (), "MVA"),
            TelemetryField(
                "transmission_constraint_voltage_min_pu", (), "pu"
            ),
            TelemetryField(
                "transmission_constraint_voltage_max_pu", (), "pu"
            ),
        )
