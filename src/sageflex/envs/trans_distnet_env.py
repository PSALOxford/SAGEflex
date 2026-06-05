"""Hierarchical transmission + distribution environment."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any

import chex
import jax
import jax.numpy as jnp
from flax import struct

from .distnet_env import DistNetEnv, EnvParams as DistNetEnvParams, State
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockTransmissionNetwork
from .registry import register_env
from ..data.providers import BaseEpisodeProvider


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
        data_size: int = 30,
        test_prop: float = 0.2,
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
    ):
        # DistNetEnv builds the device blocks, distribution PF block, profiles,
        # and grouped-agent interface. This env then attaches transmission PF.
        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            data_size=data_size,
            test_prop=test_prop,
            mode=mode,
            network_seed=network_seed,
            network_name=network_name,
            env_params=env_params,
            action_type=action_type,
            action_nbins=action_nbins,
            episode_provider=episode_provider,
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

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self, key: chex.PRNGKey, state: State, actions: dict[str, chex.Array]
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        del key
        raw_action_batch = self._agent_actions_to_device_actions(actions)

        # 1) Run device physics blocks and collect their net-load contributions.
        next_soc = state.soc
        next_indoor_temp = state.indoor_temp
        next_gen_p = state.gen_p_prev
        buffers = self._init_step_buffers()
        bat_idc = self.bat_indices if self.batched_batteries is not None else None
        hp_idc = self.hp_indices if self.batched_heat_pumps is not None else None
        gen_idc = self.gen_indices if self.batched_gens is not None else None

        next_soc, buffers, res_bat = self._run_typed_block(
            batched_block=self.batched_batteries,
            block_cls=BlockBattery,
            device_idx=bat_idc,
            next_state_array=next_soc,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_indoor_temp, buffers, res_hp = self._run_typed_block(
            batched_block=self.batched_heat_pumps,
            block_cls=BlockHeatPump,
            device_idx=hp_idc,
            next_state_array=next_indoor_temp,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )
        next_gen_p, buffers, res_gen = self._run_typed_block(
            batched_block=self.batched_gens,
            block_cls=BlockGen,
            device_idx=gen_idc,
            next_state_array=next_gen_p,
            state=state,
            raw_action_batch=raw_action_batch,
            buffers=buffers,
        )

        # 2) Solve distribution PF with device net loads.
        device_net_load_contribs_va = (
            buffers.net_load_contribs + 0.2j * buffers.net_load_contribs
        ).astype(jnp.complex64) * 1000.0

        res_distribution = self.distribution_network.step(
            state, device_net_load_contribs_va, pf_method=self.pf_method
        )
        v_mag, i_mag, v_local_obs = res_distribution.next_phys_state
        substation_power = res_distribution.net_load_contrib
        line_load = res_distribution.actual_power

        # 3) Feed distribution slack real power into transmission PF.
        res_transmission = self.transmission_network.step(
            distribution_slack_p_kw=res_distribution.slack_p_kw,
            num_iterations=self.transmission_num_iterations,
        )
        transmission_v_mag, _, transmission_branch_mva = res_transmission.next_phys_state
        transmission_constraint_v_mag = transmission_v_mag[
            self.transmission_network.voltage_constraint_idx
        ]

        agent_net_load_contribs = self._sum_devices_to_agents(buffers.net_load_contribs)
        agent_meter_imports = jax.nn.relu(agent_net_load_contribs)
        agent_meter_exports = jax.nn.relu(-agent_net_load_contribs)
        agent_p_imp = state.p_imp[self.agent_meter_device_idx]
        agent_p_exp = state.p_exp[self.agent_meter_device_idx]
        # Agent rewards use the same local device and tariff accounting as DistNetEnv.
        agent_energy_cost = (
            agent_meter_imports * agent_p_imp - agent_meter_exports * agent_p_exp
        ) * self.dt
        agent_local_raw_cost = self._sum_devices_to_agents(buffers.local_raw_cost)
        agent_raw_cost = (agent_local_raw_cost + agent_energy_cost).astype(jnp.float32)

        agent_normalised_soc_vio = self._sum_devices_to_agents(buffers.normalised_soc_vio)
        agent_normalised_end_soc_vio = self._sum_devices_to_agents(
            buffers.normalised_end_soc_vio
        )
        agent_normalised_temp_vio = self._sum_devices_to_agents(buffers.normalised_temp_vio)
        agent_normalised_end_temp_vio = self._sum_devices_to_agents(
            buffers.normalised_end_temp_vio
        )
        agent_normalised_ramp_vio = self._sum_devices_to_agents(buffers.normalised_ramp_vio)

        raw_vios = self._build_raw_violation_buffers(
            bat_idx=bat_idc,
            bat_result=res_bat,
            hp_idx=hp_idc,
            hp_result=res_hp,
            gen_idx=gen_idc,
            gen_result=res_gen,
        )
        agent_raw_soc_vio = self._sum_devices_to_agents(raw_vios.soc_step)
        agent_raw_end_soc_vio = self._sum_devices_to_agents(raw_vios.soc_end)
        agent_raw_temp_vio = self._sum_devices_to_agents(raw_vios.temp_step)
        agent_raw_end_temp_vio = self._sum_devices_to_agents(raw_vios.temp_end)
        agent_raw_ramp_vio = self._sum_devices_to_agents(raw_vios.ramp)

        t_safe = jnp.clip(state.t + 1, 0, self.episode_length - 1)

        non_zero_idx = self.distribution_network.non_zero_idx
        v_valid = v_mag[non_zero_idx]
        v_A = jnp.where(non_zero_idx % 3 == 0, v_valid, jnp.nan)
        v_B = jnp.where(non_zero_idx % 3 == 1, v_valid, jnp.nan)
        v_C = jnp.where(non_zero_idx % 3 == 2, v_valid, jnp.nan)

        next_state = self._build_state(
            episode_batch_idx=state.episode_batch_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=state.outdoor_temp_ts[:, t_safe],
            sub_power=substation_power,
            v_min_A=jnp.nanmin(v_A),
            v_max_A=jnp.nanmax(v_A),
            v_min_B=jnp.nanmin(v_B),
            v_max_B=jnp.nanmax(v_B),
            v_min_C=jnp.nanmin(v_C),
            v_max_C=jnp.nanmax(v_C),
            line_load=line_load,
            demand=state.demand_ts[:, t_safe],
            solar=state.solar_ts[:, t_safe],
            p_imp=state.p_imp_ts[:, t_safe],
            p_exp=state.p_exp_ts[:, t_safe],
            demand_ts=state.demand_ts,
            solar_ts=state.solar_ts,
            p_imp_ts=state.p_imp_ts,
            p_exp_ts=state.p_exp_ts,
            outdoor_temp_ts=state.outdoor_temp_ts,
        )

        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done

        mean_power_scale = jnp.maximum(
            self.max_power_list.mean(), jnp.asarray(1e-6, dtype=jnp.float32)
        )
        # 4) Publish separate distribution and transmission global constraints.
        infos = {
            "normalised": {
                "agent_costs": (agent_raw_cost / mean_power_scale * 200).astype(
                    jnp.float32
                ),
                "agent_constraints": {
                    "soc_step": agent_normalised_soc_vio.astype(jnp.float32),
                    "soc_end": agent_normalised_end_soc_vio.astype(jnp.float32),
                    "temp_step": agent_normalised_temp_vio.astype(jnp.float32),
                    "temp_end": agent_normalised_end_temp_vio.astype(jnp.float32),
                    "gen_ramp": agent_normalised_ramp_vio.astype(jnp.float32),
                },
                "global_cost_extra": jnp.float32(0.0),
                "global_constraints": {
                    "distribution_voltage": jnp.asarray(
                        res_distribution.normalised_voltage_vio, dtype=jnp.float32
                    ),
                    "transmission_voltage": jnp.asarray(
                        res_transmission.normalised_voltage_vio, dtype=jnp.float32
                    ),
                    "transmission_lineflow": jnp.asarray(
                        res_transmission.normalised_substation_power_vio,
                        dtype=jnp.float32,
                    ),
                },
            },
            "original": {
                "agent_costs_GBP": agent_raw_cost.astype(jnp.float32),
                "agent_constraints": {
                    "soc_step_kWh": agent_raw_soc_vio,
                    "soc_end_kWh": agent_raw_end_soc_vio,
                    "temp_step_degC": agent_raw_temp_vio,
                    "temp_end_degC": agent_raw_end_temp_vio,
                    "gen_ramp_kW": agent_raw_ramp_vio,
                },
                "global_cost_extra_GBP": jnp.float32(0.0),
                "global_constraints": {
                    "distribution_voltage_pu": jnp.asarray(
                        res_distribution.raw_voltage_vio, dtype=jnp.float32
                    ),
                    "transmission_voltage_pu": jnp.asarray(
                        res_transmission.raw_voltage_vio, dtype=jnp.float32
                    ),
                    "transmission_lineflow_mva": jnp.asarray(
                        res_transmission.raw_substation_power_vio,
                        dtype=jnp.float32,
                    ),
                    "distribution_slack_p_kw": jnp.asarray(
                        res_distribution.slack_p_kw, dtype=jnp.float32
                    ),
                    "transmission_lineflow_actual_mva": jnp.max(
                        transmission_branch_mva
                    ).astype(jnp.float32),
                    "transmission_constraint_voltage_min_pu": jnp.min(
                        transmission_constraint_v_mag
                    ).astype(jnp.float32),
                    "transmission_constraint_voltage_max_pu": jnp.max(
                        transmission_constraint_v_mag
                    ).astype(jnp.float32),
                },
            },
        }

        obs_dict = self.get_obs(next_state, v_local_obs)
        return obs_dict, next_state, {}, dones, infos
