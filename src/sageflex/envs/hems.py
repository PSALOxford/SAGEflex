"""
Grouped-agent HEMS environment.

This mirrors the grouped-agent execution model used by DistNetEnv, but swaps
the three-phase power-flow network block for a simple aggregate substation
capacity model.
"""

import copy
from functools import partial
from typing import Any

import chex
import jax
import jax.numpy as jnp
from flax import struct

from ..jaxmarl_util.spaces import Box
from .distnet_env import DistNetEnv, build_plot_demo_agent_configs
from .env_base import SAGEflexBase
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetworkSimple
from .registry import register_env


@struct.dataclass
class EnvParams:
    """Hyperparameters for the simple grouped-agent HEMS environment."""

    line_amp_limit: float = 300.0
    v_min: float = 0.95
    v_max: float = 1.05
    capacity_scaler: float | None = 1.0
    substation_cap: float = 10.0
    substation_cap_reverse: float = 8.0
    overflow_penalty_coeff: float = 1.0


@struct.dataclass
class State:
    """Grouped-agent HEMS state matching DistNetEnv's public protocol."""

    data_idx: int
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
    soc_t_penalty_coeff: float = 0.0
    soc_end_penalty_coeff: float = 0.0
    ramp_penalty_coeff: float = 0.0
    temp_t_penalty_coeff: float = 0.0
    temp_end_penalty_coeff: float = 0.0
    voltage_penalty_coeff: float = 0.0
    overflow_penalty_coeff: float = 0.0


@register_env("HEMS-v0")
@register_env("hems")
class HEMS(DistNetEnv):
    """Grouped-agent HEMS with simple aggregate network constraints."""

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
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "hems",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
    ):
        if agent_configs is None:
            raise ValueError(
                "HEMS requires explicit `agent_configs` in grouped-agent format."
            )
        agent_configs = copy.deepcopy(agent_configs)

        num_control_agents = len(agent_configs)
        (
            agent_configs_complete,
            device_configs,
            agent_names,
            requested_device_net_indices,
            agent_device_indices,
            agent_device_types,
            agent_device_names,
            device_to_agent,
        ) = self._process_agent_configs(agent_configs, action_type, action_nbins)
        num_devices = len(device_configs)

        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=num_devices,
        )
        self.env_params = env_params
        self.profile_seed = int(network_seed)
        self.agent_configs_complete = agent_configs_complete
        self.agent_configs = self.agent_configs_complete
        self.device_configs = device_configs
        self.requested_device_net_indices = tuple(requested_device_net_indices)
        self.agent_device_indices = tuple(agent_device_indices)
        self.agent_device_indices_jax = tuple(
            jnp.asarray(device_indices, dtype=jnp.int32)
            for device_indices in self.agent_device_indices
        )
        self.agent_device_types = tuple(agent_device_types)
        self.agent_device_names = tuple(agent_device_names)
        self.device_to_agent = device_to_agent
        self.agent_meter_device_idx = jnp.asarray(
            [int(device_indices[0]) for device_indices in self.agent_device_indices],
            dtype=jnp.int32,
        )
        self.agent_action_dims = tuple(
            len(device_indices) for device_indices in self.agent_device_indices
        )

        self.network_cls = BlockNetworkSimple
        self.network_kwargs = dict(
            substation_cap=float(env_params.substation_cap * env_params.capacity_scaler),
            substation_cap_reverse=float(
                env_params.substation_cap_reverse * env_params.capacity_scaler
            ),
            episode_length=float(int(round(hours / dt))),
        )

        SAGEflexBase.__init__(
            self,
            agent_configs=self.device_configs,
            hours=hours,
            dt=dt,
            data_size=data_size,
            test_prop=test_prop,
            mode=mode,
            network_seed=self.profile_seed,
            network_name=network_name,
            action_type=action_type,
            num_devices=num_devices,
            env_params=env_params,
        )

        resolved_device_net_indices = [
            device_idx if net_idx is None else int(net_idx)
            for device_idx, net_idx in enumerate(self.requested_device_net_indices)
        ]
        self.device_net_indices = jnp.asarray(
            resolved_device_net_indices, dtype=jnp.int32
        )
        type_to_code = {"battery": 0, "heat_pump": 1, "gen": 2}
        self.device_type_codes = jnp.asarray(
            [type_to_code[a_type] for a_type in self.device_types_list],
            dtype=jnp.int32,
        )

        self.num_agents = num_control_agents
        self.agents = list(agent_names)
        self.action_spaces = {
            agent: Box(-1, 1, (self.agent_action_dims[agent_idx],))
            for agent_idx, agent in enumerate(self.agents)
        }

        self.agent_net_indices = tuple(
            self.device_net_indices[device_indices]
            for device_indices in self.agent_device_indices_jax
        )
        self.agent_type_codes = tuple(
            self.device_type_codes[device_indices]
            for device_indices in self.agent_device_indices_jax
        )
        self.agent_types_list = [
            "+".join(device_types) for device_types in self.agent_device_types
        ]
        self.device_owner_names = [
            self.agents[int(self.device_to_agent[device_idx])]
            for device_idx in range(self.num_devices)
        ]
        self.device_local_names = [str(cfg["device_name"]) for cfg in self.device_configs]
        self.device_display_names = [
            f"{self.device_owner_names[device_idx]} | {self.device_local_names[device_idx]}"
            for device_idx in range(self.num_devices)
        ]
        self.n_bat = int(self.bat_indices.shape[0])
        self.n_hp = int(self.hp_indices.shape[0])
        self.n_gen = int(self.gen_indices.shape[0])

        self.agent_constraint_names = [
            "soc_step",
            "soc_end",
            "temp_step",
            "temp_end",
            "gen_ramp",
        ]
        self.global_constraint_names = ["substation"]
        self.global_constraint_original_names = {"substation": "substation_kW"}
        self.agent_constraint_denoms = {
            "soc_step": max(1, self.n_bat),
            "soc_end": max(1, self.n_bat),
            "temp_step": max(1, self.n_hp),
            "temp_end": max(1, self.n_hp),
            "gen_ramp": max(1, self.n_gen),
        }
        for agent_idx in range(self.num_agents):
            for local_device_idx, device_idx in enumerate(
                self.agent_device_indices[agent_idx]
            ):
                self.agent_configs[agent_idx]["devices"][local_device_idx][
                    "net_index"
                ] = int(self.device_net_indices[int(device_idx)])

    def _build_state(
        self,
        data_idx,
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
    ) -> State:
        dtype = jnp.float32
        return State(
            data_idx=data_idx,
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
            soc_t_penalty_coeff=self.soc_t_penalty_coeff,
            soc_end_penalty_coeff=self.soc_end_penalty_coeff,
            ramp_penalty_coeff=self.ramp_penalty_coeff,
            temp_t_penalty_coeff=self.temp_t_penalty_coeff,
            temp_end_penalty_coeff=self.temp_end_penalty_coeff,
            voltage_penalty_coeff=jnp.asarray(0.0, dtype=dtype),
            overflow_penalty_coeff=jnp.asarray(
                self.env_params.overflow_penalty_coeff,
                dtype=dtype,
            ),
        )

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        del key
        raw_action_batch = self._agent_actions_to_device_actions(actions)

        next_soc = state.soc
        next_indoor_temp = state.indoor_temp
        next_gen_p = state.gen_p_prev

        device_net_load_contribs = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_actual_power = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_local_raw_cost = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_normalised_soc_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_normalised_end_soc_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_normalised_temp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_normalised_end_temp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_normalised_ramp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)

        total_raw_cost_local = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_raw_cost_gen = jnp.asarray(0.0, dtype=jnp.float32)
        total_normalised_soc_vio_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_normalised_end_soc_vio_bat = jnp.asarray(0.0, dtype=jnp.float32)
        total_normalised_temp_vio_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_normalised_end_temp_vio_hp = jnp.asarray(0.0, dtype=jnp.float32)
        total_normalised_ramp_vio_gen = jnp.asarray(0.0, dtype=jnp.float32)

        if self.batched_batteries is not None:
            bat_idc = self.bat_indices
            v_step_bat = jax.vmap(BlockBattery.step, in_axes=(0, None, None, 0))
            res_bat = v_step_bat(
                self.batched_batteries,
                state,
                raw_action_batch,
                bat_idc,
            )
            (
                next_soc,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_bat,
                total_normalised_soc_vio_bat,
                total_normalised_end_soc_vio_bat,
                _,
                _,
                _,
            ) = self._apply_block_result(
                bat_idc,
                res_bat,
                next_soc,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_bat,
                total_normalised_soc_vio_bat,
                total_normalised_end_soc_vio_bat,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            )

        if self.batched_heat_pumps is not None:
            hp_idc = self.hp_indices
            v_step_hp = jax.vmap(BlockHeatPump.step, in_axes=(0, None, None, 0))
            res_hp = v_step_hp(
                self.batched_heat_pumps,
                state,
                raw_action_batch,
                hp_idc,
            )
            (
                next_indoor_temp,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_hp,
                _,
                _,
                total_normalised_temp_vio_hp,
                total_normalised_end_temp_vio_hp,
                _,
            ) = self._apply_block_result(
                hp_idc,
                res_hp,
                next_indoor_temp,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_hp,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                total_normalised_temp_vio_hp,
                total_normalised_end_temp_vio_hp,
                jnp.asarray(0.0, dtype=jnp.float32),
            )

        if self.batched_gens is not None:
            gen_idc = self.gen_indices
            v_step_gen = jax.vmap(BlockGen.step, in_axes=(0, None, None, 0))
            res_gen = v_step_gen(
                self.batched_gens,
                state,
                raw_action_batch,
                gen_idc,
            )
            (
                next_gen_p,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_gen,
                _,
                _,
                _,
                _,
                total_normalised_ramp_vio_gen,
            ) = self._apply_block_result(
                gen_idc,
                res_gen,
                next_gen_p,
                device_net_load_contribs,
                device_actual_power,
                device_local_raw_cost,
                device_normalised_soc_vio,
                device_normalised_end_soc_vio,
                device_normalised_temp_vio,
                device_normalised_end_temp_vio,
                device_normalised_ramp_vio,
                total_raw_cost_local,
                total_raw_cost_gen,
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
                total_normalised_ramp_vio_gen,
            )

        agent_net_load_contribs = self._sum_devices_to_agents(device_net_load_contribs)
        res_network = self.network.step(state, agent_net_load_contribs)
        substation_power, _, _ = res_network.next_phys_state
        total_raw_substation_vio_kW = res_network.raw_substation_power_vio
        normalised_substation_vio = res_network.normalised_substation_power_vio

        agent_meter_imports = jax.nn.relu(agent_net_load_contribs)
        agent_meter_exports = jax.nn.relu(-agent_net_load_contribs)
        agent_p_imp = state.p_imp[self.agent_meter_device_idx]
        agent_p_exp = state.p_exp[self.agent_meter_device_idx]
        agent_energy_cost = (
            agent_meter_imports * agent_p_imp - agent_meter_exports * agent_p_exp
        ) * self.dt
        agent_local_raw_cost = self._sum_devices_to_agents(device_local_raw_cost)
        agent_raw_cost = (agent_local_raw_cost + agent_energy_cost).astype(jnp.float32)
        total_raw_cost_meter = jnp.sum(agent_energy_cost).astype(jnp.float32)
        total_raw_cost = (total_raw_cost_local + total_raw_cost_meter).astype(jnp.float32)

        agent_normalised_soc_vio = self._sum_devices_to_agents(device_normalised_soc_vio)
        agent_normalised_end_soc_vio = self._sum_devices_to_agents(device_normalised_end_soc_vio)
        agent_normalised_temp_vio = self._sum_devices_to_agents(device_normalised_temp_vio)
        agent_normalised_end_temp_vio = self._sum_devices_to_agents(device_normalised_end_temp_vio)
        agent_normalised_ramp_vio = self._sum_devices_to_agents(device_normalised_ramp_vio)

        # Aggregate raw physical violations (used for logging/original info) to agent order.
        device_raw_soc_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_raw_end_soc_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_raw_temp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_raw_end_temp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        device_raw_ramp_vio = jnp.zeros(self.num_devices, dtype=jnp.float32)
        if self.batched_batteries is not None:
            device_raw_soc_vio = device_raw_soc_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_soc_vio.astype(jnp.float32)))
            device_raw_end_soc_vio = device_raw_end_soc_vio.at[bat_idc].set(jnp.ravel(res_bat.raw_end_soc_vio.astype(jnp.float32)))
        if self.batched_heat_pumps is not None:
            device_raw_temp_vio = device_raw_temp_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_temp_vio.astype(jnp.float32)))
            device_raw_end_temp_vio = device_raw_end_temp_vio.at[hp_idc].set(jnp.ravel(res_hp.raw_end_temp_vio.astype(jnp.float32)))
        if self.batched_gens is not None:
            device_raw_ramp_vio = device_raw_ramp_vio.at[gen_idc].set(jnp.ravel(res_gen.raw_ramp_vio.astype(jnp.float32)))
        agent_raw_soc_vio = self._sum_devices_to_agents(device_raw_soc_vio)
        agent_raw_end_soc_vio = self._sum_devices_to_agents(device_raw_end_soc_vio)
        agent_raw_temp_vio = self._sum_devices_to_agents(device_raw_temp_vio)
        agent_raw_end_temp_vio = self._sum_devices_to_agents(device_raw_end_temp_vio)
        agent_raw_ramp_vio = self._sum_devices_to_agents(device_raw_ramp_vio)

        t_safe = jnp.clip(state.t + 1, 0, self.episode_length - 1)
        d_safe = state.data_idx
        v_const = jnp.asarray(1.0, dtype=jnp.float32)
        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=self.outdoor_temp_profile[d_safe, :, t_safe],
            sub_power=substation_power,
            v_min_A=v_const,
            v_max_A=v_const,
            v_min_B=v_const,
            v_max_B=v_const,
            v_min_C=v_const,
            v_max_C=v_const,
            line_load=jnp.abs(substation_power),
            demand=self.demand_profile[d_safe, :, t_safe],
            solar=self.solar_profile[d_safe, :, t_safe],
            p_imp=self.import_price[d_safe, :, t_safe],
            p_exp=self.export_price[d_safe, :, t_safe],
        )

        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done

        mean_power_scale = jnp.maximum(
            self.max_power_list.mean(),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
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
                    "substation": normalised_substation_vio,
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
                    "substation_kW": total_raw_substation_vio_kW,
                },
            },
        }

        obs_dict = self.get_obs(
            next_state,
            voltage_obs=jnp.ones(self.num_devices, dtype=jnp.float32),
        )
        return obs_dict, next_state, {}, dones, infos

    def get_obs(self, state: State, voltage_obs: chex.Array) -> dict[str, chex.Array]:
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        curr_demand = state.demand
        curr_solar = state.solar
        curr_outdoor_temp = state.outdoor_temp
        curr_p_imp = state.p_imp
        curr_p_exp = state.p_exp
        remaining_steps = jnp.maximum(
            jnp.asarray(1.0, dtype=jnp.float32),
            jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
        ) / self.episode_length

        norm_resource = jnp.zeros(self.num_devices, dtype=jnp.float32)
        urgency = jnp.zeros(self.num_devices, dtype=jnp.float32)
        caps = self.capacity_list + 1e-5
        pmaxs = self.max_power_list + 1e-5
        net_demand_raw = curr_demand - curr_solar

        if self.batched_batteries is not None:
            b_idx = self.bat_indices
            bat_targets = jnp.asarray(
                self.batched_batteries.end_soc_target, dtype=jnp.float32
            )
            norm_resource = norm_resource.at[b_idx].set(state.soc[b_idx] / caps[b_idx])
            urgency = urgency.at[b_idx].set(
                (bat_targets - state.soc[b_idx])
                / remaining_steps
                / (caps[b_idx] / 2)
            )

        if self.batched_heat_pumps is not None:
            h_idx = self.hp_indices
            hp_targets = jnp.asarray(
                self.batched_heat_pumps.end_temp_target, dtype=jnp.float32
            )
            temp_dev = (
                state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]
            ) / (self.hp_deadband_list[h_idx] + 1e-5)
            norm_resource = norm_resource.at[h_idx].set(temp_dev)
            urgency = urgency.at[h_idx].set(
                (hp_targets - state.indoor_temp[h_idx])
                / remaining_steps
                / (self.hp_deadband_list[h_idx] + 1e-5)
            )

        if self.batched_gens is not None:
            g_idx = self.gen_indices
            norm_resource = norm_resource.at[g_idx].set(
                state.gen_p_prev[g_idx] / pmaxs[g_idx]
            )

        net_demand_norm = (net_demand_raw - self.net_demand_min) / (
            self.net_demand_max - self.net_demand_min + 1e-5
        )
        curr_p_imp_norm = (curr_p_imp - self.import_price_min) / (
            self.import_price_max - self.import_price_min + 1e-5
        )
        curr_p_exp_norm = (curr_p_exp - self.export_price_min) / (
            self.export_price_max - self.export_price_min + 1e-5
        )
        curr_outdoor_temp_norm = (curr_outdoor_temp - self.outdoor_temp_min) / (
            self.outdoor_temp_max - self.outdoor_temp_min + 1e-5
        )
        t_norm = jnp.broadcast_to(
            jnp.asarray(t_safe, dtype=jnp.float32)
            / jnp.asarray(self.episode_length, dtype=jnp.float32),
            (self.num_devices,),
        )
        voltage_half_band = jnp.maximum(
            jnp.asarray(
                (self.env_params.v_max - self.env_params.v_min) / 2.0,
                dtype=jnp.float32,
            ),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )
        v_local_norm = (
            jnp.asarray(voltage_obs, dtype=jnp.float32) - 1.0
        ) / voltage_half_band

        obs_vecs = jnp.stack(
            [
                t_norm,
                norm_resource,
                net_demand_norm,
                curr_p_imp_norm,
                curr_p_exp_norm,
                curr_outdoor_temp_norm,
                urgency,
                v_local_norm,
            ],
            axis=-1,
        ).astype(jnp.float32)
        agent_obs = self._build_agent_obs(obs_vecs)
        return {a: agent_obs[i] for i, a in enumerate(self.agents)}


def plot_main():
    from ..viz.rollout_viz_tools import plot_grouped_rollout

    key = jax.random.PRNGKey(42)
    env = HEMS(agent_configs=build_plot_demo_agent_configs(), dt=0.5, mode="test")

    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key, data_idx=0)
    del obs

    key, action_key = jax.random.split(key)
    action_keys = jax.random.split(action_key, env.num_agents)
    actions = {
        agent: env.action_space(agent).sample(action_keys[i])
        for i, agent in enumerate(env.agents)
    }

    rollout = {"state": state}
    for _ in range(10):
        key, step_key = jax.random.split(key)
        _, state, _, _, _ = env.step_env(step_key, state, actions)
        rollout["state"] = state

    plot_grouped_rollout(
        env=env,
        soc_hist=jnp.tile(state.soc[:, None], (1, 10)),
        indoor_temp_hist=jnp.tile(state.indoor_temp[:, None], (1, 10)),
        gen_p_hist=jnp.tile(state.gen_p_prev[:, None], (1, 10)),
        power_hist=jnp.zeros((env.num_devices, 10), dtype=jnp.float32),
        solar_hist=jnp.tile(state.solar[:, None], (1, 10)),
        demand_hist=jnp.tile(state.demand[:, None], (1, 10)),
        substation_power_hist=jnp.zeros((10,), dtype=jnp.float32),
        v_min_A_hist=jnp.ones((10,), dtype=jnp.float32),
        v_max_A_hist=jnp.ones((10,), dtype=jnp.float32),
        v_min_B_hist=jnp.ones((10,), dtype=jnp.float32),
        v_max_B_hist=jnp.ones((10,), dtype=jnp.float32),
        v_min_C_hist=jnp.ones((10,), dtype=jnp.float32),
        v_max_C_hist=jnp.ones((10,), dtype=jnp.float32),
        data_idx=0,
    )


if __name__ == "__main__":
    plot_main()
