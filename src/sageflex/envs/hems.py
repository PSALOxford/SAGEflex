"""
Grouped-agent HEMS environment.

This is the lightweight specialisation of ``DistNetEnv``.
Most grouped-agent plumbing is inherited unchanged; HEMS mainly customizes:
- the network block (simple substation-capacity physics)
- the global constraint namespace (``substation`` instead of ``voltage``)
- the network/accounting part of ``step_env``
"""

import copy
from functools import partial
from typing import Any

import chex
import jax
import jax.numpy as jnp
from flax import struct

from ..data.providers import BaseEpisodeProvider
from ..jaxmarl_util.spaces import Box
from .distnet_env import DistNetEnv, build_plot_demo_agent_configs
from .env_base import SAGEflexBase
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetworkSimple
from .registry import register_env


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


@struct.dataclass
class State:
    """Grouped-agent HEMS state matching DistNetEnv's public protocol."""

    episode_batch_idx: int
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
    demand_ts: chex.Array
    solar_ts: chex.Array
    p_imp_ts: chex.Array
    p_exp_ts: chex.Array
    outdoor_temp_ts: chex.Array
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
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42,
        network_name: str = "hems",
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous",
        action_nbins: int = 5,
        episode_provider: BaseEpisodeProvider | None = None,
    ):
        """
        Build the grouped-agent HEMS variant.

        Most users only need to touch:
        - ``agent_configs`` to decide which devices each home owns
        - ``env_params.substation_cap`` and ``substation_cap_reverse``
        - ``data_size`` / ``test_prop`` / ``mode`` for dataset splits
        """
        if agent_configs is None:
            raise ValueError(
                "HEMS requires explicit `agent_configs` in grouped-agent format."
            )
        agent_configs = copy.deepcopy(agent_configs)

        # --- 1) Resolve the grouped-agent specification ----------------------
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

        # --- 2) Configure the HEMS-specific simple network -------------------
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

        # HEMS replaces the three-phase feeder with an aggregate substation cap.
        self.network_cls = BlockNetworkSimple
        self.network_kwargs = dict(
            substation_cap=float(
                env_params.substation_cap * env_params.capacity_scaler
            ),
            substation_cap_reverse=float(
                env_params.substation_cap_reverse * env_params.capacity_scaler
            ),
            episode_length=float(int(round(hours / dt))),
        )

        # --- 3) Reuse the concrete device-level base env ---------------------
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
            episode_provider=episode_provider,
        )

        # --- 4) Publish the grouped-agent interface seen by algorithms -------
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
        self.device_local_names = [
            str(cfg["device_name"]) for cfg in self.device_configs
        ]
        self.device_display_names = [
            f"{self.device_owner_names[device_idx]} | {self.device_local_names[device_idx]}"
            for device_idx in range(self.num_devices)
        ]
        self.n_bat = int(self.bat_indices.shape[0])
        self.n_hp = int(self.hp_indices.shape[0])
        self.n_gen = int(self.gen_indices.shape[0])

        # --- 5) Publish the trainer-facing constraint interface --------------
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

    # --- HEMS-specific state / step logic -----------------------------------

    def _build_state(
        self,
        episode_batch_idx,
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
        demand_ts,
        solar_ts,
        p_imp_ts,
        p_exp_ts,
        outdoor_temp_ts,
    ) -> State:
        dtype = jnp.float32
        return State(
            episode_batch_idx=episode_batch_idx,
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
            demand_ts=jnp.asarray(demand_ts, dtype=dtype),
            solar_ts=jnp.asarray(solar_ts, dtype=dtype),
            p_imp_ts=jnp.asarray(p_imp_ts, dtype=dtype),
            p_exp_ts=jnp.asarray(p_exp_ts, dtype=dtype),
            outdoor_temp_ts=jnp.asarray(outdoor_temp_ts, dtype=dtype),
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
        """
        Execute one grouped-agent HEMS step.

        The typed device execution path is inherited from ``DistNetEnv``.
        The main difference from the feeder version is the global network stage:
        HEMS aggregates to agent net load first and then applies the simple
        substation-capacity block.
        """
        del key
        raw_action_batch = self._agent_actions_to_device_actions(actions)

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

        agent_net_load_contribs = self._sum_devices_to_agents(buffers.net_load_contribs)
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
        agent_local_raw_cost = self._sum_devices_to_agents(buffers.local_raw_cost)
        agent_raw_cost = (agent_local_raw_cost + agent_energy_cost).astype(jnp.float32)

        agent_normalised_soc_vio = self._sum_devices_to_agents(
            buffers.normalised_soc_vio
        )
        agent_normalised_end_soc_vio = self._sum_devices_to_agents(
            buffers.normalised_end_soc_vio
        )
        agent_normalised_temp_vio = self._sum_devices_to_agents(
            buffers.normalised_temp_vio
        )
        agent_normalised_end_temp_vio = self._sum_devices_to_agents(
            buffers.normalised_end_temp_vio
        )
        agent_normalised_ramp_vio = self._sum_devices_to_agents(
            buffers.normalised_ramp_vio
        )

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
        v_const = jnp.asarray(1.0, dtype=jnp.float32)
        next_state = self._build_state(
            episode_batch_idx=state.episode_batch_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=state.outdoor_temp_ts[:, t_safe],
            sub_power=substation_power,
            v_min_A=v_const,
            v_max_A=v_const,
            v_min_B=v_const,
            v_max_B=v_const,
            v_min_C=v_const,
            v_max_C=v_const,
            line_load=jnp.abs(substation_power),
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
        remaining_steps = (
            jnp.maximum(
                jnp.asarray(1.0, dtype=jnp.float32),
                jnp.asarray(self.episode_length - t_safe, dtype=jnp.float32),
            )
            / self.episode_length
        )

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
                (bat_targets - state.soc[b_idx]) / remaining_steps / (caps[b_idx] / 2)
            )

        if self.batched_heat_pumps is not None:
            h_idx = self.hp_indices
            hp_targets = jnp.asarray(
                self.batched_heat_pumps.end_temp_target, dtype=jnp.float32
            )
            temp_dev = (state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]) / (
                self.hp_deadband_list[h_idx] + 1e-5
            )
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


# --- Demo helper --------------------------------------------------------------


def plot_main():
    from ..viz.rollout_viz_tools import plot_grouped_rollout

    key = jax.random.PRNGKey(42)
    env = HEMS(agent_configs=build_plot_demo_agent_configs(), dt=0.5, mode="test")

    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key, episode_batch_idx=0)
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
