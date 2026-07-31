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
from .distnet_env import DistNetEnv, EpisodeStep
from .env_base import SAGEflexBase
from .env_blocks import BlockNetworkSimple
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
    """Grouped-agent HEMS state matching DistNetEnv's public protocol.

    Physical device state, demand, solar, and outdoor temperature are float32
    with shape ``(D,)``. Import and export prices are float32 with shape
    ``(A,)``. Network summaries and penalty coefficients are scalar float32.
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
        - ``mode`` to choose the provider's train or test split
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
            agent_controllable_device_indices,
            agent_device_types,
            agent_device_names,
            device_to_agent,
        ) = self._process_agent_configs(agent_configs, action_type, action_nbins)
        num_devices = len(device_configs)
        num_controllable_devices = sum(
            len(indices) for indices in agent_controllable_device_indices
        )
        if episode_provider is None:
            raise ValueError(
                "HEMS requires an episode_provider built from the same agent_configs."
            )
        self._validate_provider_structure(
            episode_provider,
            agent_configs_complete,
        )

        # --- 2) Configure the HEMS-specific simple network -------------------
        env_params = self._resolve_capacity_scaler(
            env_params=env_params,
            network_name=network_name,
            num_devices=num_controllable_devices,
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
        self.agent_controllable_device_indices = tuple(
            agent_controllable_device_indices
        )
        self.agent_controllable_device_indices_jax = tuple(
            jnp.asarray(device_indices, dtype=jnp.int32)
            for device_indices in self.agent_controllable_device_indices
        )
        self.agent_device_types = tuple(agent_device_types)
        self.agent_device_names = tuple(agent_device_names)
        self.device_to_agent = device_to_agent
        self.num_agents = num_control_agents
        self.agents = list(agent_names)
        self.agent_action_dims = tuple(
            len(device_indices)
            for device_indices in self.agent_controllable_device_indices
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
        type_to_code = {
            "battery": 0,
            "heat_pump": 1,
            "gen": 2,
            "demand": 3,
            "solar": 4,
        }
        self.device_type_codes = jnp.asarray(
            [type_to_code[a_type] for a_type in self.device_types_list],
            dtype=jnp.int32,
        )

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
            for device_indices in self.agent_controllable_device_indices_jax
        )
        self.agent_types_list = [
            "+".join(
                device_type
                for device_type in device_types
                if device_type in self.CONTROLLABLE_DEVICE_TYPES
            )
            for device_types in self.agent_device_types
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
        self.n_demand = int(self.demand_indices.shape[0])
        self.n_solar = int(self.solar_indices.shape[0])
        self.mean_power_scale = jnp.maximum(
            self.max_power_list[self.controllable_indices].mean(),
            jnp.asarray(1e-6, dtype=jnp.float32),
        )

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
        # Input shapes:
        # t, step_count: scalar ints
        # soc, indoor_temp, gen_p, outdoor_temp, demand, solar: float32 (D,)
        # p_imp, p_exp: float32 (A,)
        # sub_power, voltage summaries, line_load: scalar float32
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
        next_episode_step: EpisodeStep,
    ) -> tuple[dict[str, chex.Array], State, dict, dict[str, bool], dict[str, Any]]:
        """
        Execute one grouped-agent HEMS step.

        The typed device execution path is inherited from ``DistNetEnv``.
        The main difference from the feeder version is the global network stage:
        HEMS aggregates to agent net load first and then applies the simple
        substation-capacity block.
        """
        del key
        # Fixed protocol:
        # non-controllable block batch -> controllable batches:
        # battery -> heat pump -> generator -> network.
        buffers = self._run_non_controllable_blocks(state)
        raw_action_batch = self._agent_actions_to_device_actions(actions)
        device_step = self._run_controllable_blocks(
            state,
            raw_action_batch,
            buffers,
        )
        buffers = device_step.buffers

        agent_metrics = self._aggregate_agent_step(state, buffers)
        agent_raw_cost = agent_metrics.raw_cost
        res_network = self.network.step(state, agent_metrics.net_load)
        substation_power, _, _ = res_network.next_phys_state
        total_raw_substation_vio_kW = res_network.raw_substation_power_vio
        normalised_substation_vio = res_network.normalised_substation_power_vio

        agent_normalised_soc_vio = agent_metrics.normalised_soc_vio
        agent_normalised_end_soc_vio = agent_metrics.normalised_end_soc_vio
        agent_normalised_temp_vio = agent_metrics.normalised_temp_vio
        agent_normalised_end_temp_vio = agent_metrics.normalised_end_temp_vio
        agent_normalised_ramp_vio = agent_metrics.normalised_ramp_vio

        raw_vios = self._aggregate_raw_violations(
            bat_idx=self.bat_indices,
            bat_result=device_step.battery_result,
            hp_idx=self.hp_indices,
            hp_result=device_step.heat_pump_result,
            gen_idx=self.gen_indices,
            gen_result=device_step.generator_result,
        )
        agent_raw_soc_vio = raw_vios.soc_step
        agent_raw_end_soc_vio = raw_vios.soc_end
        agent_raw_temp_vio = raw_vios.temp_step
        agent_raw_end_temp_vio = raw_vios.temp_end
        agent_raw_ramp_vio = raw_vios.ramp

        # Expand only the next compact step; episode time series stay outside State.
        next_exogenous = self._global_exogenous_from_episode_step(next_episode_step)
        v_const = jnp.asarray(1.0, dtype=jnp.float32)
        next_state = self._build_state(
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=device_step.next_soc,
            indoor_temp=device_step.next_indoor_temp,
            gen_p=device_step.next_gen_p,
            outdoor_temp=next_exogenous.outdoor_temp,
            sub_power=substation_power,
            v_min_A=v_const,
            v_max_A=v_const,
            v_min_B=v_const,
            v_max_B=v_const,
            v_min_C=v_const,
            v_max_C=v_const,
            line_load=jnp.abs(substation_power),
            demand=next_exogenous.demand,
            solar=next_exogenous.solar,
            p_imp=next_exogenous.p_imp,
            p_exp=next_exogenous.p_exp,
        )

        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done

        infos = {
            "normalised": {
                "agent_costs": (agent_raw_cost / self.mean_power_scale * 200).astype(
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
