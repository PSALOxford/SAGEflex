import jax
import jax.numpy as jnp
import numpy as onp
import chex
from flax import struct
from typing import Any
from functools import partial
import matplotlib.pyplot as plt
import os
import matplotlib
import pandas as pd

import sys
from pathlib import Path

from ..jaxmarl_util.spaces import Box
from ..jaxmarl_util.multi_agent_env import MultiAgentEnv
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump

# =============================================================================
# 1. State & Params Definition 
# =============================================================================

@struct.dataclass
class EnvParams:
    """Env Hyperparameters"""
    pass

@struct.dataclass
class State:
    """Global System State"""
    data_idx: int         
    t: int                 
    step_count: int        
    soc: chex.Array        # [N]
    gen_p_prev: chex.Array # [N]
    substation_power: float 
    min_voltage: float     
    max_voltage: float
    max_line_loading: float 

# =============================================================================
# 2. The Abstract Base Class (The Heavy Lifter)
# =============================================================================

class SAGEflexBase(MultiAgentEnv):
    def __init__(
        self,
        # Universal Configuration Interface: List of Dicts
        agent_configs: list[dict[str, Any]] | None = None,
        
        hours: int = 24,
        dt: float = 0.25,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42, 
        network_name: str = 'ieee13',
        env_params: EnvParams = EnvParams(),
        # Add discrete/continuous toggle as backup default if config is missing it
        action_type: str = "continuous",
        
        # Fallback defaults if simple initialization is desired
        num_agents: int = 3 
    ):
        self._BlockBattery = BlockBattery
        self._BlockGen = BlockGen
        self._BlockHeatPump = BlockHeatPump

        self.env_params = env_params
        self.dt = float(dt)
        self.mode = mode
        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.network_seed = int(network_seed)
        self.network_name = network_name

        # --- 1. Agent Configuration Parsing ---
        # use default configs if none provided
        if agent_configs is None:
            agent_configs = self._get_default_configs(num_agents, action_type)
            
        self.num_agents = len(agent_configs)
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]

        self.data_size = data_size

        # --- 2. Devices (Agents) ---
        self.init_devices(agent_configs, action_type)
        self._init_action_state_space()

        # --- 3. Data Profiles ---
        self._init_data_profiles(test_prop, mode)

        # --- 4. Network ---
        self.init_network()

    def _init_data_profiles(self, test_prop, mode):
        raise NotImplementedError("Subclasses must implement _init_data_profiles to set self.import_price_profile, self.export_price_profile, self.solar_profile, self.demand_profile, self.outdoor_temp_profile.")

    def _init_action_state_space(self):
        # --- 4. Spaces & Data ---
        # [CORRECTED] Extract extract spaces from REAL instances
        self.action_spaces = {
            self.agents[i]: self.all_agent_instances[i].get_action_space() 
            for i in range(self.num_agents)
        }
        
        
    def _get_default_configs(self, num_agents, action_type):
        """Helper to create standard heterogeneous battery configs with random efficiency curves"""
        eta_1_chg_opts = onp.linspace(88, 92, 10)
        eta_0_chg_opts = onp.linspace(0, 60, 10)
        k_chg_opts     = onp.linspace(3, 10.0, 10)
        eta_1_dis_opts = onp.linspace(88, 92, 10)
        eta_0_dis_opts = onp.linspace(20, 60, 10)
        k_dis_opts     = onp.linspace(2.5, 10, 10)

        configs = []
        for _ in range(num_agents):
            configs.append({
                'type': 'battery',
                'capacity': 10.0,
                'init_soc': 0.5,
                'action_type': action_type,
                'action_dim': 1,
                'nonlinear_eff_mode': True,
                'eta_1_chg': float(onp.random.choice(eta_1_chg_opts)),
                'eta_0_chg': float(onp.random.choice(eta_0_chg_opts)),
                'k_chg':     float(onp.random.choice(k_chg_opts)),
                'eta_1_dis': float(onp.random.choice(eta_1_dis_opts)),
                'eta_0_dis': float(onp.random.choice(eta_0_dis_opts)),
                'k_dis':     float(onp.random.choice(k_dis_opts)),
            })
        return configs

    def init_devices(self, agent_configs: list[dict[str, Any]], action_type: str):
        """
        Build all agent devices from configs.
        Populates:
          - all_agent_instances, batched_batteries, batched_heat_pumps, batched_gens
          - bat_indices, hp_indices, gen_indices
          - hp_setpoint_list, hp_deadband_list
          - per-agent penalty coeff vectors:
              soc_t_penalty_coeff, soc_end_penalty_coeff,
              ramp_penalty_coeff, temp_t_penalty_coeff, temp_end_penalty_coeff
          - max_power_list, capacity_list, agent_types_list, act_dim
        """
        capacity_scaler = float(getattr(self.env_params, "capacity_scaler", 1.0))
        default_soc_t = float(getattr(self.env_params, "soc_t_penalty_coeff", 0.01))
        default_soc_end = float(getattr(self.env_params, "soc_end_penalty_coeff", 0.5))
        default_ramp = float(getattr(self.env_params, "ramp_penalty_coeff", 1.0))
        default_temp_t = float(getattr(self.env_params, "temp_t_penalty_coeff", 1.0))
        default_temp_end_raw = float(getattr(self.env_params, "temp_end_penalty_coeff", default_temp_t))
        default_temp_end = max(default_temp_end_raw, default_temp_t)

        self.bat_indices = []
        self.hp_indices = []
        self.gen_indices = []
        bat_objs = []
        hp_objs = []
        gen_objs = []

        self.agent_types_list = []
        self.max_power_list = []
        self.capacity_list = []
        self.solar_scaler_list = []

        self.hp_setpoint_list = []
        self.hp_deadband_list = []
        self.soc_t_penalty_coeff_list = []
        self.soc_end_penalty_coeff_list = []
        self.ramp_penalty_coeff_list = []
        self.temp_t_penalty_coeff_list = []
        self.temp_end_penalty_coeff_list = []

        self.all_agent_instances = []

        for i, cfg in enumerate(agent_configs):
            raw_type = cfg.get("type", "battery")
            a_type = "heat_pump" if raw_type == "heatpump" else raw_type
            self.agent_types_list.append(a_type)

            # Default action type from global if not in config
            act_type = cfg.get("action_type", action_type)
            act_dim = cfg.get("action_dim", 1)
            action_nbins = cfg.get("action_nbins", 5)

            if a_type == "battery":
                cap = cfg.get("capacity", 10.0) * capacity_scaler
                max_p = cfg.get("max_power", cfg.get("capacity", 10.0) * 0.5) * capacity_scaler
                end_soc_target = cfg.get("end_soc_target", 0.5 * cap) * capacity_scaler

                agent = self._BlockBattery(
                    battery_capacity=jnp.array(cap, dtype=jnp.float32),
                    max_power=jnp.array(max_p, dtype=jnp.float32),
                    end_soc_target=jnp.array(end_soc_target, dtype=jnp.float32),
                    charge_eff=cfg.get("charge_eff", 0.95),
                    discharge_eff=cfg.get("discharge_eff", 0.95),
                    nonlinear_eff_mode=cfg.get("nonlinear_eff_mode", False),
                    eta_1_chg=cfg.get("eta_1_chg", 90.0),
                    eta_0_chg=cfg.get("eta_0_chg", 30.0),
                    k_chg=cfg.get("k_chg", 5.0),
                    eta_1_dis=cfg.get("eta_1_dis", 90.0),
                    eta_0_dis=cfg.get("eta_0_dis", 40.0),
                    k_dis=cfg.get("k_dis", 5.0),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                bat_objs.append(agent)
                self.all_agent_instances.append(agent)

                self.hp_setpoint_list.append(0.0)
                self.hp_deadband_list.append(1.0)
                self.max_power_list.append(max_p)
                self.capacity_list.append(cap)
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(float(cfg.get("soc_t_penalty_coeff", default_soc_t)))
                self.soc_end_penalty_coeff_list.append(float(cfg.get("soc_end_penalty_coeff", default_soc_end)))
                self.ramp_penalty_coeff_list.append(0.0)
                self.temp_t_penalty_coeff_list.append(0.0)
                self.temp_end_penalty_coeff_list.append(0.0)
                self.bat_indices.append(i)

            elif a_type == "heat_pump":
                p_rated = cfg.get("p_rated", 5.6) * capacity_scaler
                # Keep the reference rating in physical units (kW) so R/C autoscaling
                # remains meaningful when p_rated is globally scaled.
                p_rated_ref = cfg.get("p_rated_ref", 5.6)
                theta_r = cfg.get("theta_r", 20)
                deadband = max(float(cfg.get("deadband", 1)), 1e-3)
                end_temp_target = cfg.get("end_temp_target", theta_r)

                agent = self._BlockHeatPump(
                    c_th=cfg.get("c_th", 2.0),
                    r_th=cfg.get("r_th", 2.0),
                    p_rated=float(p_rated),
                    p_rated_ref=float(p_rated_ref),
                    cop=cfg.get("cop", 2.25),
                    theta_r=theta_r,
                    end_temp_target=end_temp_target,
                    deadband=deadband,
                    comfort_penalty_coeff=cfg.get("comfort_penalty_coeff", 1.0),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                hp_objs.append(agent)
                self.all_agent_instances.append(agent)

                self.hp_setpoint_list.append(theta_r)
                self.hp_deadband_list.append(deadband)
                self.max_power_list.append(p_rated)
                self.capacity_list.append(p_rated)
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(0.0)
                self.soc_end_penalty_coeff_list.append(0.0)
                self.ramp_penalty_coeff_list.append(0.0)
                hp_temp_t = float(cfg.get("temp_t_penalty_coeff", default_temp_t))
                hp_temp_end = float(cfg.get("temp_end_penalty_coeff", default_temp_end))
                hp_temp_end = max(hp_temp_end, hp_temp_t)
                self.temp_t_penalty_coeff_list.append(hp_temp_t)
                self.temp_end_penalty_coeff_list.append(hp_temp_end)
                self.hp_indices.append(i)

            elif a_type == "gen":
                p_max = cfg.get("p_max", 10.0) * capacity_scaler
                p_min = cfg.get("p_min", 0.0) * capacity_scaler
                ramp_up = cfg.get("ramp_up", 1.0)
                ramp_down = cfg.get("ramp_down", 1.0)

                agent = self._BlockGen(
                    p_min=jnp.array(p_min, dtype=jnp.float32),
                    p_max=jnp.array(p_max, dtype=jnp.float32),
                    ramp_up=jnp.array(ramp_up, dtype=jnp.float32),
                    ramp_down=jnp.array(ramp_down, dtype=jnp.float32),
                    # cost_coeff_linear=cfg.get("cost_coeff", 0.05),
                    # cost_coeff_quad=cfg.get("cost_coeff_quad", 0.01),
                    dt=self.dt,
                    action_type=act_type,
                    action_nbins=action_nbins,
                    action_dim=act_dim,
                    sim_real=cfg.get("sim_real", "real"),
                )
                gen_objs.append(agent)
                self.all_agent_instances.append(agent)

                self.hp_setpoint_list.append(0.0)
                self.hp_deadband_list.append(1.0)
                self.max_power_list.append(p_max)
                self.capacity_list.append(p_max)
                self.solar_scaler_list.append(cfg.get("solar_scaler", 1.0))
                self.soc_t_penalty_coeff_list.append(0.0)
                self.soc_end_penalty_coeff_list.append(0.0)
                self.ramp_penalty_coeff_list.append(float(cfg.get("ramp_penalty_coeff", default_ramp)))
                self.temp_t_penalty_coeff_list.append(0.0)
                self.temp_end_penalty_coeff_list.append(0.0)
                self.gen_indices.append(i)
            else:
                raise ValueError(f"Unknown agent type: {a_type}")

        self.max_power_list = jnp.array(self.max_power_list, dtype=jnp.float32)
        self.capacity_list = jnp.array(self.capacity_list, dtype=jnp.float32)
        self.solar_scaler_list = jnp.array(self.solar_scaler_list, dtype=jnp.float32)

        action_dims = [cfg.get("action_dim", 1) for cfg in agent_configs]
        if len(set(action_dims)) != 1:
            raise ValueError(
                f"All agents must currently share the same action_dim, got {action_dims}."
            )
        self.act_dim = action_dims[0]

        self.bat_indices = jnp.array(self.bat_indices, dtype=jnp.int32)
        self.hp_indices = jnp.array(self.hp_indices, dtype=jnp.int32)
        self.gen_indices = jnp.array(self.gen_indices, dtype=jnp.int32)
        self.hp_setpoint_list = jnp.array(self.hp_setpoint_list, dtype=jnp.float32)
        self.hp_deadband_list = jnp.array(self.hp_deadband_list, dtype=jnp.float32)
        self.soc_t_penalty_coeff = jnp.array(self.soc_t_penalty_coeff_list, dtype=jnp.float32)
        self.soc_end_penalty_coeff = jnp.array(self.soc_end_penalty_coeff_list, dtype=jnp.float32)
        self.ramp_penalty_coeff = jnp.array(self.ramp_penalty_coeff_list, dtype=jnp.float32)
        self.temp_t_penalty_coeff = jnp.array(self.temp_t_penalty_coeff_list, dtype=jnp.float32)
        self.temp_end_penalty_coeff = jnp.array(self.temp_end_penalty_coeff_list, dtype=jnp.float32)

        if len(bat_objs) > 0:
            self.batched_batteries = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *bat_objs)
        else:
            self.batched_batteries = None

        if len(hp_objs) > 0:
            self.batched_heat_pumps = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *hp_objs)
        else:
            self.batched_heat_pumps = None

        if len(gen_objs) > 0:
            self.batched_gens = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *gen_objs)
        else:
            self.batched_gens = None

    def init_network(self):
        """
        Build network block. Subclasses can override, or set:
          - self.network_cls
          - self.network_kwargs
        """
        network_cls = getattr(self, "network_cls", None)
        if network_cls is None:
            raise ValueError("network_cls must be set before init_network().")
        network_kwargs = getattr(self, "network_kwargs", {})
        self.network = network_cls.create(**network_kwargs)

    # Common Helpers
    def action_space(self, agent: str) -> Box:
        return self.action_spaces[agent]
    
    def scaleback_action(self, actions: dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions -> physical power (kW), aligned with DistNetEnv utility.
        """
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        power_vals = jnp.zeros([self.num_agents, self.act_dim], dtype=jnp.float32)

        if self.batched_batteries is not None:
            v_fn = jax.vmap(BlockBattery.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_batteries, raw_action_batch[self.bat_indices])
            power_vals = power_vals.at[self.bat_indices].set(p)

        if self.batched_heat_pumps is not None:
            v_fn = jax.vmap(BlockHeatPump.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_heat_pumps, raw_action_batch[self.hp_indices])
            power_vals = power_vals.at[self.hp_indices].set(p)

        if self.batched_gens is not None:
            v_fn = jax.vmap(BlockGen.decode_action, in_axes=(0, 0))
            p = v_fn(self.batched_gens, raw_action_batch[self.gen_indices])
            power_vals = power_vals.at[self.gen_indices].set(p)

        return power_vals
    
    def _interp_profile(self, raw_profile: onp.ndarray, axis: int) -> jnp.ndarray:
        x_orig = onp.arange(raw_profile.shape[axis], dtype=onp.float32)
        x_target = onp.linspace(0, raw_profile.shape[axis]-1, num=self.episode_length, dtype=onp.float32)
        interp_fn = lambda d: onp.interp(x_target, x_orig, d)
        interp_profile = onp.apply_along_axis(interp_fn, axis=axis, arr=raw_profile)
        return jnp.asarray(interp_profile)
    
    def generate_price_profile_real(self) -> tuple[chex.Array, chex.Array]:
        # get the location of the current file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        arr = onp.load(os.path.join(current_dir, "data", "processed_reshaped_agile_data.npy"))
        import_price = arr[0] # shape (N_day, 48)
        export_price = arr[1] # shape (N_day, 48)
        # interpolate to match episode_length
        import_price = self._interp_profile(import_price, axis=1)
        export_price = self._interp_profile(export_price, axis=1)
        # select the first self.data_size days
        import_price = import_price[:self.data_size]
        export_price = export_price[:self.data_size]

        # for axis 1, we need to repeat it to the number of agents
        import_price = import_price[:, None, :].repeat(self.num_agents, axis=1)
        export_price = export_price[:, None, :].repeat(self.num_agents, axis=1)

        return import_price, export_price
    
    def generate_solar_profile_real(self) -> jnp.ndarray:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        solar_profile = onp.load(os.path.join(current_dir, "data", "processed_reshaped_pv_data.npy")) # shape (N_day, 48)
        solar_profile = self._interp_profile(solar_profile, axis=1)
        solar_profile = solar_profile[:self.data_size]
        solar_profile = solar_profile[:, None, :].repeat(self.num_agents, axis=1)
        # normalise by each agent across the whole dataset
        solar_profile = solar_profile / solar_profile.max(axis=(0,2), keepdims=True)
        # scale by max_power_list to get physical units (kW)
        solar_profile = solar_profile * self.max_power_list.reshape([1, self.num_agents, 1]) * self.solar_scaler_list.reshape([1, self.num_agents, 1])
        # Mild intra-day fluctuation
        profile_seed = int(getattr(self, "profile_seed", 42))
        key_step = jax.random.PRNGKey(profile_seed + 303)
        step_scale = jax.random.uniform(
            key_step, shape=(self.data_size, self.num_agents, self.episode_length), minval=0.7, maxval=1.3
        )
        solar_profile = solar_profile * step_scale
        return solar_profile
    
    def generate_demand_profile_real(self) -> jnp.ndarray:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        demand_profile = onp.load(os.path.join(current_dir, "data", "res_load_data", "processed_reshaped_res_load_data.npy")) # shape (121 days, 2310 households, 48)
        # select a random subset of households for our agents
        onp.random.seed(self.network_seed) # for reproducibility
        selected_households = onp.random.choice(demand_profile.shape[1], size=self.num_agents, replace=False)
        demand_profile = demand_profile[:, selected_households, :] # shape (121 days, num_agents, 48)
        demand_profile = self._interp_profile(demand_profile, axis=2)
        demand_profile = demand_profile[:self.data_size]
        # normalise by each agent across the whole dataset
        demand_profile = demand_profile / demand_profile.max(axis=(0,2), keepdims=True)
        # scale by max_power_list to get physical units (kW)
        demand_profile = demand_profile * self.max_power_list.reshape([1, self.num_agents, 1])
        return demand_profile
    
    def generate_outdoor_temperature_profile_real(self) -> jnp.ndarray:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        temp_profile = onp.load(os.path.join(current_dir, "data", "processed_reshaped_temp_data.npy")) # shape (N_day, 48)
        temp_profile = self._interp_profile(temp_profile, axis=1)
        temp_profile = temp_profile[:self.data_size]
        temp_profile = temp_profile[:, None, :].repeat(self.num_agents, axis=1)
        return jnp.asarray(temp_profile, dtype=jnp.float32)
    
    def generate_price_profile_simple(self) -> tuple[chex.Array, chex.Array]:
        import_price = jnp.array([0.2]*5 + [0.6]*2 + [0.9]*2 + [0.6]*3 + [0.4]*3 + [0.6]*3 + [0.9]*2 + [0.6]*2 + [0.2]*2)
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        import_price = import_price.reshape(1, 1, -1).repeat(self.data_size, axis=0).repeat(self.num_agents, axis=1) / 3
        return import_price, import_price/2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 12
        solar_profile = jnp.interp(jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile)
        solar_scaler = self.max_power_list.reshape([1, self.num_agents, 1]) * 1
        base_curve = solar_profile.reshape([1, 1, self.episode_length])
        solar_profile = base_curve * solar_scaler

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 101)
        key_day, key_step = jax.random.split(key)

        # Different weather per day and agent
        day_scale = jax.random.uniform(
            key_day, shape=(self.data_size, self.num_agents, 1), minval=0.6, maxval=1.4
        )
        # Mild intra-day fluctuation
        step_scale = jax.random.uniform(
            key_step, shape=(self.data_size, self.num_agents, self.episode_length), minval=0.7, maxval=1.3
        )
        return solar_profile * day_scale * step_scale

    def generate_demand_profile_simple(self, import_price: jnp.ndarray) -> jnp.ndarray:
        # the output shape should be (Data, Agent, Time)
        base_shape = import_price[0, :, :] / import_price[0, :, :].max()  # shape (Agent, Time)
        
        demand_scaler = self.solar_profile.max(axis=[0,2]) * 0.3
        demand_profile = base_shape * demand_scaler[..., None]

        profile_seed = int(getattr(self, "profile_seed", 42))
        key = jax.random.PRNGKey(profile_seed + 202)

        demand_profile = demand_profile[None, ...].repeat(self.data_size, axis=0)

        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.7, maxval=1.3)
        demand_profile = demand_profile * random_factors
        
        return demand_profile

    def generate_outdoor_temperature_profile_oxford(self, csv_filename: str = "ninja_temp_oxford_2019.csv") -> jnp.ndarray:
        """
        Load Oxford outdoor temperature from CSV and build a profile tensor:
            (Data, Agent, Time).
        The hourly data are linearly interpolated to match `episode_length`.
        """
        current_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path = os.path.join(current_dir, "data", csv_filename)
        df = pd.read_csv(csv_path, comment="#")
        df["local_time"] = pd.to_datetime(df["local_time"])
        df = df.sort_values("local_time")
        df["date"] = df["local_time"].dt.date

        daily_blocks = []
        for _, g in df.groupby("date"):
            temps = g["t2m"].to_numpy(dtype=onp.float32)
            if temps.shape[0] == 24:
                daily_blocks.append(temps)
        if len(daily_blocks) == 0:
            raise ValueError(f"No valid 24-hour temperature blocks found in {csv_path}")

        daily = onp.stack(daily_blocks, axis=0)  # [N_day, 24]
        n_day = daily.shape[0]
        day_indices = onp.arange(self.data_size) % n_day
        selected = daily[day_indices]  # [Data, 24]

        x_hour = onp.arange(24, dtype=onp.float32)
        x_target = onp.linspace(0, 23, num=self.episode_length, dtype=onp.float32)
        interp = onp.stack([onp.interp(x_target, x_hour, d) for d in selected], axis=0)  # [Data, Time]

        profile = interp[:, None, :].repeat(self.num_agents, axis=1)  # [Data, Agent, Time]
        return jnp.asarray(profile, dtype=jnp.float32)
    
    def _plot_rollout(
        self,
        soc_hist,
        power_hist,
        reward_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
        v_min_A_hist,
        v_max_A_hist,
        v_min_B_hist,
        v_max_B_hist,
        v_min_C_hist,
        v_max_C_hist,
        data_idx,
        save_path=None,
        plot_voltage=True,
        indoor_temp_hist=None,
    ):
        """Visualize rollout with subplots where each column corresponds to one agent."""
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_agents = self.num_agents 

        # configure matplotlib for better aesthetics
        matplotlib.rcParams.update({'font.size': 16,})

        fig, axes = plt.subplots(5, n_agents, figsize=(5 * n_agents, 12), sharex=True, squeeze=False)
        for aidx in range(n_agents):
            a_type = self.agent_types_list[aidx]
            agent_name = f"{self.agents[aidx]} ({a_type})"

            # Row 0: Prices (same for all agents)
            ax = axes[0, aidx]
            # Note: import_price has shape [Data, Agent, Time]
            ax.plot(timesteps, self.import_price[data_idx, aidx, :T], label="Import Price")
            ax.plot(timesteps, self.export_price[data_idx, aidx, :T], label="Export Price")
            ax.set_title(agent_name)
            if aidx == 0:
                ax.set_ylabel("Price (£/kWh)")
            ax.grid(True)
            if aidx == 0:
                ax.legend()

            # Row 1: Solar and Demand (per agent)
            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[aidx, :T], label="Solar")
            ax.plot(timesteps, demand_hist[aidx, :T], label="Demand")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 2: Resource state
            ax = axes[2, aidx]
            if a_type == 'battery':
                ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
                cap = self.capacity_list[aidx]
                ax.axhline(cap, color='r', linestyle='--', label="Max SoC")
                ax.axhline(0, color='g', linestyle='--', label="Min SoC")
                if aidx == 0:
                    ax.set_ylabel("SoC (kWh)")
                    # ax.legend()
                ax.grid(True)
            elif a_type == 'heat_pump':
                if indoor_temp_hist is not None:
                    temp_series = indoor_temp_hist[aidx, :]
                else:
                    # Backward-compat fallback when older callers only pass soc_hist.
                    temp_series = soc_hist[aidx, :]
                ax.step(timesteps, temp_series, where="post", label="Indoor Temp")
                setpoint = float(self.hp_setpoint_list[aidx])
                deadband = float(self.hp_deadband_list[aidx])
                ax.axhline(setpoint, color='r', linestyle='--', label="Setpoint")
                ax.axhline(setpoint + deadband, color='gray', linestyle='--', label="Upper Band")
                ax.axhline(setpoint - deadband, color='gray', linestyle='--', label="Lower Band")
                if aidx == 0:
                    ax.set_ylabel("Indoor Temp (degC)")
                    # ax.legend()
                ax.grid(True)
            else:
                pass

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            if a_type == 'battery':
                limit_p = self.max_power_list[aidx]
                min_p = -limit_p
                max_p = limit_p
            elif a_type == 'heat_pump':
                max_p = self.max_power_list[aidx]
                min_p = 0.0
            elif a_type == 'gen':
                # Decode mapping uses [p_min, p_max] for generators.
                gen_obj = self.all_agent_instances[aidx]
                min_p = float(jnp.asarray(gen_obj.p_min).reshape(-1)[0])
                max_p = float(jnp.asarray(gen_obj.p_max).reshape(-1)[0])
            else:
                limit_p = self.max_power_list[aidx]
                min_p = -limit_p
                max_p = limit_p

            ax.axhline(max_p, color='r', linestyle='--', label="Max Power")
            ax.axhline(min_p, color='g', linestyle='--', label="Min Power")
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Actual Power", zorder=3)
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                # ax.legend()
            ax.grid(True)

            # Row 4: Reward
            ax = axes[4, aidx]
            ax.step(timesteps, reward_hist[aidx, :T], where="post", label="Reward")
            if aidx == 0:
                ax.set_ylabel("Reward (£)")
            ax.grid(True)

        # --- Handle the bottom row spanning columns --- #
        # Clean up existing axes in last row
        bottom_row = list(axes[-1, :])
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        # Create three separate subplots at bottom: Phase A, Phase B, Phase C Voltages
        gs = axes[0, 0].get_gridspec()
        sub_gs = gs[-1, :].subgridspec(1, 3)
        ax_volt_a = fig.add_subplot(sub_gs[0, 0])
        ax_volt_b = fig.add_subplot(sub_gs[0, 1])
        ax_volt_c = fig.add_subplot(sub_gs[0, 2])

        # Voltage Plot
        if plot_voltage:
            # Phase A
            ax_volt_a.fill_between(timesteps, v_min_A_hist[:T], v_max_A_hist[:T], color='blue', alpha=0.3, label="Voltage Range")
            ax_volt_a.axhline(self.network.v_min, color='r', linestyle='--')
            ax_volt_a.axhline(self.network.v_max, color='r', linestyle='--')
            ax_volt_a.set_ylabel("Phase A (p.u.)")
            ax_volt_a.set_xlabel("Time step")
            ax_volt_a.grid(True)
            
            # Phase B
            ax_volt_b.fill_between(timesteps, v_min_B_hist[:T], v_max_B_hist[:T], color='green', alpha=0.3, label="Voltage Range")
            ax_volt_b.axhline(self.network.v_min, color='r', linestyle='--')
            ax_volt_b.axhline(self.network.v_max, color='r', linestyle='--')
            ax_volt_b.set_ylabel("Phase B (p.u.)")
            ax_volt_b.set_xlabel("Time step")
            ax_volt_b.grid(True)
            
            # Phase C
            ax_volt_c.fill_between(timesteps, v_min_C_hist[:T], v_max_C_hist[:T], color='orange', alpha=0.3, label="Voltage Range")
            ax_volt_c.axhline(self.network.v_min, color='r', linestyle='--')
            ax_volt_c.axhline(self.network.v_max, color='r', linestyle='--')
            ax_volt_c.set_ylabel("Phase C (p.u.)")
            ax_volt_c.set_xlabel("Time step")
            ax_volt_c.grid(True)

        plt.tight_layout()
        if save_path is None:
            # save to the file directory of the script
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "env_network_rollout.png")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()
        return
