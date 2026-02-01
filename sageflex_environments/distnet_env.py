"""
distnet_env.py
The Coordinator Environment.
Integrates agents (from agents.py) and network (from network.py).
"""

import jax
import jax.numpy as jnp
import numpy as onp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
import chex
from jaxmarl.environments.spaces import Box, Discrete
from flax import struct
from typing import Tuple, Optional, Dict, Union, List
from functools import partial
import matplotlib.pyplot as plt
import os
import sys
import matplotlib
import pandas as pd

# --- Imports from your modular files ---
# 假设这些文件在同一目录下
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from agents import AgentBattery, AgentGen
    from networks import DistNetwork
except ImportError:
    print("CRITICAL: agents.py or network.py not found. Please ensure they exist.")

# --- Configuration Handlers ---

@struct.dataclass
class BatteryConfig:
    """用户用于指定 Battery Agent 的配置"""
    capacity: float = 10.0
    max_power_rate: float = 0.3 # relative to capacity 
    init_soc_prop: float = 0.5
    # 其他特定参数...

@struct.dataclass
class GenConfig:
    """用户用于指定 Generator Agent 的配置"""
    p_min: float = 0.0
    p_max: float = 10.0
    ramp_up: float = 5.0
    ramp_down: float = 5.0
    cost_coeff: float = 0.5

@struct.dataclass
class EnvParams:
    """包含了 Agent 和 Network 所需的所有超参数"""
    # Network Constraints
    voltage_penalty_coeff: float = 1000
    current_penalty_coeff: float = 0
    line_amp_limit: float = 300.0  
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Agent Constraints (Battery)
    soc_end_penalty_coeff: float = 0.5
    soc_t_penalty_coeff: float = 0.1
    
    # Agent Constraints (Generator)
    ramp_penalty_coeff: float = 5.0
    
    # Multi-Agent Learning
    softmax_temperature: float = 5.0 # 用于分配全局惩罚的权重
    reward_scaler: float = 200.0

@struct.dataclass
class State:
    data_idx: int         
    t: int                 
    step_count: int        
    
    # --- Split States ---
    # 数组形状: [N_batteries]
    bat_soc: chex.Array        
    
    # 数组形状: [N_generators]
    gen_power: chex.Array      
    
    # --- Network Metrics ---
    substation_power: chex.Array 
    min_voltage: chex.Array     
    max_voltage: chex.Array
    max_line_loading: chex.Array

class DistNetEnv(MultiAgentEnv):
    def __init__(
        self,
        num_agents: int = 3, 
        hours: int = 24,
        # Default Params usually imply Batteries
        battery_capacity: chex.Array = jnp.array([10., 7., 13.], dtype=jnp.float32), 
        solar_capacity: chex.Array = jnp.array([10., 15., 3.], dtype=jnp.float32), 
        init_soc_prop: float = 0.5,
        dt: float = 0.5,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42, 
        network_name: str = 'ieee13',
        env_params: EnvParams = EnvParams(),
        action_type: str = "continuous", 
        action_dim: int = 5 
    ):
        self.num_agents = num_agents
        self.env_params = env_params
        self.dt = float(dt)
        self.mode = mode
        
        # --- 1. Data Setup (Scaling) ---
        scaler = env_params.reward_scaler
        
        # Broadcasting Logic
        if len(battery_capacity) != num_agents:
            tile_n = int(jnp.ceil(num_agents/len(battery_capacity)))
            battery_capacity = jnp.tile(battery_capacity, tile_n)[:num_agents]
            solar_capacity = jnp.tile(solar_capacity, tile_n)[:num_agents]
            
        self.battery_capacity = jnp.array(battery_capacity, dtype=jnp.float32) * scaler
        self.solar_capacity = jnp.array(solar_capacity, dtype=jnp.float32) * scaler
        self.init_soc = (init_soc_prop * self.battery_capacity).astype(jnp.float32)

        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.agent_range = jnp.arange(num_agents)
        self.hours = hours
        self.episode_length = int(round(hours / dt))

        # --- 2. Initialize Sub-Modules (Stacking Strategy) ---
        
        # A. Network Initialization (Using Factory)
        self.network = DistNetwork.create(
            network_name=network_name,
            num_agents=num_agents,
            seed=network_seed,
            v_min=env_params.v_min,
            v_max=env_params.v_max,
            i_limit=env_params.line_amp_limit,
            # Inject Params
            vol_coeff=env_params.voltage_penalty_coeff,
            cur_coeff=env_params.current_penalty_coeff
        )

        # B. Agent Initialization (Array of Structures -> Structure of Arrays)
        # 这里演示的是“方案2”的自动化版本：
        # 我们先创建单体对象列表，然后把它们 Stack 起来。
        
        agents_list_obj = []
        for i in range(num_agents):
            cap_i = self.battery_capacity[i]
            max_p_i = (cap_i * 0.3).astype(jnp.float32) # 0.3 C-rate
            
            # TODO: 如果你想混合 Generator，在这里加 if/else 判断 i 的类型
            # if i == 0: agent = AgentGen(...)
            # else: agent = AgentBattery(...)
            # 注意：如果混合不同类，不能直接 stack，需要分两组存放 (self.bat_agents, self.gen_agents)
            
            agent = AgentBattery(
                battery_capacity=cap_i,
                max_power=max_p_i,
                soc_t_penalty_coeff=env_params.soc_t_penalty_coeff, # Inject param
                soc_end_penalty_coeff=env_params.soc_end_penalty_coeff,
                dt=dt,
                action_type=action_type,
                action_dim=action_dim,
                sim_real='real' # 'real' or 'sim'
            )
            agents_list_obj.append(agent)
        
        # MAGIC: Stack list of objects into one vectorized object
        # 这允许我们在 step_env 直接调用 jax.vmap(AgentBattery.step)
        self.batched_agents = jax.tree_util.tree_map(
             lambda *xs: jnp.stack(xs), *agents_list_obj
        )
        
        # --- 3. Spaces & Data ---
        # 假设所有 Agent 动作空间定义逻辑一致，用第一个做样本
        sample_space = agents_list_obj[0].get_action_space()
        self.action_spaces = {a: sample_space for a in self.agents}
        self.observation_spaces = {a: Box(-jnp.inf, jnp.inf, (6,)) for a in self.agents}

        self.data_size = data_size
        self._init_data_profiles(test_prop, mode)


    def _init_data_profiles(self, test_prop, mode):
        """Standard data loading logic."""
        # Assuming generation methods exist
        self.import_price, self.export_price = self.generate_price_profile_simple()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)
        
        # Cast
        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32) * 0.5 
        self.demand_profile = self.demand_profile.astype(jnp.float32) * 0.5 # Solar/Demand scaler

        # Slice
        self.train_size = int((1 - test_prop) * self.data_size)
        self.test_size = self.data_size - self.train_size
        
        if mode == "train":
            s = slice(0, self.train_size)
            self.data_size_eff = self.train_size
        else:
            s = slice(self.train_size, self.data_size)
            self.data_size_eff = self.test_size
            
        self.import_price = self.import_price[s]
        self.export_price = self.export_price[s]
        self.solar_profile = self.solar_profile[s]
        self.demand_profile = self.demand_profile[s]

    def _build_state(self, data_idx, t, step_count, soc, sub_power, v_min, v_max, line_load):
        """
        统一的状态构建器。
        无论输入是 int, float64(scalar) 还是 float64(array)，这里统一转成 float32。
        这样 reset 和 step 返回的结构绝对一致，lax.select 就不会报错了。
        """
        # 使用 jnp.asarray 配合 dtype，既能处理标量也能处理数组，还能自动强转类型
        dtype = jnp.float32
        
        return State(
            data_idx=data_idx,
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=dtype),
            substation_power=jnp.asarray(sub_power, dtype=dtype),
            min_voltage=jnp.asarray(v_min, dtype=dtype),
            max_voltage=jnp.asarray(v_max, dtype=dtype),
            max_line_loading=jnp.asarray(line_load, dtype=dtype)
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, data_idx: Optional[Union[int, chex.Array]] = None) -> Tuple[Dict[str, chex.Array], State]:
        if data_idx is None:
            key, data_key = jax.random.split(key)
            data_idx = jax.random.randint(data_key, (), 0, self.data_size_eff)

        # Agent State Initialization
        # TODO: If using GenAgents, provide their init state (e.g. 0.0 power) too
        init_soc = self.init_soc
        
        state = self._build_state(
            data_idx=data_idx % self.data_size, # 简单的防越界
            t=0,
            step_count=0,
            soc=self.init_soc, 
            sub_power=0.0,    # 传 python float 也没事
            v_min=1.0, 
            v_max=1.0,
            line_load=0.0
        )

        obs = self.get_obs(state, voltage_obs=jnp.ones(self.num_agents, dtype=jnp.float32))
        return obs, state
    
    # @partial(jax.jit, static_argnums=(0,))
    # def step(self, key: chex.PRNGKey, state: State, actions: Dict[str, chex.Array]):
    #     key, key_reset = jax.random.split(key)
    #     obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)

    #     obs_re, states_re = self.reset(key_reset)

    #     states = jax.tree.map(lambda x, y: jax.lax.select(dones["__all__"], x, y), states_re, states_st)
    #     obs = jax.tree.map(lambda x, y: jax.lax.select(dones["__all__"], x, y), obs_re, obs_st)
    #     return obs, states, rewards, dones, infos

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: chex.PRNGKey, state: State, actions: Dict[str, chex.Array]):
        
        # --- 1. Align Actions ---
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).squeeze().astype(jnp.float32)
        
        # --- 2. AGENT STEP (Vectorized) ---
        # 使用 vmap 调用 AgentBattery.step
        # 注意：这里我们知道 self.batched_agents 是同一类 Agent 的堆叠，所以用 vmap 是安全的
        v_step_fn = jax.vmap(AgentBattery.step, in_axes=(0, 0, 0))
        
        new_soc, new_soc_unc, batt_power_kw = v_step_fn(
            self.batched_agents, # Stacked PyTree
            state.soc,           # Stacked State
            raw_action_batch     # Stacked Action
        )
        
        # --- 3. DATA LOOKUP ---
        t_idx = jnp.minimum(state.t, self.episode_length - 1)
        d_idx = state.data_idx
        
        curr_demand = self.demand_profile[d_idx, :, t_idx]
        curr_solar = self.solar_profile[d_idx, :, t_idx]
        curr_imp = self.import_price[d_idx, :, t_idx]
        curr_exp = self.export_price[d_idx, :, t_idx]
        
        # --- 4. INTERACTION (Net Load Calc) ---
        # 同样需要 vmap
        v_net_load_fn = jax.vmap(AgentBattery.compute_net_load, in_axes=(0, 0, 0, 0))
        net_load_kw = v_net_load_fn(self.batched_agents, curr_demand, curr_solar, batt_power_kw)
        
        # --- 5. NETWORK STEP ---
        injections_va = (net_load_kw + 1j * 0.0).astype(jnp.complex64) * 1000.0
        v_mag, i_mag, v_agent_local = self.network.solve_power_flow(injections_va)
        
        # --- 6. REWARD CALCULATION ---
        
        # A. Local Rewards (vmapped)
        v_reward_fn = jax.vmap(AgentBattery.compute_local_reward, in_axes=(0, 0, 0, 0, 0, 0, 0))
        r_local = v_reward_fn(
            self.batched_agents,
            new_soc_unc,
            batt_power_kw,
            curr_demand, 
            curr_solar, 
            curr_imp, 
            curr_exp
        )
        
        # B. Global Safety Reward
        r_global_safety = self.network.compute_safety_reward(v_mag, i_mag)
        
        # C. Distribution
        weight_metric = jnp.abs(net_load_kw)
        max_ps_batch = self.batched_agents.max_power # Access stacked attribute
        
        penalty_weights = jax.nn.softmax(weight_metric / max_ps_batch * self.env_params.softmax_temperature)
        
        # D. End-of-Episode Penalty
        done = (state.t >= self.episode_length - 1)
        soc_end_pen = jnp.minimum(0, new_soc - self.init_soc) * self.env_params.soc_end_penalty_coeff * done
        
        total_rewards = r_local + (r_global_safety * penalty_weights) + soc_end_pen
        total_rewards = total_rewards / self.env_params.reward_scaler # Scale
        
        rewards_dict = {a: total_rewards[i] for i, a in enumerate(self.agents)}
        dones_dict = {a: done for a in self.agents}
        dones_dict["__all__"] = done
        
        # --- 7. NEXT STATE ---
        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=new_soc,
            sub_power=jnp.sum(net_load_kw),
            v_min=jnp.min(v_mag) if self.network is not None else 0.0, # 哪怕传 float64 也没事
            v_max=jnp.max(v_mag) if self.network is not None else 0.0,
            line_load=0.0
        )
        
        obs_dict = self.get_obs(next_state, v_agent_local)
        
        return obs_dict, next_state, rewards_dict, dones_dict, {}

    def get_obs(self, state: State, voltage_obs: chex.Array) -> Dict[str, chex.Array]:
        """
        Construct observations specifically for AgentBattery.
        If using mixed agents, you need to conditionally build obs based on type.
        """
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        curr_demand = self.demand_profile[state.data_idx, :, t_safe]
        curr_solar = self.solar_profile[state.data_idx, :, t_safe]
        
        # Vmap the observation builder
        # Note: We can define this logic inside AgentBattery too to be cleaner!
        # But for now keeping it here.
        @partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, 0))
        def _build_obs_vec(soc, cap, dem, sol, max_p, vol):
            # convert to float32 inside
            dtype = jnp.float32
            soc = jnp.asarray(soc, dtype=dtype)
            cap = jnp.asarray(cap, dtype=dtype)
            dem = jnp.asarray(dem, dtype=dtype)
            sol = jnp.asarray(sol, dtype=dtype)
            max_p = jnp.asarray(max_p, dtype=dtype)
            vol = jnp.asarray(vol, dtype=dtype)
            # Features: [Time, SoC, NetForecast, PriceImp, PriceExp, Voltage]
            net_load_forecast = (dem - sol) / max_p
            time_norm = state.t / self.episode_length
            p_imp = self.import_price[state.data_idx, 0, t_safe] 
            p_exp = self.export_price[state.data_idx, 0, t_safe]

            
            return jnp.array([
                time_norm,
                soc / cap,
                net_load_forecast,
                p_imp,
                p_exp,
                (vol - 1.0) * 10.0 # Normalized voltage
            ])
            
        # self.batched_agents attributes are arrays [N]
        obs_vec = _build_obs_vec(
            state.soc, 
            self.batched_agents.battery_capacity.astype(jnp.float32),
            curr_demand,
            curr_solar,
            self.batched_agents.max_power.astype(jnp.float32),
            voltage_obs
        )
        
        return {a: obs_vec[i] for i, a in enumerate(self.agents)}
    
    def scaleback_action(self, actions: Dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions (from Policy) -> Physical Power (kW).
        Vectorized version using self.batched_agents.
        """
        # 1. Stack: Dict -> Array [N_agents, ...]
        # 按照 self.agents 的顺序堆叠，并去掉多余维度 (N, 1) -> (N,)
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).squeeze().astype(jnp.float32)
        
        # 2. Vmap Decode
        # 使用类方法 AgentBattery.decode_action
        # in_axes=(0, 0):
        #   第一个 0: 对 self.batched_agents 进行切片 (Agent 维度)
        #   第二个 0: 对 raw_action_batch 进行切片 (Agent 维度)
        v_decode_fn = jax.vmap(AgentBattery.decode_action, in_axes=(0, 0))
        
        power_cmd_kw = v_decode_fn(self.batched_agents, raw_action_batch)
        
        return power_cmd_kw.astype(jnp.float32)

    # Same helpers as before...
    def action_space(self, agent: str) -> Box:
        return self.action_spaces[agent]
    
    # Helper to copy price/solar gen logic (Identical to previous hems_c)
    def generate_price_profile_real(self) -> jnp.ndarray:
        # load the real Octopus Agile price from data/agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv
        # get the location of the current file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(current_dir, "data", "agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv")
        # Fallback if file not found (for robustness in snippet)
        if not os.path.exists(path):
            return self.generate_price_profile_simple()

        df = pd.read_csv(path)
        import_price = df['Agile Import price (p/kWh)'].values / 100  
        export_price = df['Agile Export price (p/kWh)'].values / 100 
        
        import_price = jnp.array(import_price)
        export_price = jnp.array(export_price)
        # Resampling logic... matches hems_c.py
        if self.dt < 0.5:
            factor = int(round(0.5 / self.dt))
            import_price = jnp.interp(jnp.linspace(0, len(import_price)-1, num=len(import_price)*factor), jnp.arange(len(import_price)), import_price)
            export_price = jnp.interp(jnp.linspace(0, len(export_price)-1, num=len(export_price)*factor), jnp.arange(len(export_price)), export_price)
        elif self.dt > 0.5:
            factor = int(round(self.dt / 0.5))
            import_price = jnp.array([import_price[i:i+factor].mean() for i in range(0, len(import_price), factor)])
            export_price = jnp.array([export_price[i:i+factor].mean() for i in range(0, len(export_price), factor)])

        import_price = import_price.reshape([-1, self.episode_length])[-self.data_size:]
        export_price = export_price.reshape([-1, self.episode_length])[-self.data_size:]
        import_price = import_price[:, None, :].repeat(self.num_agents, axis=1)
        export_price = export_price[:, None, :].repeat(self.num_agents, axis=1)
        return import_price, export_price

    def generate_price_profile_simple(self) -> jnp.ndarray:
        # Fallback data
        import_price = jnp.array([0.2]*5 + [0.6]*2 + [0.9]*2 + [0.6]*3 + [0.4]*3 + [0.6]*3 + [0.9]*2 + [0.6]*2 + [0.2]*2)
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        import_price = import_price.reshape(1, 1, -1).repeat(self.data_size, axis=0).repeat(self.num_agents, axis=1) / 10
        return import_price, import_price/2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 3
        solar_profile = jnp.interp(jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile)
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0) * self.solar_capacity.reshape([-1, 1]) * self.battery_capacity.reshape([-1, 1]) / 800 / 1000
        key = jax.random.PRNGKey(0)
        random_factors = jax.random.uniform(key, shape=solar_profile.shape, minval=0.8, maxval=1.2)
        solar_profile = solar_profile * random_factors
        solar_profile = solar_profile[None,...].repeat(self.data_size, axis=0)
        return solar_profile

    def generate_demand_profile_simple(self, import_price) -> jnp.ndarray:
        # Basic approx based on price shape (high price ~ high demand)
        base_shape = import_price[0, :, :] 
        demand_profile = base_shape * .5 * self.battery_capacity.reshape([-1, 1])
        key = jax.random.PRNGKey(1)
        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.8, maxval=1.2)
        demand_profile = demand_profile * random_factors
        demand_profile = demand_profile[None, ...].repeat(self.data_size, axis=0)
        return demand_profile
    
    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, v_min_hist, v_max_hist, data_idx, save_path=None):
        """Visualize rollout with subplots where each column corresponds to one agent."""
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_agents = soc_hist.shape[0]

        # configure matplotlib for better aesthetics
        matplotlib.rcParams.update({'font.size': 16,})

        fig, axes = plt.subplots(5, n_agents, figsize=(5 * n_agents, 12), sharex=True, squeeze=False)
        for aidx in range(n_agents):
            # [修复 1] 使用 agents 获取名字
            agent_name = self.agents[aidx]

            # Row 0: Prices (same for all agents)
            ax = axes[0, aidx]
            # 注意: import_price 维度是 [Data, Agent, Time]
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

            # Row 2: SoC
            ax = axes[2, aidx]
            ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
            # [正确] self.battery_capacity 在 __init__ 里定义了，可以直接用
            ax.axhline(self.battery_capacity[aidx], color='r', linestyle='--', label="Max SoC")
            ax.axhline(0, color='g', linestyle='--', label="Min SoC")
            if aidx == 0:
                ax.set_ylabel("SoC (kWh)")
                ax.legend()
            ax.grid(True)

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            
            # [修复 2] 获取 Max Power. 
            # 现在的 max_power 存储在 self.batched_agents 结构体里
            # self.batched_agents.max_power 是一个数组 [N_agents]
            limit_p = self.batched_agents.max_power[aidx]
            
            ax.axhline(limit_p, color='r', linestyle='--', label="Max Power")
            ax.axhline(-limit_p, color='g', linestyle='--', label="Min Power")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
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

        # Create two separate subplots at bottom: 1 for Substation, 1 for Voltage
        gs = axes[0, 0].get_gridspec()
        # Splitting the last row area into 2 parts
        ax_sub = fig.add_subplot(gs[-1, :n_agents//2+1])  
        ax_volt = fig.add_subplot(gs[-1, n_agents//2+1:])

        # Substation Plot
        ax_sub.plot(timesteps, substation_power_hist[:T], label="Substation Power")
        ax_sub.set_ylabel("Net Import (kW)")
        ax_sub.set_xlabel("Time step")
        ax_sub.grid(True)
        ax_sub.legend()

        # Voltage Plot
        # make the min max shaded area
        ax_volt.fill_between(timesteps, v_min_hist[:T], v_max_hist[:T], color='blue', alpha=0.3, label="Voltage Range")
        # [正确] self.network 包含 vmin/vmax配置
        ax_volt.axhline(self.network.v_min, color='r', linestyle='--')
        ax_volt.axhline(self.network.v_max, color='r', linestyle='--')
        ax_volt.set_ylabel("Voltage (p.u.)")
        ax_volt.set_xlabel("Time step")
        ax_volt.set_title("Network Voltage Bounds")
        ax_volt.grid(True)

        plt.tight_layout()
        if save_path is None:
            plt.savefig("env_network_rollout.png")
            print("\nPlot saved to env_network_rollout.png")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()
        return

def ori_main():
    # test the environment with random actions
    num_agents = 3
    key = jax.random.PRNGKey(42)

    env = DistNetEnv(num_agents=num_agents, dt=0.5)

    obs, state = env.reset(key, data_idx=0)
    
    # generate mock_action
    mock_action = jnp.array([1.0], dtype=jnp.float32)

    a = env.agents.copy() # use copy() to avoid modifying the original list
    a.reverse()
    print("Reversed agent order for action dict:", a)
    actions = {agent: mock_action for agent in a}
    print("Initial mock actions:", actions)

    print("Initial state data_idx:", state.data_idx)
    print("Action spaces:", env.action_spaces[env.agents[0]])
    print(f"Agent Network Indices: {env.agent_net_indices}")

    # initialize lists to store historical data
    soc_hist = []
    
    print("Running simulation with random actions...")
    # main loop
    for i in range(env.episode_length):
        # record the current time step's state (for agent_0)
        soc_hist.append(state.soc[0])

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)

        # sample actions from the environment
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }

        obs, state, rew, dones, _ = env.step_env(key, state, actions)

        # Print some information to verify the simulation is running
        if i % 20 == 0:
            print(f"Step {i+1}:")
            print(f"  - Actions (A0): {actions['agent_0'][0]:.2f}") 
            print(f"  - Rewards (A0): {rew['agent_0']:.3f}")
            print(f"  - SoC (A0): {state.soc[0]:.2f}")
            print(f"  - Min/Max Voltage: {state.min_voltage:.3f} / {state.max_voltage:.3f}")
        
        if dones['__all__']:
            break
            
    print("\nSimulation finished.")

def plot_main():
    num_agents = 3
    key = jax.random.PRNGKey(42)

    # 确保 mode="test" 以便使用正确的数据集
    env = DistNetEnv(num_agents=num_agents, dt=0.5, mode="test", action_type="discrete")

    key, reset_key = jax.random.split(key)
    # 强制指定 data_idx 方便对比
    obs, state = env.reset(reset_key, data_idx=2)

    # Initialize history lists
    soc_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    substation_power_hist = []
    v_min_hist = []
    v_max_hist = []

    print("Running simulation with random actions for Plotting...")
    for i in range(env.episode_length):
        # 记录 State
        soc_hist.append(state.soc)
        
        # 记录 Data (利用 env.agents 确保顺序一致，或者直接用切片)
        # 注意: state.data_idx 和 state.t 是 scalar, solar_profile 是 [Data, N, T]
        # slicing [idx, :, t] 会得到 (N,) 形状的数据
        solar_hist.append(env.solar_profile[state.data_idx, :, state.t])
        demand_hist.append(env.demand_profile[state.data_idx, :, state.t])
        
        substation_power_hist.append(state.substation_power)
        v_min_hist.append(state.min_voltage)
        v_max_hist.append(state.max_voltage)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        
        # --- FIX 1: 使用 env.agents 进行遍历 ---
        actions = {
            agent_id: env.action_space(agent_id).sample(key_act[j])
            for j, agent_id in enumerate(env.agents)
        }
        
        # --- FIX 2: 使用 env.scaleback_action (现在支持 vmap) ---
        commanded_power = env.scaleback_action(actions)
        power_hist.append(commanded_power)

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)
        
        # --- FIX 3: 使用 env.agents 提取 Reward ---
        reward_hist.append(jnp.array([rew[agent_id] for agent_id in env.agents]))
        
        if i % 20 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break
            
    print("Simulation finished.")
    
    # Check shapes before stacking (Debug friendly)
    # print(f"SoC hist shape item: {soc_hist[0].shape}")
    
    # Stack lists
    soc_hist = jnp.vstack(soc_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)
    v_min_hist = jnp.array(v_min_hist)
    v_max_hist = jnp.array(v_max_hist)
    
    # 确保 data_idx 被转为 int，matplotlib 对 JAX Array 支持不好
    d_idx = int(state.data_idx)
    
    # Call plot
    env._plot_rollout(
        soc_hist, power_hist, reward_hist, solar_hist, demand_hist, 
        substation_power_hist, v_min_hist, v_max_hist, 
        data_idx=d_idx
    )

from jax import config
if __name__ == "__main__":
    # Remove comment to run ori_main
    # ori_main()
    
    # Disable JIT for easier debugging if needed, though plot_main works with JIT too
    # config.update("jax_disable_jit", True) 
    plot_main()