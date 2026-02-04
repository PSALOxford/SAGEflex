"""
distnet_env.py
The Coordinator Environment.
Integrates agents (from agents.py) and network (from network.py).
Supports Heterogeneous Agents (Batteries + Generators) using Stacked Vectorization.
"""

import jax
import jax.numpy as jnp
import numpy as onp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
import chex
from jaxmarl.environments.spaces import Box, Discrete
from flax import struct
from typing import Tuple, Optional, Dict, Union, List, Any
from functools import partial
import matplotlib.pyplot as plt
import os
import sys
import matplotlib
import pandas as pd

# --- Imports from your modular files ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    # 确保 agents.py 中包含了 AgentBattery 和 AgentGen
    from agents import AgentBattery, AgentGen, NetworkAgent
except ImportError:
    print("CRITICAL: agents.py or network.py not found. Please ensure they exist.")

# --- Configuration & State Definitions ---

@struct.dataclass
class EnvParams:
    """包含了 Agent 和 Network 所需的所有超参数"""
    # Network Constraints
    voltage_penalty_coeff: float = 1000
    current_penalty_coeff: float = 0
    line_amp_limit: float = 300.0  
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Global Rewards
    softmax_temperature: float = 5.0 # 用于分配全局惩罚的权重
    reward_scaler: float = 200.0

@struct.dataclass
class State:
    """
    Global System State.
    Union of all possible agent states.
    For agents that don't use a specific field, it serves as padding.
    """
    data_idx: int         
    t: int                 
    step_count: int        
    
    # --- Agent States (Heterogeneous Support) ---
    # Battery specific state (shape: [num_agents]), padded with 0 for generators
    soc: chex.Array        
    # Generator specific state (shape: [num_agents]), padded with 0 for batteries
    gen_p_prev: chex.Array 
    
    # --- Network Metrics (Visual/Debug) ---
    substation_power: chex.Array 
    min_voltage: float     
    max_voltage: float
    max_line_loading: float 

class DistNetEnv(MultiAgentEnv):
    def __init__(
        self,
        # Universal Configuration Interface: List of Dicts
        agent_configs: List[Dict[str, Any]] = None,
        
        hours: int = 24,
        dt: float = 0.5,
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
        self.env_params = env_params
        self.dt = float(dt)
        self.mode = mode
        self.hours = hours
        self.episode_length = int(round(hours / dt))

        # --- 1. Agent Configuration Parsing ---
        # 如果没有传入详细配置，使用默认全电池配置
        if agent_configs is None:
            agent_configs = self._get_default_configs(num_agents, action_type)
            
        self.num_agents = len(agent_configs)
        self.agents = [f"agent_{i}" for i in range(self.num_agents)]
        self.agent_ids = self.agents 

        # Categorize Agents (Split logic)
        self.bat_indices = []
        self.gen_indices = []
        
        bat_objs = []
        gen_objs = []
        
        # Metadata mostly for Plotting/Normalization
        self.agent_types_list = [] 
        self.max_power_list = [] 
        self.capacity_list = [] # For Bats: Capacity. For Gens: P_max (used to scale demand/solar)
        
        # Initialization Vals
        self.init_soc_list = []
        self.init_gen_p_list = []
        
        # [NEW] 用一个列表统一存储所有 created agents 实例，按顺序
        # 这样我们可以稍后遍历它们提取 spaces
        self.all_agent_instances = [] 

        for i, cfg in enumerate(agent_configs):
            a_type = cfg.get('type', 'battery')
            self.agent_types_list.append(a_type)
            scaler = env_params.reward_scaler 
            
            # Common params extraction
            base_size = cfg.get('capacity', 10.0) if a_type == 'battery' else cfg.get('p_max', 10.0)
            self.capacity_list.append(base_size * scaler)
            
            # Default action type from global if not in config
            act_type = cfg.get('action_type', action_type)
            act_dim = cfg.get('action_dim', 5)

            if a_type == 'battery':
                self.bat_indices.append(i)
                cap = cfg.get('capacity', 10.0)
                max_p = cfg.get('max_power', cap * 0.5)
                
                # Build Jax Object
                agent = AgentBattery(
                    battery_capacity=jnp.array(cap * scaler, dtype=jnp.float32),
                    max_power=jnp.array(max_p * scaler, dtype=jnp.float32),
                    soc_t_penalty_coeff=cfg.get('soc_t_penalty_coeff', 0.1),
                    soc_end_penalty_coeff=cfg.get('soc_end_penalty_coeff', 0.5),
                    dt=dt,
                    action_type=act_type,
                    action_dim=act_dim,
                    sim_real='real'
                )
                bat_objs.append(agent)
                self.all_agent_instances.append(agent)
                
                # Init State Tracking
                self.init_soc_list.append(cfg.get('init_soc', 0.5) * cap * scaler)
                self.init_gen_p_list.append(0.0) # Dummy
                self.max_power_list.append(max_p * scaler)

            elif a_type == 'gen':
                self.gen_indices.append(i)
                p_max = cfg.get('p_max', 10.0)
                
                # Build Jax Object
                agent = AgentGen(
                    p_min=jnp.array(cfg.get('p_min', 0.0) * scaler, dtype=jnp.float32),
                    p_max=jnp.array(p_max * scaler, dtype=jnp.float32),
                    ramp_up=jnp.array(cfg.get('ramp_up', p_max * 0.5) * scaler, dtype=jnp.float32),
                    ramp_down=jnp.array(cfg.get('ramp_down', p_max * 0.5) * scaler, dtype=jnp.float32),
                    cost_coeff_linear=cfg.get('cost_coeff', 0.5), 
                    ramp_penalty_coeff=cfg.get('ramp_penalty_coeff', 5.0),
                    dt=dt,
                    action_type=act_type,
                    action_dim=act_dim,
                    sim_real='real'
                )
                gen_objs.append(agent)
                self.all_agent_instances.append(agent)
                
                # Init State Tracking
                self.init_soc_list.append(0.0) # Dummy
                self.init_gen_p_list.append(cfg.get('init_p', 0.0) * scaler)
                self.max_power_list.append(p_max * scaler) 
                
            else:
                raise ValueError(f"Unknown agent type: {a_type}")

        # Convert lists to JAX Arrays / Indices
        self.bat_indices = jnp.array(self.bat_indices, dtype=jnp.int32)
        self.gen_indices = jnp.array(self.gen_indices, dtype=jnp.int32)
        
        self.init_soc = jnp.array(self.init_soc_list, dtype=jnp.float32)
        self.init_gen_p = jnp.array(self.init_gen_p_list, dtype=jnp.float32)
        
        # Meta arrays for Obs/Plotting
        self.max_power_all = jnp.array(self.max_power_list, dtype=jnp.float32)
        self.capacity_all = jnp.array(self.capacity_list, dtype=jnp.float32) 
        
        # --- 2. Stack Agents (The Magic Step) ---
        if len(bat_objs) > 0:
            self.batched_batteries = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *bat_objs)
        else:
            self.batched_batteries = None 

        if len(gen_objs) > 0:
            self.batched_gens = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *gen_objs)
        else:
            self.batched_gens = None

        # --- 3. Initialize Network ---
        self.network = NetworkAgent.create(
            network_name=network_name,
            num_agents=self.num_agents,
            seed=network_seed,
            v_min=env_params.v_min,
            v_max=env_params.v_max,
            i_limit=env_params.line_amp_limit,
            vol_coeff=env_params.voltage_penalty_coeff,
            cur_coeff=env_params.current_penalty_coeff
        )

        # --- 4. Spaces & Data ---
        # [CORRECTED] Extract extract spaces from REAL instances
        self.action_spaces = {
            # 这里调用每个实例的 get_action_space() 方法
            # 注意: agent id 和 self.all_agent_instances 索引是一一对应的 (由上面的循环保证)
            self.agents[i]: self.all_agent_instances[i].get_action_space() 
            for i in range(self.num_agents)
        }
        
        # Obs space is currently hardcoded as standard for this environment logic
        self.observation_spaces = {a: Box(-jnp.inf, jnp.inf, (6,)) for a in self.agents}

        self.data_size = data_size
        self._init_data_profiles(test_prop, mode)
        
    def _get_default_configs(self, num_agents, action_type):
        """Helper to create standard homogenous battery configs"""
        return [{'type': 'battery', 'capacity': 10.0, 'init_soc': 0.5, 'action_type': action_type} for _ in range(num_agents)]

    def _init_data_profiles(self, test_prop, mode):
        """Load Data"""
        self.import_price, self.export_price = self.generate_price_profile_simple()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)
        
        # Casting
        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32)
        self.demand_profile = self.demand_profile.astype(jnp.float32)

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

    def _build_state(self, data_idx, t, step_count, soc, gen_p, sub_power, v_min, v_max, line_load):
        dtype = jnp.float32
        return State(
            data_idx=data_idx,
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=dtype),
            gen_p_prev=jnp.asarray(gen_p, dtype=dtype),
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

        # Build initial state using init arrays computed in __init__
        state = self._build_state(
            data_idx=data_idx % self.data_size,
            t=0,
            step_count=0,
            soc=self.init_soc, 
            gen_p=self.init_gen_p,
            sub_power=0.0,
            v_min=1.0, 
            v_max=1.0,
            line_load=0.0
        )

        obs = self.get_obs(state, voltage_obs=jnp.ones(self.num_agents, dtype=jnp.float32))
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: chex.PRNGKey, state: State, actions: Dict[str, chex.Array]):
        """
        Main transition function.
        1. Context Lookup (Demand, Price, etc.)
        2. Agent Physics Step (Battery & Gen separately)
        3. Power Flow Solve
        4. Global Reward & State Update
        """
        
        # =====================================================================
        # Preparation & Context Lookup
        # =====================================================================
        
        # Flatten actions from Dict to Array (matching agent order)
        # Assuming actions is a dict like {'agent_0': act0, 'agent_1': act1...}
        # We stack them into shape (N_agents, Action_Dim)
        # Note: If actions are scalars, raw_action_batch is (N_agents,)
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        
        # Clamp t to avoid out-of-bounds during reset logic quirks (optional safety)
        t_idx = jnp.clip(state.t, 0, self.episode_length - 1)
        d_idx = state.data_idx
        
        # Slice Global Data Arrays for current timestep
        # Shapes: [N_agents]
        curr_demand = self.demand_profile[d_idx, :, t_idx]
        curr_solar  = self.solar_profile[d_idx, :, t_idx]
        curr_imp    = self.import_price[d_idx, :, t_idx]
        curr_exp    = self.export_price[d_idx, :, t_idx]
        
        # Check explicit Done conditions
        is_last_step = (state.t >= self.episode_length - 1)
        
        # Prepare containers for next state (initialize with copies)
        next_soc = state.soc
        next_gen_p = state.gen_p_prev
        
        # Prepare containers for results (Initialize with zeros)
        # We will scatter updates into these arrays
        agent_rewards = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_net_load_contribs = jnp.zeros(self.num_agents, dtype=jnp.float32) # Watts/kW added to grid

        # =====================================================================
        # Step Hierarchy 1. Agent Logic (Grouped Execution)
        # =====================================================================
        
        # --- Group A: Batteries ---
        if self.batched_batteries is not None:
            # Slicing inputs for batteries
            bat_idc = self.bat_indices
            
            # Use vmap to parallelize over the battery batch
            # Signature: step(self, phys_val, init_soc, act, d, s, imp, exp, done)
            v_step_bat = jax.vmap(AgentBattery.step, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))
            
            res_bat = v_step_bat(
                self.batched_batteries,       # vmapped struct
                state.soc[bat_idc],           # Current SoCs
                self.init_soc[bat_idc],       # Initial SoCs (for end penalty)
                raw_action_batch[bat_idc],    # Actions
                curr_demand[bat_idc],         # Context
                curr_solar[bat_idc],          # Context
                curr_imp[bat_idc],            # Context
                curr_exp[bat_idc],            # Context
                is_last_step                  # Broadcasted bool
            )
            
            # Scatter results back to global arrays
            # TODO: think whether .squeeze() is the best way to handle shape mismatch, because we may have multi-dim actions/states for a single agent in future
            next_soc = next_soc.at[bat_idc].set(res_bat.next_phys_state.squeeze())
            agent_rewards = agent_rewards.at[bat_idc].set(res_bat.reward.squeeze())
            agent_net_load_contribs = agent_net_load_contribs.at[bat_idc].set(res_bat.net_load_contrib.squeeze())

        # --- Group B: Generators ---
        if self.batched_gens is not None:
            # Slicing inputs for generators
            gen_idc = self.gen_indices
            
            # Generators don't use 'init_soc', so we pass a dummy array ensuring shape match
            dummy_init = jnp.zeros_like(state.gen_p_prev[gen_idc])
            
            # Signature matches Battery (polymorphic design largely maintained)
            v_step_gen = jax.vmap(AgentGen.step, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None))
            
            res_gen = v_step_gen(
                self.batched_gens,            # vmapped struct
                state.gen_p_prev[gen_idc],    # Current Power Output
                dummy_init,                   # Dummy
                raw_action_batch[gen_idc],    # Actions
                curr_demand[gen_idc],         # Gen Context
                curr_solar[gen_idc],          # Gen Context
                curr_imp[gen_idc],            # Gen Context
                curr_exp[gen_idc],            # Gen Context
                is_last_step                  # Broadcasted bool
            )
            
            # Scatter results
            next_gen_p = next_gen_p.at[gen_idc].set(res_gen.next_phys_state.squeeze())
            agent_rewards = agent_rewards.at[gen_idc].set(res_gen.reward.squeeze())
            agent_net_load_contribs = agent_net_load_contribs.at[gen_idc].set(res_gen.net_load_contrib.squeeze())

        # =====================================================================
        # Step Hierarchy 2. Network Agent Step
        # =====================================================================
        
        # Calculate the Agent nodal power injections (in VA)
        injections_va = (-agent_net_load_contribs + 1j * 0.0).astype(jnp.complex64) * 1000.0
        
        # v_mag: Voltage Mag [p.u.], i_mag: Line Current [p.u. or Amps]
        res_network = self.network.step(injections_va)
        v_mag, i_mag, v_local_obs = res_network.next_phys_state
        # =====================================================================
        # Global Reward Sharing & Finalize
        # =====================================================================
        
        total_load_mag = jnp.sum(jnp.abs(injections_va)) + 1e-4
        safety_weights = jax.nn.softmax(jnp.abs(injections_va) / total_load_mag * self.env_params.softmax_temperature)
        
        # Combine Local Agent Reward + Global Safety Reward
        total_rewards = (agent_rewards + res_network.reward * safety_weights) / self.env_params.reward_scaler
        
        # Construct Next State
        v_valid = v_mag[self.network.non_zero_idx]
        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            gen_p=next_gen_p,
            sub_power=0.0,
            v_min=jnp.min(v_valid),
            v_max=jnp.max(v_valid),
            line_load=0.0, # not considered in the current implementation
        )
        
        # Output Parsing
        # done_dict: true if LAST step
        done = is_last_step
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        
        rewards_dict = {a: total_rewards[i] for i, a in enumerate(self.agents)}
        
        # Get Observations
        obs_dict = self.get_obs(next_state, v_local_obs)
        
        return obs_dict, next_state, rewards_dict, dones, {}

    def get_obs(self, state: State, voltage_obs: chex.Array) -> Dict[str, chex.Array]:
        """
        Universal Observation Builder.
        Normalizes:
           - Bat SoC -> SoC / Capacity
           - Gen P   -> P_prev / P_max
        """
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        curr_demand = self.demand_profile[state.data_idx, :, t_safe]
        curr_solar = self.solar_profile[state.data_idx, :, t_safe]
        
        # --- Resource Normalization ---
        # Normalize fields by their respective max capacities.
        # Since indices are exclusive, we can just add them up.
        
        norm_resource = jnp.zeros(self.num_agents, dtype=jnp.float32)
        caps = self.capacity_all + 1e-5 # used for bats
        pmaxs = self.max_power_all + 1e-5 # used for gens
        
        if self.batched_batteries is not None:
             b_idx = self.bat_indices
             norm_resource = norm_resource.at[b_idx].set(state.soc[b_idx] / caps[b_idx])
             
        if self.batched_gens is not None:
             g_idx = self.gen_indices
             norm_resource = norm_resource.at[g_idx].set(state.gen_p_prev[g_idx] / pmaxs[g_idx])
             
        # Obs construction (Vectorized)
        @partial(jax.vmap, in_axes=(0, 0, 0, 0, 0, 0))
        def _build_obs_vec(res_norm, dem, sol, max_p, vol, idx):
            # idx is dummy here
            t_norm = state.t / self.episode_length
            # Forecast net load normalized 
            net_forecast = (dem - sol) / (max_p + 1e-5)
            p_imp = self.import_price[state.data_idx, 0, t_safe]
            p_exp = self.export_price[state.data_idx, 0, t_safe]
            
            return jnp.array([
                t_norm,
                res_norm,
                net_forecast,
                p_imp,
                p_exp,
                (vol - 1.0) * 10.0
            ])
            
        obs_vecs = _build_obs_vec(
            norm_resource,
            curr_demand,
            curr_solar,
            self.max_power_all,
            voltage_obs,
            jnp.arange(self.num_agents)
        )
        
        return {a: obs_vecs[i] for i, a in enumerate(self.agents)}
    
    def scaleback_action(self, actions: Dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions -> Physical Power (kW).
        Handles mixed types. Used primarily for plotting/debug.
        """
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).squeeze().astype(jnp.float32)
        power_vals = jnp.zeros(self.num_agents, dtype=jnp.float32)
        
        if self.batched_batteries is not None:
            idx = self.bat_indices
            v_fn = jax.vmap(AgentBattery.decode_action, in_axes=(0, 0))
            # Bat returns Target Power (positive = charge)
            p = v_fn(self.batched_batteries, raw_action_batch[idx])
            power_vals = power_vals.at[idx].set(p)
            
        if self.batched_gens is not None:
            idx = self.gen_indices
            v_fn = jax.vmap(AgentGen.decode_action, in_axes=(0, 0))
            # Gen returns Target Power (positive = gen)
            p = v_fn(self.batched_gens, raw_action_batch[idx])
            # For visualization consistency with "Net Load", Gen is often positive
            # But "Commanded Power" usually means output.
            power_vals = power_vals.at[idx].set(p) 

        return power_vals

    # Common Helpers
    def action_space(self, agent: str) -> Box:
        return self.action_spaces[agent]
    
    def generate_price_profile_simple(self) -> jnp.ndarray:
        import_price = jnp.array([0.2]*5 + [0.6]*2 + [0.9]*2 + [0.6]*3 + [0.4]*3 + [0.6]*3 + [0.9]*2 + [0.6]*2 + [0.2]*2)
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        import_price = import_price.reshape(1, 1, -1).repeat(self.data_size, axis=0).repeat(self.num_agents, axis=1) / 10
        return import_price, import_price/2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 3
        solar_profile = jnp.interp(jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile)
        # Scale based on all capacity
        caps = self.capacity_all.reshape([-1, 1])
        # Approx scaling
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0) * caps / 40
        key = jax.random.PRNGKey(0)
        random_factors = jax.random.uniform(key, shape=solar_profile.shape, minval=0.8, maxval=1.2)
        solar_profile = solar_profile * random_factors
        solar_profile = solar_profile[None,...].repeat(self.data_size, axis=0)
        return solar_profile

    def generate_demand_profile_simple(self, import_price) -> jnp.ndarray:
        base_shape = import_price[0, :, :] 
        caps = self.capacity_all.reshape([-1, 1])
        demand_profile = base_shape * 0.5 * caps * 10.0 # Scaling factor
        key = jax.random.PRNGKey(1)
        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.8, maxval=1.2)
        demand_profile = demand_profile * random_factors
        demand_profile = demand_profile[None, ...].repeat(self.data_size, axis=0) / 5
        return demand_profile
    
    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, v_min_hist, v_max_hist, data_idx, save_path=None):
        """Visualize rollout with subplots where each column corresponds to one agent."""
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_agents = self.num_agents 

        # configure matplotlib for better aesthetics
        matplotlib.rcParams.update({'font.size': 16,})

        fig, axes = plt.subplots(5, n_agents, figsize=(5 * n_agents, 12), sharex=True, squeeze=False)
        for aidx in range(n_agents):
            # [修复 1] 使用 agents 获取名字
            # 添加 Type hint
            a_type = self.agent_types_list[aidx]
            agent_name = f"{self.agents[aidx]} ({a_type})"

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
            # 如果是 Battery，画 SoC。如果是 Gen (没有 SoC)，留空图。
            ax = axes[2, aidx]
            if a_type == 'battery':
                ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
                # 使用 capacity_all (从 config 来的)
                cap = self.capacity_all[aidx]
                ax.axhline(cap, color='r', linestyle='--', label="Max SoC")
                ax.axhline(0, color='g', linestyle='--', label="Min SoC")
                if aidx == 0:
                    ax.set_ylabel("SoC (kWh)")
                    ax.legend()
                ax.grid(True)
            else:
                # Gen Agent: Leave Blank as requested
                # Option: Hide ticks or explicitly say "No SoC", but keeping it empty is cleaner
                pass

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            
            # 使用统一的 max_power_all
            limit_p = self.max_power_all[aidx]
            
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
            
        if dones['__all__']:
            break
            
    print("\nSimulation finished.")

def plot_main():
    # --- [NEW] Define Heterogeneous Agents ---
    # This is the "Elegant" User Interface part
    agent_configs = [
        # Agent 0: A large Battery
        {'type': 'battery', 'capacity': 20.0, 'init_soc': 0.5, 'action_type': 'continuous'},
        # Agent 1: A small Battery
        {'type': 'battery', 'capacity': 10.0, 'init_soc': 0.2, 'action_type': 'continuous'},
        # Agent 2: A Diesel Generator (Start at 5kW)
        {'type': 'gen', 'p_max': 15.0, 'p_min': 2.0, 'ramp_up': 5.0, 'init_p': 5.0, 'action_type': 'continuous'} 
    ]
    
    key = jax.random.PRNGKey(42)

    # Initialize environment with configs
    env = DistNetEnv(agent_configs=agent_configs, dt=0.5, mode="test")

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
        # 对于可视化，如果是 generator，state.soc 对应的位置是0 (padding)
        # 这通过 _plot_rollout 内部逻辑处理（留空图）
        soc_hist.append(state.soc)
        
        # 记录 Data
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
        
        # --- FIX 2: 使用 env.scaleback_action (现在支持 vmap 和混合类型) ---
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
    
    # Stack lists
    soc_hist = jnp.vstack(soc_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)
    v_min_hist = jnp.array(v_min_hist)
    v_max_hist = jnp.array(v_max_hist)
    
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