"""
hems_c_network.py
HEMS environment with 3-phase Distribution Network Constraints (IEEE 13-bus)
"""

import jax
import jax.numpy as jnp
import numpy as onp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
import chex
from jaxmarl.environments.spaces import Box
from flax import struct
from typing import Tuple, Optional, Dict
from functools import partial
import matplotlib.pyplot as plt
import matplotlib
import pandas as pd
import os
import sys
# add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Import the Network class provided by the user
from powerflow.Network_3ph_pf_jax import Network_3ph_jax

@struct.dataclass
class State:
    """
    data class for the state of the environment.
    """
    data_idx: int         # the index of the day in the dataset
    t: int                 # the current time step
    soc: chex.Array        # the state of charge for each agent's battery
    substation_power: chex.Array # for visualization
    # Network states for logging/viz
    min_voltage: float     
    max_voltage: float
    max_line_loading: float # Percentage loading

class SimpleHEMS_Network(MultiAgentEnv):
    def __init__(
        self,
        num_agents: int = 3, 
        hours: int = 24,
        battery_capacity: chex.Array = jnp.array([10, 7, 13]), 
        solar_capacity: chex.Array = jnp.array([10, 15, 3]), 
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        dt: float = 0.5,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode = "train",
        network_seed: int = 42, 
    ):
        self.num_agents = num_agents

        self.reward_scaler = 60.
        battery_capacity = battery_capacity * self.reward_scaler
        solar_capacity = solar_capacity * self.reward_scaler
        
        # Ensure capacity arrays match num_agents and are float32
        if len(battery_capacity) != num_agents:
            battery_capacity = jnp.tile(battery_capacity, int(jnp.ceil(num_agents/len(battery_capacity))))[:num_agents]
            solar_capacity = jnp.tile(solar_capacity, int(jnp.ceil(num_agents/len(solar_capacity))))[:num_agents]
            
        self.battery_capacity = jnp.array(battery_capacity, dtype=jnp.float32)
        self.solar_capacity = jnp.array(solar_capacity, dtype=jnp.float32)

        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.agent_range = jnp.arange(num_agents)

        self.hours = hours
        self.episode_length = int(round(hours / dt))
        
        self.init_soc = (init_soc_prop * battery_capacity).astype(jnp.float32)
        self.charge_eff = float(charge_eff)
        self.discharge_eff = float(discharge_eff)
        self.max_power = (battery_capacity * 3 / 10).astype(jnp.float32) # C-rate limit 0.3
        self.dt = float(dt)
        self.data_size = data_size
        self.train_size = int((1 - test_prop) * data_size)
        self.test_size = data_size - self.train_size
        self.data_idx = -1 

        self.action_spaces = {i: Box(-1, 1, (1,)) for i in self.agents}
        # Observation: Added 1 dim for Local Voltage (p.u.), Total 6 dims
        self.observation_spaces = {i: Box(-jnp.inf, jnp.inf, (6,)) for i in self.agents}

        # --- Data Generation (ensure float32) ---
        self.import_price, self.export_price = self.generate_price_profile_real()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)
        
        # Cast data to float32
        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32)
        self.demand_profile = self.demand_profile.astype(jnp.float32)

        if mode == "train":
            self.import_price = self.import_price[:self.train_size, ...]
            self.export_price = self.export_price[:self.train_size, ...]
            self.solar_profile = self.solar_profile[:self.train_size, ...]
            self.demand_profile = self.demand_profile[:self.train_size, ...]
            self.data_size = self.train_size
        elif mode == "test":
            self.import_price = self.import_price[-self.test_size:, ...]
            self.export_price = self.export_price[-self.test_size:, ...]
            self.solar_profile = self.solar_profile[-self.test_size:, ...]
            self.demand_profile = self.demand_profile[-self.test_size:, ...]
            self.data_size = self.test_size

        # --- Penalty Coefficients (float32) ---
        self.flow_penalty_coeff = (self.import_price.max() * 0.0).astype(jnp.float32)
        self.voltage_penalty_coeff = (self.import_price.max() * 0.0).astype(jnp.float32) # 6000
        self.soc_end_penalty_coeff = (self.import_price.max() * 5).astype(jnp.float32)
        self.soc_t_penalty_coeff = (self.import_price.max() * 0).astype(jnp.float32)

        self._init_network(network_seed)
        # scale down the network base load
        self.base_S_loads = self.base_S_loads * 0.3
        self.base_S_wye = self.base_S_wye * 0.3
        self.base_S_del = self.base_S_del * 0.3

    def _init_network(self, seed, vmin=0.95, vmax=1.05):
        """Initialise IEEE 13 bus and map agents to random locations."""
        self.network = Network_3ph_jax()
        # Ensure network setup runs
        self.network.setup_network_ieee13()
        self.network.prepare_line_constants()
        self.network.update_YandZ() # Ensure matrices are ready
        # set vmax and vmin, only for network nodes with non-zero Ybus_diag
        self.network.vmin = vmin
        self.network.vmax = vmax
        zero_idx = jnp.where(jnp.abs(jnp.diag(self.network.Y)) < 1e-6)[0]
        self.network.non_zero_idx = jnp.where(jnp.abs(jnp.diag(self.network.Y)) >= 1e-6)[0]

        # jit power flow function and warmup
        self.network.zbus_pf_jax = jax.jit(self.network.zbus_pf)
        _ = self.network.zbus_pf_jax(jnp.zeros_like(jnp.diag(self.network.Y)), 
                                 jnp.zeros_like(jnp.diag(self.network.Y)), 
                                 jnp.zeros_like(jnp.diag(self.network.Y)))

        # 1. Get Base Loads (Static Background Load)
        # We perform the DataFrame operations ONCE here to avoid overhead/errors in JIT
        s_loads, s_wye, s_del = self.network.get_zbus_pf_inps_from_bus_df()
        
        # Save baseline loads as JAX arrays
        self.base_S_loads = jax.device_put(s_loads)
        self.base_S_wye = jax.device_put(s_wye)
        self.base_S_del = jax.device_put(s_del)

        # 2. Identify connection indices (Where can we put agents?)
        # Indices in S_loads correspond to (Bus_i * 3 + Phase_j)
        # We need to find indices that actually exist (non-zero Y diagonal usually implies connection)
        # Or simpler: use the bus_df to find valid PQ phases.
        
        valid_indices = []
        # bus_df row 0 is slack (skip).
        connects = self.network.bus_df['connect'].values
        
        for i in range(1, len(self.network.bus_df)):
            base_idx = (i-1)*3 # Account for slack bus offset in S vector indexing
            con_type = connects[i]
            
            # Check phases A, B, C
            if con_type == 'Y': # Wye connected, check individual phases? 
                # For IEEE 13, let's assume if it exists in the model size it's connectable
                # Ideally check self.network.Y dimensions or bus_df columns, but for now assume 3-ph availability or check existing load
                valid_indices.extend([base_idx, base_idx+1, base_idx+2])
            elif con_type == 'D':
                valid_indices.extend([base_idx, base_idx+1, base_idx+2])
        
        # Filter valid indices to those within range of Y matrix
        max_idx = self.network.Y.shape[0]
        valid_indices = [x for x in valid_indices if x < max_idx]

        # 3. Random Assignment (Fixed per instance)
        rng = onp.random.RandomState(seed)
        if len(valid_indices) < self.num_agents:
            raise ValueError(f"Not enough network nodes ({len(valid_indices)}) for agents ({self.num_agents})")
        
        chosen_indices = rng.choice(valid_indices, size=self.num_agents, replace=False)
        self.agent_net_indices = jax.device_put(jnp.array(chosen_indices, dtype=jnp.int32))
        
        # Prepare Mask for updating Wye/Delta vectors efficiently
        # We need to know: for a specific chosen index, is it Wye or Delta?
        # Create boolean masks of shape (num_agents,)
        is_wye_list = []
        is_del_list = []
        
        # Re-scan to match indices to type efficiently
        conn_dict = {} # idx -> 'Y' or 'D'
        for i in range(1, len(self.network.bus_df)):
            c = connects[i]
            b = (i-1)*3
            for off in range(3):
                conn_dict[b+off] = c
                
        for idx in chosen_indices:
            ctype = conn_dict.get(idx, 'Y') # Default to Y if unsure
            is_wye_list.append(ctype == 'Y')
            is_del_list.append(ctype == 'D')
            
        self.agent_is_wye = jax.device_put(jnp.array(is_wye_list))
        self.agent_is_del = jax.device_put(jnp.array(is_del_list))

        print(f"Assigning {self.num_agents} agents to network indices: {chosen_indices}")


    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], State]:
        key, data_key = jax.random.split(key)
        data_idx = jax.random.randint(data_key, (), 0, self.data_size)
        return self.reset_withid(key, data_idx)
    
    @partial(jax.jit, static_argnums=(0,))
    def reset_withid(self, key: chex.PRNGKey, data_idx: int) -> Tuple[Dict[str, chex.Array], State]:
        
        state = State(
            data_idx = (data_idx + 1) % self.data_size,
            t=0,
            soc=(self.init_soc * jnp.ones((self.num_agents,))).astype(jnp.float32),
            substation_power=jnp.array(0.0, dtype=jnp.float32),
            min_voltage=jnp.array(1.0, dtype=jnp.float32),
            max_voltage=jnp.array(1.0, dtype=jnp.float32),
            max_line_loading=jnp.array(0.0, dtype=jnp.float32)
        )
        obs = self.get_obs(state, voltage_obs=jnp.ones(self.num_agents, dtype=jnp.float32)*1.0) # Initial Voltage 1.0 pu
        return obs, state
    
    @partial(jax.jit, static_argnums=(0,))
    def step(self, key: chex.PRNGKey, state: State, actions: Dict[str, chex.Array], reset_state: Optional[State] = None):
        key, key_reset = jax.random.split(key)
        obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)

        if reset_state is None:
            obs_re, states_re = self.reset_withid(key_reset, state.data_idx)
        else:
            states_re = reset_state
            # Initial obs for reset state assumes nominal voltage
            obs_re = self.get_obs(states_re, voltage_obs=jnp.ones(self.num_agents)) 

        states = jax.tree.map(lambda x, y: jax.lax.select(dones["__all__"], x, y), states_re, states_st)
        obs = jax.tree.map(lambda x, y: jax.lax.select(dones["__all__"], x, y), obs_re, obs_st)
        return obs, states, rewards, dones, infos

    @partial(jax.jit, static_argnums=(0,))
    def step_env(self, key: chex.PRNGKey, state: State, actions: Dict[str, chex.Array]):
        
        # 1. HEMS Physics
        action_array = jnp.stack([actions[agent] for agent in self.agents]).squeeze()
        power_cmd = jnp.clip(action_array, -1, 1) * self.max_power # kW
        
        # Calculate battery physics
        power_eff = power_cmd * self.charge_eff * (power_cmd >= 0) + power_cmd * (1/self.discharge_eff) * (power_cmd < 0)
        energy_delta = power_eff * self.dt
        new_soc_unclipped = state.soc + energy_delta
        new_soc = jnp.clip(new_soc_unclipped, 0.0, self.battery_capacity)
        
        # Back-calculate actual power delivered by battery (handling SoC limits)
        actual_power_battery = (new_soc - state.soc) / self.dt * (1/self.charge_eff * (power_cmd >= 0) + self.discharge_eff * (power_cmd < 0))
        
        # 2. Net Power Injection Calculation
        demand = self.demand_profile[state.data_idx, :, state.t]
        solar = self.solar_profile[state.data_idx, :, state.t]
        # Net Load (seen from grid) = Demand - Solar + Charging Power (positive if charging/load)
        # Note: zbus_pf_jax `S_loads` expects LOAD as positive.
        net_load_kw = demand - solar + actual_power_battery
        # Assume Unity Power Factor for simplicity (Q=0), convert to kVA (complex)
        s_agent_injection = (net_load_kw + 1j * 0.0) * 1000.0 # Convert to VA

        # 3. Construct Network Input Arrays
        # Start with base loads
        S_loads_curr = self.base_S_loads 
        S_PQ_wye_curr = self.base_S_wye
        S_PQ_del_curr = self.base_S_del
        
        # Add agent injections to the correct indices
        # We use .at[indices].add() for JAX functional updates
        S_loads_curr = S_loads_curr.at[self.agent_net_indices].add(s_agent_injection)
        
        # Update Wye/Delta arrays based on agent type
        # Mask multiplication: Add only where type matches
        dummy_wye_adds = s_agent_injection * self.agent_is_wye
        dummy_del_adds = s_agent_injection * self.agent_is_del
        
        S_PQ_wye_curr = S_PQ_wye_curr.at[self.agent_net_indices].add(dummy_wye_adds)
        S_PQ_del_curr = S_PQ_del_curr.at[self.agent_net_indices].add(dummy_del_adds)

        # 4. Run Power Flow
        # Use simple JIT-ed function from network class
        # (Assuming network.zbus_pf_jax is pure / self-contained except for 'self' constants)
        (v_total_flat, dv, di, i_slack, S_slack, 
         i_lines, S_lines, i_lines_rev, S_lines_rev) = self.network.zbus_pf_jax(
            S_loads_curr, S_PQ_wye_curr, S_PQ_del_curr
        )

        # downgrade to float32
        v_total_flat = v_total_flat.astype(jnp.complex64)
        i_lines = i_lines.astype(jnp.complex64)
        S_slack = S_slack.astype(jnp.complex64)

        # 5. Extract Metrics for Penalty/Obs
        
        # A. Voltage Metrics
        # v_total_flat contains Slack + PQ buses.
        v_abs_ns_pu = (jnp.abs(v_total_flat[3:]) / (self.network.Vslack_ph)).astype(jnp.float32) # only non-slack buses
        
        # Filter out disconnected phases
        v_valid = v_abs_ns_pu[self.network.non_zero_idx]

        # Map global voltage back to agents for observation
        # agent_net_indices is (i-1)*3 + phase. 
        # But v_total_flat includes slack at 0..2. So Index 0 in S_load (Bus 1) corresponds to Index 3 in v_total_flat
        # Offset = 3 (3 phases of slack)
        agent_v_indices = self.agent_net_indices
        agent_local_voltages = v_abs_ns_pu[agent_v_indices]

        # # B. Thermal Metrics (Line Currents)
        # # Check simple approximate thermal limit (e.g., 500A or derived from setup)
        # # Network setup sets I_limit. Let's assume a generic limit if not exposed or extract it.
        # # self.network.I_limit is set in init.
        # i_mag = jnp.abs(i_lines.astype(jnp.float32))
        # # Expand limit to shape
        # limit_i = self.network.v_limit_low * 0 + 500.0 # Placeholder or use self.network parameter if available
        # # Actually Network_3ph has sef_pf_limits called in init, but values aren't stored as easy array.
        # # Let's assume 300 Amps for distribution lines in IEEE 13
        # I_RATING = 300.0 
        # max_loading = jnp.max(i_mag) / I_RATING

        # 6. Reward Calculation
        # Financial cost
        imports = jnp.maximum(net_load_kw, 0.0)
        exports = -jnp.minimum(net_load_kw, 0.0)
        cost = (imports * self.import_price[state.data_idx, :, state.t] - exports * self.export_price[state.data_idx, :, state.t]) * self.dt
        reward = -cost
        
        # Softmax Weighting for proportional penalty sharing
        # Agents consuming/exporting most power get most penalty
        softmax_scale = 5.0
        # Use abs power for line constraints? Or directional? 
        # Usually contribution to violation depends on direction. 
        # Simplified: Weight by absolute power contribution
        weight_vector = jax.nn.softmax(jnp.abs(net_load_kw) / self.max_power * softmax_scale)
        
        # Voltage Penalty
        # Violation: V < 0.95 or V > 1.05
        # Sum of squared violations
        v_lower_vio = jnp.maximum(0, self.network.vmin - v_valid)
        v_upper_vio = jnp.maximum(0, v_valid - self.network.vmax)
        total_v_penalty = jnp.sum(v_lower_vio + v_upper_vio) * self.voltage_penalty_coeff
        
        # # Thermal Penalty
        # i_vio = jnp.maximum(0, i_mag - I_RATING)
        # total_i_penalty = jnp.sum(i_vio) * self.flow_penalty_coeff / 100.0 # Scaling
        # NOTE: For simplicity, we skip thermal penalty in this version
        total_i_penalty = jnp.array(0.0) # Placeholder if no thermal limits implemented
        max_loading = jnp.array(0.0, dtype=jnp.float32)
        
        # Apply Shared Penalties
        reward = reward - (total_v_penalty + total_i_penalty) * weight_vector

        # Original SoC Penalties
        done = (state.t >= self.episode_length - 1)
        soc_penalty_t = -(jnp.maximum(0, new_soc_unclipped - self.battery_capacity) + jnp.maximum(0, -new_soc_unclipped)) * self.soc_t_penalty_coeff
        reward = reward + soc_penalty_t
        reward = reward + jnp.minimum(0, new_soc - self.init_soc) * self.soc_end_penalty_coeff * done 
        reward = reward / self.reward_scaler # Scale reward back down to avoid numerical issues

        # Return dicts
        rewards_dict = {agent: reward[i] for i, agent in enumerate(self.agents)}
        dones_dict = {agent: done for agent in self.agents}
        dones_dict["__all__"] = done

        next_state = State(
            data_idx=state.data_idx,
            t=state.t + 1,
            soc=new_soc.astype(jnp.float32),
            substation_power=jnp.real(jnp.sum(S_slack)).astype(jnp.float32), # Just use real power at slack
            min_voltage=jnp.min(v_valid).astype(jnp.float32),
            max_voltage=jnp.max(v_valid).astype(jnp.float32),
            max_line_loading=max_loading.astype(jnp.float32)
        )
        
        obs_dict = self.get_obs(next_state, agent_local_voltages)
        
        return obs_dict, next_state, rewards_dict, dones_dict, {}

    def get_obs(self, state: State, voltage_obs: chex.Array) -> Dict[str, chex.Array]:
        @partial(jax.vmap, in_axes=(0, 0, None))
        def _get_obs(aidx: int, v_local: float, state: State):
            t_safe = jnp.minimum(state.t, self.episode_length - 1)
            # Normalised observation vector
            return jnp.array([
                state.t / self.episode_length,
                state.soc[aidx] / self.battery_capacity[aidx],
                (self.demand_profile[state.data_idx, aidx, t_safe] - self.solar_profile[state.data_idx, aidx, t_safe]) / self.max_power[aidx],
                self.import_price[state.data_idx, aidx, t_safe],
                self.export_price[state.data_idx, aidx, t_safe],
                v_local # Added feature: Local Voltage in p.u.
            ])
            
        obs = _get_obs(self.agent_range, voltage_obs, state)
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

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
        import_price = import_price.reshape(1, 1, -1).repeat(self.data_size, axis=0).repeat(self.num_agents, axis=1)
        return import_price, import_price/2

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 3
        solar_profile = jnp.interp(jnp.linspace(0, 23, self.episode_length), jnp.arange(24), solar_profile)
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0) * self.solar_capacity.reshape([-1, 1]) / 10
        key = jax.random.PRNGKey(0)
        random_factors = jax.random.uniform(key, shape=solar_profile.shape, minval=0.8, maxval=1.2)
        solar_profile = solar_profile * random_factors
        solar_profile = solar_profile[None,...].repeat(self.data_size, axis=0)
        return solar_profile

    def generate_demand_profile_simple(self, import_price) -> jnp.ndarray:
        # Basic approx based on price shape (high price ~ high demand)
        base_shape = import_price[0, :, :] 
        demand_profile = base_shape * 1.5 * self.battery_capacity.reshape([-1, 1])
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
            agent_name = self.agents[aidx]

            # Row 0: Prices (same for all agents)
            ax = axes[0, aidx]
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
            ax.axhline(self.battery_capacity[aidx], color='r', linestyle='--', label="Max SoC")
            ax.axhline(0, color='g', linestyle='--', label="Min SoC")
            if aidx == 0:
                ax.set_ylabel("SoC (kWh)")
                ax.legend()
            ax.grid(True)

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            ax.axhline(self.max_power[aidx], color='r', linestyle='--', label="Max Power")
            ax.axhline(-self.max_power[aidx], color='g', linestyle='--', label="Min Power")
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
        # ax_volt.plot(timesteps, v_min_hist[:T], label="Min P.U.")
        # ax_volt.plot(timesteps, v_max_hist[:T], label="Max P.U.")
        # make the min max shaded area
        ax_volt.fill_between(timesteps, v_min_hist[:T], v_max_hist[:T], color='blue', alpha=0.3, label="Voltage Range")
        ax_volt.axhline(self.network.vmin, color='r', linestyle='--')
        ax_volt.axhline(self.network.vmax, color='r', linestyle='--')
        ax_volt.set_ylabel("Voltage (p.u.)")
        ax_volt.set_xlabel("Time step")
        ax_volt.set_title("Network Voltage Bounds")
        ax_volt.grid(True)
        # ax_volt.legend()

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

    env = SimpleHEMS_Network(num_agents=num_agents, dt=0.5)

    obs, state = env.reset_withid(key, data_idx=0)
    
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

    env = SimpleHEMS_Network(num_agents=num_agents, dt=0.5, mode="test")

    key, reset_key = jax.random.split(key)
    obs, state = env.reset_withid(reset_key, data_idx=env.data_idx)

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
        soc_hist.append(state.soc)
        solar_hist.append(env.solar_profile[state.data_idx, ..., state.t])
        demand_hist.append(env.demand_profile[state.data_idx, ..., state.t])
        substation_power_hist.append(state.substation_power)
        v_min_hist.append(state.min_voltage)
        v_max_hist.append(state.max_voltage)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }
        
        # Scaling action for plotting
        commanded_power = jnp.array([actions[agent][0] * env.max_power[i] for i, agent in enumerate(env.agents)])
        power_hist.append(commanded_power)

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(jnp.array([rew[agent] for agent in env.agents]))
        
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
    
    # Call plot
    env._plot_rollout(
        soc_hist, power_hist, reward_hist, solar_hist, demand_hist, 
        substation_power_hist, v_min_hist, v_max_hist, 
        data_idx=state.data_idx
    )

from jax import config
if __name__ == "__main__":
    # Remove comment to run ori_main
    # ori_main()
    
    # Disable JIT for easier debugging if needed, though plot_main works with JIT too
    # config.update("jax_disable_jit", True) 
    plot_main()