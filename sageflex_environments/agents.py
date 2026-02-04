from flax import struct
import jax.numpy as jnp
import chex
from jaxmarl.environments.spaces import Box, Discrete
import jax
import sys
import os

# Ensure the backend power flow solver is importable
# Assuming user's folder structure
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from powerflow.Network_3ph_pf_jax import Network_3ph_jax
except ImportError:
    # Fallback mock for syntax check only
    print("Warning: Network_3ph_pf_jax module not found.")
    class Network_3ph_jax:
        def __init__(self, network_name): pass

# =============================================================================
# Helper Struct for Clean Interface
# =============================================================================

@struct.dataclass
class AgentStepResult:
    """Standardized output from any agent's step function."""
    next_phys_state: chex.Array  # The new physical state value (e.g. SoC or Gen_P)
    reward: float                # The calculated local reward
    net_load_contrib: float = 0.0      # The power contribution to net load (+Cons, -Gen)
    actual_power: float = 0.0

# =============================================================================
# Battery Agent
# =============================================================================

@struct.dataclass
class AgentBattery:
    """
    Represents A SINGLE HEMS agent (Battery Storage).
    """
    
    # --- Physical Parameters (Arrays allow for M batteries per agent if needed) ---
    battery_capacity: chex.Array 
    max_power: chex.Array        
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    
    # --- Penalty Coefficients ---
    soc_t_penalty_coeff: float = 5.0
    soc_end_penalty_coeff: float = 10.0
    
    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    action_dim: int = struct.field(pytree_node=False, default=1)
    action_nbins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous") 
    sim_real: str = struct.field(pytree_node=False, default="real") 

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_nbins)
        else:
            return Box(-1, 1, (1,))

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            control_signal = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            act_float = raw_action.astype(jnp.float32)
            control_signal = (act_float / (self.action_nbins - 1)) * 2.0 - 1.0
            control_signal = jnp.clip(control_signal, -1.0, 1.0)
        else:
            control_signal = jnp.array(0.0)
        return control_signal * self.max_power 

    def step(self, 
             state_phys_val: chex.Array, # Current SoC (Sliced from Global State)
             init_soc: chex.Array,       # Initial SoC (For end penalty)
             action: chex.Array,         # Action
             ctx_demand: float,          # Context: Demand
             ctx_solar: float,           # Context: Solar
             ctx_p_imp: float,           # Context: Import Price
             ctx_p_exp: float,           # Context: Export Price
             done: bool                  # Context: Is episode done?
             ) -> AgentStepResult:
        """
        All-in-one step function.
        Physics -> NetLoad -> Economy -> Penalty -> Result
        """
        # 1. Physics: Calculate Next SoC
        soc = state_phys_val
        target_power = self.decode_action(action)
        
        eff = jnp.where(target_power >= 0, self.charge_eff, 1.0/self.discharge_eff)
        energy_delta = target_power * eff * self.dt
        
        new_soc_unclipped = soc + energy_delta
        
        if self.sim_real == "real":
            new_soc = jnp.clip(new_soc_unclipped, 0.0, self.battery_capacity)
        else:
            new_soc = new_soc_unclipped
        
        # Back-calculate actual power (Consumption > 0)
        actual_power = (new_soc - soc) / self.dt / eff
        
        # 2. Net Load Calculation (Battery adds load when charging)
        net_load_local = ctx_demand - ctx_solar + actual_power
        
        # 3. Reward Calculation
        # 3.1 Economic Cost
        imports = jnp.maximum(net_load_local, 0.0)
        exports = -jnp.minimum(net_load_local, 0.0)
        cost = (imports * ctx_p_imp - exports * ctx_p_exp) * self.dt
        
        # 3.2 Step Penalty (Constraints)
        upper = jax.nn.relu(new_soc_unclipped - self.battery_capacity)
        lower = jax.nn.relu(0.0 - new_soc_unclipped)
        step_penalty = jnp.sum(upper + lower) * self.soc_t_penalty_coeff
        
        # 3.3 End of Episode Penalty
        # Penalize if final SoC is lower than initial SoC
        # Only applied if done=True
        soc_diff = new_soc - init_soc
        end_penalty = jnp.minimum(0.0, soc_diff) * self.soc_end_penalty_coeff * done
        
        total_reward = (-cost - step_penalty + end_penalty).astype(jnp.float32)
        
        return AgentStepResult(
            next_phys_state=new_soc,
            reward=total_reward,
            net_load_contrib=actual_power, # Positive = Consumption
            actual_power=actual_power
        )


# =============================================================================
# Generator Agent
# =============================================================================

@struct.dataclass
class AgentGen:
    """
    Represents a Dispatchable Generator (Diesel, Gas, etc.).
    state_phys_val for this agent matches 'gen_p_prev'.
    """

    # --- Physical Parameters ---
    p_min: chex.Array         
    p_max: chex.Array         
    ramp_up: chex.Array       
    ramp_down: chex.Array     
    
    # Economics
    cost_coeff_linear: float = 0.5   
    cost_coeff_quad: float = 0.0     
    ramp_penalty_coeff: float = 5.0  
    
    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    action_dim: int = struct.field(pytree_node=False, default=1)
    action_nbins: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    sim_real: str = struct.field(pytree_node=False, default="real")
    # TODO: currently only supports single-dim action
    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_nbins)
        else:
            return Box(-1, 1, (self.action_dim,))

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (raw_action.astype(jnp.float32) / (self.action_nbins - 1)) * 2.0 - 1.0
        else:
            sig = 0.0
            
        sig_01 = (sig + 1.0) / 2.0
        target_p = self.p_min + sig_01 * (self.p_max - self.p_min)
        return target_p

    def step(self, 
             state_phys_val: chex.Array, # Current Power Output (Sliced)
             init_soc: chex.Array,       # Dummy arg for consistent signature
             action: chex.Array,
             ctx_demand: float,
             ctx_solar: float,
             ctx_p_imp: float,
             ctx_p_exp: float,
             done: bool
             ) -> AgentStepResult:
        
        # 1. Physics: Calculate Next Power
        current_power = state_phys_val
        target_p = self.decode_action(action)
        
        delta_req = target_p - current_power
        delta_clipped = jnp.clip(delta_req, -self.ramp_down, self.ramp_up)
        
        next_p_phys = current_power + delta_clipped
        next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        
        # Unclipped logic for penalty (simplified)
        next_p_desired = current_power + delta_req
        
        # 2. Net Load Calculation (Generator reduces load)
        actual_power_gen = next_p
        # Net Load = Demand - Solar - Generation
        # Note: actual_power_gen is positive, so we subtract it
        net_load_local = ctx_demand - ctx_solar - actual_power_gen
        
        # 3. Reward Calculation
        # 3.1 Grid Exchange
        imports = jnp.maximum(net_load_local, 0.0)
        exports = -jnp.minimum(net_load_local, 0.0)
        grid_cost = (imports * ctx_p_imp - exports * ctx_p_exp) * self.dt
        
        # 3.2 Fuel Cost
        fuel_cost = (self.cost_coeff_linear * actual_power_gen + \
                     self.cost_coeff_quad * (actual_power_gen**2)) * self.dt
                     
        # 3.3 Ramp Penalty (Soft constraint violation)
        # Penalize if physics prevented reaching the desired target
        violation = jnp.abs(next_p_desired - actual_power_gen)
        ramp_pen = violation * self.ramp_penalty_coeff
        
        total_reward = (-grid_cost - fuel_cost - ramp_pen)
        
        return AgentStepResult(
            next_phys_state=next_p,
            reward=total_reward,
            net_load_contrib=-actual_power_gen, # Negative = Generation (Reduces Load)
            actual_power=actual_power_gen
        )
    


@struct.dataclass
class NetworkAgent:
    """
    Represents the Distribution Network Environment.
    Handles topology, power flow physics, and grid safety constraints.
    """
    
    # --- Static Config (Metadata) ---
    # 【修复】所有字段都必须有默认值，或者无默认值的字段必修放在最前面。
    # 这里我们给 network_name 加上 default，防止它跟在其它只有 default 的字段后面报错
    network_name: str = struct.field(pytree_node=False, default='ieee13')
    
    v_min: float = struct.field(pytree_node=False, default=0.95)
    v_max: float = struct.field(pytree_node=False, default=1.05)
    line_amp_limit: float = struct.field(pytree_node=False, default=300.0)
    
    # --- Constants / Coefficients (Traced) ---
    voltage_penalty_coeff: float = 1e4
    current_penalty_coeff: float = 1e3
    
    # --- Internal Physics Model ---
    # 【修复】这里之前报错是因为 pf_model 没有默认值，但上面的 penalty_coeff 有默认值。
    # 我们给它加上 default=None 即可修复。
    pf_model: object = struct.field(pytree_node=False, default=None)
    
    # Base Loads (Static background loads)
    base_sl: chex.Array = None 
    base_sw: chex.Array = None 
    base_sd: chex.Array = None 
    v_slack: float = 1.0       

    # Topology Indices
    agent_net_indices: chex.Array = None 
    agent_is_wye: chex.Array = None      
    agent_is_del: chex.Array = None      
    non_zero_idx: chex.Array = None      

    @classmethod
    def create(cls, network_name: str, num_agents: int, seed: int = 42, 
               v_min=0.95, v_max=1.05, i_limit=300.0,
               vol_coeff=1e4, cur_coeff=1e3): # 增加默认值参数
        """
        Factory method to initialize the network and random agent placement.
        Must be called OUTSIDE of jax.jit (on CPU) during env __init__.
        """
        import numpy as onp # Use numpy for one-time setup
        
        # 1. Initialize Power Flow Model
        pf_model = Network_3ph_jax(network_name=network_name)
        pf_model.vmin = v_min
        pf_model.vmax = v_max
        
        # 2. Extract Base Loads
        s_loads, s_wye, s_del = pf_model.get_zbus_pf_inps_from_bus_df()
        
        # Scale down base load
        scale = 0.3
        base_sl = jax.device_put(s_loads * scale)
        base_sw = jax.device_put(s_wye * scale)
        base_sd = jax.device_put(s_del * scale)
        
        # 3. Determine Valid Connections
        valid_indices = []
        connects = pf_model.bus_df['connect'].values
        
        for i in range(1, len(pf_model.bus_df)):
            base_idx = (i-1)*3 
            valid_indices.extend([base_idx, base_idx+1, base_idx+2])
        
        max_idx = pf_model.Y.shape[0]
        valid_indices = [x for x in valid_indices if x < max_idx]
        
        if len(valid_indices) < num_agents:
             raise ValueError(f"Network too small ({len(valid_indices)} nodes) for {num_agents} agents.")

        # 4. Random Agent Placement
        rng = onp.random.RandomState(seed)
        chosen_indices = rng.choice(valid_indices, size=num_agents, replace=False)
        agent_net_indices = jax.device_put(jnp.array(chosen_indices, dtype=jnp.int32))
        
        # Create Phase Masks
        conn_dict = {} 
        for i in range(1, len(pf_model.bus_df)):
            c = connects[i]
            b = (i-1)*3
            for off in range(3): conn_dict[b+off] = c
                
        is_wye = [conn_dict.get(idx, 'Y') == 'Y' for idx in chosen_indices]
        is_del = [conn_dict.get(idx, 'Y') == 'D' for idx in chosen_indices]
        
        agent_is_wye = jax.device_put(jnp.array(is_wye, dtype=jnp.float32))
        agent_is_del = jax.device_put(jnp.array(is_del, dtype=jnp.float32))
        
        non_zero_idx = jnp.where(jnp.abs(jnp.diag(pf_model.Y)) >= 1e-6)[0]

        return cls(
            network_name=network_name,
            v_min=v_min,
            v_max=v_max,
            line_amp_limit=i_limit,
            voltage_penalty_coeff=vol_coeff, # Explicitly set coefficients
            current_penalty_coeff=cur_coeff,
            pf_model=pf_model,
            base_sl=base_sl,
            base_sw=base_sw,
            base_sd=base_sd,
            v_slack=pf_model.Vslack_ph,
            agent_net_indices=agent_net_indices,
            agent_is_wye=agent_is_wye,
            agent_is_del=agent_is_del,
            non_zero_idx=non_zero_idx
        )

    def step(self, agent_injections: chex.Array):
        """
        Runs the Physics Engine.
        Args:
            agent_injections: Complex power (VA) injected by each agent. [N_agents]
        Returns:
            v_mag: Voltage magnitude vector (all nodes)
            i_mag: Line current magnitude vector
            v_agent: Voltage magnitudes at specific agent locations
        """
        # 1. Update Injections
        S_L = self.base_sl.at[self.agent_net_indices].add(agent_injections).astype(jnp.complex128)
        S_W = self.base_sw.at[self.agent_net_indices].add(agent_injections * self.agent_is_wye).astype(jnp.complex128)
        S_D = self.base_sd.at[self.agent_net_indices].add(agent_injections * self.agent_is_del).astype(jnp.complex128)
        
        # 2. Call Solver
        (v_flat, _, _, _, _, i_lines, _) = self.pf_model.zbus_pf_jax(S_L, S_W, S_D)
        
        # 3. Process Results
        v_mag = jnp.abs(v_flat[3:]) / self.v_slack 
        # 
        i_mag = jnp.abs(i_lines)
        
        v_agent_local = v_mag[self.agent_net_indices]

        # convert to float32
        v_mag = v_mag.astype(jnp.float32)
        i_mag = i_mag.astype(jnp.float32)
        v_agent_local = v_agent_local.astype(jnp.float32)
        
        ### calculate safety reward ###
        v_valid = v_mag[self.non_zero_idx]
        
        v_lower_vio = jnp.sum(jax.nn.relu(self.v_min - v_valid))
        v_upper_vio = jnp.sum(jax.nn.relu(v_valid - self.v_max))
        total_v_vio = v_lower_vio + v_upper_vio
        
        # Current Violations (Disabled/Zeroed if needed for stability, else ensure i_limit is correct)
        i_vio = jnp.sum(jax.nn.relu(i_mag - self.line_amp_limit))
        i_vio = 0.0 # currently skipped
        
        penalty = (total_v_vio * self.voltage_penalty_coeff) + \
                  (i_vio * self.current_penalty_coeff)
        
        return AgentStepResult(
            next_phys_state=(v_mag, i_mag, v_agent_local),
            reward=-penalty.astype(jnp.float32),
        )
                  