from flax import struct
import jax.numpy as jnp
import chex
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

@struct.dataclass
class DistNetwork:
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

    def solve_power_flow(self, agent_injections: chex.Array):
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
        
        return v_mag, i_mag, v_agent_local

    def compute_safety_reward(self, v_mag, i_mag):
        """Calculates Global Safety Penalty."""
        v_valid = v_mag[self.non_zero_idx]
        
        v_lower_vio = jnp.sum(jax.nn.relu(self.v_min - v_valid))
        v_upper_vio = jnp.sum(jax.nn.relu(v_valid - self.v_max))
        total_v_vio = v_lower_vio + v_upper_vio
        
        # Current Violations (Disabled/Zeroed if needed for stability, else ensure i_limit is correct)
        i_vio = jnp.sum(jax.nn.relu(i_mag - self.line_amp_limit))
        i_vio = 0.0 # currently skipped
        
        penalty = (total_v_vio * self.voltage_penalty_coeff) + \
                  (i_vio * self.current_penalty_coeff)
                  
        return -penalty.astype(jnp.float32)