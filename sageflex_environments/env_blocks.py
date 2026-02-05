from flax import struct
import jax.numpy as jnp
import chex
from jaxmarl.environments.spaces import Box, Discrete
import jax
import sys
from pathlib import Path

try:
    from powerflow.Network_3ph_pf_jax import Network_3ph_jax
except ModuleNotFoundError:
    # Fallback when running files directly without repo root on PYTHONPATH.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from powerflow.Network_3ph_pf_jax import Network_3ph_jax

# =============================================================================
# Helper Struct for Clean Interface
# =============================================================================

@struct.dataclass
class BlockStepResult:
    """Standardized output from any agent's step function."""
    next_phys_state: chex.Array  # The new physical state value (e.g. SoC or Gen_P)
    reward: float                # The calculated local reward
    net_load_contrib: float = 0.0      # The power contribution to net load (+Cons, -Gen)
    actual_power: float = 0.0

# =============================================================================
# Battery Block
# =============================================================================

@struct.dataclass
class BlockBattery:
    """
    Represents A SINGLE HEMS agent (Battery Storage).
    """
    
    # --- Physical Parameters (Arrays allow for M batteries per agent if needed) ---
    battery_capacity: chex.Array 
    max_power: chex.Array        
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    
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
            return Box(-1, 1, (self.action_dim,))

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
             global_state: chex.Array, # Current SoC (Sliced from Global State)
             global_action: chex.Array,         # Action
             bat_idx: int,                # Battery index for context
             ) -> BlockStepResult:
        """
        All-in-one step function.
        Physics -> NetLoad -> Economy -> Penalty -> Result
        """
        # 1. Physics: Calculate Next SoC
        soc = global_state.soc[bat_idx]
        action = global_action[bat_idx]
        ctx_demand = global_state.demand[bat_idx]
        ctx_solar = global_state.solar[bat_idx]
        ctx_p_imp = global_state.p_imp[bat_idx]
        ctx_p_exp = global_state.p_exp[bat_idx]
        init_soc = global_state.init_soc[bat_idx]
        soc_t_penalty_coeff = global_state.soc_t_penalty_coeff
        soc_end_penalty_coeff = global_state.soc_end_penalty_coeff
        
        done = (global_state.t >= global_state.episode_length - 1)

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
        net_load_local = ctx_demand - ctx_solar + actual_power.sum()
        
        # 3. Reward Calculation
        # 3.1 Economic Cost
        imports = jnp.maximum(net_load_local, 0.0)
        exports = -jnp.minimum(net_load_local, 0.0)
        cost = (imports * ctx_p_imp - exports * ctx_p_exp) * self.dt
        
        # 3.2 Step Penalty (Constraints)
        upper = jax.nn.relu(new_soc_unclipped - self.battery_capacity)
        lower = jax.nn.relu(0.0 - new_soc_unclipped)
        step_penalty = jnp.sum(upper + lower) * soc_t_penalty_coeff
        
        # 3.3 End of Episode Penalty
        # Penalize if final SoC is lower than initial SoC
        # Only applied if done=True
        soc_diff = init_soc - new_soc
        end_penalty = jnp.maximum(0.0, soc_diff) * soc_end_penalty_coeff * done
        
        total_reward = (-cost - step_penalty - end_penalty).sum().astype(jnp.float32)
        
        return BlockStepResult(
            next_phys_state=new_soc.squeeze(),
            reward=total_reward,
            net_load_contrib = net_load_local, # Positive = Consumption
            actual_power=actual_power
        )


# =============================================================================
# Generator Block
# =============================================================================

@struct.dataclass
class BlockGen:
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
            global_state: chex.Array, 
            global_action: chex.Array,
            gen_idx: int
            ) -> BlockStepResult:
        
        # 1. Physics: Calculate Next Power
        current_power = global_state.gen_p_prev[gen_idx]
        action = global_action[gen_idx]
        ctx_demand = global_state.demand[gen_idx]
        ctx_solar = global_state.solar[gen_idx]
        ctx_p_imp = global_state.p_imp[gen_idx]
        ctx_p_exp = global_state.p_exp[gen_idx]

        target_p = self.decode_action(action)
        
        delta_req = target_p - current_power
        
        if self.sim_real == "real":
            delta_clipped = jnp.clip(delta_req, -self.ramp_down, self.ramp_up)
            next_p_phys = current_power + delta_clipped
            next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        else:
            next_p = target_p
        
        # Unclipped logic for penalty (simplified)
        next_p_desired = current_power + delta_req
        
        # 2. Net Load Calculation (Generator reduces load)
        actual_power_gen = next_p
        # Net Load = Demand - Solar - Generation
        # Note: actual_power_gen is positive, so we subtract it
        net_load_local = ctx_demand - ctx_solar - actual_power_gen.sum()
        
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
        
        total_reward = (-grid_cost - fuel_cost - ramp_pen).sum().astype(jnp.float32)
        
        return BlockStepResult(
            next_phys_state=next_p.squeeze(),
            reward=total_reward,
            net_load_contrib = net_load_local, 
            actual_power=actual_power_gen
        )
    


@struct.dataclass
class BlockNetwork:
    """
    Represents the Distribution Network Environment.
    Handles topology, power flow physics, and grid safety constraints.
    """
    
    # --- Static Config (Metadata) ---
    network_name: str = struct.field(pytree_node=False, default='ieee13')
    
    v_min: float = struct.field(pytree_node=False, default=0.95)
    v_max: float = struct.field(pytree_node=False, default=1.05)
    line_amp_limit: float = struct.field(pytree_node=False, default=300.0)
    
    # --- Internal Physics Model ---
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
               vol_coeff=1e4, cur_coeff=1e3): 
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

        # 4. Random Placement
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

    def step(self, state, agent_loads: chex.Array):
        """
        Runs the Physics Engine.
        Args:
            agent_loads: Complex power (VA) consumption of each agent. [N_agents]
        Returns:
            v_mag: Voltage magnitude vector (all nodes)
            i_mag: Line current magnitude vector
            v_agent: Voltage magnitudes at specific agent locations
        """
        voltage_penalty_coeff = state.voltage_penalty_coeff

        # 1. Update Injections
        S_L = self.base_sl.at[self.agent_net_indices].add(agent_loads).astype(jnp.complex128)
        S_W = self.base_sw.at[self.agent_net_indices].add(agent_loads * self.agent_is_wye).astype(jnp.complex128)
        S_D = self.base_sd.at[self.agent_net_indices].add(agent_loads * self.agent_is_del).astype(jnp.complex128)
        
        # 2. Call Solver
        (v_flat, _, _, _, S_slack, i_lines, _) = self.pf_model.zbus_pf_jax(S_L, S_W, S_D)
        
        # 3. Process Results
        v_mag = jnp.abs(v_flat[3:]) / self.v_slack 
        # 
        i_mag = jnp.abs(i_lines)
        substation_power = jnp.sum(jnp.abs(S_slack))
        line_loading = jnp.max(i_mag)
        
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
        
        penalty = (total_v_vio * voltage_penalty_coeff) 
                #   + (i_vio * self.current_penalty_coeff)
        
        return BlockStepResult(
            next_phys_state=(v_mag, i_mag, v_agent_local),
            reward=-penalty.astype(jnp.float32),
            net_load_contrib=substation_power.astype(jnp.float32),
            actual_power=line_loading.astype(jnp.float32),
        )


@struct.dataclass
class BlockNetworkSimple:
    """
    Simplified network block for HEMS:
    - no power-flow
    - only aggregate active-power import/export at substation
    - computes scalar substation capacity penalties
    """
    substation_cap: float = struct.field(pytree_node=False, default=0.0)
    substation_cap_reverse: float = struct.field(pytree_node=False, default=0.0)
    overflow_penalty_coeff: float = struct.field(pytree_node=False, default=1.0)
    softmax_scale: float = struct.field(pytree_node=False, default=10.0)

    @classmethod
    def create(
        cls,
        substation_cap: float,
        substation_cap_reverse: float,
        overflow_penalty_coeff: float,
        softmax_scale: float = 10.0,
    ):
        return cls(
            substation_cap=float(substation_cap),
            substation_cap_reverse=float(substation_cap_reverse),
            overflow_penalty_coeff=float(overflow_penalty_coeff),
            softmax_scale=float(softmax_scale),
        )

    def step(self, state, agent_loads: chex.Array) -> BlockStepResult:
        """
        Args:
            state: HEMS env state (expects overflow_penalty_coeff field).
            agent_loads: active net import of each agent (kW), shape [N_agents].
        """
        penalty_coeff = jnp.asarray(
            getattr(state, "overflow_penalty_coeff", self.overflow_penalty_coeff),
            dtype=jnp.float32,
        )
        substation_net_import = jnp.sum(agent_loads, axis=0)
        substation_penalty = jnp.maximum(0.0, substation_net_import - self.substation_cap) * penalty_coeff
        substation_reverse_penalty = jnp.maximum(
            0.0, -substation_net_import - self.substation_cap_reverse
        ) * penalty_coeff

        return BlockStepResult(
            next_phys_state=(substation_net_import, substation_penalty, substation_reverse_penalty),
            reward=-(substation_penalty + substation_reverse_penalty).astype(jnp.float32),
            net_load_contrib=substation_net_import.astype(jnp.float32),
            actual_power=jnp.array(0.0, dtype=jnp.float32),
        )
                  
