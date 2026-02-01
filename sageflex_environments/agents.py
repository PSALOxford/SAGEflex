from flax import struct
import jax.numpy as jnp
import chex
from jaxmarl.environments.spaces import Box, Discrete
import jax

@struct.dataclass
class AgentBattery:
    """
    Represents A SINGLE HEMS agent.
    
    Flexibility:
    - This class represents 1 Agent in the environment.
    - However, internal attributes (battery_capacity, max_power) are chex.Array.
    - If this Agent has 1 battery, shape is (1,) or scalar.
    - If this Agent has M batteries, shape is (M,).
    
    The 'step' logic supports broadcasting:
    A scalar action from the policy can control M batteries simultaneously.
    """
    
    # --- Physical Parameters ---
    # Can be shape () or (M,) for M batteries inside this agent
    battery_capacity: chex.Array 
    max_power: chex.Array        
    charge_eff: float = 0.95
    discharge_eff: float = 0.95
    soc_t_penalty_coeff: float = 5.0
    soc_end_penalty_coeff: float = 10.0
    
    # --- Configuration ---
    # These defines the structure (must be consistent for vmap across agents)
    dt: float = struct.field(pytree_node=False, default=0.5)
    action_dim: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous") 
    sim_real: str = struct.field(pytree_node=False, default="real") 

    def get_action_space(self):
        # Defines the interface to the RL Policy
        if self.action_type == "discrete":
            return Discrete(self.action_dim)
        else:
            return Box(-1, 1, (1,))

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        """
        Decodes action -> Power Command (kW).
        Input raw_action: usually scalar or (1,) from policy.
        Output: Same shape as self.max_power (Broadcasts if agent has mulitple batteries).
        """
        # 1. Normalize
        if self.action_type == "continuous":
            control_signal = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            act_float = raw_action.astype(jnp.float32)
            control_signal = (act_float / (self.action_dim - 1)) * 2.0 - 1.0
            control_signal = jnp.clip(control_signal, -1.0, 1.0)
        else:
            control_signal = jnp.array(0.0)

        # 2. Scale & Broadcast
        # If max_power is (M,) and signal is (1,), this broadcasts.
        # This implies 1 Action controls M batteries proportionally.
        power_cmd_kw = control_signal * self.max_power 
        return power_cmd_kw

    def step(self, soc: chex.Array, action: chex.Array):
        """
        Steps this Agent's physics.
        soc: Current SoC (same shape as battery_capacity)
        action: Policy action
        """
        # 1. Decode
        target_power = self.decode_action(action)
        
        # 2. Physics (Element-wise if M batteries)
        eff = jnp.where(target_power >= 0, self.charge_eff, 1.0/self.discharge_eff)
        energy_delta = target_power * eff * self.dt
        
        new_soc_unclipped = soc + energy_delta
        
        if self.sim_real == "real":
            new_soc = jnp.clip(new_soc_unclipped, 0.0, self.battery_capacity)
        else:
            new_soc = new_soc_unclipped
        
        actual_power = (new_soc - soc) / self.dt / eff
        return new_soc, new_soc_unclipped, actual_power

    def compute_net_load(self, demand, solar, batt_power):
        # Summing potentially multiple batteries to get total agent injection?
        # Typically demand/solar are per-household (Agent level).
        # batt_power might be (M,). We likely want to sum it if M > 1.
        total_batt_power = jnp.sum(batt_power) 
        return demand - solar + total_batt_power

    def compute_local_reward(self, unclipped_soc, batt_power, demand, solar, p_imp, p_exp):
        net_load = self.compute_net_load(demand, solar, batt_power)
        
        imports = jnp.maximum(net_load, 0.0)
        exports = -jnp.minimum(net_load, 0.0)
        cost = (imports * p_imp - exports * p_exp) * self.dt
        
        # SoC penalty (Element-wise for each battery)
        upper = jax.nn.relu(unclipped_soc - self.battery_capacity)
        lower = jax.nn.relu(0.0 - unclipped_soc)
        soc_pen = jnp.sum(upper + lower) * self.soc_t_penalty_coeff
        
        return (-cost - soc_pen).astype(jnp.float32)
    


@struct.dataclass
class AgentGen:
    """
    Represents a Dispatchable Generator (Diesel, Gas, etc.).
    Constraint: Ramp Rate Limits & Min/Max Output.
    State: Previous Power Output (kW).
    """

    # --- Physical Parameters ---
    p_min: chex.Array         # Min generation (kW)
    p_max: chex.Array         # Max generation (kW)
    ramp_up: chex.Array       # Max increase per step (kW)
    ramp_down: chex.Array     # Max decrease per step (kW)
    
    # Economics
    cost_coeff_linear: float = 0.5   # $/kWh (Fuel cost)
    cost_coeff_quad: float = 0.0     # $/kWh^2 (Optional quadratic cost)
    ramp_penalty_coeff: float = 5.0  # Penalty for trying to exceed ramp
    
    # --- Configuration ---
    dt: float = struct.field(pytree_node=False, default=0.5)
    action_dim: int = struct.field(pytree_node=False, default=5)
    action_type: str = struct.field(pytree_node=False, default="continuous")
    sim_real: str = struct.field(pytree_node=False, default="real")

    def get_action_space(self):
        if self.action_type == "discrete":
            return Discrete(self.action_dim)
        else:
            return Box(-1, 1, (1,))

    def decode_action(self, raw_action: chex.Array) -> chex.Array:
        """
        Decodes action -> Target Power Setpoint (kW).
        Maps action [-1, 1] to [p_min, p_max].
        """
        # 1. Normalize
        if self.action_type == "continuous":
            sig = jnp.clip(raw_action, -1.0, 1.0)
        elif self.action_type == "discrete":
            sig = (raw_action.astype(jnp.float32) / (self.action_dim - 1)) * 2.0 - 1.0
        else:
            sig = 0.0
            
        # 2. Scale to [p_min, p_max]
        # map [-1, 1] -> [0, 1]
        sig_01 = (sig + 1.0) / 2.0
        # map [0, 1] -> [min, max]
        target_p = self.p_min + sig_01 * (self.p_max - self.p_min)
        return target_p

    def step(self, current_power: chex.Array, action: chex.Array):
        """
        Steps the Generator Physics.
        Args:
            current_power: The power output at previous step t-1 (State).
            action: Target setpoint for step t.
        Returns:
            next_power: The actual power output at step t (New State).
            power_unrestrained: The theoretical power if no ramp limits (for penalty).
            gen_power: Same as next_power (Output to grid).
        """
        # 1. Decode Action -> Desired Setpoint
        target_p = self.decode_action(action)
        
        # 2. Calculate requested change
        delta_req = target_p - current_power
        
        # 3. Apply Ramp Constraints
        # Clip the delta to [-ramp_down, ramp_up]
        delta_clipped = jnp.clip(delta_req, -self.ramp_down, self.ramp_up)
        
        # 4. Calculate Next Power
        # Note: If sim_real=='sim', we might want to return the violating value for gradients,
        # but for generators, the physics of ramp is usually hard. 
        # Let's track the "desired" vs "actual" for penalty.
        
        next_p_unclipped = current_power + delta_req # If we could jump instantly
        next_p_phys = current_power + delta_clipped  # Physically limited
        
        # 5. Apply Box Constraints (Min/Max)
        # (Though decode_action handles this, the ramp logic might push it out if start state is weird)
        next_p = jnp.clip(next_p_phys, self.p_min, self.p_max)
        
        return next_p, next_p_unclipped, next_p

    def compute_net_load(self, demand, solar, gen_power):
        """
        Generator REDUCES net load.
        Net = Demand - Solar - Gen
        """
        return demand - solar - gen_power

    def compute_local_reward(self, unclipped_p, gen_power, demand, solar, p_imp, p_exp):
        """
        Reward = -Running_Cost - Ramp_Penalty - Grid_Exchange_Cost
        """
        # 1. Net Load Calculation
        net_load = self.compute_net_load(demand, solar, gen_power)
        
        # 2. Grid Interaction Cost (Revenue if exporting)
        imports = jnp.maximum(net_load, 0.0)
        exports = -jnp.minimum(net_load, 0.0)
        grid_cost = (imports * p_imp - exports * p_exp) * self.dt
        
        # 3. Generation Fuel Cost
        # Linear: $A * P * dt
        # Quadratic: ($A * P^2 + $B * P) * dt (optional)
        gen_cost = (self.cost_coeff_linear * gen_power + \
                    self.cost_coeff_quad * (gen_power**2)) * self.dt
                    
        # 4. Ramp Violation Penalty (Soft)
        # If the policy asked for a jump larger than ramp, penalize the difference
        # unclipped_p is where the agent WANTED to go.
        # This isn't perfect because unclipped_p is absolute, not delta. 
        # But if next_p != unclipped_p, it means we hit a constraint (ramp or box).
        # We can penalize expected deviation.
        # Simple Proxy: Penalty for not reaching target due to physics
        # (This guides policy to learn the ramp physics)
        violation = jnp.abs(unclipped_p - gen_power)
        ramp_pen = violation * self.ramp_penalty_coeff
        
        return -grid_cost - gen_cost - ramp_pen