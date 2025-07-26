""" 
Base class for MPE PettingZoo envs.

TODO: viz for communication env, e.g. crypto
"""

import jax
import jax.numpy as jnp
import numpy as onp
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
import chex
from jaxmarl.environments.spaces import Box, Discrete
from flax import struct
from typing import Tuple, Optional, Dict
from functools import partial

import matplotlib.pyplot as plt
import matplotlib

@struct.dataclass
class State:
    """
    data class for the state of the environment.
    """
    t: int          # the current time step
    soc: chex.Array # the state of charge for each agent's battery

class SimpleHEMS_d(MultiAgentEnv):
    def __init__(
        self,
        num_agents: int,
        hours: int = 24,
        battery_capacity: float = 10.0,
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        max_power: float = 3.0,
        dt: float = 1.0,
    ):
        self.num_agents = num_agents
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.agent_range = jnp.arange(num_agents)

        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.battery_capacity = battery_capacity
        self.init_soc = init_soc_prop * battery_capacity
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        self.max_power = max_power
        self.dt = dt

        # --- CHANGE START ---
        # 1. define action spaces for each agent
        # Actions: 0=full discharge, 1=half discharge, 2=idle, 3=half charge, 4=full charge
        self.action_spaces = {i: Discrete(5) for i in self.agents}
        # --- CHANGE END ---
        
        self.observation_spaces = {i: Box(-jnp.inf, jnp.inf, (5,)) for i in self.agents}

        self.import_price, self.export_price = self.generate_price_profile()
        self.solar_profile = self.generate_solar_profile()
        self.demand_profile = self.generate_demand_profile(self.import_price)
        
        self.soc_end_penalty_coeff = self.import_price.max() * 3 
        self.soc_t_penalty_coeff = self.import_price.max() * 0

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], State]:
        state = State(
            t=0,
            soc=self.init_soc * jnp.ones((self.num_agents,)),
        )
        obs = self.get_obs(state)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        
        action_array = jnp.stack([actions[agent] for agent in self.agents]).squeeze()
        
        # --- CHANGE START ---
        # 2. map discrete actions to power values
        # Actions: 0, 1, 2, 3, 4  -> Power Coefficients: -1, -0.5, 0, 0.5, 1
        power_control_coeff = (action_array - 2) / 2.0
        power = power_control_coeff * self.max_power
        # --- CHANGE END ---
        
        # Clip is no longer needed since power is determined by discrete actions, 
        # but we can keep it for safety.
        power = jnp.clip(power, -self.max_power, self.max_power)

        energy_delta = power * self.dt * self.charge_eff * (power >= 0) + power * self.dt * (1/self.discharge_eff) * (power < 0)
        # the new_soc if the action is actually taken
        new_soc_action = state.soc + energy_delta
        new_soc = jnp.clip(new_soc_action, 0.0, self.battery_capacity)
        
        actual_power = (new_soc - state.soc) / self.dt * (1/self.charge_eff * (power >= 0) + self.discharge_eff * (power < 0))

        done = (state.t >= self.episode_length - 1)
        rewards = self.rewards(state, actual_power, new_soc, new_soc_action, done)

        next_state = State(
            t=state.t + 1,
            soc=new_soc,
        )

        obs = self.get_obs(next_state)
        
        dones = {agent: done for agent in self.agents}
        dones["__all__"] = done

        return obs, next_state, rewards, dones, {}

    def get_obs(self, state: State) -> Dict[str, chex.Array]:
        @partial(jax.vmap, in_axes=(0, None))
        def _get_obs(aidx: int, state: State):
            ts_back = (self.init_soc - state.soc[aidx]) / (self.max_power * self.dt * self.charge_eff)
            ts_remain = self.episode_length - state.t
            t_safe = jnp.minimum(state.t, self.episode_length - 1)
            return jnp.array([
                state.t / self.episode_length,  # time step normalization
                state.soc[aidx] / self.battery_capacity,  # SoC normalization
                # ts_back >= ts_remain,  # whether it can be charged within the remaining time
                (self.demand_profile[aidx, t_safe] - self.solar_profile[aidx, t_safe]) / self.max_power,  # net demand normalized
                self.import_price[t_safe],  # import price
                self.export_price[t_safe]  # export price
            ])
            
        obs = _get_obs(self.agent_range, state)
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

    def rewards(self, state: State, power: chex.Array, new_soc: chex.Array, new_soc_action: chex.Array, done: bool) -> Dict[str, float]:
        demand = self.demand_profile[:, state.t]
        solar = self.solar_profile[:, state.t]
        net_import = demand - solar + power

        imports = jnp.maximum(net_import, 0.0)
        exports = -jnp.minimum(net_import, 0.0)
        cost = (imports * self.import_price[state.t] - exports * self.export_price[state.t]) * self.dt
        
        reward = -cost
        # add penalty for constraint violation
        # soc constraint violation
        soc_penalty_t = -(jnp.maximum(0, new_soc_action - self.battery_capacity) + jnp.maximum(0, -new_soc_action)) * self.soc_t_penalty_coeff
        reward = reward + soc_penalty_t

        # add penalty of the soc_end
        reward = reward + jnp.minimum(0, new_soc - self.init_soc) * self.soc_end_penalty_coeff * done  
        
        # # calculate the number of time steps required to charge the soc above the initial level
        # ts_back = (self.init_soc - new_soc) / (self.max_power * self.dt * self.charge_eff)
        # ts_remain = jnp.maximum(0, self.episode_length - state.t - 1)
        # ts_tolerance = ts_remain - ts_back

        # reward = reward + ts_tolerance * 0.01  # reward for being able to charge the battery in time

        # # keep your previous reward shaping
        # reward = reward + jnp.abs(power) * .1 # I modified this a little bit
        
        return {agent: reward[i] for i, agent in enumerate(self.agents)}

    # 3. modify the return type hint of action_space function
    def action_space(self, agent: str) -> Discrete:
        return self.action_spaces[agent]

    # --- helper functions ---
    def generate_price_profile(self) -> jnp.ndarray:
        import_price = jnp.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.6,
                                  0.9, 0.6, 0.6, 0.2, 0.2, 0.2, 0.2, 0.2,
                                  0.6, 0.6, 0.9, 0.6, 0.6, 0.2, 0.2, 0.2])
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        export_price = import_price / 2
        return import_price, export_price

    def generate_solar_profile(self) -> jnp.ndarray:
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 2,
                               3.5, 5, 7, 10, 11, 11.5, 11, 10,
                               7, 5, 3, 2, 1, 0.0, 0.0, 0.0]) / 3
        solar_profile = jnp.repeat(solar_profile, int(round(1/self.dt)))
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0)
        return solar_profile

    def generate_demand_profile(self, import_price) -> jnp.ndarray:
        demand_profile = import_price * 4
        demand_profile = demand_profile.reshape(1, -1).repeat(self.num_agents, axis=0)
        return demand_profile
    

    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, save_path=None):
        """Visualize the results of a rollout."""
        timesteps = onp.arange(len(soc_hist))
        num_timesteps = len(timesteps)

        plt.figure(figsize=(10, 12))

        plt.subplot(6, 1, 1)
        plt.plot(timesteps, solar_hist, label="Solar Generation")
        plt.plot(timesteps, demand_hist, label="Demand")
        plt.title("Solar Generation and Demand")
        plt.ylabel("Power (kW)")
        plt.legend()
        plt.grid(True)
        
        plt.subplot(6, 1, 2)
        plt.plot(timesteps, self.import_price[:num_timesteps], label="Import Price")
        plt.plot(timesteps, self.export_price[:num_timesteps], label="Export Price")
        plt.title("Import and Export Prices")
        plt.ylabel("Price (£/kWh)")
        plt.legend()
        plt.grid(True)
        
        plt.subplot(6, 1, 3)
        plt.step(timesteps, soc_hist, label="Battery SoC", where="post")
        plt.title("Battery State of Charge")
        plt.axhline(self.battery_capacity, color='r', linestyle='--', label="Max SoC")
        plt.axhline(0, color='g', linestyle='--', label="Min SoC")
        plt.ylabel("SoC (kWh)")
        plt.grid(True)

        plt.subplot(6, 1, 4)
        plt.step(timesteps, power_hist, label="Commanded Power", where="post")
        plt.title("Battery Power")
        plt.axhline(self.max_power, color='r', linestyle='--', label="Max Power")
        plt.axhline(-self.max_power, color='g', linestyle='--', label="Min Power")
        plt.ylabel("Power (kW)")
        plt.grid(True)

        plt.subplot(6, 1, 5)
        plt.step(timesteps, reward_hist, label="Reward")
        plt.title("Reward per Time Step")
        plt.ylabel("Reward (£)")
        plt.grid(True)

        plt.subplot(6, 1, 6)
        plt.step(timesteps, onp.cumsum(reward_hist), label="Accumulated Reward")
        plt.title("Accumulated Reward")
        plt.xlabel("Time step")
        plt.ylabel("Accumulated Reward (£)")
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.suptitle("Test Rollout for Agent 0", y=1.02)
        if save_path is None:
            plt.savefig("env_test_rollout.png")
            print("\nPlot saved to env_test_rollout.png")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()

def ori_main():
    # test the environment with random actions
    num_agents = 3
    key = jax.random.PRNGKey(0)

    env = SimpleHEMS_discrete(num_agents=num_agents, dt=0.5)

    obs, state = env.reset(key)
    
    # 这个 mock_action
    mock_action = jnp.array([1.0])

    a = env.agents.copy() # use copy() to avoid modifying the original list
    a.reverse()
    print("Reversed agent order for action dict:", a)
    actions = {agent: mock_action for agent in a}
    print("Initial mock actions:", actions)

    state_seq = []
    print("Initial state:", state)
    print("Action spaces:", env.action_spaces[env.agents[0]])

    # initialize lists to store historical data
    soc_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    
    print("Running simulation with random actions...")
    # main loop
    for i in range(env.episode_length):
        # record the current time step's state (for agent_0)
        soc_hist.append(state.soc[0])
        solar_hist.append(env.solar_profile[0, state.t])
        demand_hist.append(env.demand_profile[0, state.t])

        state_seq.append(state)
        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)

        # sample actions from the environment, this is standard JAX MARL practice
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }

        obs, state, rew, dones, _ = env.step_env(key, state, actions)

        # Print some information to verify the simulation is running
        print(f"Step {i+1}:")
        print(f"  - Actions: {{'agent_0': {actions['agent_0'][0]:.2f}, ...}}") # Only print the first dimension's action
        print(f"  - Rewards: {{'agent_0': {rew['agent_0']:.3f}, ...}}")
        print(f"  - SoC: {{'agent_0': {state.soc[0]:.2f}, ...}}")
        print(f"  - Done: {dones['__all__']}")
        
        if dones['__all__']:
            break
            
    print("\nSimulation finished.")

# --- important modification! ---
# Your plot_main now needs to handle the conversion from discrete actions to power
def plot_main():
    num_agents = 3
    key = jax.random.PRNGKey(0)

    env = SimpleHEMS_discrete(num_agents=num_agents, dt=0.5)

    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key)

    soc_hist, power_hist, reward_hist, solar_hist, demand_hist = [], [], [], [], []

    print("Running simulation with random actions...")
    for i in range(env.episode_length):
        soc_hist.append(state.soc[0])
        solar_hist.append(env.solar_profile[0, state.t])
        demand_hist.append(env.demand_profile[0, state.t])

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }
        
        # --- CHANGE START for plotting ---
        # Manually convert the discrete action of agent_0 to power values for plotting
        action_0 = actions['agent_0']
        power_control_coeff_0 = (action_0 - 2) / 2.0
        commanded_power = power_control_coeff_0 * env.max_power
        power_hist.append(commanded_power)
        # --- CHANGE END for plotting ---

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(rew['agent_0'])
        
        if i % 10 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break
            
    print("Simulation finished.")
    env._plot_rollout(soc_hist, power_hist, reward_hist, solar_hist, demand_hist)

if __name__ == "__main__":
#    ori_main()
   plot_main()
