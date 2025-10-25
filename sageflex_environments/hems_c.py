""" 
Base class for MPE PettingZoo envs.

TODO: viz for communication env, e.g. crypto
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

@struct.dataclass
class State:
    """
    data class for the state of the environment.
    """
    data_idx: int  # the index of the day in the dataset
    t: int          # the current time step
    soc: chex.Array # the state of charge for each agent's battery
    substation_power: chex.Array # the substation net import trace, used for visualization

class SimpleHEMS_c(MultiAgentEnv):
    def __init__(
        self,
        num_agents: int,
        hours: int = 24,
        battery_capacity: chex.Array = jnp.array([10.0, 7, 13.0]),  # kWh
        solar_capacity: chex.Array = jnp.array([10, 15, 3]),  # kW
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        substation_cap_prop: float = 0.3,
        substation_cap_reverse_cap_prop: float = 1,
        dt: float = 1.0,
        data_size: int = 30, # number of days in the dataset
        test_prop: float = 0.2, # proportion of data used for testing
        mode = "train", # "train" or "test"
    ):
        self.num_agents = num_agents
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.agent_range = jnp.arange(num_agents)

        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.battery_capacity = battery_capacity
        self.solar_capacity = solar_capacity
        self.init_soc = init_soc_prop * battery_capacity
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        self.max_power = battery_capacity * 3 / 10
        self.dt = dt
        self.data_size = data_size
        self.train_size = int((1 - test_prop) * data_size)
        self.test_size = data_size - self.train_size
        self.data_idx = -1 # record the current data index for reset_withid

        # --- CHANGE START ---
        # 1. define continuous action spaces for each agent
        self.action_spaces = {i: Box(-1, 1, (1,)) for i in self.agents}
        # --- CHANGE END ---
        
        self.observation_spaces = {i: Box(-jnp.inf, jnp.inf, (5,)) for i in self.agents}

        self.import_price, self.export_price = self.generate_price_profile_real()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)

        self.substation_cap = substation_cap_prop *(battery_capacity.mean().item() + (self.demand_profile.sum(axis=1) - self.solar_profile.sum(axis=1)).max())
        self.substation_cap_reverse = substation_cap_reverse_cap_prop * self.substation_cap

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

        self.overflow_penalty_coeff = self.import_price.max() * 10
        
        self.soc_end_penalty_coeff = self.import_price.max() * 3 
        self.soc_t_penalty_coeff = self.import_price.max() * 0


    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], State]:
        # generate a random data index
        key, data_key = jax.random.split(key)
        data_idx = jax.random.randint(data_key, (), 0, self.data_size)
        state = State(
            data_idx = data_idx,
            t=0,
            soc=self.init_soc * jnp.ones((self.num_agents,)),
            substation_power=jnp.array(0.0, dtype=jnp.float32),
        )
        obs = self.get_obs(state)
        return obs, state
    
    @partial(jax.jit, static_argnums=(0,))
    def reset_withid(self, key: chex.PRNGKey, data_idx: int) -> Tuple[Dict[str, chex.Array], State]:
        state = State(
            data_idx = (data_idx + 1) % self.data_size,
            t=0,
            soc=self.init_soc * jnp.ones((self.num_agents,)),
            substation_power=jnp.array(0.0, dtype=jnp.float32),
        )
        obs = self.get_obs(state)
        return obs, state
    
    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: Dict[str, chex.Array],
        reset_state: Optional[State] = None,
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        """This overwrites JaxMARL MultiAgentEnv.reset, such that I can use my customised reset function. Resets the environment if done.
        To control the reset state, pass `reset_state`. Otherwise, the environment will reset using `self.reset`.

        Args:
            key (chex.PRNGKey): random key
            state (State): environment state
            actions (Dict[str, chex.Array]): agent actions, keyed by agent name
            reset_state (Optional[State], optional): Optional environment state to reset to on episode completion. Defaults to None.

        Returns:
            Observations (Dict[str, chex.Array]): next observations
            State (State): next environment state
            Rewards (Dict[str, float]): rewards, keyed by agent name
            Dones (Dict[str, bool]): dones, keyed by agent name:
            Info (Dict): info dictionary
        """

        key, key_reset = jax.random.split(key)
        obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)

        if reset_state is None:
            obs_re, states_re = self.reset_withid(key_reset, state.data_idx)
        else:
            states_re = reset_state
            obs_re = self.get_obs(states_re)

        # Auto-reset environment based on termination
        states = jax.tree.map(
            lambda x, y: jax.lax.select(dones["__all__"], x, y), states_re, states_st
        )
        obs = jax.tree.map(
            lambda x, y: jax.lax.select(dones["__all__"], x, y), obs_re, obs_st
        )
        return obs, states, rewards, dones, infos

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        
        action_array = jnp.stack([actions[agent] for agent in self.agents]).squeeze()
        power = jnp.clip(action_array, -1, 1)
        power = self.max_power * action_array 

        energy_delta = power * self.dt * self.charge_eff * (power >= 0) + power * self.dt * (1/self.discharge_eff) * (power < 0)
        # the new_soc if the action is actually taken
        new_soc_action = state.soc + energy_delta
        new_soc = jnp.clip(new_soc_action, 0.0, self.battery_capacity)
        
        actual_power = (new_soc - state.soc) / self.dt * (1/self.charge_eff * (power >= 0) + self.discharge_eff * (power < 0))

        done = (state.t >= self.episode_length - 1)
        rewards, substation_net_import = self.rewards(state, actual_power, new_soc, new_soc_action, done)

        next_state = State(
            data_idx=state.data_idx,
            t=state.t + 1,
            soc=new_soc,
            substation_power=substation_net_import,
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
                state.soc[aidx] / self.battery_capacity[aidx],  # SoC normalization
                # ts_back >= ts_remain,  # whether it can be charged within the remaining time
                (self.demand_profile[state.data_idx, aidx, t_safe] - self.solar_profile[state.data_idx, aidx, t_safe]) / self.max_power[aidx],  # net demand normalized
                self.import_price[state.data_idx, aidx, t_safe],  # import price
                self.export_price[state.data_idx, aidx, t_safe]  # export price
            ])
            
        obs = _get_obs(self.agent_range, state)
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

    def rewards(self, state: State, power: chex.Array, new_soc: chex.Array, new_soc_action: chex.Array, done: bool) -> Dict[str, float]:
        demand = self.demand_profile[state.data_idx, :, state.t]
        solar = self.solar_profile[state.data_idx, :, state.t]
        net_import = demand - solar + power

        imports = jnp.maximum(net_import, 0.0)
        exports = -jnp.minimum(net_import, 0.0)
        cost = (imports * self.import_price[state.data_idx, :, state.t] - exports * self.export_price[state.data_idx, :, state.t]) * self.dt
        
        reward = -cost
        # add penalty for constraint violation
        # soc constraint violation
        soc_penalty_t = -(jnp.maximum(0, new_soc_action - self.battery_capacity) + jnp.maximum(0, -new_soc_action)) * self.soc_t_penalty_coeff
        reward = reward + soc_penalty_t

        # add penalty of the soc_end
        reward = reward + jnp.minimum(0, new_soc - self.init_soc) * self.soc_end_penalty_coeff * done  

        # add penalty for substation capacity violation
        substation_net_import = jnp.sum(net_import, axis=0)
        substation_penalty = jnp.maximum(0, substation_net_import - self.substation_cap) * self.overflow_penalty_coeff
        substation_reverse_penalty = jnp.maximum(0, -substation_net_import - self.substation_cap_reverse) * self.overflow_penalty_coeff
        # substation_penalty = (substation_net_import - self.substation_cap) * self.overflow_penalty_coeff
        # substation_reverse_penalty = (-substation_net_import - self.substation_cap_reverse) * self.overflow_penalty_coeff
        # this penalty is a scalar, we need to asign it to each agent based on the net import of each agent
        # the asignment weight is by the softmax function
        softmax_scale = 10
        substation_penalty_weighted = substation_penalty * jax.nn.softmax(net_import / self.max_power * softmax_scale)
        substation_reverse_penalty_weighted = substation_reverse_penalty * jax.nn.softmax(-net_import / self.max_power * softmax_scale)

        reward = reward - substation_penalty_weighted - substation_reverse_penalty_weighted
        
        # # calculate the number of time steps required to charge the soc above the initial level
        # ts_back = (self.init_soc - new_soc) / (self.max_power * self.dt * self.charge_eff)
        # ts_remain = jnp.maximum(0, self.episode_length - state.t - 1)
        # ts_tolerance = ts_remain - ts_back

        # reward = reward + ts_tolerance * 0.01  # reward for being able to charge the battery in time

        # # keep your previous reward shaping
        # reward = reward + jnp.abs(power) * .1 # I modified this a little bit
        
        return {agent: reward[i] for i, agent in enumerate(self.agents)}, substation_net_import

    # 3. modify the return type hint of action_space function
    def action_space(self, agent: str) -> Box:
        return self.action_spaces[agent]

    # --- helper functions ---
    def generate_price_profile_simple(self) -> jnp.ndarray:
        import_price = jnp.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.6, 0.9,
                                  0.9, 0.6, 0.6, 0.6, 0.4, 0.4, 0.4, 0.6,
                                  0.6, 0.6, 0.9, 0.9, 0.6, 0.6, 0.2, 0.2])
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        export_price = import_price / 2
        return import_price, export_price

    def generate_price_profile_real(self) -> jnp.ndarray:
        # load the real Octopus Agile price from data/agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv
        # get the location of the current file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        df = pd.read_csv(os.path.join(current_dir, "data", "agile-half-hour-actual-rates-23-09-2025_22-10-2025.csv"))
        import_price = df['Agile Import price (p/kWh)'].values / 100  # convert to £/kWh
        export_price = df['Agile Export price (p/kWh)'].values / 100  # convert to £/kWh
        # convert to jnp array
        import_price = jnp.array(import_price)
        export_price = jnp.array(export_price)
        if self.dt < 0.5:
            # interpolate to higher resolution
            factor = int(round(0.5 / self.dt))
            import_price = jnp.interp(
                jnp.linspace(0, len(import_price)-1, num=len(import_price)*factor),
                jnp.arange(len(import_price)),
                import_price
            )
            export_price = jnp.interp(
                jnp.linspace(0, len(export_price)-1, num=len(export_price)*factor),
                jnp.arange(len(export_price)),
                export_price
            )
        elif self.dt > 0.5:
            # downsample to lower resolution, by averaging
            factor = int(round(self.dt / 0.5))
            import_price = jnp.array([import_price[i:i+factor].mean() for i in range(0, len(import_price), factor)])
            export_price = jnp.array([export_price[i:i+factor].mean() for i in range(0, len(export_price), factor)])

        # reshape to (episode_length * data_size,)
        import_price = import_price.reshape([-1, self.episode_length])
        export_price = export_price.reshape([-1, self.episode_length])
        # select the last self.data_size days
        import_price = import_price[-self.data_size:]
        export_price = export_price[-self.data_size:]

        # for axis 1, we need to repeat it to the number of agents
        import_price = import_price[:, None, :].repeat(self.num_agents, axis=1)
        export_price = export_price[:, None, :].repeat(self.num_agents, axis=1)
        return import_price, export_price

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0,
                               1, 6, 10, 10, 11, 12, 11, 7,
                               2, 1, 1, 1, 1, 0.0, 0.0, 0.0]) / 3
        # expand by linear interpolation to match int(round(1/self.dt))
        solar_profile = jnp.interp(
            jnp.linspace(0, 23, self.episode_length),
            jnp.arange(24),
            solar_profile
        )
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0) * self.solar_capacity.reshape([-1, 1]) / 10
        # multipled with a uniform random factor between 0.8 and 1.2 for each agent
        key = jax.random.PRNGKey(0)
        random_factors = jax.random.uniform(key, shape=solar_profile.shape, minval=0.8, maxval=1.2)
        solar_profile = solar_profile * random_factors
        # we also need to expand the solar profile to match the data size (number of days)
        solar_profile = solar_profile[None,...].repeat(self.data_size, axis=0)
        return solar_profile

    def generate_demand_profile_simple(self, import_price) -> jnp.ndarray:
        demand_profile = import_price * 1.2 * self.battery_capacity.reshape([-1, 1])
        # multipled with a uniform random factor between 0.8 and 1.2 for each agent
        key = jax.random.PRNGKey(1)
        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.8, maxval=1.2)
        demand_profile = demand_profile * random_factors
        return demand_profile
    

    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, data_idx, save_path=None):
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

            # # Row 4: Reward
            # ax = axes[4, aidx]
            # ax.step(timesteps, reward_hist[:, aidx], where="post", label="Reward")
            # if aidx == 0:
            #     ax.set_ylabel("Reward (£)")
            # ax.grid(True)

            # # Row 5: Accumulated Reward
            # ax = axes[5, aidx]
            # ax.step(timesteps, onp.cumsum(onp.asarray(reward_hist[:, aidx])), where="post", label="Accum Reward")
            # ax.set_xlabel("Time step")
            # if aidx == 0:
            #     ax.set_ylabel("Accum Reward (£)")
            # ax.grid(True)

        # --- After the loop: Handle the 7th row spanning columns --- #
        # First, delete the original small cells (only delete once, safety check)
        bottom_row = list(axes[-1, :])  # Copy as a list to avoid reference confusion
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        gs = axes[0, 0].get_gridspec()
        ax_big = fig.add_subplot(gs[-1, :])  # the last row spanning all columns

        ax_big.plot(timesteps, substation_power_hist[:T], label="Substation Net Import")
        ax_big.axhline(self.substation_cap, linestyle='--', label="Substation Cap")
        ax_big.axhline(-self.substation_cap_reverse, linestyle='--', label="Substation Reverse Cap")
        ax_big.set_xlabel("Time step")
        ax_big.set_ylabel("Substation Net Import (kW)")
        ax_big.grid(True)
        ax_big.legend()

        # fig.suptitle("Agent Behaviours", y=0.98)
        # plt.tight_layout(rect=(0, 0, 1, 0.96))
        plt.tight_layout()
        if save_path is None:
            plt.savefig("env_test_rollout.png")
            print("\nPlot saved to env_test_rollout.png")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()
        return

def ori_main():
    # test the environment with random actions
    num_agents = 3
    key = jax.random.PRNGKey(0)

    env = SimpleHEMS_c(num_agents=num_agents, dt=0.5)

    obs, state = env.reset_withid(key, data_idx=0)
    
    # generate mock_action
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

        obs, state, rew, dones, _, substation_net_import = env.step_env(key, state, actions)

        # Print some information to verify the simulation is running
        print(f"Step {i+1}:")
        print(f"  - Actions: {{'agent_0': {actions['agent_0'][0]:.2f}, ...}}") # Only print the first dimension's action
        print(f"  - Rewards: {{'agent_0': {rew['agent_0']:.3f}, ...}}")
        print(f"  - SoC: {{'agent_0': {state.soc[0]:.2f}, ...}}")
        print(f"  - Done: {dones['__all__']}")
        
        if dones['__all__']:
            break
            
    print("\nSimulation finished.")

def plot_main():
    num_agents = 3
    key = jax.random.PRNGKey(0)

    env = SimpleHEMS_c(num_agents=num_agents, dt=0.5, mode="test")

    key, reset_key = jax.random.split(key)
    obs, state = env.reset_withid(reset_key, data_idx=env.data_idx)

    soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist = [], [], [], [], [], []

    print("Running simulation with random actions...")
    for i in range(env.episode_length):
        soc_hist.append(state.soc)
        solar_hist.append(env.solar_profile[state.data_idx, ..., state.t])
        demand_hist.append(env.demand_profile[state.data_idx, ..., state.t])
        substation_power_hist.append(state.substation_power)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }
        
        # --- CHANGE START for plotting ---
        # Manually scale up the continuous action for plotting, get the power for all agents
        commanded_power = jnp.array([actions[agent][0] * env.max_power[i] for i, agent in enumerate(env.agents)])
        power_hist.append(commanded_power)
        # --- CHANGE END for plotting ---

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)
        
        reward_hist.append(jnp.array([rew[agent] for agent in env.agents]))
        
        if i % 10 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break
            
    print("Simulation finished.")
    # cat these lists to a single array for plotting
    soc_hist = jnp.vstack(soc_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.vstack(substation_power_hist).flatten()
    env._plot_rollout(soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, data_idx=state.data_idx)

from jax import config
if __name__ == "__main__":
    # ori_main()
    config.update("jax_disable_jit", True) # for debug
    plot_main()
