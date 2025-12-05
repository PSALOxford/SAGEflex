"""
Home Energy Management System (discrete)
"""

from typing import Mapping, Tuple, Dict
from functools import partial
from typing import NamedTuple, Sequence

import jax
import distrax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import chex
from jaxmarl.environments.spaces import Box, Discrete
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from flax.linen.initializers import constant, orthogonal

from ..types import RLStep
from ..types.hems import HEMSState, HEMSParams
from ..registry import register_env
from ..data.profiles import price_profile, solar_profile, demand_profile
import matplotlib.pyplot as plt


# --- CHANGE START ---
class ActorCritic(nn.Module):
    action_dim: int
    activation: str = "tanh"

    @nn.compact
    def __call__(self, x):
        if self.activation == "relu":
            activation = nn.relu
        else:
            activation = nn.tanh
        actor_mean = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(actor_mean)
        actor_mean = activation(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(x)
        critic = activation(critic)
        critic = nn.Dense(
            16, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0)
        )(critic)
        critic = activation(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        return pi, jnp.squeeze(critic, axis=-1)


@register_env("SimpleHEMS_d")
class SimpleHEMS_d(MultiAgentEnv):
    def __init__(
        self,
        num_agents: int,
        hours: int = 24,
        dt: float = 1.0,
        params: HEMSParams = HEMSParams(),
    ):
        self.num_agents = num_agents
        self.agents = [f"agent_{i}" for i in range(num_agents)]
        self.agent_range = jnp.arange(num_agents)
        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.params = params
        self.dt = dt

        # --- CHANGE START ---
        # 1. define action spaces for each agent
        # Actions: 0=full discharge, 1=half discharge, 2=idle, 3=half charge, 4=full charge
        self.action_spaces = {i: Discrete(5) for i in self.agents}
        # --- CHANGE END ---

        self.observation_spaces = {i: Box(-jnp.inf, jnp.inf, (5,)) for i in self.agents}

        self.import_price, self.export_price = price_profile(dt)
        self.solar_profile = solar_profile(dt, num_agents)
        self.demand_profile = demand_profile(self.import_price, num_agents)

        self.substation_cap = params.substation_cap_prop * (
            params.battery_capacity
            + (self.demand_profile.sum(axis=0) - self.solar_profile.sum(axis=0)).max()
        )
        self.substation_cap_reverse = (
            params.substation_cap_reverse_cap_prop * self.substation_cap
        )

        self.overflow_penalty_coeff = self.import_price.max() * 10

        self.soc_end_penalty_coeff = self.import_price.max() * 3
        self.soc_t_penalty_coeff = self.import_price.max() * 0

    def make_network(self, config: dict) -> nn.Module:
        return ActorCritic(
            self.action_spaces[self.agents[0]].n, activation=config["ACTIVATION"]
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], HEMSState]:
        state = HEMSState(
            t=0,
            soc=self.params.init_soc * jnp.ones((self.num_agents,)),
            substation_power=jnp.array(0.0, dtype=jnp.float32),
        )
        obs = self.get_obs(state)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: HEMSState,
        actions: Dict[str, chex.Array],
    ) -> RLStep:
        action_array = jnp.stack([actions[agent] for agent in self.agents]).squeeze()

        # --- CHANGE START ---
        # 2. map discrete actions to power values
        # Actions: 0, 1, 2, 3, 4  -> Power Coefficients: -1, -0.5, 0, 0.5, 1
        power_control_coeff = (action_array - 2) / 2.0
        power = power_control_coeff * self.params.max_power
        # --- CHANGE END ---

        # Clip is no longer needed since power is determined by discrete actions,
        # but we can keep it for safety.
        power = jnp.clip(power, -self.params.max_power, self.params.max_power)

        energy_delta = power * self.dt * self.params.charge_eff * (
            power >= 0
        ) + power * self.dt * (1 / self.params.discharge_eff) * (power < 0)
        # the new_soc if the action is actually taken
        new_soc_action = state.soc + energy_delta
        new_soc = jnp.clip(new_soc_action, 0.0, self.params.battery_capacity)

        actual_power = (
            (new_soc - state.soc)
            / self.dt
            * (
                1 / self.params.charge_eff * (power >= 0)
                + self.params.discharge_eff * (power < 0)
            )
        )

        done = state.t >= self.episode_length - 1
        rewards, substation_net_import = self.rewards(
            state, actual_power, new_soc, new_soc_action, done
        )

        next_state = HEMSState(
            t=state.t + 1,
            soc=new_soc,
            substation_power=substation_net_import,
        )

        obs = self.get_obs(next_state)

        dones = {agent: done for agent in self.agents}
        dones["__all__"] = done

        return RLStep(obs=obs, state=next_state, rewards=rewards, dones=dones, infos={})

    def get_obs(self, state: HEMSState) -> Dict[str, chex.Array]:
        @partial(jax.vmap, in_axes=(0, None))
        def _get_obs(aidx: int, state: HEMSState):
            ts_back = (self.params.init_soc - state.soc[aidx]) / (
                self.params.max_power * self.dt * self.params.charge_eff
            )
            ts_remain = self.episode_length - state.t
            t_safe = jnp.minimum(state.t, self.episode_length - 1)
            return jnp.array(
                [
                    state.t / self.episode_length,  # time step normalization
                    state.soc[aidx] / self.params.battery_capacity,  # SoC normalization
                    # ts_back >= ts_remain,  # whether it can be charged within the remaining time
                    (
                        self.demand_profile[aidx, t_safe]
                        - self.solar_profile[aidx, t_safe]
                    )
                    / self.params.max_power,  # net demand normalized
                    self.import_price[t_safe],  # import price
                    self.export_price[t_safe],  # export price
                ]
            )

        obs = _get_obs(self.agent_range, state)
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

    def rewards(
        self,
        state: HEMSState,
        power: chex.Array,
        new_soc: chex.Array,
        new_soc_action: chex.Array,
        done: bool,
    ) -> tuple[Dict[str, chex.Array], chex.Array]:
        demand = self.demand_profile[:, state.t]
        solar = self.solar_profile[:, state.t]
        net_import = demand - solar + power

        imports = jnp.maximum(net_import, 0.0)
        exports = -jnp.minimum(net_import, 0.0)
        cost = (
            imports * self.import_price[state.t] - exports * self.export_price[state.t]
        ) * self.dt

        reward = -cost
        # add penalty for constraint violation
        # soc constraint violation
        soc_penalty_t = (
            -(
                jnp.maximum(0, new_soc_action - self.params.battery_capacity)
                + jnp.maximum(0, -new_soc_action)
            )
            * self.soc_t_penalty_coeff
        )
        reward = reward + soc_penalty_t

        # add penalty of the soc_end
        reward = (
            reward
            + jnp.minimum(0, new_soc - self.params.init_soc)
            * self.soc_end_penalty_coeff
            * done
        )

        # add penalty for substation capacity violation
        substation_net_import = jnp.sum(net_import, axis=0)
        substation_penalty = (
            jnp.maximum(0, substation_net_import - self.substation_cap)
            * self.overflow_penalty_coeff
        )
        substation_reverse_penalty = (
            jnp.maximum(0, -substation_net_import - self.substation_cap_reverse)
            * self.overflow_penalty_coeff
        )
        # this penalty is a scalar, we need to asign it to each agent based on the net import of each agent
        # the asignment weight is by the softmax function
        softmax_scale = 10
        substation_penalty_weighted = substation_penalty * jax.nn.softmax(
            net_import / self.params.max_power * softmax_scale
        )
        substation_reverse_penalty_weighted = (
            substation_reverse_penalty
            * jax.nn.softmax(-net_import / self.params.max_power * softmax_scale)
        )

        reward = (
            reward - substation_penalty_weighted - substation_reverse_penalty_weighted
        )

        # # calculate the number of time steps required to charge the soc above the initial level
        # ts_back = (self.init_soc - new_soc) / (self.max_power * self.dt * self.charge_eff)
        # ts_remain = jnp.maximum(0, self.episode_length - state.t - 1)
        # ts_tolerance = ts_remain - ts_back

        # reward = reward + ts_tolerance * 0.01  # reward for being able to charge the battery in time

        # # keep your previous reward shaping
        # reward = reward + jnp.abs(power) * .1 # I modified this a little bit

        return {
            agent: reward[i] for i, agent in enumerate(self.agents)
        }, substation_net_import

    # 3. modify the return type hint of action_space function
    def action_space(self, agent: str) -> Discrete:
        return self.action_spaces[agent]

    def _plot_rollout(
        self,
        soc_hist,
        power_hist,
        reward_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
        save_path=None,
    ):
        """Visualize rollout with subplots where each column corresponds to one agent."""
        # timesteps = onp.arange(soc_hist.shape[0])
        timesteps = np.arange(len(soc_hist))
        print(soc_hist)
        T = len(timesteps)
        n_agents = len(soc_hist[0])

        fig, axes = plt.subplots(
            7, n_agents, figsize=(5 * n_agents, 16), sharex=True, squeeze=False
        )
        for aidx in range(n_agents):
            agent_name = self.agents[aidx]

            # Row 0: Prices (same for all agents)
            ax = axes[0, aidx]
            ax.plot(timesteps, self.import_price[:T], label="Import Price")
            ax.plot(timesteps, self.export_price[:T], label="Export Price")
            ax.set_title(agent_name)
            if aidx == 0:
                ax.set_ylabel("Price (£/kWh)")
            ax.grid(True)
            if aidx == 0:
                ax.legend()

            # Row 1: Solar and Demand (per agent)
            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[:, aidx], label="Solar")
            ax.plot(timesteps, demand_hist[:, aidx], label="Demand")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 2: SoC
            ax = axes[2, aidx]
            ax.step(timesteps, soc_hist[:, aidx], where="post", label="SoC")
            ax.axhline(
                self.params.battery_capacity, color="r", linestyle="--", label="Max SoC"
            )
            ax.axhline(0, color="g", linestyle="--", label="Min SoC")
            if aidx == 0:
                ax.set_ylabel("SoC (kWh)")
                ax.legend()
            ax.grid(True)

            # Row 3: Commanded Power
            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[:, aidx], where="post", label="Cmd Power")
            ax.axhline(
                self.params.max_power, color="r", linestyle="--", label="Max Power"
            )
            ax.axhline(
                -self.params.max_power, color="g", linestyle="--", label="Min Power"
            )
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            # Row 4: Reward
            ax = axes[4, aidx]
            ax.step(timesteps, reward_hist[:, aidx], where="post", label="Reward")
            if aidx == 0:
                ax.set_ylabel("Reward (£)")
            ax.grid(True)

            # Row 5: Accumulated Reward
            ax = axes[5, aidx]
            ax.step(
                timesteps,
                np.cumsum(np.asarray(reward_hist[:, aidx])),
                where="post",
                label="Accum Reward",
            )
            ax.set_xlabel("Time step")
            if aidx == 0:
                ax.set_ylabel("Accum Reward (£)")
            ax.grid(True)

        # --- After the loop: Handle the 7th row spanning columns --- #
        # First, delete the original small cells (only delete once, safety check)
        bottom_row = list(axes[-1, :])  # Copy as a list to avoid reference confusion
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        gs = axes[0, 0].get_gridspec()
        ax_big = fig.add_subplot(gs[-1, :])  # the last row spanning all columns

        ax_big.plot(timesteps, substation_power_hist[:T], label="Substation Net Import")
        ax_big.axhline(self.substation_cap, linestyle="--", label="Substation Cap")
        ax_big.axhline(
            -self.substation_cap_reverse, linestyle="--", label="Substation Reverse Cap"
        )
        ax_big.set_xlabel("Time step")
        ax_big.set_ylabel("Substation Net Import (kW)")
        ax_big.grid(True)
        ax_big.legend()

        fig.suptitle("Agent Behaviours", y=0.98)
        plt.tight_layout(rect=(0, 0, 1, 0.96))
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

    env = SimpleHEMS_d(num_agents=num_agents, dt=0.5)

    obs, state = env.reset(key)

    # 这个 mock_action
    mock_action = jnp.array([1.0])

    a = env.agents.copy()  # use copy() to avoid modifying the original list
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

        # obs, state, rew, dones, _ = env.step_env(key, state, actions)
        ns: RLStep = env.step_env(key, state, actions)

        # Print some information to verify the simulation is running
        print(f"Step {i + 1}:")
        print(
            f"  - Actions: {{'agent_0': {actions['agent_0'][0]:.2f}, ...}}"
        )  # Only print the first dimension's action
        print(f"  - Rewards: {{'agent_0': {ns.rewards['agent_0']:.3f}, ...}}")
        print(f"  - SoC: {{'agent_0': {state.soc[0]:.2f}, ...}}")
        print(f"  - Done: {ns.dones['__all__']}")

        if ns.dones["__all__"]:
            break

    print("\nSimulation finished.")


# --- important modification! ---
# Your plot_main now needs to handle the conversion from discrete actions to power
def plot_main():
    num_agents = 3
    key = jax.random.PRNGKey(0)

    env = SimpleHEMS_d(num_agents=num_agents, dt=0.5)

    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key)

    (
        soc_hist,
        power_hist,
        reward_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
    ) = [], [], [], [], [], []

    print("Running simulation with random actions...")
    for i in range(env.episode_length):
        soc_hist.append([state.soc[0]])
        solar_hist.append(env.solar_profile[0, state.t])
        demand_hist.append(env.demand_profile[0, state.t])
        substation_power_hist.append(state.substation_power)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        actions = {
            agent: env.action_space(agent).sample(key_act[i])
            for i, agent in enumerate(env.agents)
        }

        # --- CHANGE START for plotting ---
        # Manually convert the discrete action of agent_0 to power values for plotting
        action_0 = actions["agent_0"]
        power_control_coeff_0 = (action_0 - 2) / 2.0
        commanded_power = power_control_coeff_0 * env.params.max_power
        power_hist.append(commanded_power)
        # --- CHANGE END for plotting ---

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)

        reward_hist.append(rew["agent_0"])

        if i % 10 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break

    print("Simulation finished.")
    env._plot_rollout(
        soc_hist,
        power_hist,
        reward_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
    )


if __name__ == "__main__":
    #    ori_main()
    plot_main()
