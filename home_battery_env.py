from typing import Dict, Tuple
import chex
import jax
import jax.numpy as jnp
from functools import partial
import matplotlib.pyplot as plt
import numpy as np


class HomeBatteryEnv:
    def __init__(
        self,
        num_agents: int,
        episode_length: int = 96,
        battery_capacity: float = 10.0,
        max_power: float = 3.0,
        dt: float = 1.0,
        import_price: jnp.ndarray = None,
        export_price: jnp.ndarray = None,
        solar_profile: jnp.ndarray = None,
        demand_profile: jnp.ndarray = None,
    ):
        self.num_agents = num_agents
        self.episode_length = episode_length
        self.battery_capacity = battery_capacity
        self.max_power = max_power
        self.dt = dt

        self.import_price = import_price if import_price is not None else jnp.linspace(0.2, 0.4, episode_length)
        self.export_price = export_price if export_price is not None else jnp.ones(episode_length) * 0.1

        self.solar_profile = solar_profile if solar_profile is not None else jnp.clip(
            5.0 * jnp.sin(jnp.linspace(0, jnp.pi, episode_length)), 0.0, None
        ).reshape(1, -1).repeat(num_agents, axis=0)

        self.demand_profile = demand_profile if demand_profile is not None else jnp.ones((num_agents, episode_length)) * 2.5

        self.agents = [f"agent_{i}" for i in range(num_agents)]

        # Run built-in test
        self._test_rollout()

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], Dict]:
        state = {
            "t": 0,
            "soc": jnp.zeros((self.num_agents,)),
        }
        obs = self.get_obs(state)
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: Dict,
        actions: Dict[str, chex.Array],
    ) -> Tuple[Dict[str, chex.Array], Dict, Dict[str, float], Dict[str, bool], Dict]:
        t = state["t"]
        soc = state["soc"]

        action_array = jnp.stack([actions[agent][0] for agent in self.agents])
        power = jnp.clip(action_array * self.max_power, -self.max_power, self.max_power)

        # Energy update: SoC(t+1) = SoC(t) + P * dt
        energy_delta = power * self.dt
        new_soc = jnp.clip(soc + energy_delta, 0.0, self.battery_capacity)

        demand = self.demand_profile[:, t]
        solar = self.solar_profile[:, t]
        net_import = demand - solar - power  # Power balance

        imports = jnp.maximum(net_import, 0.0)
        exports = -jnp.minimum(net_import, 0.0)
        cost = imports * self.import_price[t] - exports * self.export_price[t]

        reward = -cost
        done = (t >= self.episode_length - 1)

        next_state = {
            "t": t + 1,
            "soc": new_soc,
        }

        obs = self.get_obs(next_state)
        rewards = {agent: reward[i] for i, agent in enumerate(self.agents)}
        rewards["__all__"] = reward.sum()
        dones = {agent: done for agent in self.agents}
        dones["__all__"] = done

        return obs, next_state, rewards, dones, {}

    def get_obs(self, state: Dict) -> Dict[str, chex.Array]:
        t = state["t"]
        soc = state["soc"]
        obs = {}
        for i, agent in enumerate(self.agents):
            obs[agent] = jnp.array([
                soc[i],
                self.demand_profile[i, t],
                self.solar_profile[i, t],
                self.import_price[t],
            ])
        return obs

    def _test_rollout(self):
        """Run a test rollout for agent_0 and plot SoC, power, reward."""
        key = jax.random.PRNGKey(0)
        obs, state = self.reset(key)

        soc_hist = []
        power_hist = []
        reward_hist = []

        for t in range(self.episode_length):
            key, subkey = jax.random.split(key)
            actions = {
                agent: jax.random.uniform(subkey, shape=(1,), minval=-1.0, maxval=1.0)
                for agent in self.agents
            }
            obs, state, rewards, dones, _ = self.step(key, state, actions)

            soc_hist.append(state["soc"][0])
            power_hist.append(actions["agent_0"][0] * self.max_power)
            reward_hist.append(rewards["agent_0"])

            if dones["__all__"]:
                break

        self._plot_rollout(soc_hist, power_hist, reward_hist)

    def _plot_rollout(self, soc_hist, power_hist, reward_hist):
        timesteps = np.arange(len(soc_hist))

        plt.figure(figsize=(12, 6))

        plt.subplot(3, 1, 1)
        plt.step(timesteps, soc_hist, label="Battery SoC")
        plt.ylabel("SoC (kWh)")
        plt.grid(True)

        plt.subplot(3, 1, 2)
        plt.step(timesteps, power_hist, label="Power")
        plt.ylabel("Power (kW)")
        plt.grid(True)

        plt.subplot(3, 1, 3)
        plt.step(timesteps, reward_hist, label="Reward")
        plt.xlabel("Time step")
        plt.ylabel("Reward (£)")
        plt.grid(True)

        plt.tight_layout()
        plt.suptitle("Test Rollout for Agent 0", y=1.02)
        plt.show()

if __name__ == "__main__":
    env = HomeBatteryEnv(num_agents=3, dt=0.5)