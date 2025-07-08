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
        hours: int = 24,
        battery_capacity: float = 10.0,
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        max_power: float = 3.0,
        dt: float = 1.0,
        import_price: jnp.ndarray = None,
        export_price: jnp.ndarray = None,
        solar_profile: jnp.ndarray = None,
        demand_profile: jnp.ndarray = None,
    ):
        self.num_agents = num_agents
        self.hours = hours
        self.episode_length = int(round(hours / dt))
        self.battery_capacity = battery_capacity
        self.init_soc = init_soc_prop * battery_capacity
        self.charge_eff = charge_eff
        self.discharge_eff = discharge_eff
        self.max_power = max_power
        self.dt = dt

        if (import_price is None) or (export_price is None):
            self.import_price, self.export_price = self.generate_price_profile()
        
        if (solar_profile is None) or (demand_profile is None):
            self.solar_profile = self.generate_solar_profile()
            self.demand_profile = self.generate_demand_profile(self.import_price)

        self.end_soc_penalty_coeff = self.import_price.max() * 4

        self.agents = [f"agent_{i}" for i in range(num_agents)]

        # Run built-in test
        self._test_rollout()

    def generate_price_profile(self) -> jnp.ndarray:
        import_price = jnp.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.4, 0.4,
                                  0.6, 0.4, 0.4, 0.2, 0.2, 0.2, 0.2, 0.2,
                                  0.4, 0.4, 0.6, 0.4, 0.4, 0.2, 0.2, 0.2])
        # expand to episode length by repeating
        import_price = jnp.repeat(import_price, int(round(1/self.dt)))
        export_price = import_price / 2
        return import_price, export_price

    def generate_solar_profile(self) -> jnp.ndarray:
        """Generate a solar profile."""
        solar_profile = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 2,
                               3.5, 5, 7, 10, 11, 11.5, 11, 10,
                               7, 5, 3, 2, 1, 0.0, 0.0, 0.0]) / 3
        # expand to episode length by repeating
        solar_profile = jnp.repeat(solar_profile, int(round(1/self.dt)))
        # reshape to (num_agents, episode_length)
        solar_profile = solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0)
        return solar_profile
    def generate_demand_profile(self, import_price) -> jnp.ndarray:
        """Generate a demand profile based on the import price."""
        demand_profile = import_price * 4
        demand_profile = demand_profile.reshape(1, -1).repeat(self.num_agents, axis=0)
        return demand_profile

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], Dict]:
        state = {
            "t": 0,
            "soc": self.init_soc * jnp.ones((self.num_agents,)),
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
        energy_delta = power * self.dt * self.charge_eff * (power >= 0) + power * self.dt * (1/self.discharge_eff) * (power <= 0)
        new_soc = jnp.clip(soc + energy_delta, 0.0, self.battery_capacity)

        # recalculate the power based on the new SoC
        power = (new_soc - soc) / self.dt * (1/self.charge_eff * (power >= 0) + self.discharge_eff * (power <= 0))

        demand = self.demand_profile[:, t]
        solar = self.solar_profile[:, t]
        net_import = demand - solar + power  # Power balance

        imports = jnp.maximum(net_import, 0.0)
        exports = -jnp.minimum(net_import, 0.0)
        cost = (imports * self.import_price[t] - exports * self.export_price[t]) * self.dt

        reward = -cost
        done = (t >= self.episode_length - 1)
        # penalize for soc smaller than the initial soc if this is the last step
        reward = reward - (new_soc < self.init_soc) * self.end_soc_penalty_coeff * done  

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

        solar_hist = []
        demand_hist = []
        soc_hist = []
        power_hist = []
        reward_hist = []

        for t in range(self.episode_length):
            key, subkey = jax.random.split(key)
            actions = {
                agent: jax.random.uniform(subkey, shape=(1,), minval=-self.max_power, maxval=self.max_power)*0
                - jnp.ones((1,), dtype=jnp.float32) * self.max_power
                for agent in self.agents
            }
            obs, state, rewards, dones, _ = self.step(key, state, actions)

            soc_hist.append(state["soc"][0])
            power_hist.append(actions["agent_0"][0])
            reward_hist.append(rewards["agent_0"])
            solar_hist.append(self.solar_profile[0, t])
            demand_hist.append(self.demand_profile[0, t])

            if dones["__all__"]:
                break

        self._plot_rollout(soc_hist, power_hist, reward_hist, solar_hist, demand_hist)

    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, save_path=None):
        timesteps = np.arange(len(soc_hist))

        plt.figure(figsize=(10, 12))

        plt.subplot(6, 1, 1)
        # plot solar generation and demand with a title
        plt.plot(timesteps, solar_hist, label="Solar Generation")
        plt.plot(timesteps, demand_hist, label="Demand")
        plt.title("Solar Generation and Demand")
        plt.ylabel("Power (kW)")
        plt.legend()
        plt.grid(True)
        # plot import and export prices with a title
        plt.subplot(6, 1, 2)
        plt.plot(timesteps, self.import_price, label="Import Price")
        plt.plot(timesteps, self.export_price, label="Export Price")
        plt.title("Import and Export Prices")
        plt.ylabel("Price (£/kWh)")
        plt.legend()
        plt.grid(True)
        # plot battery state of charge with a title
        plt.subplot(6, 1, 3)
        plt.step(timesteps, soc_hist, label="Battery SoC", where="post")
        plt.title("Battery State of Charge")
        plt.axhline(self.battery_capacity, color='r', linestyle='--', label="Max SoC")
        plt.axhline(0, color='g', linestyle='--', label="Min SoC")
        plt.ylabel("SoC (kWh)")
        plt.grid(True)

        # plot battery power with a title
        plt.subplot(6, 1, 4)
        plt.step(timesteps, power_hist, label="Power", where="post")
        plt.title("Battery Power")
        plt.axhline(self.max_power, color='r', linestyle='--', label="Max Power")
        plt.axhline(-self.max_power, color='g', linestyle='--', label="Min Power")
        plt.ylabel("Power (kW)")
        plt.grid(True)
        # plot reward with a title
        plt.subplot(6, 1, 5)
        plt.step(timesteps, reward_hist, label="Reward")
        plt.title("Reward per Time Step")
        plt.ylabel("Reward (£)")
        plt.grid(True)

        # plot accumulated reward with a title
        plt.subplot(6, 1, 6)
        plt.step(timesteps, np.cumsum(reward_hist), label="Accumulated Reward")
        plt.title("Accumulated Reward")
        plt.xlabel("Time step")
        plt.ylabel("Accumulated Reward (£)")
        plt.grid(True)
        plt.legend()

        plt.tight_layout()
        plt.suptitle("Test Rollout for Agent 0", y=1.02)
        # save the figure
        if save_path is None:
            plt.savefig("env_test_rollout.png")
        else:
            plt.savefig(save_path)
        plt.show()

if __name__ == "__main__":
    env = HomeBatteryEnv(num_agents=3, dt=0.5)