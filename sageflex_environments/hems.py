import jax
import jax.numpy as jnp
import numpy as onp
import chex
from jaxmarl.environments.spaces import Box, Discrete
from flax import struct
from typing import Tuple, Optional, Dict, List
from functools import partial
import matplotlib.pyplot as plt
import matplotlib
import os

from pathlib import Path
import sys
# --- Imports from your modular files ---
try:
    from sageflex_environments.env_blocks import BlockBattery, BlockNetworkSimple
    from sageflex_environments.env_base import SAGEflexBase
except ModuleNotFoundError:
    # Fallback when running files directly from this folder.
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from sageflex_environments.env_blocks import BlockBattery, BlockNetworkSimple
    from sageflex_environments.env_base import SAGEflexBase


HEMS_SOC_T_PENALTY_COEFF_DEFAULT = 0.01
HEMS_SOC_END_PENALTY_COEFF_DEFAULT = 0.5
HEMS_OVERFLOW_PENALTY_COEFF_DEFAULT = 10.0


@struct.dataclass
class State:
    data_idx: int
    t: int
    step_count: int
    soc: chex.Array
    substation_power: chex.Array
    demand: chex.Array
    solar: chex.Array
    p_imp: chex.Array
    p_exp: chex.Array
    init_soc: chex.Array
    episode_length: int
    soc_t_penalty_coeff: float = HEMS_SOC_T_PENALTY_COEFF_DEFAULT
    soc_end_penalty_coeff: float = HEMS_SOC_END_PENALTY_COEFF_DEFAULT
    overflow_penalty_coeff: float = HEMS_OVERFLOW_PENALTY_COEFF_DEFAULT


class HEMS(SAGEflexBase):
    """
    HEMS coordinator environment.

    - Inherits SAGEflexBase for common agent/data setup.
    - Uses BlockBattery for per-agent dynamics/reward.
    - Uses BlockNetworkSimple for aggregate active-power substation constraints.
    """

    def __init__(
        self,
        num_agents: int,
        hours: int = 24,
        battery_capacity: chex.Array = jnp.array([10.0, 7.0, 13.0]),
        solar_capacity: chex.Array = jnp.array([10.0, 15.0, 3.0]),
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        substation_cap_prop: float = 0.3,
        substation_cap_reverse_cap_prop: float = 1.0,
        dt: float = 1.0,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        action_type: str = "continuous",
        action_nbins: int = 5,
        profile_seed: int = 42,
    ):
        self.profile_seed = int(profile_seed)
        self.battery_capacity = jnp.asarray(battery_capacity, dtype=jnp.float32)
        self.solar_capacity = jnp.asarray(solar_capacity, dtype=jnp.float32)
        self.init_soc = init_soc_prop * self.battery_capacity
        self.charge_eff = float(charge_eff)
        self.discharge_eff = float(discharge_eff)
        self.max_power = self.battery_capacity * 3.0 / 10.0

        if self.battery_capacity.shape[0] != num_agents:
            raise ValueError(
                f"battery_capacity length ({self.battery_capacity.shape[0]}) must equal num_agents ({num_agents})."
            )
        if self.solar_capacity.shape[0] != num_agents:
            raise ValueError(
                f"solar_capacity length ({self.solar_capacity.shape[0]}) must equal num_agents ({num_agents})."
            )

        self.max_power_list = self.max_power
        self.capacity_list = self.battery_capacity
        self.agent_types_list = ["battery" for _ in range(num_agents)]
        self.data_idx = -1

        agent_configs: List[dict] = []
        for i in range(num_agents):
            agent_configs.append(
                {
                    "type": "battery",
                    "capacity": float(self.battery_capacity[i]),
                    "max_power": float(self.max_power[i]),
                    "init_soc": float(init_soc_prop),
                    "action_type": action_type,
                    "action_nbins": int(action_nbins),
                    "action_dim": 1,
                }
            )

        super().__init__(
            agent_configs=agent_configs,
            hours=hours,
            dt=dt,
            data_size=data_size,
            test_prop=test_prop,
            mode=mode,
            network_seed=self.profile_seed,
            action_type=action_type,
            num_agents=num_agents,
        )

        self.bat_indices = jnp.arange(self.num_agents, dtype=jnp.int32)
        self.all_agent_instances = []
        bat_objs = []
        for i, cfg in enumerate(agent_configs):
            bat = BlockBattery(
                battery_capacity=self.battery_capacity[i],
                max_power=self.max_power[i],
                charge_eff=self.charge_eff,
                discharge_eff=self.discharge_eff,
                dt=self.dt,
                action_type=cfg.get("action_type", action_type),
                action_nbins=cfg.get("action_nbins", action_nbins),
                action_dim=cfg.get("action_dim", 1),
                sim_real="real",
            )
            self.all_agent_instances.append(bat)
            bat_objs.append(bat)

        self.batched_batteries = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *bat_objs)
        self._init_action_state_space()

        self.substation_cap = substation_cap_prop * (
            self.battery_capacity.mean().item()
            + (self.demand_profile.sum(axis=1) - self.solar_profile.sum(axis=1)).max()
        )
        self.substation_cap_reverse = substation_cap_reverse_cap_prop * self.substation_cap

        self.softmax_scale = 10.0

        self.network = BlockNetworkSimple.create(
            substation_cap=self.substation_cap,
            substation_cap_reverse=self.substation_cap_reverse,
            overflow_penalty_coeff=HEMS_OVERFLOW_PENALTY_COEFF_DEFAULT,
            softmax_scale=self.softmax_scale,
        )

    def _init_action_state_space(self):
        self.action_spaces = {
            self.agents[i]: self.all_agent_instances[i].get_action_space()
            for i in range(self.num_agents)
        }
        self.observation_spaces = {a: Box(-jnp.inf, jnp.inf, (5,)) for a in self.agents}

    def _init_data_profiles(self, test_prop, mode):
        self.import_price, self.export_price = self.generate_price_profile_real()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)

        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32)
        self.demand_profile = self.demand_profile.astype(jnp.float32)

        self.train_size = int((1 - test_prop) * self.data_size)
        self.test_size = self.data_size - self.train_size

        if mode == "train":
            s = slice(0, self.train_size)
            self.data_size_eff = self.train_size
        else:
            s = slice(self.train_size, self.data_size)
            self.data_size_eff = self.test_size

        self.import_price = self.import_price[s]
        self.export_price = self.export_price[s]
        self.solar_profile = self.solar_profile[s]
        self.demand_profile = self.demand_profile[s]

        # keep compatibility with legacy methods that read self.data_size directly
        self.data_size = self.data_size_eff

    def generate_solar_profile_simple(self) -> jnp.ndarray:
        solar_profile = jnp.array([
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            1.0, 6.0, 10.0, 10.0, 11.0, 12.0, 11.0, 7.0,
            2.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0,
        ]) / 3.0
        solar_profile = jnp.interp(
            jnp.linspace(0, 23, self.episode_length),
            jnp.arange(24),
            solar_profile,
        )
        solar_profile = (
            solar_profile.reshape(1, -1).repeat(self.num_agents, axis=0)
            * self.solar_capacity.reshape([-1, 1]) / 10.0
        )

        key = jax.random.PRNGKey(self.profile_seed + 101)
        random_factors = jax.random.uniform(key, shape=solar_profile.shape, minval=0.8, maxval=1.2)
        solar_profile = solar_profile * random_factors
        return solar_profile[None, ...].repeat(self.data_size, axis=0)

    def generate_demand_profile_simple(self, import_price: jnp.ndarray) -> jnp.ndarray:
        demand_profile = import_price * 1.2 * self.battery_capacity.reshape([1, -1, 1])
        key = jax.random.PRNGKey(self.profile_seed + 202)
        random_factors = jax.random.uniform(key, shape=demand_profile.shape, minval=0.8, maxval=1.2)
        return demand_profile * random_factors

    def _build_state(self, data_idx, t, step_count, soc, sub_power) -> State:
        t_safe = jnp.minimum(t, self.episode_length - 1)
        return State(
            data_idx=data_idx,
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=jnp.float32),
            substation_power=jnp.asarray(sub_power, dtype=jnp.float32),
            demand=jnp.asarray(self.demand_profile[data_idx, :, t_safe], dtype=jnp.float32),
            solar=jnp.asarray(self.solar_profile[data_idx, :, t_safe], dtype=jnp.float32),
            p_imp=jnp.asarray(self.import_price[data_idx, :, t_safe], dtype=jnp.float32),
            p_exp=jnp.asarray(self.export_price[data_idx, :, t_safe], dtype=jnp.float32),
            init_soc=jnp.asarray(self.init_soc, dtype=jnp.float32),
            episode_length=self.episode_length,
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, data_idx: int = None) -> Tuple[Dict[str, chex.Array], State]:
        if data_idx is None:
            key, data_key = jax.random.split(key)
            data_idx = jax.random.randint(data_key, (), 0, self.data_size_eff)

        # Build initial state using init arrays computed in __init__
        data_idx = data_idx % self.data_size_eff  # Ensure within bounds
        state = self._build_state(
            data_idx=data_idx,
            t=0,
            step_count=0,
            soc=self.init_soc,
            sub_power=0.0,
        )
        return self.get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: Dict[str, chex.Array],
        reset_state: Optional[State] = None,
    ) -> Tuple[Dict[str, chex.Array], State, Dict[str, float], Dict[str, bool], Dict]:
        key, key_reset = jax.random.split(key)
        obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)

        if reset_state is None:
            obs_re, states_re = self.reset(key_reset, state.data_idx)
        else:
            states_re = reset_state
            obs_re = self.get_obs(states_re)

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
        del key
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)

        v_step_bat = jax.vmap(BlockBattery.step, in_axes=(0, None, None, 0))
        res_bat = v_step_bat(
            self.batched_batteries,
            state,
            raw_action_batch,
            self.bat_indices,
        )

        next_soc = res_bat.next_phys_state
        agent_rewards = res_bat.reward
        agent_net_import = res_bat.net_load_contrib

        net_res = self.network.step(state, agent_net_import)
        substation_net_import, substation_penalty, substation_reverse_penalty = net_res.next_phys_state

        imp_w = jax.nn.softmax(agent_net_import / (self.max_power + 1e-6) * self.softmax_scale)
        exp_w = jax.nn.softmax(-agent_net_import / (self.max_power + 1e-6) * self.softmax_scale)
        total_rewards = agent_rewards - substation_penalty * imp_w - substation_reverse_penalty * exp_w

        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            sub_power=substation_net_import,
        )

        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        rewards = {a: total_rewards[i] for i, a in enumerate(self.agents)}
        return self.get_obs(next_state), next_state, rewards, dones, {}

    def get_obs(self, state: State) -> Dict[str, chex.Array]:
        @partial(jax.vmap, in_axes=(0, None))
        def _get_obs(aidx: int, st: State):
            t_safe = jnp.minimum(st.t, self.episode_length - 1)
            return jnp.array([
                st.t / self.episode_length,
                st.soc[aidx] / (self.battery_capacity[aidx] + 1e-6),
                (self.demand_profile[st.data_idx, aidx, t_safe] - self.solar_profile[st.data_idx, aidx, t_safe]) / (self.max_power[aidx] + 1e-6),
                self.import_price[st.data_idx, aidx, t_safe],
                self.export_price[st.data_idx, aidx, t_safe],
            ], dtype=jnp.float32)

        obs = _get_obs(jnp.arange(self.num_agents), state)
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

    def scaleback_action(self, actions: Dict[str, chex.Array]) -> chex.Array:
        """
        Decodes raw actions -> physical power (kW), aligned with DistNetEnv utility.
        """
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        v_fn = jax.vmap(BlockBattery.decode_action, in_axes=(0, 0))
        return v_fn(self.batched_batteries, raw_action_batch)

    def _plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, data_idx, save_path=None):
        timesteps = onp.arange(soc_hist.shape[-1])
        T = len(timesteps)
        n_agents = soc_hist.shape[0]

        matplotlib.rcParams.update({'font.size': 16})
        fig, axes = plt.subplots(5, n_agents, figsize=(5 * n_agents, 12), sharex=True, squeeze=False)

        for aidx in range(n_agents):
            agent_name = self.agents[aidx]

            ax = axes[0, aidx]
            ax.plot(timesteps, self.import_price[data_idx, aidx, :T], label="Import Price")
            ax.plot(timesteps, self.export_price[data_idx, aidx, :T], label="Export Price")
            ax.set_title(agent_name)
            if aidx == 0:
                ax.set_ylabel("Price (£/kWh)")
                ax.legend()
            ax.grid(True)

            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[aidx, :T], label="Solar")
            ax.plot(timesteps, demand_hist[aidx, :T], label="Demand")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            ax = axes[2, aidx]
            ax.step(timesteps, soc_hist[aidx, :], where="post", label="SoC")
            ax.axhline(self.battery_capacity[aidx], color='r', linestyle='--', label="Max SoC")
            ax.axhline(0, color='g', linestyle='--', label="Min SoC")
            if aidx == 0:
                ax.set_ylabel("SoC (kWh)")
                ax.legend()
            ax.grid(True)

            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            ax.axhline(self.max_power[aidx], color='r', linestyle='--', label="Max Power")
            ax.axhline(-self.max_power[aidx], color='g', linestyle='--', label="Min Power")
            if aidx == 0:
                ax.set_ylabel("Power (kW)")
                ax.legend()
            ax.grid(True)

            ax = axes[4, aidx]
            ax.step(timesteps, reward_hist[aidx, :T], where="post", label="Reward")
            if aidx == 0:
                ax.set_ylabel("Reward (£)")
            ax.grid(True)

        bottom_row = list(axes[-1, :])
        for ax in bottom_row:
            if ax in fig.axes:
                fig.delaxes(ax)

        gs = axes[0, 0].get_gridspec()
        ax_big = fig.add_subplot(gs[-1, :])
        ax_big.plot(timesteps, substation_power_hist[:T], label="Substation Net Import")
        ax_big.axhline(self.substation_cap, linestyle='--', label="Substation Cap")
        ax_big.axhline(-self.substation_cap_reverse, linestyle='--', label="Substation Reverse Cap")
        ax_big.set_xlabel("Time step")
        ax_big.set_ylabel("Substation Net Import (kW)")
        ax_big.grid(True)
        ax_big.legend()

        plt.tight_layout()
        if save_path is None:
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env_network_rollout.png")
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        else:
            plt.savefig(save_path)
            print(f"\nPlot saved to {save_path}")
        plt.show()


def plot_main():
    key = jax.random.PRNGKey(42)

    env = HEMS(num_agents=3, dt=0.5, mode="test", action_type="continuous")

    key, reset_key = jax.random.split(key)
    obs, state = env.reset(reset_key, data_idx=2)

    soc_hist = []
    power_hist = []
    reward_hist = []
    solar_hist = []
    demand_hist = []
    substation_power_hist = []

    print("Running simulation with random actions for Plotting...")
    for i in range(env.episode_length):
        soc_hist.append(state.soc)
        solar_hist.append(env.solar_profile[state.data_idx, :, state.t])
        demand_hist.append(env.demand_profile[state.data_idx, :, state.t])
        substation_power_hist.append(state.substation_power)

        key, key_act = jax.random.split(key)
        key_act = jax.random.split(key_act, env.num_agents)
        actions = {
            agent_id: env.action_space(agent_id).sample(key_act[j])
            for j, agent_id in enumerate(env.agents)
        }

        commanded_power = env.scaleback_action(actions)
        power_hist.append(commanded_power[..., 0])

        key, step_key = jax.random.split(key)
        obs, state, rew, dones, _ = env.step_env(step_key, state, actions)

        reward_hist.append(jnp.array([rew[agent_id] for agent_id in env.agents]))

        if i % 20 == 0:
            print(f"Step {state.t}/{env.episode_length}...")

        if dones["__all__"]:
            break

    print("Simulation finished.")

    soc_hist = jnp.vstack(soc_hist).T
    power_hist = jnp.vstack(power_hist).T
    reward_hist = jnp.vstack(reward_hist).T
    solar_hist = jnp.vstack(solar_hist).T
    demand_hist = jnp.vstack(demand_hist).T
    substation_power_hist = jnp.array(substation_power_hist)

    d_idx = int(state.data_idx)
    env._plot_rollout(
        soc_hist,
        power_hist,
        reward_hist,
        solar_hist,
        demand_hist,
        substation_power_hist,
        data_idx=d_idx,
    )


if __name__ == "__main__":
    plot_main()
