import jax
import jax.numpy as jnp
import numpy as onp
import chex
from flax import struct
from typing import Any
from functools import partial
import matplotlib.pyplot as plt
import matplotlib
import os

from ..jaxmarl_util.spaces import Box
from .env_blocks import BlockBattery, BlockGen, BlockHeatPump, BlockNetworkSimple
from .env_base import SAGEflexBase
from .registry import register_env

@struct.dataclass
class EnvParams:
    """Contain all required hyperparameters"""
    # Network Constraints
    line_amp_limit: float = 300.0  
    v_min: float = 0.95
    v_max: float = 1.05
    
    # Global Rewards
    softmax_temperature: float = 5.0 # used for more/less aggressive reward sharing based on net load contribution
    capacity_scaler: float = 1.0
    substation_cap: float = 10.0
    substation_cap_reverse_cap: float = 8.0
    soc_t_penalty_coeff: float = 0.01
    soc_end_penalty_coeff: float = 0.5
    ramp_penalty_coeff: float = 1.0
    temp_t_penalty_coeff: float = 1.0


@struct.dataclass
class State:
    data_idx: int
    t: int
    step_count: int
    soc: chex.Array
    indoor_temp: chex.Array
    gen_p_prev: chex.Array
    outdoor_temp: chex.Array
    substation_power: chex.Array
    demand: chex.Array
    solar: chex.Array
    p_imp: chex.Array
    p_exp: chex.Array
    init_soc: chex.Array
    init_indoor_temp: chex.Array
    episode_length: int
    soc_t_penalty_coeff: chex.Array = 0.01
    soc_end_penalty_coeff: chex.Array = 0.5
    ramp_penalty_coeff: chex.Array = 1.0
    temp_t_penalty_coeff: chex.Array = 1.0
    overflow_penalty_coeff: float = 0.0


@register_env("HEMS-v0")
class HEMS(SAGEflexBase):
    """
    HEMS coordinator environment.

    - Inherits SAGEflexBase for common agent/data setup.
    - Uses BlockBattery for per-agent dynamics/reward.
    - Uses BlockNetworkSimple for aggregate active-power substation constraints.
    """

    def __init__(
        self,
        agent_configs: list[dict[str, Any]] | None = None,
        hours: int = 24,
        dt: float = 1.0,
        data_size: int = 30,
        test_prop: float = 0.2,
        mode: str = "train",
        network_seed: int = 42,
        action_type: str = "continuous",
        num_agents: int = 3,
        env_params: EnvParams | None = None
    ):
        self.env_params = env_params or EnvParams()
        self.profile_seed = int(network_seed)
        
        # Network config for base init_network()
        self.network_cls = BlockNetworkSimple
        self.network_kwargs: dict[str, float] = dict(
            substation_cap=self.env_params.substation_cap * self.env_params.capacity_scaler,
            substation_cap_reverse=self.env_params.substation_cap_reverse_cap * self.env_params.capacity_scaler,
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
            env_params=self.env_params,
        )

        # Build initial state arrays from device configs
        init_soc = jnp.zeros(self.num_agents, dtype=jnp.float32)
        init_indoor_temp = jnp.zeros(self.num_agents, dtype=jnp.float32)
        init_gen_p = jnp.zeros(self.num_agents, dtype=jnp.float32)

        if self.batched_batteries is not None:
            init_soc = init_soc.at[self.bat_indices].set(self.batched_batteries.end_soc_target)
        if self.batched_heat_pumps is not None:
            init_indoor_temp = init_indoor_temp.at[self.hp_indices].set(self.batched_heat_pumps.theta_r)
        if self.batched_gens is not None:
            init_gen_p = init_gen_p.at[self.gen_indices].set(self.batched_gens.p_min)

        self.init_soc = init_soc
        self.init_indoor_temp = init_indoor_temp
        self.init_gen_p = init_gen_p

        self.data_idx = -1

    def _init_action_state_space(self):
        self.action_spaces = {
            self.agents[i]: self.all_agent_instances[i].get_action_space()
            for i in range(self.num_agents)
        }
        self.observation_spaces = {a: Box(-jnp.inf, jnp.inf, (5,)) for a in self.agents}

    def _init_data_profiles(self, test_prop, mode):
        # self.import_price, self.export_price = self.generate_price_profile_simple()
        self.import_price, self.export_price = self.generate_price_profile_real()
        self.solar_profile = self.generate_solar_profile_simple()
        self.demand_profile = self.generate_demand_profile_simple(self.import_price)
        self.outdoor_temp_profile = self.generate_outdoor_temperature_profile_oxford()

        # Casting
        self.import_price = self.import_price.astype(jnp.float32)
        self.export_price = self.export_price.astype(jnp.float32)
        self.solar_profile = self.solar_profile.astype(jnp.float32)
        self.demand_profile = self.demand_profile.astype(jnp.float32)
        self.outdoor_temp_profile = self.outdoor_temp_profile.astype(jnp.float32)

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
        self.outdoor_temp_profile = self.outdoor_temp_profile[s]


    def _build_state(self, data_idx, t, step_count, soc, indoor_temp, gen_p, outdoor_temp, sub_power) -> State:
        t_safe = jnp.minimum(t, self.episode_length - 1)
        return State(
            data_idx=data_idx,
            t=t,
            step_count=step_count,
            soc=jnp.asarray(soc, dtype=jnp.float32),
            indoor_temp=jnp.asarray(indoor_temp, dtype=jnp.float32),
            gen_p_prev=jnp.asarray(gen_p, dtype=jnp.float32),
            outdoor_temp=jnp.asarray(outdoor_temp, dtype=jnp.float32),
            substation_power=jnp.asarray(sub_power, dtype=jnp.float32),
            demand=jnp.asarray(self.demand_profile[data_idx, :, t_safe], dtype=jnp.float32),
            solar=jnp.asarray(self.solar_profile[data_idx, :, t_safe], dtype=jnp.float32),
            p_imp=jnp.asarray(self.import_price[data_idx, :, t_safe], dtype=jnp.float32),
            p_exp=jnp.asarray(self.export_price[data_idx, :, t_safe], dtype=jnp.float32),
            init_soc=jnp.asarray(self.init_soc, dtype=jnp.float32),
            init_indoor_temp=jnp.asarray(self.init_indoor_temp, dtype=jnp.float32),
            episode_length=self.episode_length,
            soc_t_penalty_coeff=jnp.asarray(self.soc_t_penalty_coeff, dtype=jnp.float32),
            soc_end_penalty_coeff=jnp.asarray(self.soc_end_penalty_coeff, dtype=jnp.float32),
            ramp_penalty_coeff=jnp.asarray(self.ramp_penalty_coeff, dtype=jnp.float32),
            temp_t_penalty_coeff=jnp.asarray(self.temp_t_penalty_coeff, dtype=jnp.float32),
        )

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: chex.PRNGKey, data_idx: int = None) -> tuple[dict[str, chex.Array], State]:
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
            indoor_temp=self.init_indoor_temp,
            gen_p=self.init_gen_p,
            outdoor_temp=self.outdoor_temp_profile[data_idx, :, 0],
            sub_power=0.0,
        )
        return self.get_obs(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: chex.PRNGKey,
        state: State,
        actions: dict[str, chex.Array],
    ) -> tuple[dict[str, chex.Array], State, dict[str, float], dict[str, bool], dict[str, Any]]:
        del key
        raw_action_batch = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)

        next_soc = state.soc
        next_indoor_temp = state.indoor_temp
        next_gen_p = state.gen_p_prev
        agent_rewards = jnp.zeros(self.num_agents, dtype=jnp.float32)
        agent_net_load_contribs = jnp.zeros(self.num_agents, dtype=jnp.float32)

        # =====================================================================
        # Step Hierarchy 1. Agent Block Env Dynamics (Grouped Execution)
        # =====================================================================

        if self.batched_batteries is not None:
            v_step_bat = jax.vmap(BlockBattery.step, in_axes=(0, None, None, 0))
            res_bat = v_step_bat(
                self.batched_batteries,
                state,
                raw_action_batch,
                self.bat_indices,
            )
            next_soc = next_soc.at[self.bat_indices].set(res_bat.next_phys_state)
            agent_rewards = agent_rewards.at[self.bat_indices].set(res_bat.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[self.bat_indices].set(res_bat.net_load_contrib)

        if self.batched_heat_pumps is not None:
            v_step_hp = jax.vmap(BlockHeatPump.step, in_axes=(0, None, None, 0))
            res_hp = v_step_hp(
                self.batched_heat_pumps,
                state,
                raw_action_batch,
                self.hp_indices,
            )
            next_indoor_temp = next_indoor_temp.at[self.hp_indices].set(res_hp.next_phys_state)
            agent_rewards = agent_rewards.at[self.hp_indices].set(res_hp.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[self.hp_indices].set(res_hp.net_load_contrib)

        if self.batched_gens is not None:
            v_step_gen = jax.vmap(BlockGen.step, in_axes=(0, None, None, 0))
            res_gen = v_step_gen(
                self.batched_gens,
                state,
                raw_action_batch,
                self.gen_indices,
            )
            next_gen_p = next_gen_p.at[self.gen_indices].set(res_gen.next_phys_state)
            agent_rewards = agent_rewards.at[self.gen_indices].set(res_gen.reward)
            agent_net_load_contribs = agent_net_load_contribs.at[self.gen_indices].set(res_gen.net_load_contrib)

        # =====================================================================
        # Step Hierarchy 2. Network Block Dynamics
        # =====================================================================

        res_network = self.network.step(state, agent_net_load_contribs)
        substation_net_import, substation_penalty, substation_reverse_penalty = res_network.next_phys_state

        # =====================================================================
        # Global Reward Sharing & Finalize
        # =====================================================================
        # we do not use the reward directly from the network block, but we use the penalties to compute a more informative global reward that is shared based on each agent's net load contribution (softmax weighting), because here the sign matters a lot.

        imp_w = jax.nn.softmax(agent_net_load_contribs / (self.max_power_list + 1e-6) * self.env_params.softmax_temperature)
        exp_w = jax.nn.softmax(-agent_net_load_contribs / (self.max_power_list + 1e-6) * self.env_params.softmax_temperature)
        total_rewards = agent_rewards - substation_penalty * imp_w - substation_reverse_penalty * exp_w

        next_state = self._build_state(
            data_idx=state.data_idx,
            t=state.t + 1,
            step_count=state.step_count + 1,
            soc=next_soc,
            indoor_temp=next_indoor_temp,
            gen_p=next_gen_p,
            outdoor_temp=self.outdoor_temp_profile[state.data_idx, :, jnp.minimum(state.t + 1, self.episode_length - 1)],
            sub_power=substation_net_import,
        )

        done = next_state.t >= self.episode_length
        dones = {a: done for a in self.agents}
        dones["__all__"] = done
        rewards = {a: total_rewards[i] for i, a in enumerate(self.agents)}
        return self.get_obs(next_state), next_state, rewards, dones, {}

    def get_obs(self, state: State) -> dict[str, chex.Array]:
        t_safe = jnp.minimum(state.t, self.episode_length - 1)
        curr_demand = self.demand_profile[state.data_idx, :, t_safe]
        curr_solar = self.solar_profile[state.data_idx, :, t_safe]

        norm_resource = jnp.zeros(self.num_agents, dtype=jnp.float32)
        caps = self.capacity_list + 1e-6
        pmaxs = self.max_power_list + 1e-6

        if self.batched_batteries is not None:
            b_idx = self.bat_indices
            norm_resource = norm_resource.at[b_idx].set(state.soc[b_idx] / caps[b_idx])

        if self.batched_heat_pumps is not None:
            h_idx = self.hp_indices
            temp_dev = (state.indoor_temp[h_idx] - self.hp_setpoint_list[h_idx]) / (self.hp_deadband_list[h_idx] + 1e-6)
            norm_resource = norm_resource.at[h_idx].set(temp_dev)

        if self.batched_gens is not None:
            g_idx = self.gen_indices
            norm_resource = norm_resource.at[g_idx].set(state.gen_p_prev[g_idx] / pmaxs[g_idx])

        @partial(jax.vmap, in_axes=(0, 0, 0, 0, 0))
        def _build_obs_vec(res_norm, dem, sol, max_p, idx):
            t_norm = state.t / self.episode_length
            net_forecast = (dem - sol) / (max_p + 1e-6)
            p_imp = self.import_price[state.data_idx, idx, t_safe]
            p_exp = self.export_price[state.data_idx, idx, t_safe]
            return jnp.array([t_norm, res_norm, net_forecast, p_imp, p_exp], dtype=jnp.float32)

        obs = _build_obs_vec(
            norm_resource,
            curr_demand,
            curr_solar,
            self.max_power_list,
            jnp.arange(self.num_agents),
        )
        return {agent: obs[i] for i, agent in enumerate(self.agents)}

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
            ax.axhline(self.capacity_list[aidx], color='r', linestyle='--', label="Max SoC")
            ax.axhline(0, color='g', linestyle='--', label="Min SoC")
            if aidx == 0:
                ax.set_ylabel("SoC (kWh)")
                ax.legend()
            ax.grid(True)

            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[aidx, :], where="post", label="Cmd Power")
            ax.axhline(self.max_power_list[aidx], color='r', linestyle='--', label="Max Power")
            ax.axhline(-self.max_power_list[aidx], color='g', linestyle='--', label="Min Power")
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
        ax_big.axhline(self.network.substation_cap, linestyle='--', label="Substation Cap")
        ax_big.axhline(-self.network.substation_cap_reverse, linestyle='--', label="Substation Reverse Cap")
        ax_big.set_xlabel("Time step")
        ax_big.set_ylabel("Substation Net Import (kW)")
        ax_big.grid(True)
        ax_big.legend()

        plt.tight_layout()
        if save_path is None:
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "env_network_rollout.png")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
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
