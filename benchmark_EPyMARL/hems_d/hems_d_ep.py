# hems_d_ep.py — Discrete-action HEMS env for EPyMARL (5 actions: -pmax, -0.5pmax, 0, 0.5pmax, pmax)
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register

# -------- helpers for per-agent discrete spaces (Gymnasium-compatible & testing-friendly) --------
class _PerAgentDiscreteWrapper:
    """Wrapper that provides sample(rng) for testing convenience (returns int)."""
    def __init__(self, disc: spaces.Discrete):
        self._disc = disc
        self.n = disc.n
    def sample(self, rng):
        return int(rng.randint(0, self.n))

class _MADiscreteTuple(spaces.Tuple):
    """Tuple of per-agent Discrete spaces; also supports env.action_space('agent_i')."""
    def __init__(self, env, n_actions: int):
        discs = [spaces.Discrete(n_actions) for _ in range(env.num_agents)]
        super().__init__(tuple(discs))
    def __call__(self, agent):
        if isinstance(agent, str) and agent.startswith("agent_"):
            idx = int(agent.split("_", 1)[1])
        else:
            idx = int(agent)
        return _PerAgentDiscreteWrapper(self.spaces[idx])

@dataclass
class State:
    t: int
    soc: np.ndarray               # (n_agents,)
    substation_power: float

class SimpleHEMS_d(gym.Env):
    metadata = {"render_modes": []}

    # 5 discrete actions mapped to these multipliers of max_power
    ACTION_MULTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

    def __init__(
        self,
        num_agents: int,
        hours: float = 24.0,
        battery_capacity: float = 10.0,
        init_soc_prop: float = 0.5,
        charge_eff: float = 0.95,
        discharge_eff: float = 0.95,
        max_power: float = 3.0,
        substation_cap_prop: float = 0.3,
        substation_cap_reverse_cap_prop: float = 1.0,
        dt: float = 1.0,
        seed: Optional[int] = None,
        # recording options for evaluation
        record: bool = False,
        record_path: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.rng = np.random.RandomState(seed if (seed is not None) else None)

        self.num_agents = int(num_agents)
        self.n_agents = self.num_agents              # EPyMARL expects this
        self.hours = float(hours)
        self.dt = float(dt)
        self.episode_length = int(round(self.hours / self.dt))
        self.episode_limit = self.episode_length     # EPyMARL often reads this

        self.battery_capacity = float(battery_capacity)
        self.init_soc = float(init_soc_prop) * self.battery_capacity
        self.charge_eff = float(charge_eff)
        self.discharge_eff = float(discharge_eff)
        self.max_power = float(max_power)

        # profiles
        self.import_price, self.export_price = self._generate_price_profile()
        self.solar_profile = self._generate_solar_profile()
        self.demand_profile = self._generate_demand_profile(self.import_price)

        # substation
        net_peak = (self.demand_profile.sum(axis=0) - self.solar_profile.sum(axis=0)).max()
        self.substation_cap = float(substation_cap_prop) * (self.battery_capacity + net_peak)
        self.substation_cap_reverse = float(substation_cap_reverse_cap_prop) * self.substation_cap

        # penalties
        self.overflow_penalty_coeff = float(self.import_price.max() * 10.0)
        self.soc_end_penalty_coeff = float(self.import_price.max() * 3.0)
        self.soc_t_penalty_coeff = float(self.import_price.max() * 0.0)

        # spaces (per-agent Tuple; EPyMARL-friendly; Gymnasium-compatible)
        self.observation_space = spaces.Tuple(
            [spaces.Box(low=-np.inf, high=np.inf, shape=(self.get_obs_size(),), dtype=np.float32)
             for _ in range(self.num_agents)]
        )
        # 5 discrete actions per agent
        self.n_actions = 5
        self.action_space = _MADiscreteTuple(self, self.n_actions)  # Tuple of Discrete(5)

        # state/record
        self.state: Optional[State] = None
        self._record = bool(record)
        self._record_path = record_path
        self._reset_record_buffers()

    # ---------- EPyMARL/Gymnasium API (MANDATORY) ----------
    def get_obs(self) -> list[np.ndarray]:
        """Returns a list of observations for each agent."""
        t_safe = min(self.state.t, self.episode_length - 1)
        obs = np.zeros((self.num_agents, self.get_obs_size()), dtype=np.float32)
        obs[:, 0] = self.state.t / float(self.episode_length)
        obs[:, 1] = self.state.soc / self.battery_capacity
        obs[:, 2] = (self.demand_profile[:, t_safe] - self.solar_profile[:, t_safe]) / self.max_power
        obs[:, 3] = self.import_price[t_safe]
        obs[:, 4] = self.export_price[t_safe]
        # per-agent list for gymnasium
        return [obs[i] for i in range(self.num_agents)]

    def get_obs_size(self) -> int:
        """Returns the size of the observation vector for a single agent."""
        return 5

    def get_state(self) -> np.ndarray:
        """
        Returns the global state of the environment.
        Concatenates all agent observations along with the substation power.
        """
        t_safe = min(self.state.t, self.episode_length - 1)
        
        time_step_norm = self.state.t / float(self.episode_length)
        all_soc_norm = self.state.soc / self.battery_capacity
        all_net_demand_norm = (self.demand_profile[:, t_safe] - self.solar_profile[:, t_safe]) / self.max_power
        
        state = np.concatenate([
            [time_step_norm],
            all_soc_norm,
            all_net_demand_norm,
            [self.import_price[t_safe]],
            [self.export_price[t_safe]],
            [self.state.substation_power / self.substation_cap]
        ]).astype(np.float32)
        
        return state

    def get_state_size(self) -> int:
        """Returns the size of the global state vector."""
        # 1 (time) + n_agents (soc) + n_agents (net_demand) + 1 (import_price) + 1 (export_price) + 1 (substation_power)
        return 1 + self.num_agents * 2 + 3

    def get_avail_actions(self) -> list[np.ndarray]:
        """Returns a list of available actions for each agent."""
        avail_actions = []
        for _ in range(self.num_agents):
            avail_actions.append(np.ones(self.n_actions, dtype=np.int8))
        return avail_actions

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[tuple, dict]:
        if seed is not None:
            self.rng = np.random.RandomState(seed)
        self.state = State(
            t=0,
            soc=np.full((self.num_agents,), self.init_soc, dtype=np.float32),
            substation_power=0.0,
        )
        self._reset_record_buffers()
        return tuple(self.get_obs()), {}

    def step(self, actions: tuple) -> Tuple[tuple, np.ndarray, bool, bool, dict]:
        # actions can be: list/tuple of ints, ndarray shape (n_agents,) or (n_agents,1)
        a = np.asarray(actions, dtype=np.int64).reshape(self.num_agents, -1).squeeze(-1)
        power_cmd = self._indices_to_power(a)  # shape (n_agents,)

        pos_mask = (power_cmd >= 0.0).astype(np.float32)
        neg_mask = 1.0 - pos_mask
        energy_delta = power_cmd * self.dt * (self.charge_eff * pos_mask + (1.0 / self.discharge_eff) * (neg_mask))

        new_soc_action = self.state.soc + energy_delta
        new_soc = np.clip(new_soc_action, 0.0, self.battery_capacity)
        actual_power = (new_soc - self.state.soc) / self.dt * ((1.0 / self.charge_eff) * pos_mask + self.discharge_eff * (neg_mask))

        terminated = (self.state.t >= self.episode_length - 1)

        demand = self.demand_profile[:, self.state.t]
        solar = self.solar_profile[:, self.state.t]
        net_import = demand - solar + actual_power

        imports = np.maximum(net_import, 0.0)
        exports = -np.minimum(net_import, 0.0)
        cost = (imports * self.import_price[self.state.t] - exports * self.export_price[self.state.t]) * self.dt
        reward = -cost

        soc_penalty_t = -(np.maximum(0.0, new_soc_action - self.battery_capacity) + np.maximum(0.0, -new_soc_action)) * self.soc_t_penalty_coeff
        reward = reward + soc_penalty_t

        if terminated:
            reward = reward + np.minimum(0.0, new_soc - self.init_soc) * self.soc_end_penalty_coeff

        substation_net_import = float(np.sum(net_import, axis=0))
        over = max(0.0, substation_net_import - self.substation_cap)
        rev_over = max(0.0, -substation_net_import - self.substation_cap_reverse)

        softmax_scale = 10.0
        logits = net_import / max(self.max_power, 1e-6) * softmax_scale
        logits = logits - np.max(logits)
        w = np.exp(logits); w = w / (np.sum(w) + 1e-8)
        logits_r = -net_import / max(self.max_power, 1e-6) * softmax_scale
        logits_r = logits_r - np.max(logits_r)
        w_r = np.exp(logits_r); w_r = w_r / (np.sum(w_r) + 1e-8)
        reward = reward - over * self.overflow_penalty_coeff * w - rev_over * self.overflow_penalty_coeff * w_r

        # next state
        self.state = State(
            t=self.state.t + 1,
            soc=new_soc.astype(np.float32),
            substation_power=substation_net_import,
        )
        obs = self.get_obs()

        # record
        if self._record:
            self._soc_hist.append(self.state.soc.copy())
            self._solar_hist.append(solar.copy())
            self._demand_hist.append(demand.copy())
            self._substation_power_hist.append(substation_net_import)
            self._power_hist.append(power_cmd.copy())
            self._reward_hist.append(reward.copy())

        truncated = False
        info = {}

        if terminated and self._record and self._record_path:
            self.save_rollout()
            
        return tuple(obs), reward.astype(np.float32), terminated, truncated, info

    # ---------- helpers ----------
    @property
    def agents(self):
        return [f"agent_{i}" for i in range(self.num_agents)]

    def _reset_record_buffers(self):
        self._soc_hist: List[np.ndarray] = []
        self._power_hist: List[np.ndarray] = []
        self._reward_hist: List[np.ndarray] = []
        self._solar_hist: List[np.ndarray] = []
        self._demand_hist: List[np.ndarray] = []
        self._substation_power_hist: List[float] = []

    def _generate_price_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        base = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.6, 0.6,
                         0.9, 0.6, 0.6, 0.2, 0.2, 0.2, 0.2, 0.2,
                         0.6, 0.6, 0.9, 0.6, 0.6, 0.2, 0.2, 0.2], dtype=np.float32)
        rep = int(round(1.0 / self.dt))
        p = np.repeat(base, rep)
        return p, p / 2.0

    def _generate_solar_profile(self) -> np.ndarray:
        base = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1, 2,
                         3.5, 5, 7, 10, 11, 11.5, 11, 10,
                         7, 5, 3, 2, 1, 0.0, 0.0, 0.0], dtype=np.float32) / 3.0
        rep = int(round(1.0 / self.dt))
        prof = np.repeat(base, rep)
        return np.tile(prof[None, :], (self.num_agents, 1))

    def _generate_demand_profile(self, import_price: np.ndarray) -> np.ndarray:
        dem = (import_price * 4.0).astype(np.float32)
        return np.tile(dem[None, :], (self.num_agents, 1))
        
    def _indices_to_power(self, indices: np.ndarray) -> np.ndarray:
        mults = SimpleHEMS_d.ACTION_MULTS[indices]  # shape (n_agents,)
        return mults * self.max_power               # kW, signed
        
    def save_rollout(self):
        """Saves the recorded episode data to a file."""
        if not self._record_path:
            return
        os.makedirs(self._record_path, exist_ok=True)
        out = {
            "soc_hist": np.stack(self._soc_hist, axis=0) if self._soc_hist else np.zeros((0, self.num_agents), np.float32),
            "power_hist": np.stack(self._power_hist, axis=0) if self._power_hist else np.zeros((0, self.num_agents), np.float32),
            "reward_hist": np.stack(self._reward_hist, axis=0) if self._reward_hist else np.zeros((0, self.num_agents), np.float32),
            "solar_hist": np.stack(self._solar_hist, axis=0) if self._solar_hist else np.zeros((0, self.num_agents), np.float32),
            "demand_hist": np.stack(self._demand_hist, axis=0) if self._demand_hist else np.zeros((0, self.num_agents), np.float32),
            "substation_power_hist": np.asarray(self._substation_power_hist, dtype=np.float32),
            "battery_capacity": float(self.battery_capacity),
            "max_power": float(self.max_power),
            "substation_cap": float(self.substation_cap),
            "substation_cap_reverse": float(self.substation_cap_reverse),
            "import_price": self.import_price[:len(self._solar_hist)],
            "export_price": self.export_price[:len(self._solar_hist)],
        }
        np.savez(os.path.join(self._record_path, "rollout_episode0.npz"), **out)

    # ... (The rest of your helper methods like JAX wrappers and plotting can remain as they are) ...
    # ---------- JAX-like convenience ----------
    def reset_like_jax(self, seed: int = 0):
        obs_list, _ = self.reset(seed=seed)
        obs_arr = np.stack(obs_list, axis=0)  # (n_agents, obs_dim)
        return obs_arr, self.state

    def step_env(self, _step_key, state, actions: dict):
        # actions: {agent_i: idx (0..4)}  or {agent_i: array([idx])}
        idx = np.array([int(np.asarray(actions[a]).reshape(-1)[0]) for a in self.agents], dtype=np.int64)
        obs_list, rew_arr, terminated, truncated, info = self.step(idx)
        obs = np.stack(obs_list, axis=0)  # stacked for convenience
        rewards = {a: float(rew_arr[i]) for i, a in enumerate(self.agents)}
        dones = {a: bool(terminated or truncated) for a in self.agents}
        dones["__all__"] = bool(terminated or truncated)
        return obs, self.state, rewards, dones, info

    # ---------- Plot helpers ----------
    def plot_rollout(self, soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist, save_path="trained_policy_rollout_ep.png"):
        import numpy as _np
        import matplotlib.pyplot as plt
        
        # Convert lists of arrays to single numpy arrays if they aren't already
        soc_hist = _np.asarray(soc_hist); power_hist = _np.asarray(power_hist)
        reward_hist = _np.asarray(reward_hist); solar_hist = _np.asarray(solar_hist)
        demand_hist = _np.asarray(demand_hist); substation_power_hist = _np.asarray(substation_power_hist)

        T, n_agents = soc_hist.shape
        timesteps = _np.arange(T)

        fig, axes = plt.subplots(7, n_agents, figsize=(5 * n_agents, 16), sharex=True, squeeze=False)
        for aidx in range(n_agents):
            ax = axes[0, aidx]
            # --- FIX: Access class attributes via `self` ---
            ax.plot(timesteps, self.import_price[:T], label="Import Price")
            ax.plot(timesteps, self.export_price[:T], label="Export Price")
            if aidx == 0: ax.set_ylabel("Price (£/kWh)"); ax.legend()
            ax.grid(True)

            ax = axes[1, aidx]
            ax.plot(timesteps, solar_hist[:, aidx], label="Solar")
            ax.plot(timesteps, demand_hist[:, aidx], label="Demand")
            if aidx == 0: ax.set_ylabel("Power (kW)"); ax.legend()
            ax.grid(True)

            ax = axes[2, aidx]
            ax.step(timesteps, soc_hist[:, aidx], where="post", label="SoC")
            # --- FIX: Access class attributes via `self` ---
            ax.axhline(self.battery_capacity, linestyle="--", label="Max SoC")
            ax.axhline(0.0, linestyle="--", label="Min SoC")
            if aidx == 0: ax.set_ylabel("SoC (kWh)"); ax.legend()
            ax.grid(True)

            ax = axes[3, aidx]
            ax.step(timesteps, power_hist[:, aidx], where="post", label="Cmd Power")
            # --- FIX: Access class attributes via `self` ---
            ax.axhline(self.max_power, linestyle="--", label="Max Power")
            ax.axhline(-self.max_power, linestyle="--", label="Min Power")
            if aidx == 0: ax.set_ylabel("Power (kW)"); ax.legend()
            ax.grid(True)

            ax = axes[4, aidx]
            ax.step(timesteps, reward_hist[:, aidx], where="post", label="Reward")
            if aidx == 0: ax.set_ylabel("Reward (£)")
            ax.grid(True)

            ax = axes[5, aidx]
            ax.step(timesteps, _np.cumsum(_np.asarray(reward_hist[:, aidx])), where="post", label="Accum Reward")
            ax.set_xlabel("Time step")
            if aidx == 0: ax.set_ylabel("Accum Reward (£)")
            ax.grid(True)

        # bottom span: substation
        for ax in list(axes[-1, :]):
            if ax in fig.axes: fig.delaxes(ax)
        gs = axes[0, 0].get_gridspec()
        ax_big = fig.add_subplot(gs[-1, :])
        ax_big.plot(timesteps, substation_power_hist[:T], label="Substation Net Import")
        # --- FIX: Access class attributes via `self` ---
        ax_big.axhline(self.substation_cap, linestyle="--", label="Substation Cap")
        ax_big.axhline(-self.substation_cap_reverse, linestyle="--", label="Substation Reverse Cap")
        ax_big.set_xlabel("Time step")
        ax_big.set_ylabel("Substation Net Import (kW)")
        ax_big.grid(True)
        ax_big.legend()

        fig.suptitle("Agent Behaviours (Discrete Actions, NumPy/Gymnasium)", y=0.98)
        plt.tight_layout(rect=(0, 0, 1, 0.96))
        
        # Use the provided save_path argument
        final_save_path = save_path if save_path is not None else "trained_policy_rollout_ep.png"
        plt.savefig(final_save_path, dpi=150)
        print(f"Plot saved to {final_save_path}")

# Register with kwargs from env var (so we don't have to fight Sacred's strict config)
try:
    import json as _json, os as _os
    _kws = _json.loads(_os.environ.get("HEMS_ENV_KWARGS_JSON", "{}"))
except Exception:
    _kws = {}
try:
    # RENAMED for clarity
    register(id="HEMSDiscrete-v0", entry_point="hems_d_ep:SimpleHEMS_d", kwargs=_kws)
except Exception:
    pass

# --- Simple random rollout test with discrete actions (for parity) ---
def plot_main():
    import numpy as np
    print("Running simulation with random actions (Discrete)...")
    num_agents = 3
    # Use the new ID from gymnasium registry
    env = gym.make("HEMSDiscrete-v0", num_agents=num_agents, dt=0.5)

    rng = np.random.RandomState(0)
    # Using the standard gymnasium reset
    obs, info = env.reset(seed=int(rng.randint(0, 1_000_000)))

    # Use .unwrapped to access the attributes of your original SimpleHEMS_d class
    unwrapped_env = env.unwrapped
    episode_limit = unwrapped_env.episode_limit
    n_agents = unwrapped_env.n_agents

    # --- RE-ADD DATA COLLECTION LISTS ---
    soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist = [], [], [], [], [], []

    for i in range(episode_limit):
        # --- RECORD DATA AT EACH STEP ---
        # Get state info from the unwrapped env before the step
        current_state = unwrapped_env.state
        soc_hist.append(current_state.soc.copy())
        # The t-th profile data is needed for the t-th state
        t_safe = min(current_state.t, episode_limit - 1)
        solar_hist.append(unwrapped_env.solar_profile[:, t_safe].copy())
        demand_hist.append(unwrapped_env.demand_profile[:, t_safe].copy())
        substation_power_hist.append(current_state.substation_power)

        # Get available actions for each agent from the wrapped env
        avail_actions = unwrapped_env.get_avail_actions()
        actions = []
        for agent_idx in range(n_agents):
            # Simple random choice from available actions
            action_indices = np.where(avail_actions[agent_idx] == 1)[0]
            action_idx = rng.choice(action_indices)
            actions.append(action_idx)
        
        # We need to record the commanded power for this step
        commanded_power = unwrapped_env._indices_to_power(np.array(actions, dtype=np.int64))
        power_hist.append(commanded_power)

        # Step the environment
        obs, reward, terminated, truncated, info = env.step(tuple(actions))
        
        # Record the rewards received after the step
        reward_hist.append(reward.copy()) # reward is already a numpy array

        if (i+1) % 10 == 0:
            print(f"Step {i+1}/{episode_limit}...")
        if terminated or truncated:
            print("Episode finished.")
            break
            
    # --- RE-ADD PLOTTING CALL ---
    print("Simulation finished. Generating plot...")
    # Convert lists of arrays into single large numpy arrays for plotting
    soc_hist = np.vstack(soc_hist)
    power_hist = np.vstack(power_hist)
    reward_hist = np.vstack(reward_hist)
    solar_hist = np.vstack(solar_hist)
    demand_hist = np.vstack(demand_hist)
    substation_power_hist = np.asarray(substation_power_hist, dtype=np.float32)

    # Call the plot function from the unwrapped environment instance
    unwrapped_env.plot_rollout(
        soc_hist, power_hist, reward_hist, solar_hist, demand_hist, substation_power_hist,
        save_path="random_rollout_plot.png"
    )

if __name__ == "__main__":
    plot_main()