"""
Discrete-action HEMS environment for EPyMARL (gymma interface).

Design:
  - 3 agents, one battery per home
  - 5 discrete actions per agent: {-1, -0.5, 0, 0.5, 1.0} × max_power
  - obs_dim = 8 per agent (matches SAGEflex per-device feature layout)
  - Uses the canonical SAGEflex manifest-backed CSV example
  - Reward: -(normalised_cost + constraint_penalties) / 1000
  - gymma/Gymnasium compatible: action_space = Tuple[Discrete(5) × 3]

Obs features (same order as SAGEflex distnet_env.get_obs per device):
  [0] t_norm          normalised time step  (0→1 over episode)
  [1] soc_norm        soc / capacity
  [2] net_demand_norm (demand - solar) normalised to [0,1]
  [3] price_imp_norm  import price normalised
  [4] price_exp_norm  export price normalised
  [5] outdoor_temp_norm
  [6] urgency         end-SoC target gap scaled by remaining time
  [7] v_local         0 (HEMS uses simple substation, no bus-voltage obs)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from gymnasium.envs.registration import register

from fleet_configs import (
    BENCHMARK_CONSTRAINT_PENALTY,
    DEMAND_PEAK_POWER_KW as CANONICAL_DEMAND_PEAK_POWER_KW,
    HEMS_BATTERIES,
    HEMS_REVERSE_SUBSTATION_CAP_KW,
    HEMS_SUBSTATION_CAP_KW,
    SOLAR_PEAK_POWER_KW as CANONICAL_SOLAR_PEAK_POWER_KW,
)

# ---------------------------------------------------------------------------
# Battery parameters (from conf/hems/ippo.py)
# ---------------------------------------------------------------------------
_BAT = [dict(battery) for battery in HEMS_BATTERIES]
MEAN_POWER_SCALE = float(np.mean([b["max_power"] for b in _BAT]))

CHARGE_EFF   = DISCHARGE_EFF = 0.95
DEG_COST_COEFF = 0.005
SUBSTATION_CAP = HEMS_SUBSTATION_CAP_KW
SUBSTATION_CAP_REVERSE = HEMS_REVERSE_SUBSTATION_CAP_KW
DT             = 0.25    # hours per step
EPISODE_LENGTH = 96      # steps per episode (24 h / 0.25 h)
SHARED_PROFILE_ID = "profile_0"
NUM_SHARED_EPISODES = 8
NUM_TRAIN_EPISODES = 6
DATA_SPLIT_SEED = 42
DEMAND_PEAK_POWER_KW = np.float32(CANONICAL_DEMAND_PEAK_POWER_KW)
SOLAR_PEAK_POWER_KW = np.float32(CANONICAL_SOLAR_PEAK_POWER_KW)

# Action → power fraction mapping
ACTION_MULTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

# Constraint penalty coefficients (from conf/hems/ippo.py)
_CC = {
    "soc_step": BENCHMARK_CONSTRAINT_PENALTY,
    "soc_end": BENCHMARK_CONSTRAINT_PENALTY,
    "substation": BENCHMARK_CONSTRAINT_PENALTY,
}

OBS_DIM = 8
N_ACTIONS = 5

# ---------------------------------------------------------------------------
# Data loading helpers (same canonical CSV dataset as SAGEflex)
# ---------------------------------------------------------------------------


def _shared_episode_signals(
    path: Path,
    id_column: str,
    value_columns: tuple[str, ...],
) -> dict[str, np.ndarray]:
    """Read ``profile_0`` signals as float32 arrays shaped ``(8, 96)``."""
    frame = pd.read_csv(path, usecols=("time_idx", id_column, *value_columns))
    source_rows = frame.loc[
        frame[id_column].astype(str) == SHARED_PROFILE_ID
    ].sort_values("time_idx")
    timeline = source_rows["time_idx"].to_numpy(dtype=np.int64)
    expected_timeline = np.arange(
        NUM_SHARED_EPISODES * EPISODE_LENGTH,
        dtype=np.int64,
    )
    if not np.array_equal(timeline, expected_timeline):
        raise ValueError(
            f"{path} must contain the canonical {SHARED_PROFILE_ID!r} "
            f"timeline 0..{expected_timeline[-1]}."
        )
    return {
        column: source_rows[column]
        .to_numpy(dtype=np.float32)
        .reshape(NUM_SHARED_EPISODES, EPISODE_LENGTH)
        for column in value_columns
    }


def _broadcast_shared_profile(values: np.ndarray, n_agents: int) -> np.ndarray:
    """Broadcast float32 ``(8, 96)`` profiles to read-only ``(8, A, 96)``."""
    return np.broadcast_to(
        values[:, None, :],
        (NUM_SHARED_EPISODES, n_agents, EPISODE_LENGTH),
    )


def _load_all_profiles(
    data_dir: Path,
    n_agents: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    agent_signals = _shared_episode_signals(
        data_dir / "agent.csv",
        "agent_id",
        ("import_price__GBP_per_kWh", "export_price__GBP_per_kWh"),
    )
    import_price = _broadcast_shared_profile(
        agent_signals["import_price__GBP_per_kWh"], n_agents
    )
    export_price = _broadcast_shared_profile(
        agent_signals["export_price__GBP_per_kWh"], n_agents
    )
    demand_signal = _shared_episode_signals(
        data_dir / "demand.csv",
        "device_id",
        ("demand__unitless",),
    )["demand__unitless"]
    solar_signal = _shared_episode_signals(
        data_dir / "solar.csv",
        "device_id",
        ("solar__unitless",),
    )["solar__unitless"]
    demand = (
        _broadcast_shared_profile(demand_signal, n_agents)
        * DEMAND_PEAK_POWER_KW
    )
    solar = (
        _broadcast_shared_profile(solar_signal, n_agents)
        * SOLAR_PEAK_POWER_KW
    )
    # Battery-only configs have no heat-pump profile, so this observation leaf
    # is zero in SAGEflex for every controllable device.
    outdoor_temp = np.zeros(
        (NUM_SHARED_EPISODES, n_agents, EPISODE_LENGTH),
        dtype=np.float32,
    )

    return tuple(
        values.astype(np.float32, copy=False)
        for values in (import_price, export_price, solar, demand, outdoor_temp)
    )


# ---------------------------------------------------------------------------
# Gymnasium env
# ---------------------------------------------------------------------------

class HEMSBatteryEnv(gym.Env):
    """
    3-home HEMS with one battery per home, discrete actions.
    Compatible with EPyMARL's gymma wrapper.
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        data_dir: str | None = None,
        n_agents: int = 3,
        seed: int = 42,
        mode: str = "train",
        bat_params: list | None = None,
        substation_cap: float = SUBSTATION_CAP,
        substation_cap_reverse: float = SUBSTATION_CAP_REVERSE,
        perturb_init: bool = True,
    ):
        super().__init__()

        self.n_agents = n_agents
        self.n_actions = N_ACTIONS
        self.episode_limit = EPISODE_LENGTH

        # battery params
        bat = bat_params if bat_params is not None else _BAT[:n_agents]
        self.bat_cap     = np.array([b["capacity"]       for b in bat], np.float32)
        self.bat_pmax    = np.array([b["max_power"]      for b in bat], np.float32)
        self.bat_esoc    = np.array([b["end_soc_target"] for b in bat], np.float32)
        self.mean_power_scale = max(float(np.mean(self.bat_pmax)), 1e-6)
        self.perturb_init = perturb_init

        self.substation_cap         = substation_cap
        self.substation_cap_reverse = substation_cap_reverse

        # spaces
        self.observation_space = spaces.Tuple(
            [spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
             for _ in range(n_agents)]
        )
        self.action_space = spaces.Tuple(
            [spaces.Discrete(N_ACTIONS) for _ in range(n_agents)]
        )

        # data
        if data_dir is None:
            data_dir = os.environ.get("HEMS_DATA_DIR", "")
        if not data_dir:
            raise ValueError("data_dir or HEMS_DATA_DIR must name the canonical dataset.")
        self._data_dir = Path(data_dir)

        self._load_data(mode)

        # internal state
        self._t = 0
        self._soc = np.zeros(n_agents, np.float32)
        self._episode_idx = 0
        self._rng = np.random.default_rng(seed)

    def _load_data(self, mode: str):
        if not self._data_dir.is_dir():
            raise FileNotFoundError(f"Canonical dataset does not exist: {self._data_dir}")
        imp, exp, solar, demand, temp = _load_all_profiles(
            self._data_dir, self.n_agents
        )
        episode_ids = np.arange(NUM_SHARED_EPISODES, dtype=np.int32)
        np.random.default_rng(DATA_SPLIT_SEED).shuffle(episode_ids)
        train_ids = episode_ids[:NUM_TRAIN_EPISODES]
        test_ids = episode_ids[NUM_TRAIN_EPISODES:]
        if mode == "train":
            self._source_episode_ids = train_ids
        elif mode == "test":
            self._source_episode_ids = test_ids
        else:
            raise ValueError("mode must be exactly 'train' or 'test'.")

        self.import_price = imp[self._source_episode_ids]
        self.export_price = exp[self._source_episode_ids]
        self.solar = solar[self._source_episode_ids]
        self.demand = demand[self._source_episode_ids]
        self.outdoor_temp = temp[self._source_episode_ids]

        tr_data = imp[train_ids]
        self._imp_min = tr_data.min()
        self._imp_max = tr_data.max()
        exp_tr = exp[train_ids]
        self._exp_min = exp_tr.min()
        self._exp_max = exp_tr.max()
        nd_tr = demand[train_ids] - solar[train_ids]
        self._nd_min = nd_tr.min(axis=(0, 2))   # (n_agents,)
        self._nd_max = nd_tr.max(axis=(0, 2))
        tmp_tr = temp[train_ids]
        self._tmp_min = tmp_tr.min()
        self._tmp_max = tmp_tr.max()

        self._n_episodes = len(self.import_price)

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._t = 0
        self._soc = self.bat_esoc.copy()
        if self.perturb_init:
            # Match SAGEflex reset: target SoC plus a clipped random offset.
            # SAGEflex uses uniform(-0.5, 0.8) * capacity * 0.5 for batteries.
            offset = self._rng.uniform(-0.5, 0.8, size=self.n_agents).astype(np.float32)
            self._soc = np.clip(
                self._soc + offset * self.bat_cap * 0.5,
                0.0,
                self.bat_cap,
            ).astype(np.float32)

        idx = int(self._rng.integers(0, self._n_episodes))
        self._episode_idx = idx
        self._ep_imp = self.import_price[idx]  # float32 (A, 96)
        self._ep_exp = self.export_price[idx]
        self._ep_solar = self.solar[idx]
        self._ep_demand = self.demand[idx]
        self._ep_temp = self.outdoor_temp[idx]

        return self._get_obs_list(), {}

    def _get_obs_list(self):
        t = min(self._t, self.episode_limit - 1)   # clamp after episode end
        ep_len = self.episode_limit
        t_norm = np.float32(t / ep_len)

        imp_range = max(self._imp_max - self._imp_min, 1e-5)
        exp_range = max(self._exp_max - self._exp_min, 1e-5)
        tmp_range = max(self._tmp_max - self._tmp_min, 1e-5)
        nd_range = np.maximum(self._nd_max - self._nd_min, 1e-5)

        obs_list = []
        for i in range(self.n_agents):
            soc_norm = self._soc[i] / (self.bat_cap[i] + 1e-8)
            net_d = self._ep_demand[i, t] - self._ep_solar[i, t]
            nd_norm = (net_d - self._nd_min[i]) / nd_range[i]
            imp_norm = (self._ep_imp[i, t] - self._imp_min) / imp_range
            exp_norm = (self._ep_exp[i, t] - self._exp_min) / exp_range
            tmp_norm = (self._ep_temp[i, t] - self._tmp_min) / tmp_range
            remaining_steps = max(1.0, float(self.episode_limit - t)) / self.episode_limit
            urgency = (
                (self.bat_esoc[i] - self._soc[i])
                / remaining_steps
                / max(float(self.bat_cap[i]) / 2.0, 1e-6)
            )
            obs = np.array(
                [t_norm, soc_norm, nd_norm, imp_norm, exp_norm, tmp_norm, urgency, 0.0],
                dtype=np.float32,
            )
            obs_list.append(obs)
        return obs_list

    def step(self, actions):
        t = self._t
        actions = np.asarray(actions, dtype=np.int32)
        power_cmd = ACTION_MULTS[actions] * self.bat_pmax   # (n_agents,) kW

        # battery SoC dynamics (clamp to capacity limits)
        pos_mask = (power_cmd >= 0).astype(np.float32)
        neg_mask = 1.0 - pos_mask
        energy_delta = power_cmd * DT * (CHARGE_EFF * pos_mask + (1.0 / DISCHARGE_EFF) * neg_mask)
        new_soc_raw = self._soc + energy_delta
        new_soc = np.clip(new_soc_raw, 0.0, self.bat_cap)
        # actual power after clamping
        actual_power = (new_soc - self._soc) / DT * ((1.0 / CHARGE_EFF) * pos_mask + DISCHARGE_EFF * neg_mask)

        # net import per home
        demand = self._ep_demand[:, t]
        solar  = self._ep_solar[:, t]
        net_import = demand - solar + actual_power   # (n_agents,)

        imp_price = self._ep_imp[:, t]
        exp_price = self._ep_exp[:, t]
        imports = np.maximum(net_import, 0.0)
        exports = np.maximum(-net_import, 0.0)
        energy_cost = (imports * imp_price - exports * exp_price) * DT   # (n_agents,)
        deg_cost = np.abs(actual_power) * DEG_COST_COEFF * DT
        raw_cost = energy_cost + deg_cost

        # SoC step penalty — normalised to match SAGEflex:
        #   SAGEflex: norm_soc_vio = raw_kWh / max_power / episode_length
        soc_viol_step = np.maximum(0.0, new_soc_raw - self.bat_cap) + np.maximum(0.0, -new_soc_raw)
        norm_soc_viol = soc_viol_step / self.bat_pmax / self.episode_limit
        soc_step_pen = _CC["soc_step"] * norm_soc_viol

        # substation constraint — normalised to match SAGEflex:
        #   SAGEflex: norm_sub_vio = raw_kW / substation_cap / episode_length,
        #             broadcast equally to all agents
        sub_cap_scale = max(self.substation_cap, self.substation_cap_reverse)
        sub_total = float(np.sum(net_import))
        sub_over  = max(0.0, sub_total - self.substation_cap)
        sub_rev   = max(0.0, -sub_total - self.substation_cap_reverse)
        norm_sub_vio = (sub_over + sub_rev) / sub_cap_scale / self.episode_limit
        sub_pen = np.full(self.n_agents, _CC["substation"] * norm_sub_vio, dtype=np.float32)

        terminated = (t >= self.episode_limit - 1)

        # end-of-episode SoC penalty — normalised to match SAGEflex:
        #   SAGEflex: norm_end_soc_vio = raw_kWh / end_soc_target
        soc_end_pen = np.zeros(self.n_agents, np.float32)
        if terminated:
            norm_end_soc_viol = np.maximum(0.0, self.bat_esoc - new_soc) / np.maximum(self.bat_esoc, 1e-6)
            soc_end_pen = _CC["soc_end"] * norm_end_soc_viol

        # total penalty per agent
        total_pen = soc_step_pen + sub_pen + soc_end_pen

        # normalised reward (matching SAGEflex formula)
        norm_cost = raw_cost / self.mean_power_scale * 200.0
        rewards = -(norm_cost + total_pen) / 1000.0

        self._soc = new_soc
        self._t += 1

        obs_list = self._get_obs_list()
        truncated = False
        return obs_list, rewards.astype(np.float32), terminated, truncated, {}

    # EPyMARL convenience
    def get_avail_actions(self):
        return [np.ones(N_ACTIONS, np.float32) for _ in range(self.n_agents)]

    def get_obs(self):
        return self._get_obs_list()

    def get_obs_size(self):
        return OBS_DIM

    def get_state_size(self):
        return OBS_DIM * self.n_agents

    def get_state(self):
        return np.concatenate(self._get_obs_list()).astype(np.float32)


# ---------------------------------------------------------------------------
# Register with gymnasium (env var to pass data_dir)
# ---------------------------------------------------------------------------
_kws = json.loads(os.environ.get("HEMS_BATTERY_KWARGS_JSON", "{}"))
register(
    id="HEMSBattery-v0",
    entry_point=__name__ + ":HEMSBatteryEnv",
    kwargs=_kws,
)
