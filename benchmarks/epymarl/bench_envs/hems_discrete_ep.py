"""
Discrete-action HEMS environment for EPyMARL (gymma interface).

Design:
  - 3 agents, one battery per home
  - 5 discrete actions per agent: {-1, -0.5, 0, 0.5, 1.0} × max_power
  - obs_dim = 8 per agent (matches SAGEflex per-device feature layout)
  - Uses real SAGEflex data files (.npy) for price / solar / temp profiles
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

import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from gymnasium.envs.registration import register
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Battery parameters (from conf/ippo_hems.py)
# ---------------------------------------------------------------------------
_BAT = [
    dict(capacity=8.0,  max_power=3.5, end_soc_target=4.0,  solar_scaler=0.8),
    dict(capacity=9.0,  max_power=4.0, end_soc_target=4.5,  solar_scaler=1.0),
    dict(capacity=7.5,  max_power=3.2, end_soc_target=3.75, solar_scaler=1.1),
]
MEAN_POWER_SCALE = float(np.mean([b["max_power"] for b in _BAT]))

CHARGE_EFF   = DISCHARGE_EFF = 0.95
DEG_COST_COEFF = 0.005
SUBSTATION_CAP         = 10.0
SUBSTATION_CAP_REVERSE = 8.0
DT             = 0.25    # hours per step
EPISODE_LENGTH = 96      # steps per episode (24 h / 0.25 h)
DATA_SIZE      = 396
TEST_PROP      = 31 / 396

# Action → power fraction mapping
ACTION_MULTS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32)

# Constraint penalty coefficients (from conf/ippo_hems.py)
_CC = dict(soc_step=50.0, soc_end=50.0, substation=50.0)

OBS_DIM = 8
N_ACTIONS = 5

# ---------------------------------------------------------------------------
# Data loading helpers (same .npy files as SAGEflex)
# ---------------------------------------------------------------------------

def _interp_to(arr: np.ndarray, n: int, axis: int = 1) -> np.ndarray:
    src = np.arange(arr.shape[axis], dtype=np.float64)
    tgt = np.linspace(0, arr.shape[axis] - 1, n, dtype=np.float64)
    return np.apply_along_axis(lambda x: np.interp(tgt, src, x), axis, arr).astype(np.float32)


def _load_all_profiles(
    data_dir: Path,
    n_agents: int,
    solar_scalers: np.ndarray,
    max_powers: np.ndarray,
    seed: int = 0,
    data_size: int = DATA_SIZE,
):
    solar_rng = np.random.default_rng(seed + 303)
    demand_rng = np.random.default_rng(seed + 202)

    # price (2, D, 48)
    raw = np.load(data_dir / "processed_reshaped_agile_data.npy")
    imp = _interp_to(raw[0][:data_size], EPISODE_LENGTH)   # (D, 96)
    exp = _interp_to(raw[1][:data_size], EPISODE_LENGTH)
    import_price = np.broadcast_to(imp[:, None, :], (data_size, n_agents, EPISODE_LENGTH)).copy()
    export_price = np.broadcast_to(exp[:, None, :], (data_size, n_agents, EPISODE_LENGTH)).copy()

    # solar (D, 24) → scale per agent
    raw_pv = np.load(data_dir / "processed_reshaped_pv_data.npy")
    pv = _interp_to(raw_pv[:data_size], EPISODE_LENGTH)    # (D, 96)
    pv /= (pv.max() + 1e-8)
    solar = np.broadcast_to(pv[:, None, :], (data_size, n_agents, EPISODE_LENGTH)).copy()
    solar = solar * max_powers[None, :, None] * solar_scalers[None, :, None]
    solar = (solar * solar_rng.uniform(0.7, 1.3, solar.shape)).astype(np.float32)

    # demand (proportional to price, scaled by solar peak)
    p_max = import_price.max(axis=(0, 2), keepdims=True) + 1e-8
    scaler = solar.max(axis=(0, 2)) * 0.3              # (n_agents,)
    demand = ((import_price / p_max) * scaler[None, :, None]).astype(np.float32)
    demand = (demand * demand_rng.uniform(0.7, 1.3, demand.shape)).astype(np.float32)

    # outdoor temp (D, 24)
    raw_tmp = np.load(data_dir / "processed_reshaped_temp_data.npy")
    tmp = _interp_to(raw_tmp[:data_size], EPISODE_LENGTH)
    outdoor_temp = np.broadcast_to(tmp[:, None, :], (data_size, n_agents, EPISODE_LENGTH)).copy().astype(np.float32)

    return import_price, export_price, solar, demand, outdoor_temp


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
        data_size: int = DATA_SIZE,
    ):
        super().__init__()

        self.n_agents = n_agents
        self.data_size = int(data_size)
        self.n_actions = N_ACTIONS
        self.episode_limit = EPISODE_LENGTH

        # battery params
        bat = bat_params if bat_params is not None else _BAT[:n_agents]
        self.bat_cap     = np.array([b["capacity"]       for b in bat], np.float32)
        self.bat_pmax    = np.array([b["max_power"]      for b in bat], np.float32)
        self.bat_esoc    = np.array([b["end_soc_target"] for b in bat], np.float32)
        self.bat_scaler  = np.array([b["solar_scaler"]   for b in bat], np.float32)
        self.mean_power_scale = max(float(np.mean(self.bat_pmax)), 1e-6)
        self.perturb_init = bool(perturb_init)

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
        self._data_dir = Path(data_dir) if data_dir else None

        self._load_data(seed, mode)

        # internal state
        self._t = 0
        self._soc = np.zeros(n_agents, np.float32)
        self._episode_idx = 0
        self._rng = np.random.default_rng(seed)

    def _load_data(self, seed: int, mode: str):
        if self._data_dir is None or not self._data_dir.exists():
            # fallback synthetic data
            self._use_synthetic = True
            return
        self._use_synthetic = False

        imp, exp, solar, demand, temp = _load_all_profiles(
            self._data_dir,
            self.n_agents,
            self.bat_scaler,
            self.bat_pmax,
            seed,
            self.data_size,
        )
        tr = self.data_size - round(TEST_PROP * self.data_size)
        if mode == "train":
            self.import_price = imp[:tr]
            self.export_price = exp[:tr]
            self.solar        = solar[:tr]
            self.demand       = demand[:tr]
            self.outdoor_temp = temp[:tr]
        else:
            self.import_price = imp[tr:]
            self.export_price = exp[tr:]
            self.solar        = solar[tr:]
            self.demand       = demand[tr:]
            self.outdoor_temp = temp[tr:]

        tr_data = imp[:tr]
        self._imp_min = tr_data.min()
        self._imp_max = tr_data.max()
        exp_tr = exp[:tr]
        self._exp_min = exp_tr.min()
        self._exp_max = exp_tr.max()
        nd_tr = demand[:tr] - solar[:tr]
        self._nd_min = nd_tr.min(axis=(0, 2))   # (n_agents,)
        self._nd_max = nd_tr.max(axis=(0, 2))
        tmp_tr = temp[:tr]
        self._tmp_min = tmp_tr.min()
        self._tmp_max = tmp_tr.max()

        self._n_episodes = len(self.import_price)

    def _synthetic_profiles(self):
        """Minimal synthetic profiles when data dir is unavailable."""
        base_price = np.array([0.2]*6 + [0.6]*2 + [0.9]*2 + [0.6]*2 + [0.2]*4 + [0.6]*2 + [0.9]*2 + [0.6]*2 + [0.2]*2, dtype=np.float32)
        # tile to 96 steps
        rep = EPISODE_LENGTH // len(base_price) + 1
        p = np.tile(base_price, rep)[:EPISODE_LENGTH]
        solar_base = np.zeros(EPISODE_LENGTH, np.float32)
        solar_base[24:72] = np.sin(np.linspace(0, np.pi, 48)).astype(np.float32) * 2.0
        demand_base = p * 1.5
        temp_base = np.full(EPISODE_LENGTH, 8.0, np.float32)
        imp = np.tile(p[None, :], (self.n_agents, 1))
        exp = imp / 2.0
        solar = np.outer(self.bat_pmax * self.bat_scaler, solar_base / (solar_base.max() + 1e-8)).astype(np.float32)
        demand = np.outer(np.ones(self.n_agents), demand_base * 0.5).astype(np.float32)
        temp = np.tile(temp_base[None, :], (self.n_agents, 1))
        return imp, exp, solar, demand, temp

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

        if self._use_synthetic:
            imp, exp, solar, demand, temp = self._synthetic_profiles()
            self._ep_imp   = imp
            self._ep_exp   = exp
            self._ep_solar = solar
            self._ep_demand = demand
            self._ep_temp  = temp
        else:
            idx = int(self._rng.integers(0, self._n_episodes))
            self._episode_idx = idx
            self._ep_imp    = self.import_price[idx]   # (n_agents, 96)
            self._ep_exp    = self.export_price[idx]
            self._ep_solar  = self.solar[idx]
            self._ep_demand = self.demand[idx]
            self._ep_temp   = self.outdoor_temp[idx]

        return self._get_obs_list(), {}

    def _get_obs_list(self):
        t = min(self._t, self.episode_limit - 1)   # clamp after episode end
        ep_len = self.episode_limit
        t_norm = np.float32(t / ep_len)

        if not self._use_synthetic:
            imp_range = max(self._imp_max - self._imp_min, 1e-5)
            exp_range = max(self._exp_max - self._exp_min, 1e-5)
            tmp_range = max(self._tmp_max - self._tmp_min, 1e-5)
            nd_range = np.maximum(self._nd_max - self._nd_min, 1e-5)
        else:
            imp_range = 1.0; exp_range = 1.0; tmp_range = 1.0
            nd_range = np.ones(self.n_agents)
            self._imp_min = 0.0; self._exp_min = 0.0; self._tmp_min = 0.0
            self._nd_min = np.zeros(self.n_agents)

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
try:
    import json as _json, os as _os
    _kws = _json.loads(_os.environ.get("HEMS_BATTERY_KWARGS_JSON", "{}"))
except Exception:
    _kws = {}

try:
    register(id="HEMSBattery-v0", entry_point=__name__ + ":HEMSBatteryEnv", kwargs=_kws)
except Exception:
    pass
