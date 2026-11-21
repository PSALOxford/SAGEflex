"""
Discrete-action IEEE13 DistNet battery environment for EPyMARL.

This is a small CPU/Gymnasium mirror of the SAGEflex DistNet battery setup:
  - N agents, one battery per agent
  - IEEE13 three-phase feeder power flow via Network_3ph_pf.py
  - 5 discrete battery actions {-1, -0.5, 0, 0.5, 1.0} x max_power
  - Per-device power scales as 80 * 5 / N to keep total flexible load stable

The NumPy power-flow module is imported by file path so the isolated EPyMARL
environment does not need JAX or the full sageflex package import side effects.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from gymnasium.envs.registration import register

from fleet_configs import (
    BENCHMARK_CONSTRAINT_PENALTY,
    DISTNET_BASE_N_AGENTS,
    DISTNET_BATTERIES,
    DISTNET_CAPACITY_SCALE,
    DISTNET_NET_INDICES,
)

from .hems_discrete_ep import (
    ACTION_MULTS,
    CHARGE_EFF,
    DEG_COST_COEFF,
    DISCHARGE_EFF,
    DT,
    HEMSBatteryEnv,
    _shared_episode_signals,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
NETWORK_PF_PATH = REPO_ROOT / "src" / "sageflex" / "networks" / "Network_3ph_pf.py"

DEFAULT_NET_INDICES = DISTNET_NET_INDICES
BASE_LOAD_SCALE = 0.2
BASE_N_AGENTS = DISTNET_BASE_N_AGENTS
CAPACITY_SCALE = DISTNET_CAPACITY_SCALE
V_MIN = 0.95
V_MAX = 1.05

_BAT_5 = [dict(battery) for battery in DISTNET_BATTERIES]

_CC = {
    "soc_step": BENCHMARK_CONSTRAINT_PENALTY,
    "soc_end": BENCHMARK_CONSTRAINT_PENALTY,
    "voltage": BENCHMARK_CONSTRAINT_PENALTY,
}


def _scale_batteries(
    battery_parameters: list[dict], capacity_scale: float
) -> list[dict]:
    scaled = []
    for battery_parameters_for_agent in battery_parameters:
        item = dict(battery_parameters_for_agent)
        item["capacity"] = float(item["capacity"]) * capacity_scale
        item["max_power"] = float(item["max_power"]) * capacity_scale
        item["end_soc_target"] = float(item["end_soc_target"]) * capacity_scale
        scaled.append(item)
    return scaled


def _tile_batteries(n_agents: int) -> list[dict]:
    return [dict(_BAT_5[i % len(_BAT_5)]) for i in range(int(n_agents))]


def _tile_net_indices(n_agents: int) -> np.ndarray:
    return np.asarray(
        [DEFAULT_NET_INDICES[i % len(DEFAULT_NET_INDICES)] for i in range(int(n_agents))],
        dtype=np.int32,
    )


def _default_capacity_scale(n_agents: int) -> float:
    return CAPACITY_SCALE * BASE_N_AGENTS / max(int(n_agents), 1)


def _load_network_cls():
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("sageflex_network_3ph_pf", NETWORK_PF_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Network_3ph_pf.py from {NETWORK_PF_PATH}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.Network_3ph


class DistNetBatteryEnv(HEMSBatteryEnv):
    """
    IEEE13 battery environment compatible with EPyMARL's gymma wrapper.
    """

    def __init__(
        self,
        data_dir: str | None = None,
        n_agents: int = 5,
        seed: int = 42,
        mode: str = "train",
        bat_params: list | None = None,
        net_indices: list[int] | None = None,
        v_min: float = V_MIN,
        v_max: float = V_MAX,
        base_load_scale: float = BASE_LOAD_SCALE,
        capacity_scale: float | None = None,
    ):
        self.net_indices = np.asarray(
            net_indices if net_indices is not None else _tile_net_indices(n_agents),
            dtype=np.int32,
        )
        if len(self.net_indices) != int(n_agents):
            raise ValueError("net_indices must have one flattened IEEE13 phase index per agent.")
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.base_load_scale = float(base_load_scale)
        self.capacity_scale = (
            float(capacity_scale)
            if capacity_scale is not None
            else _default_capacity_scale(n_agents)
        )
        self._v_local_pu = np.ones(int(n_agents), dtype=np.float32)
        raw_bat_params = bat_params if bat_params is not None else _tile_batteries(n_agents)

        super().__init__(
            data_dir=data_dir,
            n_agents=n_agents,
            seed=seed,
            mode=mode,
            bat_params=_scale_batteries(raw_bat_params, self.capacity_scale),
            perturb_init=True,
        )
        self.fixed_demand = _shared_episode_signals(
            self._data_dir, "distribution_demand",
        )["demand"][self._source_episode_ids]

        network_cls = _load_network_cls()
        self._network = network_cls()
        self._nonzero_idx = np.where(np.abs(np.diag(self._network.Y)) > 1e-5)[0]
        valid = set(int(i) for i in self._nonzero_idx)
        bad = [int(i) for i in self.net_indices if int(i) not in valid]
        if bad:
            raise ValueError(f"Invalid IEEE13 phase indices {bad}; valid indices include {sorted(valid)}")

        self._base_pa = self._network.bus_df["Pa"].to_numpy(dtype=np.float64) * self.base_load_scale
        self._base_pb = self._network.bus_df["Pb"].to_numpy(dtype=np.float64) * self.base_load_scale
        self._base_pc = self._network.bus_df["Pc"].to_numpy(dtype=np.float64) * self.base_load_scale
        self._base_qa = self._network.bus_df["Qa"].to_numpy(dtype=np.float64) * self.base_load_scale
        self._base_qb = self._network.bus_df["Qb"].to_numpy(dtype=np.float64) * self.base_load_scale
        self._base_qc = self._network.bus_df["Qc"].to_numpy(dtype=np.float64) * self.base_load_scale

    def reset(self, *, seed=None, options=None):
        self._v_local_pu.fill(1.0)
        return super().reset(seed=seed, options=options)

    def _get_obs_list(self):
        obs_list = super()._get_obs_list()
        half_band = max((self.v_max - self.v_min) / 2.0, 1e-6)
        out = []
        for obs, v in zip(obs_list, self._v_local_pu):
            obs = np.array(obs, dtype=np.float32, copy=True)
            obs[7] = (float(v) - 1.0) / half_band
            out.append(obs)
        return out

    def _run_power_flow(self, net_import: np.ndarray) -> tuple[np.ndarray, float]:
        scale = self.fixed_demand[self._episode_idx, self._t]
        pa = self._base_pa * scale
        pb = self._base_pb * scale
        pc = self._base_pc * scale
        qa = self._base_qa * scale
        qb = self._base_qb * scale
        qc = self._base_qc * scale

        for agent_idx, flat_idx in enumerate(self.net_indices):
            row = int(flat_idx) // 3 + 1
            phase = int(flat_idx) % 3
            p_kw = float(net_import[agent_idx])
            q_kvar = 0.2 * p_kw
            if phase == 0:
                pa[row] += p_kw
                qa[row] += q_kvar
            elif phase == 1:
                pb[row] += p_kw
                qb[row] += q_kvar
            else:
                pc[row] += p_kw
                qc[row] += q_kvar

        self._network.bus_df.loc[:, "Pa"] = pa
        self._network.bus_df.loc[:, "Pb"] = pb
        self._network.bus_df.loc[:, "Pc"] = pc
        self._network.bus_df.loc[:, "Qa"] = qa
        self._network.bus_df.loc[:, "Qb"] = qb
        self._network.bus_df.loc[:, "Qc"] = qc
        self._network.zbus_pf()

        v_mag = np.abs(self._network.v_res).astype(np.float64) / float(self._network.Vslack_ph)
        v_valid = v_mag[self._nonzero_idx]
        voltage_vio = max(0.0, self.v_min - float(np.min(v_valid)))
        voltage_vio += max(0.0, float(np.max(v_valid)) - self.v_max)
        self._v_local_pu = v_mag[self.net_indices].astype(np.float32)
        return self._v_local_pu, float(voltage_vio)

    def step(self, actions):
        t = self._t
        actions = np.asarray(actions, dtype=np.int32)
        power_cmd = ACTION_MULTS[actions] * self.bat_pmax

        pos_mask = (power_cmd >= 0).astype(np.float32)
        neg_mask = 1.0 - pos_mask
        energy_delta = power_cmd * DT * (CHARGE_EFF * pos_mask + (1.0 / DISCHARGE_EFF) * neg_mask)
        new_soc_raw = self._soc + energy_delta
        new_soc = np.clip(new_soc_raw, 0.0, self.bat_cap)
        actual_power = (new_soc - self._soc) / DT * ((1.0 / CHARGE_EFF) * pos_mask + DISCHARGE_EFF * neg_mask)

        demand = self._ep_demand[:, t]
        solar = self._ep_solar[:, t]
        net_import = demand - solar + actual_power
        _, voltage_vio = self._run_power_flow(net_import)

        imp_price = self._ep_imp[:, t]
        exp_price = self._ep_exp[:, t]
        imports = np.maximum(net_import, 0.0)
        exports = np.maximum(-net_import, 0.0)
        energy_cost = (imports * imp_price - exports * exp_price) * DT
        deg_cost = np.abs(actual_power) * DEG_COST_COEFF * DT
        raw_cost = energy_cost + deg_cost

        soc_viol_step = np.maximum(0.0, new_soc_raw - self.bat_cap) + np.maximum(0.0, -new_soc_raw)
        norm_soc_viol = soc_viol_step / self.bat_pmax / self.episode_limit
        soc_step_pen = _CC["soc_step"] * norm_soc_viol

        terminated = t >= self.episode_limit - 1
        soc_end_pen = np.zeros(self.n_agents, np.float32)
        if terminated:
            norm_end_soc_viol = np.maximum(0.0, self.bat_esoc - new_soc) / np.maximum(self.bat_esoc, 1e-6)
            soc_end_pen = _CC["soc_end"] * norm_end_soc_viol

        norm_voltage_vio = voltage_vio / max((self.v_max - self.v_min) / 2.0, 1e-6) / self.episode_limit
        voltage_pen = _CC["voltage"] * norm_voltage_vio

        norm_cost = raw_cost / self.mean_power_scale * 200.0
        rewards = -(norm_cost + soc_step_pen + soc_end_pen + voltage_pen) / 1000.0

        self._soc = new_soc
        self._t += 1

        obs_list = self._get_obs_list()
        truncated = False
        return obs_list, rewards.astype(np.float32), terminated, truncated, {}


_kws = json.loads(os.environ.get("DISTNET_BATTERY_KWARGS_JSON", "{}"))
register(
    id="DistNetBattery-v0",
    entry_point=__name__ + ":DistNetBatteryEnv",
    kwargs=_kws,
)
