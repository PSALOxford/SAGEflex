"""Independent NumPy/pandapower battery task for the EPyMARL comparison."""

from pathlib import Path
import os

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandapower as pp
from pandapower.converter.pypower.from_ppc import from_ppc

from benchmarks.case_study_1.transnet_common import (
    DT_HOURS, EPISODE_STEPS, Q_OVER_P, battery_parameters, connection_bus_rows, load_case,
)
from benchmarks.case_study_1.prepared_power_flow import PreparedNewtonPowerFlow


class TransNetBatteryEnv(gym.Env):
    """Match the current continuous physical equations with five action bins."""

    def __init__(self, dataset_path, n_agents=5, capacity_scaler=10.0,
                 v_min=0.94, v_max=1.06, line_mva_limit=2500.0,
                 max_iterations=100, tolerance=1e-5, seed=42, progress_dir=None,
                 prepared_power_flow=False):
        self.n_agents = n_agents
        self.episode_limit = EPISODE_STEPS
        self.v_min, self.v_max = np.float32(v_min), np.float32(v_max)
        self.line_mva_limit = np.float32(line_mva_limit)
        self.max_iterations, self.tolerance = max_iterations, tolerance
        self._rng = np.random.default_rng(seed)
        self.parameters = battery_parameters(n_agents, capacity_scaler)
        self.capacity, self.max_power, self.target, solar_scale = self.parameters.T
        self.mean_power_scale = np.mean(self.max_power)
        with np.load(Path(dataset_path) / "profiles.npz", allow_pickle=False) as profiles:
            self.import_price = profiles["import_price"].copy()
            self.export_price = profiles["export_price"].copy()
            self.demand = np.broadcast_to(profiles["demand"][:, :, None],
                                          (*profiles["demand"].shape, n_agents)).copy()
            self.solar = (profiles["solar"][:, :, None] * self.max_power * solar_scale)
        episode_count = len(self.import_price)
        self.train_episode_ids = np.arange(episode_count - int(episode_count * 0.25))
        training = self.train_episode_ids
        self.price_min = self.import_price[training].min()
        self.price_range = self.import_price[training].max() - self.price_min + np.float32(1e-5)
        self.export_min = self.export_price[training].min()
        self.export_range = self.export_price[training].max() - self.export_min + np.float32(1e-5)
        passive_demand = self.demand[training] - self.solar[training]
        self.demand_min = passive_demand.min(axis=(0, 1))
        self.demand_range = passive_demand.max(axis=(0, 1)) - self.demand_min + np.float32(1e-5)
        case = load_case(Path(dataset_path) / "case.npz")
        self._net = from_ppc(case, f_hz=50)
        rows = connection_bus_rows(case["bus"], n_agents)
        self.connection_buses = case["bus"][rows, 0].astype(np.int64)
        self.constraint_buses = case["bus"][case["bus"][:, 1] == 1, 0].astype(np.int64)
        self.dynamic_buses, self.connection_indices = np.unique(
            self.connection_buses, return_inverse=True,
        )
        self.dynamic_load_rows = np.asarray([
            pp.create_load(self._net, int(bus), p_mw=0.0, q_mvar=0.0)
            for bus in self.dynamic_buses
        ])
        self.action_space = spaces.Tuple(tuple(spaces.Discrete(5) for _ in range(n_agents)))
        self.observation_space = spaces.Tuple(tuple(
            spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
            for _ in range(n_agents)
        ))
        self._episode_cursor = 0
        self._t = 0
        self.energy = self.target.copy()
        self.voltage = np.ones(n_agents, np.float32)
        self.last_metrics = {}
        self._prepared_power_flow = None
        if prepared_power_flow:
            # Build pi-model admittance and compile Numba once per persistent
            # worker. This preparation is not a counted training transition.
            self.solve_power_flow(np.zeros(n_agents, dtype=np.float32))
            self._prepared_power_flow = PreparedNewtonPowerFlow(
                self._net, self.dynamic_buses, self.connection_buses, self.constraint_buses,
            )
        # This cumulative counter spans episode resets and records completed
        # physical steps even when a timeout interrupts the learner update.
        self._completed_transitions = 0
        self._progress_path = None
        if progress_dir is not None:
            self._progress_path = Path(progress_dir) / f"{os.getpid()}_{id(self)}.steps"
            self._progress_path.write_text("0", encoding="ascii")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._episode = int(self.train_episode_ids[self._episode_cursor % len(self.train_episode_ids)])
        self._episode_cursor += 1
        self._t = 0
        offset = self._rng.uniform(-0.5, 0.8, size=self.n_agents).astype(np.float32)
        self.energy = np.clip(self.target + offset * self.capacity * np.float32(0.5),
                              0, self.capacity).astype(np.float32)
        self.voltage = np.ones(self.n_agents, np.float32)
        return self.observations(), {}

    def observations(self):
        t = min(self._t, EPISODE_STEPS - 1)
        remaining = np.float32(max(1, EPISODE_STEPS - t) / EPISODE_STEPS)
        episode = self._episode
        passive = self.demand[episode, t] - self.solar[episode, t]
        observations = np.stack([
            np.full(self.n_agents, t / EPISODE_STEPS, np.float32),
            self.energy / self.capacity,
            (passive - self.demand_min) / self.demand_range,
            np.full(self.n_agents, (self.import_price[episode, t] - self.price_min) / self.price_range),
            np.full(self.n_agents, (self.export_price[episode, t] - self.export_min) / self.export_range),
            np.zeros(self.n_agents, np.float32),
            (self.target - self.energy) / remaining / (self.capacity / np.float32(2)),
            (self.voltage - np.float32(1)) / ((self.v_max - self.v_min) / np.float32(2)),
        ], axis=-1).astype(np.float32)
        return tuple(observations)

    def solve_power_flow(self, meter_p_kW):
        active_load_mw = np.bincount(
            self.connection_indices, weights=meter_p_kW.astype(np.float64) / 1000,
            minlength=len(self.dynamic_buses),
        )
        if self._prepared_power_flow is None:
            self._net.load.loc[self.dynamic_load_rows, "p_mw"] = active_load_mw
            self._net.load.loc[self.dynamic_load_rows, "q_mvar"] = active_load_mw * Q_OVER_P
            pp.runpp(self._net, algorithm="nr", init="flat", trafo_model="pi", calculate_voltage_angles=True,
                     max_iteration=self.max_iterations, tolerance_mva=self.tolerance,
                     enforce_q_lims=False, voltage_depend_loads=False, distributed_slack=False,
                     numba=True)
            self.voltage = self._net.res_bus.vm_pu.loc[self.connection_buses].to_numpy(np.float32)
            voltages = self._net.res_bus.vm_pu.loc[self.constraint_buses].to_numpy()
            line_power = np.maximum(
                np.hypot(self._net.res_line.p_from_mw, self._net.res_line.q_from_mvar),
                np.hypot(self._net.res_line.p_to_mw, self._net.res_line.q_to_mvar),
            ).to_numpy()
            transformer_power = np.maximum(
                np.hypot(self._net.res_trafo.p_hv_mw, self._net.res_trafo.q_hv_mvar),
                np.hypot(self._net.res_trafo.p_lv_mw, self._net.res_trafo.q_lv_mvar),
            ).to_numpy()
            largest_flow = np.concatenate((line_power, transformer_power)).max()
        else:
            connection_voltage, voltages, largest_flow = self._prepared_power_flow.solve(active_load_mw)
            self.voltage = connection_voltage.astype(np.float32)
        voltage_violation = max(0.0, float(self.v_min) - voltages.min())
        voltage_violation += max(0.0, voltages.max() - float(self.v_max))
        line_violation = max(0.0, largest_flow - float(self.line_mva_limit))
        return np.float32(voltage_violation), np.float32(line_violation), np.float32(largest_flow)

    def step(self, actions):
        commands = (np.asarray(actions, np.float32) / np.float32(2) - np.float32(1)) * self.max_power
        efficiency = np.where(commands >= 0, np.float32(0.95), np.float32(1 / 0.95))
        energy_delta = commands * efficiency * np.float32(DT_HOURS)
        candidate_energy = self.energy + energy_delta
        accepted_delta = np.clip(energy_delta, -self.energy, self.capacity - self.energy)
        next_energy = np.clip(self.energy + accepted_delta, 0, self.capacity)
        actual_power = np.clip(accepted_delta / np.float32(DT_HOURS) / efficiency,
                               np.minimum(commands, 0), np.maximum(commands, 0))
        net_power = self.demand[self._episode, self._t] - self.solar[self._episode, self._t] + actual_power
        voltage_violation, line_violation, largest_flow = self.solve_power_flow(net_power)
        raw_cost = (
            np.maximum(net_power, 0) * self.import_price[self._episode, self._t]
            - np.maximum(-net_power, 0) * self.export_price[self._episode, self._t]
            + np.abs(actual_power) * np.float32(0.005)
        ) * np.float32(DT_HOURS)
        soc_violation = np.maximum(-candidate_energy, 0) + np.maximum(candidate_energy - self.capacity, 0)
        soc_violation /= self.max_power * np.float32(EPISODE_STEPS)
        terminal = self._t == EPISODE_STEPS - 1
        end_violation = np.maximum(self.target - next_energy, 0) / self.target if terminal else np.zeros(self.n_agents, np.float32)
        network_penalty = (
            voltage_violation / ((self.v_max - self.v_min) / np.float32(2) * EPISODE_STEPS)
            + line_violation / (self.line_mva_limit * EPISODE_STEPS)
        )
        rewards = -(raw_cost / self.mean_power_scale * np.float32(200)
                    + np.float32(50) * (soc_violation + end_violation + network_penalty)) / np.float32(1000)
        self.last_metrics = {
            "net_power_kW": net_power, "raw_cost_GBP": raw_cost,
            "soc_step": soc_violation, "soc_end": end_violation,
            "transmission_voltage_pu": voltage_violation,
            "transmission_lineflow_mva": line_violation, "max_line_flow_MVA": largest_flow,
        }
        self.energy = next_energy
        self._t += 1
        if self._progress_path is not None:
            self._completed_transitions += 1
            temporary = self._progress_path.with_suffix(".tmp")
            temporary.write_text(str(self._completed_transitions), encoding="ascii")
            temporary.replace(self._progress_path)
        return self.observations(), rewards.astype(np.float32), terminal, False, {}
