"""Discrete IPPO on SAGEflex and persistent EPyMARL CPU workers."""

from pathlib import Path
from functools import partialmethod
import numpy as np
from pandapower import LoadflowNotConverged
from pandapower.pypower.makeSbus import makeSbus
from pandapower.pypower.newtonpf import newtonpf
import os
import gymnasium as gym
from gymnasium import spaces
import pandapower as pp
from pandapower.converter.pypower.from_ppc import from_ppc
import csv
import json
import sys
import math
from importlib.metadata import version
import runpy
import time
from gymnasium.envs.registration import register
from pandapower.auxiliary import NUMBA_INSTALLED
from datetime import datetime, timezone
import hashlib
import shutil
import signal
import subprocess
from copy import copy

from benchmarks.case_study_1.run import (
    ROOT,
    STUDY,
    capture_source,
    hardware_metadata,
    source_hashes,
)

EPISODE_STEPS = 96

DT_HOURS = 0.25

SEED = 42

Q_OVER_P = np.float32(0.2)

PPO_EPOCHS = 10

HIDDEN_DIMS = (16, 16)

BASE_BATTERIES = np.asarray(
    [
        (8.0, 3.5, 4.0, 0.8),
        (9.0, 4.0, 4.5, 1.0),
        (7.5, 3.2, 3.75, 1.1),
        (8.5, 3.7, 4.25, 0.9),
        (10.0, 4.4, 5.0, 1.2),
    ],
    dtype=np.float32,
)

PROTOCOL = "cs1_transnet_full_episode_v1"


def battery_parameters(num_agents: int, capacity_scaler: float) -> np.ndarray:
    """Return capacity/kW/terminal-kWh/solar-scale rows with fixed fleet size."""
    parameters = BASE_BATTERIES[np.arange(num_agents) % len(BASE_BATTERIES)].copy()
    parameters[:, :3] *= np.float32(capacity_scaler / num_agents)
    return parameters


def connection_bus_rows(bus: np.ndarray, num_agents: int) -> np.ndarray:
    """Place meters cyclically on non-slack buses in descending base-load order."""
    candidates = np.flatnonzero((bus[:, 2] > 1e-9) & (bus[:, 1] != 3))
    candidates = candidates[np.argsort(-bus[candidates, 2], kind="stable")]
    return candidates[np.arange(num_agents) % len(candidates)].astype(np.int32)


def synthetic_profiles(episode_count: int) -> dict[str, np.ndarray]:
    """Author periodic benchmark days; these are not independent real samples."""
    tariff = np.asarray(
        [0.2] * 6
        + [0.6] * 2
        + [0.9] * 2
        + [0.6] * 2
        + [0.2] * 4
        + [0.6] * 2
        + [0.9] * 2
        + [0.6] * 2
        + [0.2] * 2,
        dtype=np.float32,
    )
    import_price = np.tile(tariff, 4)
    solar = np.zeros(EPISODE_STEPS, np.float32)
    solar[24:72] = np.sin(np.linspace(0, np.pi, 48)).astype(np.float32)
    solar[24] = solar[71] = 0.0
    solar /= solar.max()
    day = {
        "import_price": import_price,
        "export_price": import_price / np.float32(2),
        "demand": import_price * np.float32(0.75),
        "solar": solar,
    }
    return {
        name: np.broadcast_to(profile, (episode_count, EPISODE_STEPS)).copy()
        for name, profile in day.items()
    }


def load_case(path: str | Path) -> dict:
    """Load the shared MATPOWER equations without framework-specific defaults."""
    with np.load(path, allow_pickle=False) as arrays:
        return {
            "version": "2",
            "baseMVA": float(arrays["baseMVA"]),
            "bus": arrays["bus"].copy(),
            "gen": arrays["gen"].copy(),
            "branch": arrays["branch"].copy(),
        }


class PreparedNewtonPowerFlow:
    """Keep one warmed model; reset voltages for every changing load solve."""

    def __init__(self, network, dynamic_buses, connection_buses, constraint_buses):
        internal = network._ppc["internal"]
        self.ppci = {**network._ppc, **internal}
        self.options = dict(network._options)
        self.ybus, self.y_from, self.y_to = (
            internal["Ybus"],
            internal["Yf"],
            internal["Yt"],
        )
        self.ref, self.pv, self.pq = internal["ref"], internal["pv"], internal["pq"]
        self.base_mva = self.ppci["baseMVA"]
        self.nominal_power = makeSbus(self.base_mva, self.ppci["bus"], self.ppci["gen"])
        lookup = network._pd2ppc_lookups["bus"]
        self.dynamic_rows = lookup[dynamic_buses]
        self.connection_rows = lookup[connection_buses]
        self.constraint_rows = lookup[constraint_buses]
        branches = network._ppc["branch"][internal["branch_is"]]
        self.from_rows, self.to_rows = branches[:, 0].astype(int), branches[
            :, 1
        ].astype(int)
        self.initial_voltage = np.ones(len(self.nominal_power), dtype=np.complex128)
        controlled = np.r_[self.ref, self.pv]
        self.initial_voltage[controlled] = self.ppci["bus"][controlled, 7]
        self.initial_voltage[self.ref] *= np.exp(
            1j * np.deg2rad(self.ppci["bus"][self.ref, 8])
        )

    def solve(self, dynamic_active_mw):
        specified_power = self.nominal_power.copy()
        np.add.at(
            specified_power,
            self.dynamic_rows,
            -dynamic_active_mw * (1 + 1j * Q_OVER_P) / self.base_mva,
        )
        voltage, converged, *_ = newtonpf(
            self.ybus,
            specified_power,
            self.initial_voltage.copy(),
            self.ref,
            self.pv,
            self.pq,
            self.ppci,
            self.options,
        )
        if not converged:
            raise LoadflowNotConverged(
                "Prepared EPyMARL Newton power flow did not converge."
            )
        magnitude = np.abs(voltage)
        power_from = (
            voltage[self.from_rows] * np.conj(self.y_from @ voltage) * self.base_mva
        )
        power_to = voltage[self.to_rows] * np.conj(self.y_to @ voltage) * self.base_mva
        largest_flow = np.maximum(np.abs(power_from), np.abs(power_to)).max()
        return (
            magnitude[self.connection_rows],
            magnitude[self.constraint_rows],
            largest_flow,
        )


class TransNetBatteryEnv(gym.Env):
    """Match the current continuous physical equations with five action bins."""

    def __init__(
        self,
        dataset_path,
        n_agents=5,
        capacity_scaler=10.0,
        v_min=0.94,
        v_max=1.06,
        line_mva_limit=2500.0,
        max_iterations=100,
        tolerance=1e-5,
        seed=42,
        progress_dir=None,
        prepared_power_flow=False,
    ):
        self.n_agents = n_agents
        self.episode_limit = EPISODE_STEPS
        self.v_min, self.v_max = np.float32(v_min), np.float32(v_max)
        self.line_mva_limit = np.float32(line_mva_limit)
        self.max_iterations, self.tolerance = max_iterations, tolerance
        self._rng = np.random.default_rng(seed)
        self.parameters = battery_parameters(n_agents, capacity_scaler)
        self.capacity, self.max_power, self.target, solar_scale = self.parameters.T
        self.mean_power_scale = np.mean(self.max_power)
        with np.load(
            Path(dataset_path) / "profiles.npz", allow_pickle=False
        ) as profiles:
            self.import_price = profiles["import_price"].copy()
            self.export_price = profiles["export_price"].copy()
            self.demand = np.broadcast_to(
                profiles["demand"][:, :, None], (*profiles["demand"].shape, n_agents)
            ).copy()
            self.solar = profiles["solar"][:, :, None] * self.max_power * solar_scale
        episode_count = len(self.import_price)
        self.train_episode_ids = np.arange(episode_count - int(episode_count * 0.25))
        training = self.train_episode_ids
        self.price_min = self.import_price[training].min()
        self.price_range = (
            self.import_price[training].max() - self.price_min + np.float32(1e-5)
        )
        self.export_min = self.export_price[training].min()
        self.export_range = (
            self.export_price[training].max() - self.export_min + np.float32(1e-5)
        )
        passive_demand = self.demand[training] - self.solar[training]
        self.demand_min = passive_demand.min(axis=(0, 1))
        self.demand_range = (
            passive_demand.max(axis=(0, 1)) - self.demand_min + np.float32(1e-5)
        )
        case = load_case(Path(dataset_path) / "case.npz")
        self._net = from_ppc(case, f_hz=50)
        rows = connection_bus_rows(case["bus"], n_agents)
        self.connection_buses = case["bus"][rows, 0].astype(np.int64)
        self.constraint_buses = case["bus"][case["bus"][:, 1] == 1, 0].astype(np.int64)
        self.dynamic_buses, self.connection_indices = np.unique(
            self.connection_buses,
            return_inverse=True,
        )
        self.dynamic_load_rows = np.asarray(
            [
                pp.create_load(self._net, int(bus), p_mw=0.0, q_mvar=0.0)
                for bus in self.dynamic_buses
            ]
        )
        self.action_space = spaces.Tuple(
            tuple(spaces.Discrete(5) for _ in range(n_agents))
        )
        self.observation_space = spaces.Tuple(
            tuple(
                spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
                for _ in range(n_agents)
            )
        )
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
                self._net,
                self.dynamic_buses,
                self.connection_buses,
                self.constraint_buses,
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
        self._episode = int(
            self.train_episode_ids[self._episode_cursor % len(self.train_episode_ids)]
        )
        self._episode_cursor += 1
        self._t = 0
        offset = self._rng.uniform(-0.5, 0.8, size=self.n_agents).astype(np.float32)
        self.energy = np.clip(
            self.target + offset * self.capacity * np.float32(0.5), 0, self.capacity
        ).astype(np.float32)
        self.voltage = np.ones(self.n_agents, np.float32)
        return self.observations(), {}

    def observations(self):
        t = min(self._t, EPISODE_STEPS - 1)
        remaining = np.float32(max(1, EPISODE_STEPS - t) / EPISODE_STEPS)
        episode = self._episode
        passive = self.demand[episode, t] - self.solar[episode, t]
        observations = np.stack(
            [
                np.full(self.n_agents, t / EPISODE_STEPS, np.float32),
                self.energy / self.capacity,
                (passive - self.demand_min) / self.demand_range,
                np.full(
                    self.n_agents,
                    (self.import_price[episode, t] - self.price_min) / self.price_range,
                ),
                np.full(
                    self.n_agents,
                    (self.export_price[episode, t] - self.export_min)
                    / self.export_range,
                ),
                np.zeros(self.n_agents, np.float32),
                (self.target - self.energy)
                / remaining
                / (self.capacity / np.float32(2)),
                (self.voltage - np.float32(1))
                / ((self.v_max - self.v_min) / np.float32(2)),
            ],
            axis=-1,
        ).astype(np.float32)
        return tuple(observations)

    def solve_power_flow(self, meter_p_kW):
        active_load_mw = np.bincount(
            self.connection_indices,
            weights=meter_p_kW.astype(np.float64) / 1000,
            minlength=len(self.dynamic_buses),
        )
        if self._prepared_power_flow is None:
            self._net.load.loc[self.dynamic_load_rows, "p_mw"] = active_load_mw
            self._net.load.loc[self.dynamic_load_rows, "q_mvar"] = (
                active_load_mw * Q_OVER_P
            )
            pp.runpp(
                self._net,
                algorithm="nr",
                init="flat",
                trafo_model="pi",
                calculate_voltage_angles=True,
                max_iteration=self.max_iterations,
                tolerance_mva=self.tolerance,
                enforce_q_lims=False,
                voltage_depend_loads=False,
                distributed_slack=False,
                numba=True,
            )
            self.voltage = self._net.res_bus.vm_pu.loc[self.connection_buses].to_numpy(
                np.float32
            )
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
            connection_voltage, voltages, largest_flow = (
                self._prepared_power_flow.solve(active_load_mw)
            )
            self.voltage = connection_voltage.astype(np.float32)
        voltage_violation = max(0.0, float(self.v_min) - voltages.min())
        voltage_violation += max(0.0, voltages.max() - float(self.v_max))
        line_violation = max(0.0, largest_flow - float(self.line_mva_limit))
        return (
            np.float32(voltage_violation),
            np.float32(line_violation),
            np.float32(largest_flow),
        )

    def step(self, actions):
        commands = (
            np.asarray(actions, np.float32) / np.float32(2) - np.float32(1)
        ) * self.max_power
        efficiency = np.where(commands >= 0, np.float32(0.95), np.float32(1 / 0.95))
        energy_delta = commands * efficiency * np.float32(DT_HOURS)
        candidate_energy = self.energy + energy_delta
        accepted_delta = np.clip(
            energy_delta, -self.energy, self.capacity - self.energy
        )
        next_energy = np.clip(self.energy + accepted_delta, 0, self.capacity)
        actual_power = np.clip(
            accepted_delta / np.float32(DT_HOURS) / efficiency,
            np.minimum(commands, 0),
            np.maximum(commands, 0),
        )
        net_power = (
            self.demand[self._episode, self._t]
            - self.solar[self._episode, self._t]
            + actual_power
        )
        voltage_violation, line_violation, largest_flow = self.solve_power_flow(
            net_power
        )
        raw_cost = (
            np.maximum(net_power, 0) * self.import_price[self._episode, self._t]
            - np.maximum(-net_power, 0) * self.export_price[self._episode, self._t]
            + np.abs(actual_power) * np.float32(0.005)
        ) * np.float32(DT_HOURS)
        soc_violation = np.maximum(-candidate_energy, 0) + np.maximum(
            candidate_energy - self.capacity, 0
        )
        soc_violation /= self.max_power * np.float32(EPISODE_STEPS)
        terminal = self._t == EPISODE_STEPS - 1
        end_violation = (
            np.maximum(self.target - next_energy, 0) / self.target
            if terminal
            else np.zeros(self.n_agents, np.float32)
        )
        network_penalty = voltage_violation / (
            (self.v_max - self.v_min) / np.float32(2) * EPISODE_STEPS
        ) + line_violation / (self.line_mva_limit * EPISODE_STEPS)
        rewards = -(
            raw_cost / self.mean_power_scale * np.float32(200)
            + np.float32(50) * (soc_violation + end_violation + network_penalty)
        ) / np.float32(1000)
        self.last_metrics = {
            "net_power_kW": net_power,
            "raw_cost_GBP": raw_cost,
            "soc_step": soc_violation,
            "soc_end": end_violation,
            "transmission_voltage_pu": voltage_violation,
            "transmission_lineflow_mva": line_violation,
            "max_line_flow_MVA": largest_flow,
        }
        self.energy = next_energy
        self._t += 1
        if self._progress_path is not None:
            self._completed_transitions += 1
            temporary = self._progress_path.with_suffix(".tmp")
            temporary.write_text(str(self._completed_transitions), encoding="ascii")
            temporary.replace(self._progress_path)
        return self.observations(), rewards.astype(np.float32), terminal, False, {}


def prepare_inputs(destination: Path, episode_count: int, case_name: str) -> None:
    from pandapower.converter.pypower.to_ppc import to_ppc
    import pandapower.networks as networks
    from sageflex.data.verification import verify_data_package

    destination.mkdir(parents=True, exist_ok=True)
    profiles = synthetic_profiles(episode_count)
    groups = {}
    columns = {
        "agent": (
            "agent_id",
            ("import_price", "export_price"),
            ("import_price__GBP_per_kWh", "export_price__GBP_per_kWh"),
        ),
        "demand": ("device_id", ("demand",), ("demand__unitless",)),
        "solar": ("device_id", ("solar",), ("solar__unitless",)),
    }
    for group, (identifier, signals, headers) in columns.items():
        with (destination / f"{group}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_idx", identifier, *headers))
            for time_index in range(episode_count * EPISODE_STEPS):
                episode, step = divmod(time_index, EPISODE_STEPS)
                writer.writerow(
                    (
                        time_index,
                        "profile_0",
                        *[float(profiles[signal][episode, step]) for signal in signals],
                    )
                )
        groups[group] = {
            "file": f"{group}.csv",
            "id_column": identifier,
            "signals": dict(zip(signals, headers, strict=True)),
        }
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": "cs1-synthetic-transnet",
        "time_axis": {"column": "time_idx", "step": 1, "interval_seconds": 900},
        "groups": groups,
    }
    plan = {
        "schema_version": "1.0.0",
        "episode_hours": 24,
        "episode_steps": EPISODE_STEPS,
        "episode_count": episode_count,
        "interval_minutes": 15,
        "groups": {
            name: {
                "origin": "user",
                "requested_source_count": 1,
                "required_steps_per_source": episode_count * EPISODE_STEPS,
            }
            for name in groups
        },
        "warnings": [],
    }
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (destination / "data-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    verify_data_package(destination, print_fn=lambda message: None)

    network = getattr(networks, case_name)()
    case = to_ppc(
        network,
        calculate_voltage_angles=True,
        init="flat",
        mode="pf",
        voltage_depend_loads=False,
    )
    np.savez(
        destination / "case.npz",
        baseMVA=case["baseMVA"],
        bus=case["bus"],
        gen=case["gen"],
        branch=case["branch"],
    )
    np.savez(destination / "profiles.npz", **profiles)
    print(
        json.dumps(
            {
                "case": case_name,
                "buses": len(case["bus"]),
                "branches": len(case["branch"]),
                "episodes": episode_count,
            }
        )
    )


def timed_rollout(
    runner, test_mode=False, *, original, progress, timing, progress_path
):
    temporary = progress_path.with_suffix(".tmp")
    # CS1 measures training only; upstream otherwise evaluates after update1.
    if test_mode:
        return None
    progress["environment_worker_pids"] = [worker.pid for worker in runner.ps]
    progress["environment_worker_pid_history"].append(
        progress["environment_worker_pids"]
    )
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(progress_path)
    timing["started"] = time.perf_counter()
    return original(runner, test_mode=test_mode)


def timed_train(
    learner, batch, t_env, episode_num, *, original, progress, timing, progress_path
):
    temporary = progress_path.with_suffix(".tmp")
    original(learner, batch, t_env, episode_num)
    elapsed = time.perf_counter() - timing["started"]
    learning_metrics = {
        name: float(learner.logger.stats[name][-1][1])
        for name in ("critic_loss", "critic_grad_norm", "pg_loss", "agent_grad_norm")
    }
    if not all(math.isfinite(scalar) for scalar in learning_metrics.values()):
        raise FloatingPointError(
            "Non-finite EPyMARL learner metrics; no valid timing result."
        )
    progress["update_seconds"].append(elapsed)
    progress["learning_metrics"].append(learning_metrics)
    progress["completed_updates"] += 1
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(progress_path)
    print(
        f"CS1 EPyMARL completed update {progress['completed_updates']}: {elapsed:.6f}s",
        flush=True,
    )


def run_epymarl(job_path):
    import torch

    job = json.loads(job_path.read_text())
    if not NUMBA_INSTALLED:
        raise RuntimeError(
            "The declared CPU reference requires pandapower's Numba kernels."
        )
    progress_path = job_path.with_suffix(".progress.json")
    temporary = progress_path.with_suffix(".tmp")
    epymarl_source = Path(job["epymarl_source"]) / "src"
    sys.path.insert(0, str(epymarl_source))
    register(
        id="CS1TransNet-v0",
        entry_point="benchmarks.case_study_1.worker_scaling:TransNetBatteryEnv",
        kwargs={
            "dataset_path": job["dataset_path"],
            "n_agents": job["num_agents"],
            "capacity_scaler": job["capacity_scaler"],
            "line_mva_limit": job["line_mva_limit"],
            "max_iterations": job["max_iterations"],
            "tolerance": job["tolerance"],
            "progress_dir": job["env_step_progress_dir"],
            "prepared_power_flow": job["prepared_power_flow"],
        },
    )
    torch.set_num_threads(1)
    from runners.parallel_runner import ParallelRunner
    from learners.ppo_learner import PPOLearner

    original_rollout, original_train = ParallelRunner.run, PPOLearner.train
    progress = {
        "completed_updates": 0,
        "update_seconds": [],
        "num_envs": job["num_envs"],
        "episode_steps": EPISODE_STEPS,
        "torch_threads": torch.get_num_threads(),
        "python": sys.version,
        "environment_processes": job["num_envs"],
        "prepared_power_flow": job["prepared_power_flow"],
        "environment_worker_pid_history": [],
        "packages": {
            name: version(name)
            for name in (
                "torch",
                "pandapower",
                "numba",
                "llvmlite",
                "numpy",
                "scipy",
                "gymnasium",
                "sacred",
            )
        },
        "learning_metrics": [],
    }
    timing = {}

    ParallelRunner.run = partialmethod(
        timed_rollout,
        original=original_rollout,
        progress=progress,
        timing=timing,
        progress_path=progress_path,
    )
    PPOLearner.train = partialmethod(
        timed_train,
        original=original_train,
        progress=progress,
        timing=timing,
        progress_path=progress_path,
    )
    temporary.write_text(json.dumps(progress, indent=2) + "\n")
    temporary.replace(progress_path)
    num_envs = job["num_envs"]
    transitions_per_update = num_envs * EPISODE_STEPS
    arguments = [
        "--config=ippo_ns",
        "--env-config=gymma",
        "with",
        "env_args.key=CS1TransNet-v0",
        f"env_args.time_limit={EPISODE_STEPS}",
        f"seed={SEED}",
        f"t_max={job['updates'] * transitions_per_update - 1}",
        "runner=parallel",
        f"batch_size_run={num_envs}",
        f"buffer_size={num_envs}",
        f"batch_size={num_envs}",
        "lr=0.0003",
        "gamma=0.9999",
        "eps_clip=0.2",
        "entropy_coef=0.002",
        f"epochs={PPO_EPOCHS}",
        "q_nstep=5",
        f"hidden_dim={HIDDEN_DIMS[0]}",
        "grad_norm_clip=0.5",
        "target_update_interval_or_tau=0.01",
        "use_rnn=False",
        "obs_agent_id=False",
        "obs_last_action=False",
        "standardise_rewards=False",
        "standardise_returns=False",
        "common_reward=False",
        "test_interval=999999999",
        "test_nepisode=10",
        f"runner_log_interval={transitions_per_update}",
        f"learner_log_interval={transitions_per_update}",
        "use_wandb=False",
        "use_cuda=False",
        "save_model=False",
        "checkpoint_path=''",
        f"local_results_path={job['epymarl_results_path']}",
    ]
    sys.argv = [str(epymarl_source / "main.py"), *arguments]
    runpy.run_path(str(epymarl_source / "main.py"), run_name="__main__")


def experiment_jobs(parameters, dataset_path, output):
    """Measure each population at the selected CPU pool or GPU batch size."""
    specifications = [
        ("agent_scaling", n, parameters.sageflex_agent_envs) for n in parameters.agents
    ]
    jobs = {}
    for sweep, num_agents, batch in specifications:
        for framework, num_envs, updates in [
            ("epymarl", parameters.epymarl_envs, parameters.n_updates),
            ("sageflex", batch, parameters.sageflex_updates),
        ]:
            if (framework == "epymarl" and parameters.skip_epymarl) or (
                framework == "sageflex" and parameters.skip_sageflex
            ):
                continue
            key = f"{framework}_n{num_agents}_b{num_envs}_u{updates}"
            sweep_point = {
                "name": sweep,
                "num_agents": num_agents,
                "num_envs": num_envs if sweep == "agent_scaling" else batch,
            }
            if key in jobs:
                jobs[key]["sweeps"].append(sweep_point)
                continue
            jobs[key] = {
                "id": key,
                "experiment": "cs1_transnet_scaling",
                "protocol": PROTOCOL,
                "system_timing_protocol": "archived-process-and-training-windows-v1",
                "framework": framework,
                "num_agents": num_agents,
                "num_envs": num_envs,
                "updates": updates,
                "episode_steps": EPISODE_STEPS,
                "transitions_per_update": num_envs * EPISODE_STEPS,
                "action_type": "discrete",
                "discrete_action_bins": 5,
                "compilation_boundary": (
                    "update" if framework == "sageflex" else "eager_pytorch"
                ),
                "hidden_dims": list(HIDDEN_DIMS),
                "ppo_epochs": PPO_EPOCHS,
                "seed": SEED,
                "activation": "relu",
                "evaluation_rollouts": False,
                "prepared_power_flow": framework == "epymarl",
                "learner_details": (
                    {
                        "advantage": "GAE",
                        "gae_lambda": 0.95,
                        "adam_epsilon": 1e-5,
                        "optimizer": "joint_actor_critic",
                        "value_loss_coefficient": 0.25,
                    }
                    if framework == "sageflex"
                    else {
                        "advantage": "n_step",
                        "q_nstep": 5,
                        "adam_epsilon": 1e-8,
                        "optimizer": "separate_actor_critic",
                        "target_critic_tau": 0.01,
                    }
                ),
                "transmission_case": parameters.transmission_case,
                "capacity_scaler": parameters.capacity_scaler,
                "line_mva_limit": parameters.line_mva_limit,
                "max_iterations": parameters.max_iterations,
                "tolerance": parameters.tolerance,
                "linear_solver": (
                    parameters.linear_solver
                    if framework == "sageflex"
                    else "pandapower_nr"
                ),
                "dataset_path": str(dataset_path),
                "data_size": parameters.data_size,
                "epymarl_source": str(ROOT / "benchmarks/epymarl/epymarl"),
                "epymarl_results_path": str(output / "epymarl_runs"),
                "sweeps": [sweep_point],
            }
    return list(jobs.values())


def summarize_record(job, progress, process_seconds, return_code, timed_out):
    completed = progress.get("completed_updates", 0)
    update_times = progress.get("update_seconds", [])
    # SAGEflex discards its compilation update; EPyMARL's first update is warm-up.
    steady_times = update_times if job["framework"] == "sageflex" else update_times[1:]
    completed_steps = completed * job["transitions_per_update"]
    is_complete = not timed_out and return_code == 0 and completed == job["updates"]
    status = "completed" if is_complete else "timeout" if timed_out else "failed"
    process_throughput = completed_steps / process_seconds if completed_steps else None
    steady_seconds = sum(steady_times)
    steady_throughput = (
        len(steady_times) * job["transitions_per_update"] / steady_seconds
        if steady_times
        else None
    )
    # Archive-compatible system timing keeps EP subprocess wall time and the
    # SAGEflex whole-training window; neither discards an EP training update.
    if job["framework"] == "epymarl":
        observed_steps = progress.get("observed_env_transitions")
        training_seconds = process_seconds
        total_seconds = process_seconds
    else:
        training_seconds = progress.get("train_only_seconds")
        observed_steps = completed_steps if training_seconds is not None else None
        warmup_seconds = progress.get("compile_first_update_seconds")
        total_seconds = (
            training_seconds + warmup_seconds
            if training_seconds is not None and warmup_seconds is not None
            else None
        )
    usable = status in {"completed", "timeout"}
    training_throughput = (
        observed_steps / training_seconds
        if usable and observed_steps and training_seconds
        else None
    )
    total_throughput = (
        observed_steps / total_seconds
        if usable and observed_steps and total_seconds
        else None
    )
    return {
        **job,
        "status": status,
        "return_code": return_code,
        "completed_updates": completed,
        "completed_transitions": completed_steps,
        "process_seconds": process_seconds,
        "process_env_transitions_per_second": process_throughput,
        "process_agent_transitions_per_second": (
            process_throughput * job["num_agents"]
            if process_throughput is not None
            else None
        ),
        "steady_measured_updates": len(steady_times),
        "steady_update_seconds": steady_times,
        "steady_env_transitions_per_second": steady_throughput,
        "steady_agent_transitions_per_second": (
            steady_throughput * job["num_agents"]
            if steady_throughput is not None
            else None
        ),
        "compile_first_update_seconds": progress.get("compile_first_update_seconds"),
        "first_epymarl_update_seconds": (
            update_times[0] if update_times and job["framework"] == "epymarl" else None
        ),
        "observed_env_transitions": observed_steps,
        "archive_training_seconds": training_seconds,
        "archive_total_seconds": total_seconds,
        "archive_env_transitions_per_second": training_throughput,
        "archive_agent_transitions_per_second": (
            training_throughput * job["num_agents"] if training_throughput else None
        ),
        "archive_total_env_transitions_per_second": total_throughput,
        "archive_timing_scope": (
            "EPyMARL successful training environment steps / subprocess wall time, including partial rollouts."
            if job["framework"] == "epymarl"
            else "SAGEflex complete training environment steps / whole post-warm-up training wall time."
        ),
        "progress": progress,
    }


def execute_job(job, parameters, output, source_snapshot, source_digest):
    if job["framework"] == "epymarl":
        progress_directory = output / f"{job['id']}.env_steps"
        progress_directory.mkdir()
        job["env_step_progress_dir"] = str(progress_directory)
    job["process_timeout_seconds"] = (
        parameters.sageflex_timeout_sec
        if job["framework"] == "sageflex"
        else parameters.epymarl_timeout_sec
    )
    job_path = output / f"{job['id']}.job.json"
    job_path.write_text(json.dumps(job, indent=2) + "\n")
    environment = os.environ.copy()
    environment["CS1_WORKER"] = job["framework"]
    environment.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        MPLCONFIGDIR="/tmp/sageflex-cs1-mpl",
        PYTHONUNBUFFERED="1",
        XDG_CACHE_HOME=str(output / "cache"),
    )
    if job["framework"] == "sageflex":
        executable = sys.executable
        script = source_snapshot / "benchmarks/case_study_1/worker_scaling.py"
        environment.update(
            JAX_PLATFORMS=parameters.jax_platform, XLA_PYTHON_CLIENT_PREALLOCATE="false"
        )
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(source_snapshot / "src"), str(source_snapshot))
        )
        timeout = parameters.sageflex_timeout_sec
    else:
        executable = parameters.epymarl_python
        script = source_snapshot / "benchmarks/case_study_1/worker_scaling.py"
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["PYTHONPATH"] = str(source_snapshot)
        timeout = parameters.epymarl_timeout_sec
    command = [str(executable), str(script), str(job_path)]
    print(
        f"Running {job['id']} ({job['num_envs']} x {EPISODE_STEPS} steps/update)",
        flush=True,
    )
    started = time.perf_counter()
    timed_out = False
    with (output / f"{job['id']}.log").open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return_code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return_code = process.wait()
    elapsed = time.perf_counter() - started
    progress_path = job_path.with_suffix(".progress.json")
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    if job["framework"] == "epymarl":
        progress["observed_env_transitions"] = sum(
            int(path.read_text(encoding="ascii"))
            for path in progress_directory.glob("*.steps")
        )
        progress["env_step_counter_files"] = sorted(
            str(path) for path in progress_directory.glob("*.steps")
        )
    record = summarize_record(job, progress, elapsed, return_code, timed_out)
    record.update(source_sha256=source_digest, command=command)
    (output / f"{job['id']}.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(
        f"  {record['status']}: {record['completed_updates']}/{job['updates']} updates, {elapsed:.2f}s",
        flush=True,
    )
    return record


def run_experiments(parameters):
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_path = (
        Path(parameters.input_dir).resolve()
        if parameters.input_dir
        else output / "inputs"
    )
    if parameters.input_dir is None:
        preparation_environment = {
            **os.environ,
            "JAX_PLATFORMS": "cpu",
            "PYTHONPATH": os.pathsep.join((str(ROOT / "src"), str(ROOT))),
            "MPLCONFIGDIR": "/tmp/sageflex-cs1-mpl",
        }
        subprocess.run(
            [
                sys.executable,
                str(STUDY / "worker_scaling.py"),
                "prepare",
                str(dataset_path),
                str(parameters.data_size),
                parameters.transmission_case,
            ],
            env=preparation_environment,
            cwd=ROOT,
            check=True,
        )
    source_snapshot = output / "source"
    hashes, source_digest = capture_source(source_snapshot)
    epymarl = ROOT / "benchmarks/epymarl/epymarl"
    shutil.copytree(
        epymarl / "src",
        source_snapshot / "epymarl/src",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    epymarl_hashes = {
        str(path.relative_to(source_snapshot / "epymarl")): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted((source_snapshot / "epymarl/src").rglob("*"))
        if path.is_file()
    }
    input_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(dataset_path.iterdir())
        if path.is_file()
    }
    common_case = load_case(dataset_path / "case.npz")
    network_size = {
        "network_bus_count": len(common_case["bus"]),
        "network_branch_count": len(common_case["branch"]),
    }
    source_metadata = {
        **network_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": source_digest,
        "files": hashes,
        "git_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=ROOT, text=True
        ),
        "hardware": hardware_metadata(),
        "protocol": PROTOCOL,
        "system_timing": {
            "reference": "~/JAX_no_git_transnet_20260603.tar.gz",
            "epymarl": "Successful training environment steps, including partial rollouts, divided by subprocess wall time.",
            "sageflex": "Completed training environment steps divided by the synchronized whole post-warm-up training window; compile/first update separate.",
            "retained_current_protocol": "Complete96-step reset-per-update training with evaluation disabled in both systems.",
            "update_steady_metrics": "Additional diagnostics; not the archived system comparison denominator.",
        },
        "input_files": input_hashes,
        "epymarl": {
            "git_head": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=epymarl, text=True
            ).strip(),
            "git_status": subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=epymarl, text=True
            ),
            "files": epymarl_hashes,
        },
        "source_snapshots": [
            {"directory": "source", "source_sha256": source_digest, "files": hashes}
        ],
    }
    (output / "metadata.json").write_text(json.dumps(source_metadata, indent=2) + "\n")
    jobs = experiment_jobs(parameters, dataset_path, output)
    # EPyMARL results do not depend on SAGEflex learner implementation changes.
    jobs.sort(key=lambda job: job["framework"] != "epymarl")
    records = []
    started_sageflex = False
    for job in jobs:
        job.update(network_size)
        job["epymarl_source"] = str(output / "source/epymarl")
        if job["framework"] == "sageflex" and not started_sageflex:
            started_sageflex = True
            # Follow production updates completed while the CPU reference ran.
            if source_hashes() != hashes:
                source_snapshot = output / "source_sageflex"
                hashes, source_digest = capture_source(source_snapshot)
                source_metadata["source_snapshots"].append(
                    {
                        "directory": "source_sageflex",
                        "source_sha256": source_digest,
                        "files": hashes,
                    }
                )
                source_metadata.update(source_sha256=source_digest, files=hashes)
                print(
                    "Captured the latest SAGEflex source before GPU timing.", flush=True
                )
        records.append(
            execute_job(job, parameters, output, source_snapshot, source_digest)
        )
        (output / "results.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )
    columns = [
        "id",
        "framework",
        "num_agents",
        "num_envs",
        "episode_steps",
        "status",
        "completed_updates",
        "completed_transitions",
        "process_seconds",
        "process_env_transitions_per_second",
        "steady_env_transitions_per_second",
        "compile_first_update_seconds",
    ]
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    source_metadata["working_source_changed_during_run"] = source_hashes() != hashes
    (output / "metadata.json").write_text(json.dumps(source_metadata, indent=2) + "\n")
    print(f"Saved {len(records)} records to {output}", flush=True)
    return records


def run_worker_scaling(parameters):
    """Compare persistent EPyMARL process counts on the same prepared inputs."""
    output = Path(parameters.output_dir).resolve()
    output.mkdir(parents=True)
    records, campaigns = [], {}
    for case in parameters.transmission_cases:
        input_dir = (
            Path(parameters.network_input_root).resolve() / case / "inputs"
            if parameters.network_input_root
            else None
        )
        # Each pool and the GPU use the same prepared network and price profiles.
        pools = parameters.epymarl_workers
        for workers in pools if parameters.epymarl_only else (*pools, None):
            label = f"workers_{workers}" if workers is not None else "gpu"
            case_parameters = copy(parameters)
            case_parameters.transmission_case = case
            case_parameters.epymarl_envs = workers or 10
            case_parameters.skip_sageflex = workers is not None
            case_parameters.skip_epymarl = workers is None
            case_parameters.output_dir = str(output / case / label)
            case_parameters.input_dir = (
                str(input_dir) if input_dir is not None else None
            )
            selected = run_experiments(case_parameters)
            if input_dir is None:
                input_dir = Path(case_parameters.output_dir) / "inputs"
            metadata_path = Path(case_parameters.output_dir) / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            campaigns[f"{case}/{label}"] = {
                "metadata": str(metadata_path.relative_to(output)),
                "source_sha256": metadata["source_sha256"],
                "input_files": metadata["input_files"],
            }
            for record in selected:
                raw = f"{case}/{label}/{record['id']}.json"
                records.append(
                    {
                        **record,
                        "record_id": raw.removesuffix(".json"),
                        "raw_record": raw,
                    }
                )
            (output / "results.json").write_text(
                json.dumps(records, indent=2, allow_nan=False) + "\n"
            )
            (output / "metadata.json").write_text(
                json.dumps(
                    {
                        "experiment": "cs1_epymarl_worker_scaling",
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "campaigns": campaigns,
                        "agents": list(parameters.agents),
                        "worker_counts": list(parameters.epymarl_workers),
                        "process_timeout_seconds": parameters.epymarl_timeout_sec,
                        "target_updates": parameters.n_updates,
                        "scope": "Worker count and environment batch change together; compare observed environment throughput, not equal-work update latency.",
                    },
                    indent=2,
                )
                + "\n"
            )
    return records


CPU_COLOURS = {10: "#ba7345", 100: "#438575"}

CPU_MARKERS = {10: "o", 100: "s"}

GPU_COLOUR = "#32688e"

CASES = ("case14", "case118", "GBnetwork")

TITLES = {"case14": "14 buses", "case118": "118 buses", "GBnetwork": "GBnetwork"}


def plot_measured_work(axis, rows, coordinate, metric, colour, marker):
    """Use the same curve style for valid measurements under the fixed budget."""
    measured = sorted(
        (row[coordinate], row[metric])
        for row in rows
        if row["status"] in {"completed", "timeout"} and row[metric] is not None
    )
    if measured:
        x, y = zip(*measured, strict=True)
        axis.plot(
            x,
            y,
            color=colour,
            marker=marker,
            markersize=3,
            linestyle="--" if marker == "s" else "-",
            markerfacecolor="none" if marker == "s" else colour,
        )


def plot_worker_scaling(cpu_records, gpu_records, output, gpu_batch_size=100):
    """Show physical throughput and endpoint GPU/CPU ratios on one row."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter
    from benchmarks.paper_style import STYLE, save_figure

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            1, 3, figsize=(5.5, 2.15), layout="constrained", sharey=True
        )
        for column, case in enumerate(CASES):
            axis = axes[column]
            cpu = [row for row in cpu_records if row["transmission_case"] == case]
            gpu = [
                row
                for row in gpu_records
                if row["transmission_case"] == case and row["num_envs"] == gpu_batch_size
            ]
            populations = [row["num_agents"] for row in cpu + gpu]
            plot_measured_work(
                axis,
                gpu,
                "num_agents",
                "archive_env_transitions_per_second",
                GPU_COLOUR,
                "D",
            )
            endpoint = max(row["num_agents"] for row in gpu)
            endpoint_gpu = next(row for row in gpu if row["num_agents"] == endpoint)
            axis.text(
                0.97,
                0.62,
                f"N={endpoint}",
                transform=axis.transAxes,
                ha="right",
                fontsize=6.5,
            )
            for index, workers in enumerate((10, 100)):
                selected = [row for row in cpu if row["num_envs"] == workers]
                plot_measured_work(
                    axis,
                    selected,
                    "num_agents",
                    "archive_env_transitions_per_second",
                    CPU_COLOURS[workers],
                    CPU_MARKERS[workers],
                )
                endpoint_cpu = next(
                    row for row in selected if row["num_agents"] == endpoint
                )
                gpu_rate = endpoint_gpu["archive_env_transitions_per_second"]
                cpu_rate = endpoint_cpu["archive_env_transitions_per_second"]
                if gpu_rate is not None and cpu_rate is not None:
                    ratio = gpu_rate / cpu_rate
                    label = f"{ratio:,.0f}" if ratio >= 100 else f"{ratio:.1f}"
                    axis.text(
                        0.97,
                        0.53 - index * 0.09,
                        f"GPU/CPU{workers}: {label}×",
                        transform=axis.transAxes,
                        ha="right",
                        fontsize=6.5,
                        color="#303030",
                    )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(min(populations) / 1.1, max(populations) * 1.1)
            ticks = sorted({10, 100, 1000, max(populations)})
            axis.set_xticks(ticks, [str(population) for population in ticks])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_xlabel("Number of agents")
            axis.set_title(TITLES[case])
            axis.text(
                0.0,
                1.04,
                f"({chr(97 + column)})",
                transform=axis.transAxes,
                fontweight="bold",
            )
            axis.tick_params(direction="out", length=3)
        axes[0].set_ylabel("Env steps / s")
        handles = [
            Line2D(
                [],
                [],
                color=GPU_COLOUR,
                marker="D",
                markersize=3,
                label="SAGEflex: warm GPU",
            )
        ]
        handles += [
            Line2D(
                [],
                [],
                color=CPU_COLOURS[workers],
                marker=CPU_MARKERS[workers],
                markersize=3,
                markerfacecolor="none" if workers == 100 else CPU_COLOURS[workers],
                linestyle="--" if workers == 100 else "-",
                label=f"EPyMARL: {workers} workers",
            )
            for workers in (10, 100)
        ]
        figure.legend(
            handles=handles,
            loc="outside upper center",
            ncol=3,
            frameon=False,
            fontsize=6.5,
        )
        save_figure(figure, output, "epymarl_workers")
    return figure


if os.environ.get("CS1_WORKER") != "epymarl":
    from dataclasses import dataclass
    from flax import struct
    import jax
    import jax.numpy as jnp
    import numpy as np
    from sageflex.envs.grid_env import GridEnv
    from sageflex.networks.api import NetworkNumericBounds, NetworkNumericPrecision
    from sageflex.networks.transmission import TransmissionNetwork
    from pathlib import Path
    from sageflex import build_experiment
    from sageflex.algorithms.ippo import IPPO, TrainingConfig

    @struct.dataclass
    class EnvironmentParameters:
        case_path: str = struct.field(pytree_node=False)
        linear_solver: str = struct.field(pytree_node=False, default="spineax_cudss")
        max_iterations: int = struct.field(pytree_node=False, default=100)
        tolerance: float = struct.field(pytree_node=False, default=1e-5)
        capacity_scale: float = 1.0
        v_min: float = 0.94
        v_max: float = 1.06
        line_amp_limit: float = 300.0
        line_mva_limit: float = 2500.0
        solver_failure_penalty: float = 0.0

    @dataclass(frozen=True)
    class DirectTransmissionNetwork:
        """Convert import-positive meter kW to the standalone solver's bus pu."""

        transmission: TransmissionNetwork
        meter_to_bus: jax.Array
        max_iterations: int
        tolerance: float
        profile_requirements: tuple = ()

        @property
        def injection_component_abs_limit(self):
            return np.float32(np.sqrt(np.finfo(np.float32).max) / 16)

        @property
        def numeric_precision(self):
            return NetworkNumericPrecision(
                "float32", "float64", "complex128", "float32", True
            )

        def numeric_bounds(self, aggregate_p_abs_kW, aggregate_q_abs_kVAr):
            finite_measurement_limit = np.float32(
                np.sqrt(np.finfo(np.float32).max) / 16
            )
            return NetworkNumericBounds(
                np.float32(aggregate_p_abs_kW),
                np.float32(aggregate_q_abs_kVAr),
                finite_measurement_limit,
                finite_measurement_limit,
                finite_measurement_limit,
            )

        def initial_solver_state(self):
            return self.transmission.initial_solver_state()

        def solve_pf(self, p_kW, q_kVAr, *, solver_state=None, adjoint_diagnostic=None):
            p_inj, q_inj = self.transmission.specified_power()
            base_kVA = self.transmission.base_mva * 1000.0
            p_inj = p_inj.at[self.meter_to_bus].add(
                -p_kW.astype(jnp.float64) / base_kVA
            )
            q_inj = q_inj.at[self.meter_to_bus].add(
                -q_kVAr.astype(jnp.float64) / base_kVA
            )
            power_flow = self.transmission.solve_pf(
                p_inj,
                q_inj,
                solver_state=solver_state,
                max_iterations=self.max_iterations,
                convergence_tolerance=self.tolerance,
                adjoint_diagnostic=adjoint_diagnostic,
            )
            return power_flow.replace(
                substation_p_kW=jnp.sum(p_kW), substation_q_kVAr=jnp.sum(q_kVAr)
            )

    class TransNetEnv(GridEnv):
        """Connect battery agents directly to the common balanced AC case."""

        @classmethod
        def network_profile_requirements(cls, config):
            return ()

        def build_network(
            self,
            *,
            network_name,
            network_seed,
            hours,
            dt,
            environment_parameters,
            network,
        ):
            parameters = environment_parameters
            self.global_constraint_names = [
                "transmission_voltage",
                "transmission_lineflow",
            ]
            self.global_constraint_raw_names = {
                "transmission_voltage": "transmission_voltage_pu",
                "transmission_lineflow": "transmission_lineflow_mva",
            }
            if network is None:
                case = load_case(parameters.case_path)
                transmission = TransmissionNetwork.from_ppc(
                    case,
                    case_name=network_name,
                    transmission_linear_solver=parameters.linear_solver,
                    v_min=parameters.v_min,
                    v_max=parameters.v_max,
                    line_mva_limit=parameters.line_mva_limit,
                )
                case_rows = connection_bus_rows(case["bus"], self.num_agents)
                solver_rows = {
                    int(bus): row
                    for row, bus in enumerate(np.asarray(transmission.bus_ids))
                }
                mapping = [solver_rows[int(bus)] for bus in case["bus"][case_rows, 0]]
                network = DirectTransmissionNetwork(
                    transmission,
                    jnp.asarray(mapping, dtype=jnp.int32),
                    parameters.max_iterations,
                    parameters.tolerance,
                )
            self.set_network(network)
            self.voltage_normalisation = np.float32(
                (parameters.v_max - parameters.v_min) / 2 * self.episode_length
            )
            self.line_normalisation = np.float32(
                parameters.line_mva_limit * self.episode_length
            )

        def network_step(
            self, state, meter_p_kW, meter_q_kVAr, *, adjoint_diagnostic=None
        ):
            power_flow = self.network.solve_pf(
                meter_p_kW,
                meter_q_kVAr,
                solver_state=state.network_state,
                adjoint_diagnostic=adjoint_diagnostic,
            )
            measurements = power_flow.measurements
            voltage = measurements.bus_voltage_pu
            next_state = state.replace(
                network_state=power_flow.solver_state,
                substation_p_kW=power_flow.substation_p_kW,
                v_min_A=jnp.min(voltage),
                v_max_A=jnp.max(voltage),
                v_min_B=jnp.min(voltage),
                v_max_B=jnp.max(voltage),
                v_min_C=jnp.min(voltage),
                v_max_C=jnp.max(voltage),
                max_line_loading=jnp.max(measurements.line_flow_MVA),
            )
            device_voltage = voltage[self.network.meter_to_bus[self.device_to_agent]]
            return next_state, power_flow, device_voltage

        def costs(
            self,
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        ):
            costs = super().costs(
                previous_state,
                actions,
                device_output,
                agent_metrics,
                power_flow_output,
                next_state,
            )
            # A failed AC solve invalidates this comparison just as runpp raises.
            return costs.replace(
                normalised_global_extra=jnp.where(
                    power_flow_output.status.converged,
                    costs.normalised_global_extra,
                    jnp.nan,
                )
            )

        def constraints(
            self,
            previous_state,
            actions,
            device_output,
            agent_metrics,
            power_flow_output,
            next_state,
        ):
            constraints = super().constraints(
                previous_state,
                actions,
                device_output,
                agent_metrics,
                power_flow_output,
                next_state,
            )
            transmission = self.network.transmission
            voltage = power_flow_output.measurements.bus_voltage_pu[
                transmission.voltage_constraint_indices
            ]
            voltage_violation, voltage_margin = self._two_sided_constraint(
                jnp.max(self.environment_parameters.v_min - voltage),
                jnp.max(voltage - self.environment_parameters.v_max),
            )
            line_margin = jnp.max(power_flow_output.measurements.line_flow_MVA) - (
                self.environment_parameters.line_mva_limit
            )
            line_violation = jax.nn.relu(line_margin)
            return constraints.replace(
                normalised_global_violations={
                    "transmission_voltage": voltage_violation
                    / self.voltage_normalisation,
                    "transmission_lineflow": line_violation / self.line_normalisation,
                },
                normalised_global_margins={
                    "transmission_voltage": voltage_margin / self.voltage_normalisation,
                    "transmission_lineflow": line_margin / self.line_normalisation,
                },
                raw_global_violations={
                    "transmission_voltage_pu": voltage_violation,
                    "transmission_lineflow_mva": line_violation,
                },
                raw_global_margins={
                    "transmission_voltage_pu": voltage_margin,
                    "transmission_lineflow_mva": line_margin,
                },
                global_applicability={
                    name: power_flow_output.status.converged
                    for name in self.global_constraint_names
                },
            )

    def training_config(job):
        agents = []
        for index, (capacity, power, target, solar_scale) in enumerate(
            battery_parameters(job["num_agents"], job["capacity_scaler"])
        ):
            agents.append(
                {
                    "agent_name": f"bat_{index}",
                    "devices": [
                        {
                            "type": "battery",
                            "device_name": "storage",
                            "capacity": float(capacity),
                            "max_power": float(power),
                            "end_soc_target": float(target),
                        },
                        {
                            "type": "demand",
                            "device_name": "demand",
                            "peak_power_kW": 1.0,
                        },
                        {
                            "type": "solar",
                            "device_name": "solar",
                            "peak_power_kW": float(power * solar_scale),
                        },
                    ],
                }
            )
        return TrainingConfig(
            algorithm=IPPO,
            environment=TransNetEnv,
            network_name=job["transmission_case"],
            data_path="cs1-transnet",
            agent_configs=agents,
            action_type="discrete",
            discrete_action_bins=5,
            seed=SEED,
            num_parallel_envs=job["num_envs"],
            steps_per_environment_per_update=EPISODE_STEPS,
            training_updates=job["updates"],
            ppo_epochs=PPO_EPOCHS,
            num_minibatches=1,
            hidden_dims=HIDDEN_DIMS,
            learning_rate=3e-4,
            gamma=0.9999,
            gae_lambda=0.95,
            clip_epsilon=0.2,
            entropy_coefficient=0.002,
            value_loss_coefficient=0.25,
            max_gradient_norm=0.5,
            activation="relu",
            anneal_learning_rate=False,
            tracking_mode="disabled",
            test_fraction=0.25,
            validation_fraction=0.0,
            constraint_penalties={
                "soc_step": 50.0,
                "soc_end": 50.0,
                "transmission_voltage": 50.0,
                "transmission_lineflow": 50.0,
            },
            profile_assignments={
                "assignment": {
                    "agents": "shared",
                    "devices": {
                        "demand": "shared",
                        "solar": "shared",
                    },
                },
                "assignment_seed": SEED,
            },
            environment_options={
                "environment_parameters": EnvironmentParameters(
                    case_path=str(Path(job["dataset_path"]) / "case.npz"),
                    linear_solver=job["linear_solver"],
                    max_iterations=job["max_iterations"],
                    tolerance=job["tolerance"],
                    line_mva_limit=job["line_mva_limit"],
                )
            },
        )

    def run_sageflex(job, progress_path):
        config = training_config(job)
        progress = {
            "completed_updates": 0,
            "update_seconds": [],
            "metrics": [],
            "num_envs": job["num_envs"],
            "episode_steps": EPISODE_STEPS,
            "devices": [str(device) for device in jax.devices()],
            "backend": jax.default_backend(),
        }
        with build_experiment(
            config, purpose="training", data_path=job["dataset_path"]
        ) as runtime:
            learner = runtime.learner
            state = learner.initialize(jax.random.PRNGKey(SEED))
            batches = runtime.episode_provider.batches(
                split="train",
                batch_size=job["num_envs"],
                seed=SEED,
                shuffle=True,
                repeat=True,
            )
            snapshot = batches.snapshot()
            batch = next(batches)
            started = time.perf_counter()
            warmed_state, metrics = learner.update(state, batch.profiles)
            jax.block_until_ready((warmed_state, metrics.metric_values))
            progress["compile_first_update_seconds"] = time.perf_counter() - started
            if not np.all(np.isfinite(np.asarray(metrics.metric_values))):
                raise FloatingPointError(
                    "Non-finite compilation-update metrics; invalid physical case."
                )
            progress["metric_names"] = list(learner.metric_names)
            del warmed_state, metrics, batch
            batches.close()
            batches = runtime.episode_provider.restore_batches(snapshot)
            temporary = progress_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(progress, indent=2) + "\n")
            temporary.replace(progress_path)
            training_started = time.perf_counter()
            try:
                for update in range(job["updates"]):
                    started = time.perf_counter()
                    batch = next(batches)
                    state, metrics = learner.update(state, batch.profiles)
                    jax.block_until_ready((state, metrics.metric_values))
                    elapsed = time.perf_counter() - started
                    metric_values = np.asarray(metrics.metric_values, dtype=np.float64)
                    if not np.all(np.isfinite(metric_values)):
                        raise FloatingPointError(
                            "Non-finite learner metrics; no valid timing result."
                        )
                    progress["update_seconds"].append(elapsed)
                    progress["metrics"].append(metric_values.tolist())
                    progress["completed_updates"] = update + 1
                    temporary.write_text(json.dumps(progress, indent=2) + "\n")
                    temporary.replace(progress_path)
                    print(
                        f"SAGEflex update {update + 1}/{job['updates']}: {elapsed:.6f}s",
                        flush=True,
                    )
                jax.block_until_ready((state, metrics.metric_values))
                progress["train_only_seconds"] = time.perf_counter() - training_started
            finally:
                batches.close()
        progress["status"] = "completed"
        progress["jax_x64"] = bool(jax.config.jax_enable_x64)
        temporary.write_text(json.dumps(progress, indent=2) + "\n")
        temporary.replace(progress_path)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare_inputs(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
    else:
        job_path = Path(sys.argv[1])
        job = json.loads(job_path.read_text())
        if job["framework"] == "epymarl":
            run_epymarl(job_path)
        else:
            run_sageflex(job, job_path.with_suffix(".progress.json"))
