"""
IEEE13 DistNet scaling benchmark for SAGEflex vs EPyMARL.

The benchmark keeps total flexible battery capacity roughly constant as the
number of agents grows:

    effective_capacity_scaler = 80 * 5 / n_agents

Run from repo root with plain Python:

    python benchmarks/epymarl/scale_distnet.py \
        --network ieee13 \
        --agents 5,10,30,100,300,1000 \
        --n-updates 30 \
        --epymarl-timeout-sec 300 \
        --sageflex-timeout-sec 600
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter


REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).resolve().parent
EPYMARL_DIR = BENCHMARK_DIR / "epymarl"
RESULTS_DIR = BENCHMARK_DIR / "results"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "conf"))
sys.path.insert(0, str(BENCHMARK_DIR))

N_STEPS = 96
N_ENVS = 10
ENV_STEPS_PER_UPDATE = N_ENVS * N_STEPS
PPO_EPOCHS = 10
EPYMARL_Q_NSTEP = 5
SAGEFLEX_DATA_PIPELINE = "agent_meter_grain_v2"
SAGEFLEX_TIMING_CONTRACT = "external_jit_plus_train_only_v1"
HIDDEN_DIM = 16
SEED = 42
EPYMARL_CONFIG = "ippo_ns"

BASE_N_AGENTS = 5
SAGEFLEX_AUTO_CAPACITY_SCALER = 80.0
BASE_NET_INDICES = [0, 5, 14, 23, 31]
BASE_BATTERIES = [
    dict(capacity=8.0, max_power=3.5, end_soc_target=4.0),
    dict(capacity=9.0, max_power=4.0, end_soc_target=4.5),
    dict(capacity=7.5, max_power=3.2, end_soc_target=3.75),
    dict(capacity=8.5, max_power=3.7, end_soc_target=4.25),
    dict(capacity=10.0, max_power=4.4, end_soc_target=5.0),
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scale IEEE13 DistNet IPPO across agent counts."
    )
    parser.add_argument("--network", default="ieee13", choices=["ieee13"])
    parser.add_argument("--agents", default="5,10,30,100,300,1000")
    parser.add_argument("--fixed-agent", type=int, default=1000)
    parser.add_argument("--jax-envs", default="10,20,40,80,160")
    parser.add_argument("--n-updates", type=int, default=30)
    parser.add_argument("--epymarl-timeout-sec", type=float, default=300.0)
    parser.add_argument("--sageflex-timeout-sec", type=float, default=600.0)
    parser.add_argument("--data-size", type=int, default=32)
    parser.add_argument("--out-prefix", default="distnet_scaling_ieee13")
    parser.add_argument("--skip-epymarl", action="store_true")
    parser.add_argument("--skip-sageflex", action="store_true")
    parser.add_argument("--skip-env-sweep", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _positive_int_list(text: str, name: str) -> list[int]:
    vals = [int(x.strip()) for x in text.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"{name} must contain positive integers.")
    return vals


def _agent_list(text: str) -> list[int]:
    return _positive_int_list(text, "--agents")


def _jax_env_list(text: str) -> list[int]:
    return _positive_int_list(text, "--jax-envs")


def _jax_steps_for_envs(n_envs: int) -> int:
    return max(1, int(math.ceil(ENV_STEPS_PER_UPDATE / float(n_envs))))


def _capacity_scaler(n_agents: int) -> float:
    return SAGEFLEX_AUTO_CAPACITY_SCALER * BASE_N_AGENTS / float(n_agents)


def _pre_scale_for_sageflex(n_agents: int) -> float:
    return BASE_N_AGENTS / float(n_agents)


def _tag(prefix: str, n_agents: int, n_updates: int) -> str:
    return f"{prefix}_distnet_ieee13_n{n_agents}_u{n_updates}"


def _jax_tag(n_agents: int, n_updates: int, n_envs: int, n_steps: int) -> str:
    if int(n_envs) == N_ENVS and int(n_steps) == N_STEPS:
        return _tag("jax", n_agents, n_updates)
    return f"jax_distnet_ieee13_n{n_agents}_e{n_envs}_s{n_steps}_u{n_updates}"


def _save_npz(tag: str, h: dict) -> None:
    path = RESULTS_DIR / f"{tag}.npz"
    np.savez(path, **{k: np.asarray(v) for k, v in h.items()})
    print(f"    saved {path}", flush=True)


def _load_npz(tag: str) -> dict | None:
    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def _matching_npz(
    tag: str,
    n_agents: int,
    n_updates: int,
    n_envs: int | None = None,
    n_steps: int | None = None,
    data_size: int | None = None,
    data_pipeline: str | None = None,
    timing_contract: str | None = None,
) -> dict | None:
    h = _load_npz(tag)
    if h is None:
        return None
    try:
        if int(np.asarray(h["n_agents"]).flat[0]) != int(n_agents):
            return None
        if int(np.asarray(h["n_updates"]).flat[0]) != int(n_updates):
            return None
        if n_envs is not None and int(np.asarray(h["n_envs"]).flat[0]) != int(n_envs):
            return None
        if n_steps is not None and int(np.asarray(h["n_steps"]).flat[0]) != int(n_steps):
            return None
        if data_size is not None and int(np.asarray(h["data_size"]).flat[0]) != int(data_size):
            return None
        if data_pipeline is not None:
            stored_pipeline = str(np.asarray(h["data_pipeline"]).flat[0])
            if stored_pipeline != data_pipeline:
                return None
        if timing_contract is not None:
            stored_contract = str(np.asarray(h["timing_contract"]).flat[0])
            if stored_contract != timing_contract:
                return None
        return h
    except Exception:
        return None


def _parse_sacred_metrics(run_dir: Path) -> dict:
    mp = run_dir / "metrics.json"
    if not mp.exists():
        return {}
    raw = json.load(open(mp))
    h: dict = {}
    for key, data in raw.items():
        h[key] = np.asarray(data.get("values", []))
        h[key + "_steps"] = np.asarray(data.get("steps", []))
    if "total_return_mean" in h and "return_mean" not in h:
        h["return_mean"] = h["total_return_mean"]
        h["return_mean_steps"] = h["total_return_mean_steps"]
    return h


def _find_latest_sacred_run(env_key: str, alg_name: str) -> Path | None:
    base = EPYMARL_DIR / "results" / "sacred" / alg_name / env_key
    if not base.exists():
        return None
    runs = sorted(
        (p for p in base.iterdir() if p.is_dir() and p.name.isdigit()),
        key=lambda p: p.stat().st_mtime,
    )
    return runs[-1] if runs else None


def _epymarl_cmd(n_updates: int) -> list[str]:
    t_max = max(0, n_updates * ENV_STEPS_PER_UPDATE - 1)
    helper = str(BENCHMARK_DIR / "run_epymarl.py")
    return [
        "conda", "run", "-n", "epymarl", "python", helper,
        f"--config={EPYMARL_CONFIG}", "--env-config=gymma", "with",
        "env_args.key=DistNetBattery-v0",
        f"env_args.time_limit={N_STEPS}",
        f"seed={SEED}",
        f"t_max={t_max}",
        "runner=parallel",
        f"batch_size_run={N_ENVS}",
        f"buffer_size={N_ENVS}",
        f"batch_size={N_ENVS}",
        "lr=3e-4",
        "gamma=0.9999",
        "eps_clip=0.2",
        "entropy_coef=0.002",
        f"epochs={PPO_EPOCHS}",
        f"q_nstep={EPYMARL_Q_NSTEP}",
        f"hidden_dim={HIDDEN_DIM}",
        "grad_norm_clip=0.5",
        "target_update_interval_or_tau=0.01",
        "use_rnn=False",
        "obs_agent_id=False",
        "obs_last_action=False",
        "standardise_rewards=False",
        "standardise_returns=False",
        "common_reward=False",
        "test_interval=999999999",
        f"runner_log_interval={ENV_STEPS_PER_UPDATE}",
        "use_wandb=False",
        "use_cuda=False",
        "checkpoint_path=''",
    ]


def _completed_env_steps(h: dict, target_env_steps: int) -> int:
    steps = np.asarray(h.get("return_mean_steps", []), dtype=float).ravel()
    if len(steps):
        return int(min(float(np.max(steps)), float(target_env_steps)))
    returns = np.asarray(h.get("return_mean", []), dtype=float).ravel()
    if len(returns):
        return int(min(len(returns) * ENV_STEPS_PER_UPDATE, target_env_steps))
    return 0


def _run_epymarl_timeout(
    n_agents: int,
    n_updates: int,
    timeout_sec: float,
    data_size: int,
) -> dict:
    target_env_steps = n_updates * ENV_STEPS_PER_UPDATE
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["DISTNET_BATTERY_KWARGS_JSON"] = json.dumps(
        {"n_agents": n_agents, "data_size": data_size}
    )

    print(
        f"  [EPyMARL n={n_agents}] target_updates={n_updates} "
        f"timeout={timeout_sec:.0f}s scaler={_capacity_scaler(n_agents):.4g}",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        _epymarl_cmd(n_updates),
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    status = "completed"
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        status = "timeout"
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            stdout, stderr = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            stdout, stderr = proc.communicate()
    elapsed = time.perf_counter() - t0

    if proc.returncode not in (0, None) and status != "timeout":
        status = "failed"

    run_dir = _find_latest_sacred_run("DistNetBattery-v0", EPYMARL_CONFIG)
    h = _parse_sacred_metrics(run_dir) if run_dir else {}
    completed_env_steps = _completed_env_steps(h, target_env_steps)
    completed_updates = completed_env_steps / float(ENV_STEPS_PER_UPDATE)
    env_steps_per_sec = completed_env_steps / elapsed if elapsed > 0 else 0.0
    agent_steps_per_sec = env_steps_per_sec * n_agents

    h.update(
        {
            "status": np.asarray([status]),
            "total_time": np.asarray([elapsed]),
            "completed_env_steps": np.asarray([completed_env_steps]),
            "completed_updates": np.asarray([completed_updates]),
            "env_steps_per_sec": np.asarray([env_steps_per_sec]),
            "agent_steps_per_sec": np.asarray([agent_steps_per_sec]),
            "target_env_steps": np.asarray([target_env_steps]),
            "env_steps_per_update": np.asarray([ENV_STEPS_PER_UPDATE]),
            "n_updates": np.asarray([n_updates]),
            "n_agents": np.asarray([n_agents]),
            "n_envs": np.asarray([N_ENVS]),
            "n_steps": np.asarray([N_STEPS]),
            "ppo_epochs": np.asarray([PPO_EPOCHS]),
            "data_size": np.asarray([data_size]),
            "capacity_scaler": np.asarray([_capacity_scaler(n_agents)]),
            "epymarl_config": np.asarray([EPYMARL_CONFIG]),
            "epymarl_q_nstep": np.asarray([EPYMARL_Q_NSTEP]),
        }
    )

    if status == "failed":
        print("    EPyMARL failed; stderr tail:", stderr[-1000:], flush=True)
    print(
        f"    status={status} elapsed={elapsed:.1f}s "
        f"completed_updates={completed_updates:.2f} "
        f"agent_steps/s={agent_steps_per_sec:.1f}",
        flush=True,
    )
    return h


def _build_sageflex_agent_configs(n_agents: int) -> list[dict]:
    pre_scale = _pre_scale_for_sageflex(n_agents)
    agents = []
    for idx in range(int(n_agents)):
        bat = dict(BASE_BATTERIES[idx % len(BASE_BATTERIES)])
        bat["capacity"] = float(bat["capacity"]) * pre_scale
        bat["max_power"] = float(bat["max_power"]) * pre_scale
        bat["end_soc_target"] = float(bat["end_soc_target"]) * pre_scale
        bat["net_index"] = BASE_NET_INDICES[idx % len(BASE_NET_INDICES)]
        agents.append(
            dict(
                agent_name=f"bat_{idx}",
                devices=[
                    dict(type="battery", device_name="battery_main", **bat),
                    dict(
                        type="demand",
                        device_name="demand_main",
                        peak_power_kW=4.0,
                        net_index=bat["net_index"],
                    ),
                    dict(
                        type="solar",
                        device_name="solar_main",
                        peak_power_kW=3.0,
                        net_index=bat["net_index"],
                    ),
                ],
            )
        )
    return agents


def _sageflex_raw_config(
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> dict:
    import importlib

    raw = dict(importlib.import_module("ippo_ieee13_d5").config)
    raw["agent_configs"] = _build_sageflex_agent_configs(n_agents)
    raw["episodes_per_batch"] = n_envs
    raw["num_primal_steps"] = n_updates
    raw["num_envstep_per_update"] = n_steps
    raw["ppo_epochs"] = PPO_EPOCHS
    raw["print_every"] = max(1, n_updates // 5)
    return raw


def _run_sageflex_distnet_inprocess(
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> dict:
    from sageflex.algorithms.ippo import IPPOTrainer, TrainingConfig
    from sageflex.data.runner_support import build_episode_provider
    from sageflex.envs.device_catalog import DEVICE_SPECS, build_profile_requirements

    raw = _sageflex_raw_config(n_agents, n_updates, n_envs, n_steps)
    fields = TrainingConfig.__dataclass_fields__
    cfg = TrainingConfig(**{k: v for k, v in raw.items() if k in fields})
    cfg.agent_configs = raw["agent_configs"]
    cfg.constraint_coeffs = raw["constraint_coeffs"]
    cfg.episode_provider = build_episode_provider(
        agent_configs=cfg.agent_configs,
        profile_requirements=build_profile_requirements(
            cfg.agent_configs,
            DEVICE_SPECS,
        ),
        profile_data=cfg.profile_data,
        episode_length=cfg.episode_length,
        episodes_per_batch=cfg.episodes_per_batch,
        test_prop=cfg.test_prop,
        validation_prop=cfg.validation_prop,
        seed=cfg.seed,
        purpose="training",
        data_storage=cfg.data_storage,
    )

    print(
        f"  [SAGEflex n={n_agents}] updates={n_updates} "
        f"n_envs={n_envs} steps/update/env={n_steps} "
        f"env_steps/update={n_envs * n_steps} "
        f"effective_scaler={_capacity_scaler(n_agents):.4g}",
        flush=True,
    )
    try:
        print("    constructing trainer...", flush=True)
        trainer = IPPOTrainer(cfg)
        actual_n = int(trainer.env.num_agents)
        print("    warming up JIT...", flush=True)

        t_jit0 = time.perf_counter()
        trainer._warmup()
        jit_time = time.perf_counter() - t_jit0

        t0 = time.perf_counter()
        _, history = trainer.train(warmup=False)
        train_time = time.perf_counter() - t0
        total_time = jit_time + train_time
    finally:
        cfg.episode_provider.close()
    env_steps = n_updates * n_envs * n_steps
    env_steps_per_sec = env_steps / total_time if total_time > 0 else 0.0
    agent_steps_per_sec = env_steps_per_sec * actual_n

    history.update(
        {
            "status": ["completed"],
            "total_time": [total_time],
            "jit_time": [jit_time],
            "train_only_time": [train_time],
            "completed_env_steps": [env_steps],
            "completed_updates": [n_updates],
            "env_steps_per_sec": [env_steps_per_sec],
            "agent_steps_per_sec": [agent_steps_per_sec],
            "target_env_steps": [env_steps],
            "env_steps_per_update": [n_envs * n_steps],
            "n_updates": [n_updates],
            "n_agents": [actual_n],
            "n_envs": [n_envs],
            "n_steps": [n_steps],
            "ppo_epochs": [PPO_EPOCHS],
            "capacity_scaler": [_capacity_scaler(n_agents)],
            "data_pipeline": [SAGEFLEX_DATA_PIPELINE],
            "timing_contract": [SAGEFLEX_TIMING_CONTRACT],
        }
    )
    print(
        f"    total={total_time:.1f}s jit={jit_time:.1f}s train={train_time:.1f}s "
        f"agent_steps/s={agent_steps_per_sec:.1f}",
        flush=True,
    )
    return history


def _run_sageflex_distnet(
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    tag: str,
    timeout_sec: float,
) -> dict:
    code = (
        "import sys; "
        "sys.path.insert(0, '.'); "
        "from benchmarks.epymarl.scale_distnet import "
        "_run_sageflex_distnet_inprocess, _save_npz; "
        f"h = _run_sageflex_distnet_inprocess({n_agents}, {n_updates}, {n_envs}, {n_steps}); "
        f"_save_npz({tag!r}, h)"
    )
    cmd = ["uv", "run", "python", "-c", code]
    print("  [SAGEflex] $ " + " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), start_new_session=True)
    status = "completed"
    try:
        proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        status = "timeout"
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
    elapsed = time.perf_counter() - t0

    if status == "timeout":
        h = _sageflex_incomplete_result(
            status=status,
            elapsed=elapsed,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
        )
        print(
            f"    SAGEflex timeout after {elapsed:.1f}s; saved incomplete result",
            flush=True,
        )
        _save_npz(tag, h)
        return h

    if proc.returncode != 0:
        h = _sageflex_incomplete_result(
            status="failed",
            elapsed=elapsed,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
        )
        print(f"    SAGEflex failed rc={proc.returncode}; saved incomplete result", flush=True)
        _save_npz(tag, h)
        return h

    h = _load_npz(tag)
    if h is None:
        h = _sageflex_incomplete_result(
            status="missing_result",
            elapsed=elapsed,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
        )
        print(f"    SAGEflex subprocess finished but {tag}.npz was not written.", flush=True)
        _save_npz(tag, h)
    return h


def _sageflex_incomplete_result(
    *,
    status: str,
    elapsed: float,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> dict:
    target_env_steps = n_updates * n_envs * n_steps
    return {
        "status": np.asarray([status]),
        "total_time": np.asarray([elapsed]),
        "jit_time": np.asarray([np.nan]),
        "train_only_time": np.asarray([np.nan]),
        "completed_env_steps": np.asarray([0]),
        "completed_updates": np.asarray([0.0]),
        "env_steps_per_sec": np.asarray([np.nan]),
        "agent_steps_per_sec": np.asarray([np.nan]),
        "target_env_steps": np.asarray([target_env_steps]),
        "env_steps_per_update": np.asarray([n_envs * n_steps]),
        "n_updates": np.asarray([n_updates]),
        "n_agents": np.asarray([n_agents]),
        "n_envs": np.asarray([n_envs]),
        "n_steps": np.asarray([n_steps]),
        "ppo_epochs": np.asarray([PPO_EPOCHS]),
        "capacity_scaler": np.asarray([_capacity_scaler(n_agents)]),
        "data_pipeline": np.asarray([SAGEFLEX_DATA_PIPELINE]),
        "timing_contract": np.asarray([SAGEFLEX_TIMING_CONTRACT]),
    }


def _scalar(h: dict | None, key: str, default=np.nan):
    if h is None or key not in h:
        return default
    arr = np.asarray(h[key]).ravel()
    return arr[0] if len(arr) else default


def _status(h: dict | None, default: str = "skipped") -> str:
    return str(_scalar(h, "status", default))


def _throughput_from_time(agent_steps: float, seconds: float) -> float:
    if not np.isfinite(agent_steps) or not np.isfinite(seconds) or seconds <= 0:
        return np.nan
    return agent_steps / seconds


def _row(experiment: str, n_agents: int, ep: dict | None, jax_h: dict | None) -> dict:
    ep_agent_sps = float(_scalar(ep, "agent_steps_per_sec", 0.0))
    jax_agent_sps = float(_scalar(jax_h, "agent_steps_per_sec", 0.0))
    jax_completed_env_steps = float(_scalar(jax_h, "completed_env_steps", 0.0))
    jax_actual_agents = float(_scalar(jax_h, "n_agents", n_agents))
    jax_train_s = float(_scalar(jax_h, "train_only_time", np.nan))
    jax_train_agent_steps = jax_completed_env_steps * jax_actual_agents
    jax_train_agent_sps = _throughput_from_time(jax_train_agent_steps, jax_train_s)
    speedup_incl_jit = np.nan
    speedup_excl_jit = np.nan
    if np.isfinite(ep_agent_sps) and np.isfinite(jax_agent_sps) and ep_agent_sps > 0 and jax_agent_sps > 0:
        speedup_incl_jit = jax_agent_sps / ep_agent_sps
    if np.isfinite(ep_agent_sps) and np.isfinite(jax_train_agent_sps) and ep_agent_sps > 0 and jax_train_agent_sps > 0:
        speedup_excl_jit = jax_train_agent_sps / ep_agent_sps
    return {
        "experiment": experiment,
        "n_agents": n_agents,
        "capacity_scaler": _capacity_scaler(n_agents),
        "target_updates": int(_scalar(jax_h, "n_updates", _scalar(ep, "n_updates", 0))),
        "epymarl_status": _status(ep),
        "epymarl_n_envs": int(_scalar(ep, "n_envs", N_ENVS)),
        "epymarl_n_steps": int(_scalar(ep, "n_steps", N_STEPS)),
        "epymarl_elapsed_s": float(_scalar(ep, "total_time", np.nan)),
        "epymarl_completed_updates": float(_scalar(ep, "completed_updates", 0.0)),
        "epymarl_agent_steps_per_sec": ep_agent_sps,
        "sageflex_status": _status(jax_h),
        "sageflex_n_envs": int(_scalar(jax_h, "n_envs", N_ENVS)),
        "sageflex_n_steps": int(_scalar(jax_h, "n_steps", N_STEPS)),
        "sageflex_total_s_incl_jit": float(_scalar(jax_h, "total_time", np.nan)),
        "sageflex_jit_s": float(_scalar(jax_h, "jit_time", np.nan)),
        "sageflex_train_s": jax_train_s,
        "sageflex_agent_steps_per_sec_incl_jit": jax_agent_sps,
        "sageflex_agent_steps_per_sec_excl_jit": jax_train_agent_sps,
        "speedup_estimate": speedup_incl_jit,
        "speedup_excl_jit": speedup_excl_jit,
    }


def _plot_valid(ax, x, y, *args, **kwargs) -> bool:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if np.any(mask):
        ax.plot(x[mask], y[mask], *args, **kwargs)
        return True
    return False


def _compact_number(value: float, _pos=None) -> str:
    if not np.isfinite(value) or value <= 0:
        return ""
    if value >= 1000:
        scaled = value / 1000.0
        return f"{scaled:.1f}k".replace(".0k", "k")
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}".rstrip("0").rstrip(".")
    return f"{value:.2g}"


def _format_speedup(value: float) -> str:
    if not np.isfinite(value) or value <= 0:
        return ""
    if value >= 1000:
        return f"{value / 1000.0:.1f}kx"
    if value >= 100:
        return f"{value:.0f}x"
    if value >= 10:
        return f"{value:.0f}x"
    return f"{value:.1f}x"


def _format_seconds(value: float) -> str:
    if not np.isfinite(value) or value <= 0:
        return ""
    if value >= 100:
        return f"{value:.0f}s"
    if value >= 10:
        return f"{value:.1f}s"
    return f"{value:.2f}s"


def _set_data_xticks(ax, values) -> None:
    vals = np.asarray(values, dtype=float)
    vals = np.unique(vals[np.isfinite(vals) & (vals > 0)])
    if len(vals) == 0:
        return
    ax.set_xticks(vals)
    ax.set_xticklabels([_compact_number(v) for v in vals])


def _style_axis(ax, *, xlog: bool = True, ylog: bool = True) -> None:
    if xlog:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(_compact_number))
        ax.xaxis.set_minor_formatter(NullFormatter())
    if ylog:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(_compact_number))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", color="#d7dce2", linewidth=0.8)
    ax.grid(True, which="minor", color="#edf0f3", linewidth=0.5)
    ax.tick_params(axis="both", which="major", length=4, width=0.8, color="#3c4147")
    ax.tick_params(axis="both", which="minor", length=2, width=0.6, color="#6b7280")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_linewidth(0.8)
        ax.spines[spine].set_color("#3c4147")


def _panel_label(ax, label: str) -> None:
    ax.text(
        -0.16,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="top",
        ha="left",
    )


def _annotate_speedups(ax, x_values, y_values) -> None:
    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0) & (y_arr > 0)
    for x, y in zip(x_arr[mask], y_arr[mask]):
        ax.annotate(
            _format_speedup(y),
            xy=(x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=10,
            color="#1f2937",
            ha="left",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="none",
                edgecolor="none",
                alpha=0.78,
            ),
        )


def _annotate_times(ax, x_values, y_values) -> None:
    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0) & (y_arr > 0)
    for x, y in zip(x_arr[mask], y_arr[mask]):
        ax.annotate(
            _format_seconds(y),
            xy=(x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=10,
            color="#1f2937",
            ha="left",
            va="bottom",
            bbox=dict(
                boxstyle="round,pad=0.12",
                facecolor="none",
                edgecolor="none",
                alpha=0.78,
            ),
        )


def _annotate_bad_rows(ax, rows: list[dict], x_key: str, y_key: str) -> None:
    for row in rows:
        y = float(row[y_key])
        x = float(row[x_key])
        if np.isfinite(y) and y > 0:
            continue
        labels = []
        if row["epymarl_status"] not in ("completed", "skipped"):
            labels.append(f"EP {row['epymarl_status']}")
        if row["sageflex_status"] not in ("completed", "skipped"):
            labels.append(f"JAX {row['sageflex_status']}")
        if labels:
            ax.annotate(
                ", ".join(labels),
                (x, 1.0),
                fontsize=7,
                color="#6b7280",
                rotation=18,
            )


def _write_outputs(agent_rows: list[dict], env_rows: list[dict], out_prefix: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{out_prefix}.csv"
    json_path = RESULTS_DIR / f"{out_prefix}.json"
    png_path = RESULTS_DIR / f"{out_prefix}.png"
    rows = agent_rows + env_rows

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    agent_x = np.asarray([r["n_agents"] for r in agent_rows], dtype=float)
    agent_speedup = np.asarray([r["speedup_excl_jit"] for r in agent_rows], dtype=float)
    agent_jit = np.asarray([r["sageflex_jit_s"] for r in agent_rows], dtype=float)
    env_x = np.asarray([r["sageflex_n_envs"] for r in env_rows], dtype=float)
    env_speedup = np.asarray([r["speedup_excl_jit"] for r in env_rows], dtype=float)
    env_jit = np.asarray([r["sageflex_jit_s"] for r in env_rows], dtype=float)
    fixed_n = int(env_rows[0]["n_agents"]) if env_rows else 0

    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "axes.linewidth": 0.8,
            "savefig.dpi": 300,
            "figure.dpi": 150,
        }
    ):
        fig, axes = plt.subplots(2, 2, figsize=(7.4, 6.2), constrained_layout=True)
        line_kwargs = dict(linewidth=2.0, markersize=4.8, markeredgewidth=0.9)
        speed_color = "#0072B2"
        jit_color = "#D55E00"

        ax = axes[0, 0]
        _plot_valid(ax, agent_x, agent_speedup, "o-", color=speed_color, **line_kwargs)
        _style_axis(ax)
        _set_data_xticks(ax, agent_x)
        ax.set_xlabel("Number of agents")
        ax.set_ylabel("Speedup vs EPyMARL")
        ax.set_title("Agent scaling, training only")
        _panel_label(ax, "a")
        _annotate_speedups(ax, agent_x, agent_speedup)
        _annotate_bad_rows(ax, agent_rows, "n_agents", "speedup_excl_jit")

        ax = axes[0, 1]
        _plot_valid(ax, env_x, env_speedup, "o-", color=speed_color, **line_kwargs)
        _style_axis(ax, xlog=False)
        _set_data_xticks(ax, env_x)
        ax.set_xlabel("SAGEflex parallel envs")
        ax.set_ylabel(f"Speedup vs EPyMARL ({N_ENVS} envs)")
        ax.set_title(f"Env parallelism at N_agents={fixed_n}, training only")
        _panel_label(ax, "b")
        _annotate_speedups(ax, env_x, env_speedup)
        _annotate_bad_rows(ax, env_rows, "sageflex_n_envs", "speedup_excl_jit")

        ax = axes[1, 0]
        _plot_valid(ax, agent_x, agent_jit, "s-", color=jit_color, **line_kwargs)
        _style_axis(ax)
        _set_data_xticks(ax, agent_x)
        ax.set_xlabel("Number of agents")
        ax.set_ylabel("Compilation/JIT time (s)")
        ax.set_title("Agent scaling compilation cost")
        _panel_label(ax, "c")
        _annotate_times(ax, agent_x, agent_jit)
        _annotate_bad_rows(ax, agent_rows, "n_agents", "sageflex_jit_s")

        ax = axes[1, 1]
        _plot_valid(ax, env_x, env_jit, "s-", color=jit_color, **line_kwargs)
        _style_axis(ax, xlog=False)
        _set_data_xticks(ax, env_x)
        ax.set_xlabel("SAGEflex parallel envs")
        ax.set_ylabel("Compilation/JIT time (s)")
        ax.set_title(f"Env parallelism compilation cost at N_agents={fixed_n}")
        _panel_label(ax, "d")
        _annotate_times(ax, env_x, env_jit)
        _annotate_bad_rows(ax, env_rows, "sageflex_n_envs", "sageflex_jit_s")

        fig.suptitle("IEEE13 DistNet scaling", fontsize=11, fontweight="bold")
        fig.text(
            0.5,
            -0.015,
            (
                f"Top row excludes SAGEflex compilation/JIT from speedup; "
                f"bottom row reports SAGEflex compilation/JIT. "
                f"EPyMARL baseline uses {N_ENVS} envs x {N_STEPS} steps; "
                f"JAX env sweep uses ceil({ENV_STEPS_PER_UPDATE}/envs) steps/env/update."
            ),
            ha="center",
            va="top",
            fontsize=7.5,
            color="#4b5563",
        )
        plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close()

    print(f"\nSummary CSV  -> {csv_path}")
    print(f"Summary JSON -> {json_path}")
    print(f"Summary PNG  -> {png_path}")


def _get_epymarl_result(
    *,
    args: argparse.Namespace,
    n_agents: int,
    cache: dict[int, dict | None],
) -> dict | None:
    if n_agents in cache:
        return cache[n_agents]

    ep_tag = _tag("ep", n_agents, args.n_updates)
    ep_h = None
    if args.skip_epymarl:
        print("  [EPyMARL] skipped", flush=True)
    elif not args.force:
        ep_h = _matching_npz(
            ep_tag,
            n_agents,
            args.n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            data_size=args.data_size,
        )
        if ep_h is not None:
            print(f"  [EPyMARL] using cached {ep_tag}.npz", flush=True)
    if ep_h is None and not args.skip_epymarl:
        ep_h = _run_epymarl_timeout(
            n_agents=n_agents,
            n_updates=args.n_updates,
            timeout_sec=args.epymarl_timeout_sec,
            data_size=args.data_size,
        )
        _save_npz(ep_tag, ep_h)

    cache[n_agents] = ep_h
    return ep_h


def _get_sageflex_result(
    *,
    args: argparse.Namespace,
    n_agents: int,
    n_envs: int,
    n_steps: int,
    cache: dict[tuple[int, int, int], dict | None],
) -> dict | None:
    key = (n_agents, n_envs, n_steps)
    if key in cache:
        return cache[key]

    jax_tag = _jax_tag(n_agents, args.n_updates, n_envs, n_steps)
    jax_h = None
    if args.skip_sageflex:
        print("  [SAGEflex] skipped", flush=True)
    elif not args.force:
        jax_h = _matching_npz(
            jax_tag,
            n_agents,
            args.n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
            data_pipeline=SAGEFLEX_DATA_PIPELINE,
            timing_contract=SAGEFLEX_TIMING_CONTRACT,
        )
        if jax_h is not None:
            print(f"  [SAGEflex] using cached {jax_tag}.npz", flush=True)
    if jax_h is None and not args.skip_sageflex:
        jax_h = _run_sageflex_distnet(
            n_agents=n_agents,
            n_updates=args.n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
            tag=jax_tag,
            timeout_sec=args.sageflex_timeout_sec,
        )

    cache[key] = jax_h
    return jax_h


def main() -> None:
    args = _parse_args()
    agents = _agent_list(args.agents)
    jax_envs = _jax_env_list(args.jax_envs)
    if args.n_updates <= 0:
        raise SystemExit("--n-updates must be positive.")
    if args.fixed_agent <= 0:
        raise SystemExit("--fixed-agent must be positive.")
    if args.data_size <= 1:
        raise SystemExit("--data-size must be > 1.")
    if os.environ.get("VIRTUAL_ENV"):
        raise SystemExit("Run scale_distnet.py with plain python, not uv run python.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ep_cache: dict[int, dict | None] = {}
    jax_cache: dict[tuple[int, int, int], dict | None] = {}
    agent_rows = []

    for n_agents in agents:
        print(f"\n{'=' * 72}\nN={n_agents}\n{'=' * 72}", flush=True)
        ep_h = _get_epymarl_result(args=args, n_agents=n_agents, cache=ep_cache)
        jax_h = _get_sageflex_result(
            args=args,
            n_agents=n_agents,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            cache=jax_cache,
        )

        row = _row("agent_scaling", n_agents, ep_h, jax_h)
        agent_rows.append(row)
        print(
            f"  speedup_excl_jit={row['speedup_excl_jit']:.2f}x "
            f"speedup_incl_jit={row['speedup_estimate']:.2f}x "
            f"EPyMARL={row['epymarl_agent_steps_per_sec']:.1f} agent-step/s "
            f"SAGEflex_train_only={row['sageflex_agent_steps_per_sec_excl_jit']:.1f} agent-step/s",
            flush=True,
        )

    env_rows = []
    if not args.skip_env_sweep:
        fixed_agent = int(args.fixed_agent)
        print(
            f"\n{'=' * 72}\nJAX env sweep at N={fixed_agent} "
            f"(EPyMARL baseline: {N_ENVS} envs, {N_STEPS} steps/env/update)\n"
            f"{'=' * 72}",
            flush=True,
        )
        ep_h = _get_epymarl_result(args=args, n_agents=fixed_agent, cache=ep_cache)
        for n_envs in jax_envs:
            n_steps = _jax_steps_for_envs(int(n_envs))
            print(
                f"\n  [env sweep] SAGEflex n_envs={n_envs} "
                f"steps/env/update={n_steps} "
                f"env_steps/update={int(n_envs) * int(n_steps)}",
                flush=True,
            )
            jax_h = _get_sageflex_result(
                args=args,
                n_agents=fixed_agent,
                n_envs=int(n_envs),
                n_steps=int(n_steps),
                cache=jax_cache,
            )
            row = _row("jax_env_sweep", fixed_agent, ep_h, jax_h)
            env_rows.append(row)
            print(
                f"  env_sweep_speedup_excl_jit={row['speedup_excl_jit']:.2f}x "
                f"incl_jit={row['speedup_estimate']:.2f}x "
                f"EPyMARL10env={row['epymarl_agent_steps_per_sec']:.1f} agent-step/s "
                f"SAGEflex{n_envs}env_train_only={row['sageflex_agent_steps_per_sec_excl_jit']:.1f} agent-step/s",
                flush=True,
            )

    _write_outputs(agent_rows, env_rows, args.out_prefix)


if __name__ == "__main__":
    main()
