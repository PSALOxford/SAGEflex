"""
IEEE13 DistNet scaling benchmark for SAGEflex vs EPyMARL.

The benchmark keeps total flexible battery capacity roughly constant as the
number of agents grows:

    effective_capacity_scale = 80 * 5 / n_agents

Run from repo root with plain Python:

    python benchmarks/epymarl/scale_distnet.py \
        --data-path distnet \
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
from zipfile import BadZipFile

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

from data_protocol import configure_data, configured_data_subpath, VALIDATION_FRACTION, TEST_FRACTION
from fleet_configs import (
    COMPARISON_FLEET_CONTRACT,
    COMPARISON_RETURN_CONTRACT,
    DISTNET_BASE_N_AGENTS,
    DISTNET_CAPACITY_SCALE,
    build_benchmark_constraint_penalties,
    build_distnet_agent_configs,
)
from result_contracts import (
    BENCHMARK_CONFIG_CONTRACT,
    EPYMARL_DATA_PIPELINE,
    SAGEFLEX_DATA_PIPELINE,
    SAGEFLEX_TIMING_CONTRACT,
    validate_completed_epymarl_result,
    validate_completed_sageflex_result,
    validate_epymarl_timeout_result,
    validate_sageflex_timeout_result,
)
from run_benchmark import (
    EPYMARL_Q_NSTEP,
    HIDDEN_DIM,
    N_ENVS,
    N_STEPS,
    PPO_EPOCHS,
    SEED,
    _apply_sageflex_process_timing,
    _find_latest_sacred_run,
    _parse_sacred_metrics,
    _sacred_run_dirs,
    build_epymarl_command,
    require_epymarl_environment,
)

ENV_STEPS_PER_UPDATE = N_ENVS * N_STEPS
SAGEFLEX_FLEET_CONTRACT = COMPARISON_FLEET_CONTRACT
BENCHMARK_RETURN_CONTRACT = COMPARISON_RETURN_CONTRACT
EPYMARL_CONFIG = "ippo_ns"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scale IEEE13 DistNet IPPO across agent counts."
    )
    parser.add_argument("--network", default="ieee13", choices=["ieee13"])
    parser.add_argument("--data-path", required=True, help="Verified dataset subpath below data/.")
    parser.add_argument("--agents", default="5,10,30,100,300,1000")
    parser.add_argument("--fixed-agent", type=int, default=1000)
    parser.add_argument("--jax-envs", default="10,20,40,80,160")
    parser.add_argument("--n-updates", type=int, default=30)
    parser.add_argument("--epymarl-timeout-sec", type=float, default=300.0)
    parser.add_argument("--sageflex-timeout-sec", type=float, default=600.0)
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


def _capacity_scale(n_agents: int) -> float:
    return DISTNET_CAPACITY_SCALE * DISTNET_BASE_N_AGENTS / float(n_agents)


def _tag(prefix: str, n_agents: int, n_updates: int) -> str:
    return f"{prefix}_distnet_ieee13_n{n_agents}_u{n_updates}"


def _jax_tag(n_agents: int, n_updates: int, n_envs: int, n_steps: int) -> str:
    if int(n_envs) == N_ENVS and int(n_steps) == N_STEPS:
        return _tag("jax", n_agents, n_updates)
    return f"jax_distnet_ieee13_n{n_agents}_e{n_envs}_s{n_steps}_u{n_updates}"


def _save_npz(tag: str, h: dict) -> None:
    from data_protocol import configured_protocol_hash
    h = dict(h, data_protocol_sha256=[configured_protocol_hash()])
    path = RESULTS_DIR / f"{tag}.npz"
    np.savez(path, **{k: np.asarray(v) for k, v in h.items()})
    print(f"    saved {path}", flush=True)


def _load_npz(tag: str) -> dict | None:
    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _result_scalar(result: dict, key: str) -> float:
    values = np.asarray(result[key])
    if values.size != 1:
        raise ValueError(f"Scale result field {key!r} must contain one value.")
    value = float(values.flat[0])
    if not np.isfinite(value):
        raise ValueError(f"Scale result field {key!r} must be finite.")
    return value


def _validate_scale_progress(
    result: dict,
    *,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> None:
    """Validate process-level throughput stored by the scaling runner."""
    required = {
        "completed_env_steps",
        "completed_updates",
        "target_env_steps",
        "capacity_scale",
        "env_steps_per_sec_process",
        "agent_steps_per_sec_process",
    }
    missing = sorted(required - set(result))
    if missing:
        raise ValueError(f"Scale result is missing fields: {missing}")

    status = str(np.asarray(result["status"]).flat[0])
    env_steps_per_update = n_envs * n_steps
    target_env_steps = n_updates * env_steps_per_update
    completed_env_steps = _result_scalar(result, "completed_env_steps")
    completed_updates = _result_scalar(result, "completed_updates")
    stored_target = _result_scalar(result, "target_env_steps")
    if status == "completed" and completed_env_steps != target_env_steps:
        raise ValueError("Completed scale result has incomplete environment steps.")
    if stored_target != target_env_steps:
        raise ValueError("Scale result target_env_steps is inconsistent.")
    if not np.isclose(
        completed_updates,
        completed_env_steps / float(env_steps_per_update),
    ):
        raise ValueError("Scale result completed_updates is inconsistent.")
    if not np.isclose(
        _result_scalar(result, "capacity_scale"),
        _capacity_scale(n_agents),
    ):
        raise ValueError("Scale result capacity_scale is inconsistent.")

    total_time = _result_scalar(result, "total_time")
    env_steps_per_second = completed_env_steps / total_time
    if not np.isclose(
        _result_scalar(result, "env_steps_per_sec_process"),
        env_steps_per_second,
    ):
        raise ValueError("Scale result process environment throughput is inconsistent.")
    if not np.isclose(
        _result_scalar(result, "agent_steps_per_sec_process"),
        env_steps_per_second * n_agents,
    ):
        raise ValueError("Scale result process agent throughput is inconsistent.")


def _matching_npz(
    tag: str,
    *,
    framework: str,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    timeout_seconds: float,
) -> dict | None:
    from data_protocol import configured_protocol_hash
    try:
        result = _load_npz(tag)
        if result is None:
            return None
        if str(np.asarray(result.get('data_protocol_sha256', '')).flat[0]) != configured_protocol_hash():
            return None
        status = str(np.asarray(result["status"]).flat[0])
        common = {
            "n_agents": n_agents,
            "n_updates": n_updates,
            "n_envs": n_envs,
            "n_steps": n_steps,
            "ppo_epochs": PPO_EPOCHS,
            "config_contract": BENCHMARK_CONFIG_CONTRACT,
            "seed": SEED,
            "hidden_dim": HIDDEN_DIM,
        }
        if status == "completed" and framework == "EPyMARL":
            validate_completed_epymarl_result(
                result,
                **common,
                data_pipeline=EPYMARL_DATA_PIPELINE,
                epymarl_config=EPYMARL_CONFIG,
                q_nstep=EPYMARL_Q_NSTEP,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                return_contract=BENCHMARK_RETURN_CONTRACT,
            )
        elif status == "completed" and framework == "SAGEflex":
            validate_completed_sageflex_result(
                result,
                **common,
                data_pipeline=SAGEFLEX_DATA_PIPELINE,
                timing_contract=SAGEFLEX_TIMING_CONTRACT,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                return_contract=BENCHMARK_RETURN_CONTRACT,
            )
        elif status == "timeout" and framework == "EPyMARL":
            validate_epymarl_timeout_result(
                result,
                **common,
                data_pipeline=EPYMARL_DATA_PIPELINE,
                timeout_seconds=timeout_seconds,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                epymarl_config=EPYMARL_CONFIG,
                q_nstep=EPYMARL_Q_NSTEP,
                return_contract=BENCHMARK_RETURN_CONTRACT,
            )
        elif status == "timeout" and framework == "SAGEflex":
            validate_sageflex_timeout_result(
                result,
                **common,
                data_pipeline=SAGEFLEX_DATA_PIPELINE,
                timeout_seconds=timeout_seconds,
                timing_contract=SAGEFLEX_TIMING_CONTRACT,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                return_contract=BENCHMARK_RETURN_CONTRACT,
            )
        else:
            raise ValueError("Scale result status or framework is not reusable.")
        _validate_scale_progress(
            result,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
        )
        return result
    except (
        BadZipFile,
        EOFError,
        IndexError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
    ):
        return None


def _valid_return_prefix(
    history: dict,
    target_updates: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep only paired finite returns at the exact update cadence."""
    values = np.asarray(history.get("return_mean", []))
    steps = np.asarray(history.get("return_mean_steps", []))
    if (
        values.ndim != 1
        or steps.ndim != 1
        or not np.issubdtype(values.dtype, np.number)
        or not np.issubdtype(steps.dtype, np.number)
        or not np.isrealobj(values)
        or not np.isrealobj(steps)
    ):
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)

    count = min(values.size, steps.size, target_updates)
    expected_steps = np.arange(1, count + 1, dtype=np.int64) * (
        N_ENVS * N_STEPS
    )
    valid = (
        np.isfinite(values[:count])
        & np.isfinite(steps[:count])
        & (steps[:count] == expected_steps)
    )
    invalid_indices = np.flatnonzero(~valid)
    valid_count = int(invalid_indices[0]) if invalid_indices.size else count
    return (
        np.asarray(values[:valid_count], dtype=np.float64),  # float64 (U_valid,)
        expected_steps[:valid_count],  # int64 (U_valid,)
    )


def _run_epymarl_timeout(
    n_agents: int,
    n_updates: int,
    timeout_sec: float,
) -> dict:
    require_epymarl_environment()
    target_env_steps = n_updates * ENV_STEPS_PER_UPDATE
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["DISTNET_BATTERY_KWARGS_JSON"] = json.dumps(
        {"n_agents": n_agents}
    )

    previous_runs = set(
        _sacred_run_dirs(
            EPYMARL_DIR,
            "DistNetBattery-v0",
            EPYMARL_CONFIG,
        )
    )
    print(
        f"  [EPyMARL n={n_agents}] target_updates={n_updates} "
        f"timeout={timeout_sec:.0f}s scale={_capacity_scale(n_agents):.4g}",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        build_epymarl_command(
            "DistNetBattery-v0",
            n_updates,
            EPYMARL_CONFIG,
        ),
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

    run_dir = _find_latest_sacred_run(
        EPYMARL_DIR,
        "DistNetBattery-v0",
        EPYMARL_CONFIG,
        previous_runs,
    )
    h = _parse_sacred_metrics(run_dir) if run_dir else {}
    raw_return_values = np.asarray(h.get("return_mean", []))
    raw_return_steps = np.asarray(h.get("return_mean_steps", []))
    exact_complete_shapes = (
        raw_return_values.shape == (n_updates,)
        and raw_return_steps.shape == (n_updates,)
    )
    return_mean, return_steps = _valid_return_prefix(h, n_updates)
    completed_updates = len(return_mean)
    completed_env_steps = completed_updates * ENV_STEPS_PER_UPDATE
    h["return_mean"] = return_mean
    h["return_mean_steps"] = return_steps
    if status == "completed" and (
        not exact_complete_shapes or completed_updates != n_updates
    ):
        status = "incomplete"
    elif status == "timeout" and completed_updates >= n_updates:
        status = "incomplete"
    env_steps_per_second = completed_env_steps / elapsed
    agent_steps_per_second = env_steps_per_second * n_agents

    h.update(
        {
            "status": np.asarray([status]),
            "total_time": np.asarray([elapsed]),
            "completed_env_steps": np.asarray([completed_env_steps]),
            "completed_updates": np.asarray([completed_updates]),
            "env_steps_per_sec_process": np.asarray([env_steps_per_second]),
            "agent_steps_per_sec_process": np.asarray(
                [agent_steps_per_second]
            ),
            "target_env_steps": np.asarray([target_env_steps]),
            "env_steps_per_update": np.asarray([ENV_STEPS_PER_UPDATE]),
            "n_updates": np.asarray([n_updates]),
            "n_agents": np.asarray([n_agents]),
            "n_envs": np.asarray([N_ENVS]),
            "n_steps": np.asarray([N_STEPS]),
            "ppo_epochs": np.asarray([PPO_EPOCHS]),
            "capacity_scale": np.asarray([_capacity_scale(n_agents)]),
            "data_pipeline": np.asarray([EPYMARL_DATA_PIPELINE]),
            "fleet_contract": np.asarray([SAGEFLEX_FLEET_CONTRACT]),
            "return_contract": np.asarray([BENCHMARK_RETURN_CONTRACT]),
            "config_contract": np.asarray([BENCHMARK_CONFIG_CONTRACT]),
            "seed": np.asarray([SEED]),
            "hidden_dim": np.asarray([HIDDEN_DIM]),
            "epymarl_config": np.asarray([EPYMARL_CONFIG]),
            "epymarl_q_nstep": np.asarray([EPYMARL_Q_NSTEP]),
            "timeout_seconds": np.asarray([timeout_sec]),
        }
    )

    common = {
        "n_agents": n_agents,
        "n_updates": n_updates,
        "n_envs": N_ENVS,
        "n_steps": N_STEPS,
        "ppo_epochs": PPO_EPOCHS,
        "config_contract": BENCHMARK_CONFIG_CONTRACT,
        "seed": SEED,
        "hidden_dim": HIDDEN_DIM,
    }
    if status == "completed":
        validate_completed_epymarl_result(
            h,
            **common,
            data_pipeline=EPYMARL_DATA_PIPELINE,
            epymarl_config=EPYMARL_CONFIG,
            q_nstep=EPYMARL_Q_NSTEP,
            fleet_contract=SAGEFLEX_FLEET_CONTRACT,
            return_contract=BENCHMARK_RETURN_CONTRACT,
        )
        _validate_scale_progress(
            h,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
        )
    elif status == "timeout":
        validate_epymarl_timeout_result(
            h,
            **common,
            data_pipeline=EPYMARL_DATA_PIPELINE,
            timeout_seconds=timeout_sec,
            epymarl_config=EPYMARL_CONFIG,
            q_nstep=EPYMARL_Q_NSTEP,
            fleet_contract=SAGEFLEX_FLEET_CONTRACT,
            return_contract=BENCHMARK_RETURN_CONTRACT,
        )
        _validate_scale_progress(
            h,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
        )

    if status == "failed":
        print("    EPyMARL failed; stderr tail:", stderr[-1000:], flush=True)
    print(
        f"    status={status} elapsed={elapsed:.1f}s "
        f"completed_updates={completed_updates:.2f} "
        f"process agent_steps/s={agent_steps_per_second:.1f}",
        flush=True,
    )
    return h


def _sageflex_config(
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> object:
    from dataclasses import replace

    from sageflex import load_config
    base_config = load_config(
        str(REPO_ROOT / "conf" / "distnet" / "ippo_ieee13_d5.py")
    )
    agent_configs = build_distnet_agent_configs(n_agents)
    return replace(
        base_config,
        data_path=configured_data_subpath(),
        validation_fraction=VALIDATION_FRACTION,
        test_fraction=TEST_FRACTION,
        agent_configs=agent_configs,
        num_parallel_envs=n_envs,
        training_updates=n_updates,
        steps_per_environment_per_update=n_steps,
        ppo_epochs=PPO_EPOCHS,
        seed=SEED,
        hidden_dims=(HIDDEN_DIM, HIDDEN_DIM),
        constraint_penalties=build_benchmark_constraint_penalties(
            base_config.constraint_penalties,
            "distnet",
        ),
    )


def _run_sageflex_distnet_inprocess(
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
) -> dict:
    from sageflex_runner import run_sageflex_learner

    config = _sageflex_config(n_agents, n_updates, n_envs, n_steps)

    print(
        f"  [SAGEflex n={n_agents}] updates={n_updates} "
        f"n_envs={n_envs} steps/update/env={n_steps} "
        f"env_steps/update={n_envs * n_steps} "
        f"effective_scale={_capacity_scale(n_agents):.4g}",
        flush=True,
    )
    print("    constructing runtime and warming up JIT...", flush=True)
    history, jit_time, train_time, actual_n = run_sageflex_learner(config)
    if actual_n != n_agents:
        raise ValueError(
            f"SAGEflex built {actual_n} agents, expected {n_agents}."
        )
    metric_names = tuple(history)
    env_steps = n_updates * n_envs * n_steps

    history.update(
        {
            "status": ["inner_complete"],
            "metric_names": metric_names,
            "jit_time": [jit_time],
            "train_only_time": [train_time],
            "completed_env_steps": [env_steps],
            "completed_updates": [n_updates],
            "target_env_steps": [env_steps],
            "env_steps_per_update": [n_envs * n_steps],
            "n_updates": [n_updates],
            "n_agents": [actual_n],
            "n_envs": [n_envs],
            "n_steps": [n_steps],
            "ppo_epochs": [PPO_EPOCHS],
            "capacity_scale": [_capacity_scale(n_agents)],
            "data_pipeline": [SAGEFLEX_DATA_PIPELINE],
            "timing_contract": [SAGEFLEX_TIMING_CONTRACT],
            "fleet_contract": [SAGEFLEX_FLEET_CONTRACT],
            "return_contract": [BENCHMARK_RETURN_CONTRACT],
            "config_contract": [BENCHMARK_CONFIG_CONTRACT],
            "seed": [SEED],
            "hidden_dim": [HIDDEN_DIM],
        }
    )
    print(
        f"    inner JIT={jit_time:.1f}s train={train_time:.1f}s",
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
        f"h = _run_sageflex_distnet_inprocess("
        f"{n_agents}, {n_updates}, {n_envs}, {n_steps}); "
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
            timeout_seconds=timeout_sec,
        )
        validate_sageflex_timeout_result(
            h,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
            ppo_epochs=PPO_EPOCHS,
            data_pipeline=SAGEFLEX_DATA_PIPELINE,
            timeout_seconds=timeout_sec,
            timing_contract=SAGEFLEX_TIMING_CONTRACT,
            fleet_contract=SAGEFLEX_FLEET_CONTRACT,
            return_contract=BENCHMARK_RETURN_CONTRACT,
            config_contract=BENCHMARK_CONFIG_CONTRACT,
            seed=SEED,
            hidden_dim=HIDDEN_DIM,
        )
        _validate_scale_progress(
            h,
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
            timeout_seconds=timeout_sec,
        )
        print(
            f"    SAGEflex failed rc={proc.returncode}; "
            "saved incomplete result",
            flush=True,
        )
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
            timeout_seconds=timeout_sec,
        )
        print(
            f"    SAGEflex subprocess finished but {tag}.npz was not written.",
            flush=True,
        )
        _save_npz(tag, h)
        return h

    h = _apply_sageflex_process_timing(h, elapsed)
    completed_env_steps = n_updates * n_envs * n_steps
    env_steps_per_second = completed_env_steps / elapsed
    h["env_steps_per_sec_process"] = np.asarray([env_steps_per_second])
    h["agent_steps_per_sec_process"] = np.asarray(
        [env_steps_per_second * n_agents]
    )
    h["timeout_seconds"] = np.asarray([timeout_sec])
    validate_completed_sageflex_result(
        h,
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
        ppo_epochs=PPO_EPOCHS,
        data_pipeline=SAGEFLEX_DATA_PIPELINE,
        timing_contract=SAGEFLEX_TIMING_CONTRACT,
        fleet_contract=SAGEFLEX_FLEET_CONTRACT,
        return_contract=BENCHMARK_RETURN_CONTRACT,
        config_contract=BENCHMARK_CONFIG_CONTRACT,
        seed=SEED,
        hidden_dim=HIDDEN_DIM,
    )
    _validate_scale_progress(
        h,
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=n_envs,
        n_steps=n_steps,
    )
    _save_npz(tag, h)
    print(
        f"    process wall={elapsed:.1f}s "
        f"process agent_steps/s={env_steps_per_second * n_agents:.1f}",
        flush=True,
    )
    return h


def _sageflex_incomplete_result(
    *,
    status: str,
    elapsed: float,
    n_agents: int,
    n_updates: int,
    n_envs: int,
    n_steps: int,
    timeout_seconds: float,
) -> dict:
    target_env_steps = n_updates * n_envs * n_steps
    return {
        "status": np.asarray([status]),
        "total_time": np.asarray([elapsed]),
        "jit_time": np.asarray([np.nan]),
        "train_only_time": np.asarray([np.nan]),
        "completed_env_steps": np.asarray([0]),
        "completed_updates": np.asarray([0.0]),
        "env_steps_per_sec_process": np.asarray([0.0]),
        "agent_steps_per_sec_process": np.asarray([0.0]),
        "target_env_steps": np.asarray([target_env_steps]),
        "env_steps_per_update": np.asarray([n_envs * n_steps]),
        "n_updates": np.asarray([n_updates]),
        "n_agents": np.asarray([n_agents]),
        "n_envs": np.asarray([n_envs]),
        "n_steps": np.asarray([n_steps]),
        "ppo_epochs": np.asarray([PPO_EPOCHS]),
        "capacity_scale": np.asarray([_capacity_scale(n_agents)]),
        "data_pipeline": np.asarray([SAGEFLEX_DATA_PIPELINE]),
        "timing_contract": np.asarray([SAGEFLEX_TIMING_CONTRACT]),
        "fleet_contract": np.asarray([SAGEFLEX_FLEET_CONTRACT]),
        "return_contract": np.asarray([BENCHMARK_RETURN_CONTRACT]),
        "config_contract": np.asarray([BENCHMARK_CONFIG_CONTRACT]),
        "seed": np.asarray([SEED]),
        "hidden_dim": np.asarray([HIDDEN_DIM]),
        "timeout_seconds": np.asarray([timeout_seconds]),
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
    ep_status = _status(ep)
    jax_status = _status(jax_h)
    ep_process_agent_sps = (
        float(_scalar(ep, "agent_steps_per_sec_process", 0.0))
        if ep_status in {"completed", "timeout"}
        else 0.0
    )
    jax_process_agent_sps = (
        float(_scalar(jax_h, "agent_steps_per_sec_process", 0.0))
        if jax_status in {"completed", "timeout"}
        else 0.0
    )
    jax_completed_env_steps = float(_scalar(jax_h, "completed_env_steps", 0.0))
    jax_actual_agents = float(_scalar(jax_h, "n_agents", n_agents))
    jax_train_s = float(_scalar(jax_h, "train_only_time", np.nan))
    jax_train_agent_steps = jax_completed_env_steps * jax_actual_agents
    jax_learner_agent_sps = _throughput_from_time(
        jax_train_agent_steps,
        jax_train_s,
    )
    process_speedup = np.nan
    if ep_process_agent_sps > 0.0 and jax_process_agent_sps > 0.0:
        process_speedup = jax_process_agent_sps / ep_process_agent_sps
    return {
        "experiment": experiment,
        "n_agents": n_agents,
        "capacity_scale": _capacity_scale(n_agents),
        "target_updates": int(_scalar(jax_h, "n_updates", _scalar(ep, "n_updates", 0))),
        "epymarl_status": ep_status,
        "epymarl_n_envs": int(_scalar(ep, "n_envs", N_ENVS)),
        "epymarl_n_steps": int(_scalar(ep, "n_steps", N_STEPS)),
        "epymarl_process_wall_s": float(_scalar(ep, "total_time", np.nan)),
        "epymarl_completed_updates": float(_scalar(ep, "completed_updates", 0.0)),
        "epymarl_agent_steps_per_sec_process": ep_process_agent_sps,
        "sageflex_status": jax_status,
        "sageflex_n_envs": int(_scalar(jax_h, "n_envs", N_ENVS)),
        "sageflex_n_steps": int(_scalar(jax_h, "n_steps", N_STEPS)),
        "sageflex_process_wall_s": float(_scalar(jax_h, "total_time", np.nan)),
        "sageflex_process_overhead_s": float(
            _scalar(jax_h, "process_overhead_time", np.nan)
        ),
        "sageflex_jit_s": float(_scalar(jax_h, "jit_time", np.nan)),
        "sageflex_train_s": jax_train_s,
        "sageflex_agent_steps_per_sec_process": jax_process_agent_sps,
        "sageflex_agent_steps_per_sec_learner_diagnostic": (
            jax_learner_agent_sps
        ),
        "process_speedup": process_speedup,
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


def _write_outputs(
    agent_rows: list[dict],
    env_rows: list[dict],
    out_prefix: str,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{out_prefix}.csv"
    json_path = RESULTS_DIR / f"{out_prefix}.json"
    png_path = RESULTS_DIR / f"{out_prefix}.png"
    rows = agent_rows + env_rows

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("w", encoding="utf-8") as f:
        json_rows = [
            {
                key: (
                    None
                    if isinstance(value, (float, np.floating))
                    and not np.isfinite(value)
                    else value
                )
                for key, value in row.items()
            }
            for row in rows
        ]
        json.dump(json_rows, f, indent=2, allow_nan=False)

    agent_x = np.asarray([r["n_agents"] for r in agent_rows], dtype=float)
    agent_speedup = np.asarray(
        [r["process_speedup"] for r in agent_rows],
        dtype=float,
    )
    agent_jit = np.asarray([r["sageflex_jit_s"] for r in agent_rows], dtype=float)
    env_x = np.asarray([r["sageflex_n_envs"] for r in env_rows], dtype=float)
    env_speedup = np.asarray(
        [r["process_speedup"] for r in env_rows],
        dtype=float,
    )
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
        ax.set_title("Agent scaling, process wall")
        _panel_label(ax, "a")
        _annotate_speedups(ax, agent_x, agent_speedup)
        _annotate_bad_rows(ax, agent_rows, "n_agents", "process_speedup")

        ax = axes[0, 1]
        _plot_valid(ax, env_x, env_speedup, "o-", color=speed_color, **line_kwargs)
        _style_axis(ax, xlog=False)
        _set_data_xticks(ax, env_x)
        ax.set_xlabel("SAGEflex parallel envs")
        ax.set_ylabel(f"Speedup vs EPyMARL ({N_ENVS} envs)")
        ax.set_title(f"Env parallelism at N_agents={fixed_n}, process wall")
        _panel_label(ax, "b")
        _annotate_speedups(ax, env_x, env_speedup)
        _annotate_bad_rows(
            ax,
            env_rows,
            "sageflex_n_envs",
            "process_speedup",
        )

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
                "Top-row speedups use parent-measured process wall time "
                "for both frameworks, including setup and SAGEflex JIT; "
                "bottom row reports SAGEflex JIT as a diagnostic. "
                f"EPyMARL baseline uses {N_ENVS} envs x {N_STEPS} steps; "
                f"JAX env sweep uses ceil({ENV_STEPS_PER_UPDATE}/envs) "
                "steps/env/update."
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
            framework="EPyMARL",
            n_agents=n_agents,
            n_updates=args.n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            timeout_seconds=args.epymarl_timeout_sec,
        )
        if ep_h is not None:
            print(f"  [EPyMARL] using cached {ep_tag}.npz", flush=True)
    if ep_h is None and not args.skip_epymarl:
        ep_h = _run_epymarl_timeout(
            n_agents=n_agents,
            n_updates=args.n_updates,
            timeout_sec=args.epymarl_timeout_sec,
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
            framework="SAGEflex",
            n_agents=n_agents,
            n_updates=args.n_updates,
            n_envs=n_envs,
            n_steps=n_steps,
            timeout_seconds=args.sageflex_timeout_sec,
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
    configure_data(args.data_path, RESULTS_DIR)
    agents = _agent_list(args.agents)
    jax_envs = _jax_env_list(args.jax_envs)
    if args.n_updates <= 0:
        raise SystemExit("--n-updates must be positive.")
    if args.fixed_agent <= 0:
        raise SystemExit("--fixed-agent must be positive.")
    if (
        not math.isfinite(args.epymarl_timeout_sec)
        or not math.isfinite(args.sageflex_timeout_sec)
        or args.epymarl_timeout_sec <= 0.0
        or args.sageflex_timeout_sec <= 0.0
    ):
        raise SystemExit("Benchmark timeouts must be finite and positive.")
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
            f"  process_speedup={row['process_speedup']:.2f}x "
            f"EPyMARL_process="
            f"{row['epymarl_agent_steps_per_sec_process']:.1f} agent-step/s "
            f"SAGEflex_process="
            f"{row['sageflex_agent_steps_per_sec_process']:.1f} agent-step/s "
            f"SAGEflex_learner_diagnostic="
            f"{row['sageflex_agent_steps_per_sec_learner_diagnostic']:.1f} "
            "agent-step/s",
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
                f"  process_speedup={row['process_speedup']:.2f}x "
                f"EPyMARL{N_ENVS}env_process="
                f"{row['epymarl_agent_steps_per_sec_process']:.1f} "
                "agent-step/s "
                f"SAGEflex{n_envs}env_process="
                f"{row['sageflex_agent_steps_per_sec_process']:.1f} "
                "agent-step/s "
                f"SAGEflex{n_envs}env_learner_diagnostic="
                f"{row['sageflex_agent_steps_per_sec_learner_diagnostic']:.1f} "
                "agent-step/s",
                flush=True,
            )

    _write_outputs(agent_rows, env_rows, args.out_prefix)


if __name__ == "__main__":
    main()
