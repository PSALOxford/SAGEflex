"""
Scaling benchmark: SAGEflex (JAX) vs EPyMARL (PyTorch) across N_agents.
IPPO only, discrete actions (5 bins per battery).

Measures parent-observed process wall time as N_agents scales from 3 to 1000.
All experiments use equal total environment interactions and gradient updates.
SAGEflex also records process setup, JIT, and steady-state learner time as an
exact breakdown of that process total.

Usage (from repo root):
    uv run python benchmarks/epymarl/run_benchmark.py

Results → benchmarks/epymarl/results/   (.npz per run + timing_summary.json)
"""

from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np

REPO_ROOT     = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).parent
EPYMARL_DIR   = BENCHMARK_DIR / "epymarl"
EPYMARL_VENV  = BENCHMARK_DIR / ".venv"
EPYMARL_PYTHON = EPYMARL_VENV / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python"
)

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "conf"))
sys.path.insert(0, str(BENCHMARK_DIR))

from data_protocol import (VALIDATION_FRACTION, TEST_FRACTION, configure_data,
                           configured_data_subpath, configured_protocol_hash)

from fleet_configs import (
    COMPARISON_FLEET_CONTRACT,
    COMPARISON_RETURN_CONTRACT,
    build_benchmark_constraint_penalties,
    build_distnet_agent_configs,
    build_hems_agent_configs,
    build_hems_environment_options,
)
from result_contracts import (
    BENCHMARK_CONFIG_CONTRACT,
    EPYMARL_DATA_PIPELINE,
    SAGEFLEX_DATA_PIPELINE,
    SAGEFLEX_TIMING_CONTRACT,
    validate_completed_epymarl_result,
    validate_completed_sageflex_result,
)

RESULTS_DIR = BENCHMARK_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── fixed hyperparameters (same for both frameworks) ─────────────────────────
N_STEPS    = 96
PPO_EPOCHS = 10   # 10 epochs is appropriate for 960-transition batches;
                  # 80 was too many for fixed-advantage PPO and caused policy regression
EPYMARL_Q_NSTEP = 5
HIDDEN_DIM = 16
SEED       = 42
N_ENVS     = 10   # identical across frameworks for a fair comparison
SAGEFLEX_FLEET_CONTRACT = COMPARISON_FLEET_CONTRACT
BENCHMARK_RETURN_CONTRACT = COMPARISON_RETURN_CONTRACT

# ── per-scale experiment config ───────────────────────────────────────────────
# (n_agents, n_updates, ep_env_key, jax_conf_module, epymarl_config, fleet)
# n_updates chosen so JAX JIT overhead (~13s) is <20% of total JAX wall-clock time.
# EPyMARL runtime ≈ n_updates × n_agents × 0.16s; JAX JIT ≈ 13s (one-time).
SCALE_EXPERIMENTS = [
    (3,    300, "HEMSBattery-v0",     "ippo_d3",         "ippo_ns", "hems"),
    (9,    300, "DistNetBattery-v0",  "ippo_ieee13_d5",  "ippo",    "distnet"),
    (30,   100, "ScaledBat30-v0",    None,               "ippo",    "hems"),
    (100,  50,  "ScaledBat100-v0",   None,               "ippo",    "hems"),
    (300,  20,  "ScaledBat300-v0",   None,               "ippo",    "hems"),
    (1000, 10,  "ScaledBat1000-v0",  None,               "ippo",    "hems"),
]

def _build_agent_configs(n_agents: int, fleet: str) -> list[dict]:
    if fleet == "hems":
        return build_hems_agent_configs(n_agents)
    if fleet == "distnet":
        return build_distnet_agent_configs(n_agents)
    raise ValueError("fleet must be exactly 'hems' or 'distnet'.")


# ===========================================================================
# Helpers
# ===========================================================================

def _save(name: str, h: dict):
    path = RESULTS_DIR / f"{name}.npz"
    h = dict(h, data_protocol_sha256=[configured_protocol_hash()])
    np.savez(path, **{k: np.array(v) for k, v in h.items()})
    print(f"    Saved → {path}")
    return h


def _load_result(name: str) -> dict:
    path = RESULTS_DIR / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _load_cache_candidate(name: str) -> dict | None:
    """Return a readable NPZ cache candidate; corrupt files are not reusable."""
    try:
        return _load_result(name)
    except (BadZipFile, EOFError, OSError, ValueError):
        return None


def _parse_sacred_metrics(run_dir: Path) -> dict:
    mp = run_dir / "metrics.json"
    if not mp.exists():
        return {}
    with mp.open(encoding="utf-8") as handle:
        raw = json.load(handle)
    h: dict = {}
    for key, data in raw.items():
        h[key]            = np.array(data.get("values", []))
        h[key + "_steps"] = np.array(data.get("steps",  []))
    if "total_return_mean" in h and "return_mean" not in h:
        h["return_mean"]       = h["total_return_mean"]
        h["return_mean_steps"] = h["total_return_mean_steps"]
    return h


def _sacred_run_dirs(
    epymarl_dir: Path,
    env_key: str,
    alg_name: str,
) -> tuple[Path, ...]:
    base = epymarl_dir / "results" / "sacred" / alg_name / env_key
    if not base.exists():
        return ()
    return tuple(
        p for p in base.iterdir() if p.is_dir() and p.name.isdigit()
    )


def _find_latest_sacred_run(
    epymarl_dir: Path,
    env_key: str,
    alg_name: str,
    previous_runs: set[Path],
) -> Path | None:
    new_runs = sorted(
        (
            path
            for path in _sacred_run_dirs(epymarl_dir, env_key, alg_name)
            if path not in previous_runs
        ),
        key=lambda path: path.stat().st_mtime,
    )
    return new_runs[-1] if new_runs else None


def build_epymarl_command(
    env_key: str,
    n_updates: int,
    epymarl_config: str,
) -> list[str]:
    """Build the one matched EPyMARL learner protocol used by every benchmark."""
    t_max = max(0, n_updates * N_ENVS * N_STEPS - 1)
    helper = str(BENCHMARK_DIR / "run_epymarl.py")
    return [
        str(EPYMARL_PYTHON), helper,
        f"--config={epymarl_config}", "--env-config=gymma", "with",
        f"env_args.key={env_key}",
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
        "grad_norm_clip=0.5",  # Match SAGEflex max_grad_norm.
        "target_update_interval_or_tau=0.01",
        "use_rnn=False",
        "obs_agent_id=False",
        "obs_last_action=False",
        "standardise_rewards=False",
        "standardise_returns=False",
        "common_reward=False",
        "test_interval=999999999",
        f"runner_log_interval={N_ENVS * N_STEPS}",  # One point per update.
        "use_wandb=False",
        "use_cuda=False",
        "checkpoint_path=''",
    ]


def require_epymarl_environment() -> None:
    """Fail before a benchmark run when its isolated Python is unavailable."""
    if EPYMARL_PYTHON.is_file():
        return
    raise FileNotFoundError(
        f"EPyMARL Python was not found at {EPYMARL_PYTHON}. "
        "Create the benchmark environment with "
        "`uv venv --python 3.10 benchmarks/epymarl/.venv`, then install "
        "its requirements with `uv pip install --python "
        "benchmarks/epymarl/.venv -r "
        "benchmarks/epymarl/epymarl/requirements.txt`."
    )


def _needs_rerun(
    h: dict,
    *,
    is_jax: bool,
    n_agents: int,
    n_updates: int,
    epymarl_config: str,
) -> bool:
    if str(np.asarray(h.get('data_protocol_sha256', '')).flat[0]) != configured_protocol_hash():
        return True
    try:
        if is_jax:
            validate_completed_sageflex_result(
                h,
                n_agents=n_agents,
                n_updates=n_updates,
                n_envs=N_ENVS,
                n_steps=N_STEPS,
                ppo_epochs=PPO_EPOCHS,
                data_pipeline=SAGEFLEX_DATA_PIPELINE,
                timing_contract=SAGEFLEX_TIMING_CONTRACT,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                return_contract=BENCHMARK_RETURN_CONTRACT,
                config_contract=BENCHMARK_CONFIG_CONTRACT,
                seed=SEED,
                hidden_dim=HIDDEN_DIM,
            )
        else:
            validate_completed_epymarl_result(
                h,
                n_agents=n_agents,
                n_updates=n_updates,
                n_envs=N_ENVS,
                n_steps=N_STEPS,
                ppo_epochs=PPO_EPOCHS,
                data_pipeline=EPYMARL_DATA_PIPELINE,
                epymarl_config=epymarl_config,
                q_nstep=EPYMARL_Q_NSTEP,
                fleet_contract=SAGEFLEX_FLEET_CONTRACT,
                return_contract=BENCHMARK_RETURN_CONTRACT,
                config_contract=BENCHMARK_CONFIG_CONTRACT,
                seed=SEED,
                hidden_dim=HIDDEN_DIM,
            )
    except (KeyError, TypeError, ValueError):
        return True
    return False


# ===========================================================================
# EPyMARL runner
# ===========================================================================

def _run_epymarl(
    env_key: str,
    n_agents: int,
    n_updates: int,
    epymarl_config: str = "ippo",
) -> dict:
    require_epymarl_environment()
    # EPyMARL trains while runner.t_env <= t_max. Subtract one step so exactly
    # n_updates complete N_ENVS x N_STEPS batches are collected and trained.
    t_max  = max(0, n_updates * N_ENVS * N_STEPS - 1)
    cmd = build_epymarl_command(env_key, n_updates, epymarl_config)
    print(f"  [EPyMARL-{epymarl_config} n={n_agents}] env={env_key}  "
          f"n_envs={N_ENVS}  n_updates={n_updates}  t_max={t_max:,}")

    previous_runs = set(
        _sacred_run_dirs(EPYMARL_DIR, env_key, epymarl_config)
    )
    env_copy = dict(os.environ)
    env_copy["PYTHONPATH"] = (str(REPO_ROOT / "src")
                              + os.pathsep + env_copy.get("PYTHONPATH", ""))
    if env_key == "HEMSBattery-v0":
        if n_agents != 3:
            raise ValueError("HEMSBattery-v0 benchmark requires n_agents=3.")
        env_copy["HEMS_BATTERY_KWARGS_JSON"] = json.dumps(
            {"n_agents": n_agents}
        )
    elif env_key == "DistNetBattery-v0":
        env_copy["DISTNET_BATTERY_KWARGS_JSON"] = json.dumps(
            {"n_agents": n_agents}
        )
    elif env_key == f"ScaledBat{n_agents}-v0":
        # ScaledBat registration supplies n_agents; clear unrelated shell
        # overrides before run_epymarl injects the canonical data directory.
        env_copy["HEMS_BATTERY_KWARGS_JSON"] = "{}"
    else:
        raise ValueError(
            "env_key must match HEMSBattery-v0, DistNetBattery-v0, or the "
            "requested ScaledBat{n_agents}-v0 environment."
        )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env_copy, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    if proc.returncode != 0:
        print(f"  EPyMARL FAILED (rc={proc.returncode})")
        print("  STDERR:", proc.stderr[-2000:])
        return {
            "return_mean":          np.array([]),
            "total_time":           np.array([elapsed]),
            "env_steps_per_update": np.array([N_ENVS * N_STEPS]),
            "n_updates":            np.array([n_updates]),
            "n_agents":             np.array([n_agents]),
            "n_envs":               np.array([N_ENVS]),
            "n_steps":              np.array([N_STEPS]),
            "ppo_epochs":           np.array([PPO_EPOCHS]),
            "status":                np.array(["failed"]),
            "data_pipeline":         np.array([EPYMARL_DATA_PIPELINE]),
            "fleet_contract":        np.array([SAGEFLEX_FLEET_CONTRACT]),
            "return_contract":       np.array([BENCHMARK_RETURN_CONTRACT]),
            "config_contract":       np.array([BENCHMARK_CONFIG_CONTRACT]),
            "seed":                  np.array([SEED]),
            "hidden_dim":            np.array([HIDDEN_DIM]),
            "epymarl_config":        np.array([epymarl_config]),
            "epymarl_q_nstep":       np.array([EPYMARL_Q_NSTEP]),
        }

    run_dir = _find_latest_sacred_run(
        EPYMARL_DIR,
        env_key,
        epymarl_config,
        previous_runs,
    )
    h: dict = {}
    if run_dir:
        h = _parse_sacred_metrics(run_dir)

    return_values = np.asarray(h.get("return_mean", []))
    return_steps = np.asarray(h.get("return_mean_steps", []))
    expected_steps = np.arange(1, n_updates + 1, dtype=np.int64) * (
        N_ENVS * N_STEPS
    )
    status = (
        "completed"
        if return_values.shape == (n_updates,)
        and return_steps.shape == (n_updates,)
        and np.issubdtype(return_values.dtype, np.number)
        and np.issubdtype(return_steps.dtype, np.number)
        and np.isrealobj(return_values)
        and np.isrealobj(return_steps)
        and np.isfinite(return_values).all()
        and np.isfinite(return_steps).all()
        and np.array_equal(return_steps, expected_steps)
        else "incomplete"
    )

    h["total_time"]           = np.array([elapsed])
    h["env_steps_per_update"] = np.array([N_ENVS * N_STEPS])
    h["n_updates"]            = np.array([n_updates])
    h["n_agents"]             = np.array([n_agents])
    h["n_envs"]               = np.array([N_ENVS])
    h["n_steps"]              = np.array([N_STEPS])
    h["ppo_epochs"]           = np.array([PPO_EPOCHS])
    h["status"]               = np.array([status])
    h["data_pipeline"]        = np.array([EPYMARL_DATA_PIPELINE])
    h["fleet_contract"]       = np.array([SAGEFLEX_FLEET_CONTRACT])
    h["return_contract"]      = np.array([BENCHMARK_RETURN_CONTRACT])
    h["config_contract"]      = np.array([BENCHMARK_CONFIG_CONTRACT])
    h["seed"]                 = np.array([SEED])
    h["hidden_dim"]           = np.array([HIDDEN_DIM])
    h["epymarl_config"]       = np.array([epymarl_config])
    h["epymarl_q_nstep"]      = np.array([EPYMARL_Q_NSTEP])
    if status == "completed":
        validate_completed_epymarl_result(
            h,
            n_agents=n_agents,
            n_updates=n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            ppo_epochs=PPO_EPOCHS,
            data_pipeline=EPYMARL_DATA_PIPELINE,
            epymarl_config=epymarl_config,
            q_nstep=EPYMARL_Q_NSTEP,
            fleet_contract=SAGEFLEX_FLEET_CONTRACT,
            return_contract=BENCHMARK_RETURN_CONTRACT,
            config_contract=BENCHMARK_CONFIG_CONTRACT,
            seed=SEED,
            hidden_dim=HIDDEN_DIM,
        )
    print(f"    EPyMARL status={status} in {elapsed:.1f}s  "
          f"({elapsed / max(n_updates, 1):.2f}s/update)")
    return h


# ===========================================================================
# SAGEflex (JAX) runner
# ===========================================================================

def _sageflex_config(
    n_agents: int,
    n_updates: int,
    conf_module: str | None,
    fleet: str,
) -> object:
    from dataclasses import replace

    from sageflex import load_config

    config_name = conf_module or "ippo_d3"
    config_path = REPO_ROOT / "conf" / fleet / f"{config_name}.py"
    base_config = load_config(str(config_path))
    agent_configs = _build_agent_configs(n_agents, fleet)
    environment_options = (
        build_hems_environment_options(n_agents)
        if fleet == "hems"
        else base_config.environment_options
    )
    return replace(
        base_config,
        data_path=configured_data_subpath(),
        validation_fraction=VALIDATION_FRACTION,
        test_fraction=TEST_FRACTION,
        agent_configs=agent_configs,
        environment_options=environment_options,
        constraint_penalties=build_benchmark_constraint_penalties(
            base_config.constraint_penalties,
            fleet,
        ),
        num_parallel_envs=N_ENVS,
        training_updates=n_updates,
        steps_per_environment_per_update=N_STEPS,
        ppo_epochs=PPO_EPOCHS,
        seed=SEED,
        hidden_dims=(HIDDEN_DIM, HIDDEN_DIM),
    )


def _run_sageflex(
    n_agents: int,
    n_updates: int,
    conf_module: str | None,
    fleet: str,
) -> dict:
    from sageflex_runner import run_sageflex_learner

    config = _sageflex_config(n_agents, n_updates, conf_module, fleet)

    print(
        f"  [SAGEflex-IPPO n={n_agents}]  "
        f"n_envs={N_ENVS}  n_updates={n_updates}"
    )
    history, jit_time, elapsed, actual_n = run_sageflex_learner(config)
    metric_names = tuple(history)

    history["status"]               = ["inner_complete"]
    history["metric_names"]         = metric_names
    history["jit_time"]             = [jit_time]
    history["train_only_time"]      = [elapsed]
    history["env_steps_per_update"] = [N_ENVS * N_STEPS]
    history["n_updates"]            = [n_updates]
    history["n_agents"]             = [actual_n]
    history["n_envs"]               = [N_ENVS]
    history["n_steps"]              = [N_STEPS]
    history["ppo_epochs"]           = [PPO_EPOCHS]
    history["data_pipeline"]        = [SAGEFLEX_DATA_PIPELINE]
    history["timing_contract"]      = [SAGEFLEX_TIMING_CONTRACT]
    history["fleet_contract"]       = [SAGEFLEX_FLEET_CONTRACT]
    history["return_contract"]      = [BENCHMARK_RETURN_CONTRACT]
    history["config_contract"]      = [BENCHMARK_CONFIG_CONTRACT]
    history["seed"]                 = [SEED]
    history["hidden_dim"]           = [HIDDEN_DIM]
    print(
        f"    SAGEflex inner JIT={jit_time:.1f}s  "
        f"train={elapsed:.1f}s"
    )
    return history


def _apply_sageflex_process_timing(
    history: dict,
    process_seconds: float,
) -> dict:
    """Finalize one child result with parent-measured process wall time."""
    if str(np.asarray(history["status"]).flat[0]) != "inner_complete":
        raise ValueError("SAGEflex child result must have status='inner_complete'.")
    jit_time = float(np.asarray(history["jit_time"]).flat[0])
    train_time = float(np.asarray(history["train_only_time"]).flat[0])
    overhead_time = float(process_seconds) - jit_time - train_time
    if not np.isfinite(overhead_time) or overhead_time < 0.0:
        raise ValueError("Parent process timing must contain JIT and training time.")
    history["status"] = ["completed"]
    history["total_time"] = [float(process_seconds)]
    history["process_overhead_time"] = [overhead_time]
    return history


def _run_sageflex_subprocess(
    n_agents: int,
    n_updates: int,
    conf_module: str | None,
    fleet: str,
    tag: str,
) -> dict:
    """Run SAGEflex in a fresh uv process and persist process-level timing."""
    code = (
        "from benchmarks.epymarl.run_benchmark import _run_sageflex, _save; "
        f"h = _run_sageflex({n_agents}, {n_updates}, {conf_module!r}, "
        f"{fleet!r}); _save({tag!r}, h)"
    )
    started = time.perf_counter()
    process = subprocess.run(
        ["uv", "run", "python", "-c", code],
        cwd=str(REPO_ROOT),
    )
    process_seconds = time.perf_counter() - started
    if process.returncode != 0:
        raise RuntimeError(
            f"SAGEflex benchmark subprocess failed with code {process.returncode}."
        )
    history = _apply_sageflex_process_timing(
        _load_result(tag),
        process_seconds,
    )
    validate_completed_sageflex_result(
        history,
        n_agents=n_agents,
        n_updates=n_updates,
        n_envs=N_ENVS,
        n_steps=N_STEPS,
        ppo_epochs=PPO_EPOCHS,
        data_pipeline=SAGEFLEX_DATA_PIPELINE,
        timing_contract=SAGEFLEX_TIMING_CONTRACT,
        fleet_contract=SAGEFLEX_FLEET_CONTRACT,
        return_contract=BENCHMARK_RETURN_CONTRACT,
        config_contract=BENCHMARK_CONFIG_CONTRACT,
        seed=SEED,
        hidden_dim=HIDDEN_DIM,
    )
    return history


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-path', required=True, help='Verified dataset subpath below data/.')
    args = parser.parse_args()
    configure_data(args.data_path, RESULTS_DIR)
    os.chdir(str(REPO_ROOT))

    summary_path = RESULTS_DIR / "timing_summary.json"
    timing_summary: dict = {}

    for (
        n_agents,
        n_updates,
        ep_env_key,
        jax_conf,
        epymarl_config,
        fleet,
    ) in SCALE_EXPERIMENTS:
        tag_ep  = f"ep_ippo_n{n_agents}"
        tag_jax = f"jax_ippo_n{n_agents}"

        for tag, is_jax in [(tag_ep, False), (tag_jax, True)]:
            path = RESULTS_DIR / f"{tag}.npz"
            h = _load_cache_candidate(tag) if path.exists() else None
            if h is not None and not _needs_rerun(
                h,
                is_jax=is_jax,
                n_agents=n_agents,
                n_updates=n_updates,
                epymarl_config=epymarl_config,
            ):
                print(f"  [skip] {tag}")
            else:
                if path.exists():
                    reason = (
                        "unreadable result file"
                        if h is None
                        else "result contract mismatch"
                    )
                    print(f"  [rerun] {tag} ({reason})")
                else:
                    print(f"\n{'='*60}")
                    print(f"Running: {tag}")
                    print(f"{'='*60}")
                if is_jax:
                    h = _run_sageflex_subprocess(
                        n_agents,
                        n_updates,
                        jax_conf,
                        fleet,
                        tag,
                    )
                else:
                    h = _run_epymarl(
                        ep_env_key,
                        n_agents,
                        n_updates,
                        epymarl_config,
                    )
                h = _save(tag, h)

            if _needs_rerun(
                h,
                is_jax=is_jax,
                n_agents=n_agents,
                n_updates=n_updates,
                epymarl_config=epymarl_config,
            ):
                print(f"  [exclude] {tag} did not produce a valid completed result")
                continue

            n_upd = int(np.array(h["n_updates"]).flat[0])
            total = float(np.array(h["total_time"]).flat[0])

            entry: dict = {
                "n_agents":             n_agents,
                "framework":            "sageflex" if is_jax else "epymarl",
                "n_updates":            n_upd,
                "total_time_s":         total,
                "time_per_update_s":    total / max(n_upd, 1),
                "env_steps_per_update": N_ENVS * N_STEPS,
            }

            if is_jax:
                train_only = float(np.array(h["train_only_time"]).flat[0])
                jit_t = float(np.array(h["jit_time"]).flat[0])
                entry["jit_time_s"]        = jit_t
                entry["train_only_time_s"] = train_only
                entry["process_overhead_time_s"] = float(
                    np.array(h["process_overhead_time"]).flat[0]
                )
                entry["train_only_time_per_update_s"] = train_only / max(n_upd, 1)

            timing_summary[tag] = entry

    with open(summary_path, "w") as f:
        json.dump(timing_summary, f, indent=2)
    print(f"\nTiming summary → {summary_path}")

    # ── print speedup table (incl. JIT for JAX) ──────────────────────────────
    print("\n" + "="*70)
    print("Speedup: SAGEflex (JAX) vs EPyMARL (PyTorch)  [process wall/update]")
    print("="*70)
    for n, *_ in SCALE_EXPERIMENTS:
        ek = f"ep_ippo_n{n}"
        jk = f"jax_ippo_n{n}"
        if ek in timing_summary and jk in timing_summary:
            ep_t  = timing_summary[ek]["time_per_update_s"]
            jax_t = timing_summary[jk]["time_per_update_s"]
            su    = ep_t / max(jax_t, 1e-9)
            jit   = timing_summary[jk].get("jit_time_s", "?")
            print(f"  N={n:>4}:  EPyMARL {ep_t:>8.2f}s/upd  "
                  f"JAX {jax_t:>8.4f}s/upd (incl. JIT {jit:.1f}s)  →  {su:.0f}×")

    print(f"\nDone. Timing summary -> {summary_path}")


if __name__ == "__main__":
    main()
