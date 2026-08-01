"""
Scaling benchmark: SAGEflex (JAX) vs EPyMARL (PyTorch) across N_agents.
IPPO only, discrete actions (5 bins per battery).

Measures time per gradient update as N_agents scales from 3 to 1000.
All experiments use equal total env interactions and equal gradient updates;
speedup comes purely from JAX JIT/vmap efficiency.

Usage (from repo root):
    python benchmarks/epymarl/run_benchmark.py

Results → benchmarks/epymarl/results/   (.npz per run + timing_summary.json)
Plots   → python benchmarks/epymarl/plot_scaling.py
"""

from __future__ import annotations
import os, sys, json, time, copy, subprocess
import numpy as np
from pathlib import Path

REPO_ROOT     = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = Path(__file__).parent
EPYMARL_DIR   = BENCHMARK_DIR / "epymarl"

sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "conf"))
sys.path.insert(0, str(BENCHMARK_DIR))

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
SAGEFLEX_DATA_PIPELINE = "agent_meter_grain_v2"
SAGEFLEX_TIMING_CONTRACT = "external_jit_plus_train_only_v1"

# ── per-scale experiment config ───────────────────────────────────────────────
# (n_agents, n_updates, ep_env_key, jax_conf_module | None=build inline, epymarl_config)
# n_updates chosen so JAX JIT overhead (~13s) is <20% of total JAX wall-clock time.
# EPyMARL runtime ≈ n_updates × n_agents × 0.16s; JAX JIT ≈ 13s (one-time).
SCALE_EXPERIMENTS = [
    (3,    300, "HEMSBattery-v0",     "ippo_hems_d3",    "ippo_ns"),
    (9,    300, "DistNetBattery-v0",  "ippo_ieee13_d5",  "ippo"),
    (30,   100, "ScaledBat30-v0",    None,               "ippo"),
    (100,  50,  "ScaledBat100-v0",   None,               "ippo"),
    (300,  20,  "ScaledBat300-v0",   None,               "ippo"),
    (1000, 10,  "ScaledBat1000-v0",  None,               "ippo"),
]

# 3-battery template for tiling (matches bench_envs/hems_discrete_ep._BAT)
_PROTO = [
    dict(agent_name="bat_0", devices=[
        dict(type="battery", device_name="battery_main",
             capacity=8.0, max_power=3.5, end_soc_target=4.0),
        dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
        dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
    ]),
    dict(agent_name="bat_1", devices=[
        dict(type="battery", device_name="battery_main",
             capacity=9.0, max_power=4.0, end_soc_target=4.5),
        dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
        dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
    ]),
    dict(agent_name="bat_2", devices=[
        dict(type="battery", device_name="battery_main",
             capacity=7.5, max_power=3.2, end_soc_target=3.75),
        dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
        dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
    ]),
]

_CONSTRAINT_COEFFS = {
    "soc_step": 50.0, "soc_end": 50.0,
    "temp_step": 0.0, "temp_end": 0.0,
    "gen_ramp":  0.0, "substation": 50.0,
}


def _build_agent_configs(n: int) -> list:
    result = []
    for i in range(n):
        a = copy.deepcopy(_PROTO[i % 3])
        a["agent_name"] = f"bat_{i}"
        result.append(a)
    return result


# ===========================================================================
# Helpers
# ===========================================================================

def _save(name: str, h: dict):
    path = RESULTS_DIR / f"{name}.npz"
    np.savez(path, **{k: np.array(v) for k, v in h.items()})
    print(f"    Saved → {path}")


def _load_result(name: str) -> dict:
    path = RESULTS_DIR / f"{name}.npz"
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _parse_sacred_metrics(run_dir: Path) -> dict:
    mp = run_dir / "metrics.json"
    if not mp.exists():
        return {}
    raw = json.load(open(mp))
    h: dict = {}
    for key, data in raw.items():
        h[key]            = np.array(data.get("values", []))
        h[key + "_steps"] = np.array(data.get("steps",  []))
    if "total_return_mean" in h and "return_mean" not in h:
        h["return_mean"]       = h["total_return_mean"]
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


def _scalar_str(h: dict, key: str, default: str = "") -> str:
    if key not in h:
        return default
    return str(np.asarray(h[key]).flat[0])


def _needs_rerun(
    h: dict,
    *,
    is_jax: bool,
    n_agents: int,
    n_updates: int,
    epymarl_config: str,
) -> bool:
    if "n_updates" not in h or int(np.asarray(h["n_updates"]).flat[0]) != int(n_updates):
        return True
    if "n_envs" not in h or int(np.asarray(h["n_envs"]).flat[0]) != int(N_ENVS):
        return True
    if "n_steps" not in h or int(np.asarray(h["n_steps"]).flat[0]) != int(N_STEPS):
        return True
    if "ppo_epochs" not in h or int(np.asarray(h["ppo_epochs"]).flat[0]) != int(PPO_EPOCHS):
        return True
    if is_jax:
        return (
            _scalar_str(h, "data_pipeline") != SAGEFLEX_DATA_PIPELINE
            or _scalar_str(h, "timing_contract") != SAGEFLEX_TIMING_CONTRACT
        )

    # The N=3 comparison uses EPyMARL's non-shared IPPO to match SAGEflex IPPO.
    # Existing cached results without this metadata were generated with shared IPPO.
    if epymarl_config != "ippo" and _scalar_str(h, "epymarl_config") != epymarl_config:
        return True
    if "epymarl_q_nstep" not in h or int(np.asarray(h["epymarl_q_nstep"]).flat[0]) != int(EPYMARL_Q_NSTEP):
        return True

    # EPyMARL's training loop is inclusive in t_max, so older cached N=3 runs
    # have one extra logged batch. Force regeneration with the corrected t_max.
    if n_agents == 3 and "return_mean" in h and len(np.asarray(h["return_mean"]).ravel()) != int(n_updates):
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
    # EPyMARL trains while runner.t_env <= t_max. Subtract one step so exactly
    # n_updates complete N_ENVS x N_STEPS batches are collected and trained.
    t_max  = max(0, n_updates * N_ENVS * N_STEPS - 1)
    helper = str(BENCHMARK_DIR / "run_epymarl.py")
    cmd = [
        "conda", "run", "-n", "epymarl", "python", helper,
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
        "grad_norm_clip=0.5",   # match SAGEflex max_grad_norm=0.5 (default was 10)
        "target_update_interval_or_tau=0.01",
        "use_rnn=False",
        "obs_agent_id=False",
        "obs_last_action=False",
        "standardise_rewards=False",
        "standardise_returns=False",
        "common_reward=False",
        "test_interval=999999999",
        f"runner_log_interval={N_ENVS * N_STEPS}",   # one log point per update
        "use_wandb=False",
        "use_cuda=False",
        "checkpoint_path=''",
    ]
    print(f"  [EPyMARL-{epymarl_config} n={n_agents}] env={env_key}  "
          f"n_envs={N_ENVS}  n_updates={n_updates}  t_max={t_max:,}")

    t0 = time.perf_counter()
    env_copy = dict(os.environ)
    env_copy["PYTHONPATH"] = (str(REPO_ROOT / "src")
                              + os.pathsep + env_copy.get("PYTHONPATH", ""))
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
            "epymarl_config":        np.array([epymarl_config]),
            "epymarl_q_nstep":       np.array([EPYMARL_Q_NSTEP]),
        }

    run_dir = _find_latest_sacred_run(env_key, epymarl_config)
    h: dict = {}
    if run_dir:
        h = _parse_sacred_metrics(run_dir)

    h["total_time"]           = np.array([elapsed])
    h["env_steps_per_update"] = np.array([N_ENVS * N_STEPS])
    h["n_updates"]            = np.array([n_updates])
    h["n_agents"]             = np.array([n_agents])
    h["n_envs"]               = np.array([N_ENVS])
    h["n_steps"]              = np.array([N_STEPS])
    h["ppo_epochs"]           = np.array([PPO_EPOCHS])
    h["epymarl_config"]       = np.array([epymarl_config])
    h["epymarl_q_nstep"]      = np.array([EPYMARL_Q_NSTEP])
    print(f"    EPyMARL done in {elapsed:.1f}s  "
          f"({elapsed / max(n_updates, 1):.2f}s/update)")
    return h


# ===========================================================================
# SAGEflex (JAX) runner
# ===========================================================================

def _run_sageflex(n_agents: int, n_updates: int,
                  conf_module: str | None = None) -> dict:
    import importlib
    if conf_module:
        mod     = importlib.import_module(conf_module)
        raw_cfg = dict(mod.config)
    else:
        mod     = importlib.import_module("ippo_hems_d3")
        raw_cfg = dict(mod.config)
    raw_cfg["agent_configs"] = _build_agent_configs(n_agents)

    raw_cfg["episodes_per_batch"]     = N_ENVS
    raw_cfg["num_primal_steps"]       = n_updates
    raw_cfg["num_envstep_per_update"] = N_STEPS
    raw_cfg["ppo_epochs"]             = PPO_EPOCHS
    raw_cfg["print_every"]            = max(1, n_updates // 5)

    from sageflex.algorithms.ippo import IPPOTrainer, TrainingConfig
    from sageflex.data.runner_support import build_episode_provider
    from sageflex.envs.device_catalog import DEVICE_SPECS, build_profile_requirements

    fields     = TrainingConfig.__dataclass_fields__
    cfg_kwargs = {k: v for k, v in raw_cfg.items() if k in fields}
    cfg        = TrainingConfig(**cfg_kwargs)
    cfg.agent_configs     = raw_cfg["agent_configs"]
    cfg.constraint_coeffs = raw_cfg.get("constraint_coeffs", _CONSTRAINT_COEFFS)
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

    try:
        trainer = IPPOTrainer(cfg)
        actual_n = trainer.env.num_agents
        print(f"  [SAGEflex-IPPO n={actual_n}]  "
              f"n_envs={N_ENVS}  n_updates={n_updates}")

        # Measure compilation separately, then skip the trainer's default warmup.
        t_jit0 = time.perf_counter()
        trainer._warmup()
        jit_time = time.perf_counter() - t_jit0

        t0 = time.perf_counter()
        _, history = trainer.train(warmup=False)
        elapsed = time.perf_counter() - t0
        total_elapsed = jit_time + elapsed
    finally:
        cfg.episode_provider.close()

    history["total_time"]           = [total_elapsed]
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
    print(f"    SAGEflex JIT={jit_time:.1f}s  train={elapsed:.1f}s  "
          f"total={total_elapsed:.1f}s  "
          f"({total_elapsed / max(n_updates, 1):.4f}s/update, incl. JIT)")
    return history


# ===========================================================================
# Main
# ===========================================================================

def main():
    os.chdir(str(REPO_ROOT))

    # Load existing summary so we can preserve jit_time_s / train_only_time_s
    # that were added by previous runs or manually.
    summary_path = RESULTS_DIR / "timing_summary.json"
    existing: dict = {}
    if summary_path.exists():
        existing = json.load(open(summary_path))

    timing_summary: dict = {}

    for n_agents, n_updates, ep_env_key, jax_conf, epymarl_config in SCALE_EXPERIMENTS:
        tag_ep  = f"ep_ippo_n{n_agents}"
        tag_jax = f"jax_ippo_n{n_agents}"

        for tag, is_jax in [(tag_ep, False), (tag_jax, True)]:
            path = RESULTS_DIR / f"{tag}.npz"
            if path.exists():
                h = _load_result(tag)
                if _needs_rerun(
                    h,
                    is_jax=is_jax,
                    n_agents=n_agents,
                    n_updates=n_updates,
                    epymarl_config=epymarl_config,
                ):
                    reason = "config/update-count mismatch"
                    print(f"  [rerun] {tag} ({reason})")
                    if is_jax:
                        h = _run_sageflex(n_agents, n_updates, jax_conf)
                    else:
                        h = _run_epymarl(ep_env_key, n_agents, n_updates, epymarl_config)
                    _save(tag, h)
                else:
                    print(f"  [skip] {tag}")
            else:
                print(f"\n{'='*60}")
                print(f"Running: {tag}")
                print(f"{'='*60}")
                if is_jax:
                    h = _run_sageflex(n_agents, n_updates, jax_conf)
                else:
                    h = _run_epymarl(ep_env_key, n_agents, n_updates, epymarl_config)
                _save(tag, h)

            n_upd = int(np.array(h["n_updates"]).flat[0])
            total = float(np.array(h["total_time"]).flat[0])
            if is_jax and "train_only_time" in h and "jit_time" in h:
                total = (
                    float(np.array(h["train_only_time"]).flat[0])
                    + float(np.array(h["jit_time"]).flat[0])
                )

            entry: dict = {
                "n_agents":             n_agents,
                "framework":            "sageflex" if is_jax else "epymarl",
                "n_updates":            n_upd,
                "total_time_s":         total,
                "time_per_update_s":    total / max(n_upd, 1),
                "env_steps_per_update": N_ENVS * N_STEPS,
            }

            if is_jax:
                # Prefer values stored in the npz (set by new _run_sageflex).
                # Fall back to existing summary to preserve manually-patched values.
                train_only = float(np.array(h["train_only_time"]).flat[0]) \
                    if "train_only_time" in h else \
                    existing.get(tag, {}).get("train_only_time_s", total)
                jit_t = float(np.array(h["jit_time"]).flat[0]) \
                    if "jit_time" in h else \
                    existing.get(tag, {}).get("jit_time_s", total - train_only)
                entry["jit_time_s"]        = jit_t
                entry["train_only_time_s"] = train_only
                entry["train_only_time_per_update_s"] = train_only / max(n_upd, 1)

            timing_summary[tag] = entry

    with open(summary_path, "w") as f:
        json.dump(timing_summary, f, indent=2)
    print(f"\nTiming summary → {summary_path}")

    # ── print speedup table (incl. JIT for JAX) ──────────────────────────────
    print("\n" + "="*70)
    print("Speedup: SAGEflex (JAX) vs EPyMARL (PyTorch)  [end-to-end per update]")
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

    print("\nDone.  Run plot_scaling.py to generate scaling figures.")


if __name__ == "__main__":
    main()
