"""
Single-command benchmark runner for SAGEflex vs EPyMARL comparisons.

Recommended usage from repo root:

    python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100

This outer script should be run with plain Python. It launches EPyMARL through
`benchmarks/epymarl/.venv` and SAGEflex through the repository uv environment.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from data_protocol import configure_data, configured_protocol_hash

from fleet_configs import (
    COMPARISON_FLEET_CONTRACT,
    COMPARISON_RETURN_CONTRACT,
)
from result_contracts import (
    BENCHMARK_CONFIG_CONTRACT,
    EPYMARL_DATA_PIPELINE,
    SAGEFLEX_DATA_PIPELINE,
    SAGEFLEX_TIMING_CONTRACT,
    validate_completed_epymarl_result,
    validate_completed_sageflex_result,
    validate_matched_distnet_return_metrics,
)
from run_benchmark import (
    EPYMARL_Q_NSTEP,
    HIDDEN_DIM,
    N_ENVS,
    N_STEPS,
    PPO_EPOCHS,
    SEED,
    _run_epymarl as run_epymarl_benchmark,
    _run_sageflex_subprocess,
)


BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
RESULTS_DIR = BENCHMARK_DIR / "results"
SAGEFLEX_FLEET_CONTRACT = COMPARISON_FLEET_CONTRACT
BENCHMARK_RETURN_CONTRACT = COMPARISON_RETURN_CONTRACT

SUPPORTED = {
    ("ieee13", 5): {
        "ep_env_key": "DistNetBattery-v0",
        "ep_config": "ippo_ns",
        "jax_config": "ippo_ieee13_d5",
        "fleet": "distnet",
        "plot_script": "plot_ieee13_n5.py",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EPyMARL, run SAGEflex, and plot a matched comparison.",
        epilog="Supported combinations:\n" + _supported_text(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--network",
        required=True,
        help="Benchmark network name, e.g. ieee13.",
    )
    parser.add_argument("--data-path", required=True, help="Verified package below data/ used by both frameworks.")
    parser.add_argument("--n-agents", type=int, required=True, help="Number of agents.")
    parser.add_argument(
        "--n-updates",
        type=int,
        required=True,
        help="Number of gradient updates.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun experiments even if matching .npz files already exist.",
    )
    return parser.parse_args()


def _supported_text() -> str:
    rows = [f"  --network {net} --n-agents {n}" for net, n in sorted(SUPPORTED)]
    return "\n".join(rows)


def _tag(prefix: str, network: str, n_agents: int, n_updates: int) -> str:
    return f"{prefix}_ippo_{network}_n{n_agents}_u{n_updates}"


def _matching_npz_exists(
    tag: str,
    *,
    framework: str,
    n_agents: int,
    n_updates: int,
    epymarl_config: str | None = None,
) -> bool:
    if framework not in {"epymarl", "sageflex"}:
        raise ValueError("framework must be exactly 'epymarl' or 'sageflex'.")
    if framework == "epymarl" and epymarl_config is None:
        raise ValueError("epymarl_config is required for EPyMARL results.")

    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        return False
    try:
        result = _load_result(tag)
        if str(np.asarray(result.get('data_protocol_sha256', '')).flat[0]) != configured_protocol_hash():
            return False
        if framework == "epymarl":
            validate_completed_epymarl_result(
                result,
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
        else:
            validate_completed_sageflex_result(
                result,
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
            validate_matched_distnet_return_metrics(
                result,
                n_updates=n_updates,
            )
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError):
        return False
    return True


def _load_result(tag: str) -> dict[str, np.ndarray]:
    path = RESULTS_DIR / f"{tag}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _save_result(tag: str, result: dict) -> None:
    result = dict(result, data_protocol_sha256=[configured_protocol_hash()])
    path = RESULTS_DIR / f"{tag}.npz"
    np.savez(path, **{key: np.asarray(value) for key, value in result.items()})


def _run(cmd: list[str], label: str) -> None:
    print(f"\n== {label} ==", flush=True)
    print("$ " + " ".join(shlex.quote(part) for part in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _run_epymarl(cfg: dict, n_agents: int, n_updates: int, tag: str) -> None:
    print("\n== EPyMARL ==", flush=True)
    result = run_epymarl_benchmark(
        cfg["ep_env_key"],
        n_agents,
        n_updates,
        cfg["ep_config"],
    )
    _save_result(tag, result)


def _run_sageflex(cfg: dict, n_agents: int, n_updates: int, tag: str) -> None:
    print("\n== SAGEflex ==", flush=True)
    result = _run_sageflex_subprocess(
        n_agents,
        n_updates,
        cfg["jax_config"],
        cfg["fleet"],
        tag,
    )
    _save_result(tag, result)


def _plot(cfg: dict, ep_tag: str, jax_tag: str, out_name: str) -> None:
    script = BENCHMARK_DIR / cfg["plot_script"]
    _run(
        [
            sys.executable,
            str(script),
            "--ep-tag",
            ep_tag,
            "--jax-tag",
            jax_tag,
            "--out",
            out_name,
        ],
        "Plot",
    )


def main() -> None:
    args = _parse_args()
    configure_data(args.data_path, RESULTS_DIR)
    network = str(args.network).strip().lower()
    n_agents = int(args.n_agents)
    n_updates = int(args.n_updates)

    if os.environ.get("VIRTUAL_ENV"):
        raise SystemExit(
            "Run compare.py with plain `python`, not `uv run python`.\n"
            "This script invokes `uv` internally only for the SAGEflex step."
        )

    key = (network, n_agents)
    if key not in SUPPORTED:
        raise SystemExit(
            "Unsupported benchmark combination.\n"
            "Currently supported:\n"
            f"{_supported_text()}"
        )
    if n_updates <= 0:
        raise SystemExit("--n-updates must be positive.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = SUPPORTED[key]
    ep_tag = _tag("ep", network, n_agents, n_updates)
    jax_tag = _tag("jax", network, n_agents, n_updates)
    out_name = f"{network}_n{n_agents}_u{n_updates}_comparison.png"

    print(
        f"Benchmark: network={network}  n_agents={n_agents}  "
        f"n_updates={n_updates}",
        flush=True,
    )
    print(f"EPyMARL result : {RESULTS_DIR / (ep_tag + '.npz')}", flush=True)
    print(f"SAGEflex result: {RESULTS_DIR / (jax_tag + '.npz')}", flush=True)
    print(f"Plot output    : {RESULTS_DIR / out_name}", flush=True)

    if args.force or not _matching_npz_exists(
        ep_tag,
        framework="epymarl",
        n_agents=n_agents,
        n_updates=n_updates,
        epymarl_config=cfg["ep_config"],
    ):
        _run_epymarl(cfg, n_agents, n_updates, ep_tag)
    else:
        print(f"\n== EPyMARL ==\n[skip] matching result exists: {ep_tag}.npz", flush=True)

    if args.force or not _matching_npz_exists(
        jax_tag,
        framework="sageflex",
        n_agents=n_agents,
        n_updates=n_updates,
    ):
        _run_sageflex(cfg, n_agents, n_updates, jax_tag)
    else:
        print(f"\n== SAGEflex ==\n[skip] matching result exists: {jax_tag}.npz", flush=True)

    _plot(cfg, ep_tag, jax_tag, out_name)


if __name__ == "__main__":
    main()
