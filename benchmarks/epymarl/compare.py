"""
Single-command benchmark runner for SAGEflex vs EPyMARL comparisons.

Recommended usage from repo root:

    python benchmarks/epymarl/compare.py --network ieee13 --n-agents 5 --n-updates 100

This outer script should be run with plain Python. It launches EPyMARL through
the `epymarl` conda env and SAGEflex through `uv`.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np


BENCHMARK_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCHMARK_DIR.parents[1]
RESULTS_DIR = BENCHMARK_DIR / "results"

SUPPORTED = {
    ("ieee13", 5): {
        "ep_env_key": "DistNetBattery-v0",
        "ep_config": "ippo_ns",
        "jax_config": "ippo_ieee13_d5",
        "plot_script": "plot_ieee13_n5.py",
    },
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run EPyMARL, run SAGEflex, and plot a matched comparison.",
        epilog="Supported combinations:\n" + _supported_text(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--network", required=True, help="Benchmark network name, e.g. ieee13.")
    parser.add_argument("--n-agents", type=int, required=True, help="Number of agents.")
    parser.add_argument("--n-updates", type=int, required=True, help="Number of gradient updates.")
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


def _matching_npz_exists(tag: str, n_updates: int) -> bool:
    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        return False
    try:
        data = np.load(path, allow_pickle=True)
        return int(np.asarray(data["n_updates"]).flat[0]) == int(n_updates)
    except Exception:
        return False


def _run(cmd: list[str], label: str) -> None:
    print(f"\n== {label} ==", flush=True)
    print("$ " + " ".join(shlex.quote(part) for part in cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _run_epymarl(cfg: dict, n_agents: int, n_updates: int, tag: str) -> None:
    code = (
        "from benchmarks.epymarl.run_benchmark import _run_epymarl, _save; "
        f"h = _run_epymarl({cfg['ep_env_key']!r}, {n_agents}, {n_updates}, {cfg['ep_config']!r}); "
        f"_save({tag!r}, h)"
    )
    _run([sys.executable, "-c", code], "EPyMARL")


def _run_sageflex(cfg: dict, n_agents: int, n_updates: int, tag: str) -> None:
    code = (
        "from benchmarks.epymarl.run_benchmark import _run_sageflex, _save; "
        f"h = _run_sageflex({n_agents}, {n_updates}, {cfg['jax_config']!r}); "
        f"_save({tag!r}, h)"
    )
    _run(["uv", "run", "python", "-c", code], "SAGEflex")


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

    if args.force or not _matching_npz_exists(ep_tag, n_updates):
        _run_epymarl(cfg, n_agents, n_updates, ep_tag)
    else:
        print(f"\n== EPyMARL ==\n[skip] matching result exists: {ep_tag}.npz", flush=True)

    if args.force or not _matching_npz_exists(jax_tag, n_updates):
        _run_sageflex(cfg, n_agents, n_updates, jax_tag)
    else:
        print(f"\n== SAGEflex ==\n[skip] matching result exists: {jax_tag}.npz", flush=True)

    _plot(cfg, ep_tag, jax_tag, out_name)


if __name__ == "__main__":
    main()
