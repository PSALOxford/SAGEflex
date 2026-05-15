"""
Plot IEEE13 N=5 IPPO comparison: SAGEflex (JAX) vs EPyMARL (PyTorch).

Left panel : training curves, total team return vs training wall-clock time.
             SAGEflex x-axis excludes compilation/JIT, and both curves start at 0.
Right panel: end-to-end wall-clock time, with SAGEflex including compilation/JIT.

Usage:
    python benchmarks/epymarl/plot_ieee13_n5.py
    python benchmarks/epymarl/plot_ieee13_n5.py \
        --ep-tag ep_ippo_ieee13_n5_u100 \
        --jax-tag jax_ippo_ieee13_n5_u100 \
        --out ieee13_n5_u100_comparison.png
Output:
    benchmarks/epymarl/results/ieee13_n5_comparison.png
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BENCHMARK_DIR = Path(__file__).parent
RESULTS_DIR = BENCHMARK_DIR / "results"

BAT_MAX_POWER = np.array([3.5, 4.0, 3.2, 3.7, 4.4], dtype=float)
CAPACITY_SCALER = 80.0
CONSTRAINT_COEFF = 50.0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot IEEE13 N=5 SAGEflex vs EPyMARL comparison."
    )
    parser.add_argument(
        "--ep-tag",
        default="ep_ippo_ieee13_n5_smoke",
        help="EPyMARL result tag under benchmarks/epymarl/results, without .npz.",
    )
    parser.add_argument(
        "--jax-tag",
        default="jax_ippo_ieee13_n5_smoke",
        help="SAGEflex result tag under benchmarks/epymarl/results, without .npz.",
    )
    parser.add_argument(
        "--out",
        default="ieee13_n5_comparison.png",
        help="Output image filename under results/, or an absolute path.",
    )
    return parser.parse_args()


def _load(tag: str) -> dict | None:
    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        print(f"  [missing] {path}")
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _smooth(y: np.ndarray, w: int = 20) -> np.ndarray:
    w = min(w, max(1, len(y) // 5))
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y)):
        out[i] = y[max(0, i - w + 1) : i + 1].mean()
    return out


def _jax_return(jax: dict) -> np.ndarray:
    if "return_mean" in jax:
        return np.asarray(jax["return_mean"], dtype=float).ravel()

    n_agents = int(np.asarray(jax["n_agents"]).flat[0])
    mean_power_scale = float(np.mean(BAT_MAX_POWER[:n_agents] * CAPACITY_SCALER))
    cost = np.asarray(jax["cost"], dtype=float).ravel()
    vio_soc_step = np.asarray(jax["vio_soc_step"], dtype=float).ravel()
    vio_soc_end = np.asarray(jax["vio_soc_end"], dtype=float).ravel()
    vio_voltage = np.asarray(jax["vio_voltage"], dtype=float).ravel()
    total_lagrangian = (
        cost / mean_power_scale * 200.0
        + CONSTRAINT_COEFF
        * n_agents
        * (vio_soc_step + vio_soc_end + vio_voltage)
    )
    return -total_lagrangian / 1000.0


def _time_from_first_point(t: np.ndarray) -> np.ndarray:
    if len(t) == 0:
        return t
    return t - float(t[0])


def _result_path(out: str) -> Path:
    path = Path(out)
    if path.is_absolute():
        return path
    return RESULTS_DIR / path


def main():
    args = _parse_args()

    ep = _load(args.ep_tag)
    jax = _load(args.jax_tag)
    if ep is None or jax is None:
        print("Run the IEEE13 N=5 benchmark first, or pass the correct --ep-tag/--jax-tag.")
        sys.exit(1)

    ep_total = float(np.asarray(ep["total_time"]).flat[0])
    ep_n = int(np.asarray(ep["n_updates"]).flat[0])
    ep_tpu = ep_total / max(ep_n, 1)
    ep_config = str(np.asarray(ep.get("epymarl_config", np.array(["ippo"]))).flat[0])

    jax_n = int(np.asarray(jax["n_updates"]).flat[0])
    if ep_n != jax_n:
        print(
            "Refusing to plot mismatched update counts:\n"
            f"  EPyMARL tag {args.ep_tag!r}: n_updates={ep_n}\n"
            f"  SAGEflex tag {args.jax_tag!r}: n_updates={jax_n}\n"
            "Pass matching --ep-tag and --jax-tag values."
        )
        sys.exit(2)

    jax_total_field = float(np.asarray(jax["total_time"]).flat[0])
    jax_train = float(np.asarray(jax.get("train_only_time", np.array([jax_total_field]))).flat[0])
    jax_jit = float(np.asarray(jax.get("jit_time", np.array([0.0]))).flat[0])
    jax_total = jax_train + jax_jit if ("train_only_time" in jax or "jit_time" in jax) else jax_total_field
    jax_train_tpu = jax_train / max(jax_n, 1)
    jax_tpu = jax_total / max(jax_n, 1)
    speedup = ep_tpu / max(jax_tpu, 1e-9)

    env_steps_per_update = int(np.asarray(ep["env_steps_per_update"]).flat[0])
    n_envs = env_steps_per_update // int(np.asarray(ep["n_steps"]).flat[0])
    n_steps = int(np.asarray(ep["n_steps"]).flat[0])
    n_agents = int(np.asarray(jax["n_agents"]).flat[0])

    ep_raw = np.asarray(ep["return_mean"], dtype=float).ravel()
    ep_steps = np.asarray(ep["return_mean_steps"], dtype=float).ravel()
    if len(ep_raw) > ep_n:
        ep_raw = ep_raw[:ep_n]
        ep_steps = ep_steps[:ep_n]
    ep_time = ep_steps / env_steps_per_update * ep_tpu
    ep_time = _time_from_first_point(ep_time)

    jax_raw = _jax_return(jax)
    jax_upd = np.arange(1, len(jax_raw) + 1, dtype=float)
    jax_time = jax_upd * jax_train_tpu
    jax_time = _time_from_first_point(jax_time)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    all_vals = np.concatenate([ep_raw, jax_raw])
    y_lo = float(np.percentile(all_vals, 2)) - 0.03
    y_hi = float(np.percentile(all_vals, 98)) + 0.03

    ax.plot(ep_time, ep_raw, alpha=0.16, color="tab:red", lw=1)
    ax.plot(
        ep_time,
        _smooth(ep_raw, 20),
        color="tab:red",
        lw=2.5,
        label=f"EPyMARL {ep_config} ({ep_tpu:.2f} s/update, {ep_total:.1f}s total)",
    )
    ax.plot(jax_time, jax_raw, alpha=0.16, color="tab:blue", lw=1)
    ax.plot(
        jax_time,
        _smooth(jax_raw, 20),
        color="tab:blue",
        lw=2.5,
        label=f"SAGEflex ({jax_train_tpu*1000:.1f} ms/update train, {jax_train:.1f}s train)",
    )

    ax.axvline(
        x=jax_time[-1],
        color="tab:blue",
        linestyle="--",
        lw=1.2,
        alpha=0.6,
        label=f"SAGEflex train done at {jax_time[-1]:.2f}s",
    )
    ax.axhline(y=0.0, color="gray", linestyle=":", lw=1, alpha=0.5)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Training wall-clock time (s, starts at 0; compilation excluded)", fontsize=11)
    ax.set_ylabel(f"Total team return [sum over {n_agents} agents]", fontsize=12)
    ax.set_title("IPPO training curve - IEEE13 DistNet, N=5 batteries", fontsize=12)
    ax.set_ylim(y_lo, y_hi)
    ax.legend(fontsize=9.5)
    ax.grid(alpha=0.3, which="both")
    ax.text(
        0.02,
        0.04,
        "Absolute return on a shared y-axis.\n"
        "SAGEflex curve excludes compilation; right bar includes compilation/JIT.\n"
        f"Tags: EPyMARL={args.ep_tag}, SAGEflex={args.jax_tag}",
        transform=ax.transAxes,
        fontsize=8.5,
        color="gray",
        va="bottom",
    )

    ax = axes[1]
    bars = ax.bar(
        ["EPyMARL\n(PyTorch)", "SAGEflex\n(JAX, incl. JIT)"],
        [ep_total, jax_total],
        color=["tab:red", "tab:blue"],
        width=0.45,
    )
    ax.set_ylabel("End-to-end wall-clock time (s)", fontsize=12)
    ax.set_title(
        f"{ep_n} gradient updates x {n_envs} envs x {n_steps} steps\n"
        f"-> {speedup:.1f}x speedup (N=5, incl. compilation/JIT)",
        fontsize=11,
    )
    for bar, val in zip(bars, [ep_total, jax_total]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(ep_total * 0.01, 0.5),
            f"{val:.1f} s",
            ha="center",
            va="bottom",
            fontsize=13,
            fontweight="bold",
        )
    ax.text(
        bars[1].get_x() + bars[1].get_width() / 2,
        jax_total + max(ep_total * 0.08, 2.0),
        f"includes {jax_jit:.1f}s compilation/JIT",
        ha="center",
        va="bottom",
        fontsize=10,
        color="tab:blue",
    )
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "SAGEflex (JAX) vs EPyMARL (PyTorch) - IPPO, IEEE13 DistNet N=5",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()

    out = _result_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved -> {out}")
    print(f"  Tags    : EPyMARL={args.ep_tag} | SAGEflex={args.jax_tag}")
    print(f"  EPyMARL : {ep_total:.1f}s total | {ep_tpu:.3f}s/update")
    print(f"             config={ep_config}")
    print(
        f"  SAGEflex: {jax_total:.2f}s total "
        f"({jax_train:.2f}s train + {jax_jit:.2f}s compilation/JIT) "
        f"| {jax_tpu:.4f}s/update incl. JIT"
    )
    print(f"  Speedup : {speedup:.1f}x end-to-end")
    print(
        f"  Final smoothed return - SAGEflex: {_smooth(jax_raw, 20)[-1]:.3f} "
        f"EPyMARL: {_smooth(ep_raw, 20)[-1]:.3f}"
    )


if __name__ == "__main__":
    main()
