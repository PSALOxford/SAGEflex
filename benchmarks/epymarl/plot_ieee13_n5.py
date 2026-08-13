"""
Plot IEEE13 N=5 IPPO comparison: SAGEflex (JAX) vs EPyMARL (PyTorch).

Left panel : total team return for each update's pre-update rollout.
Right panel: process wall-clock time for each complete benchmark command.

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

from fleet_configs import (
    BENCHMARK_CONSTRAINT_PENALTY,
    COMPARISON_FLEET_CONTRACT,
    COMPARISON_RETURN_CONTRACT,
    DISTNET_BATTERIES,
    DISTNET_CAPACITY_SCALE,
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
)


BENCHMARK_DIR = Path(__file__).parent
RESULTS_DIR = BENCHMARK_DIR / "results"

N_AGENTS = len(DISTNET_BATTERIES)
EXPECTED_EPYMARL_CONFIG = "ippo_ns"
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
    with np.load(path, allow_pickle=False) as data:
        return {key: np.array(data[key], copy=True) for key in data.files}


def _scalar_text(result: dict, key: str) -> str:
    return str(np.asarray(result[key]).flat[0])


def _update_count(result: dict, framework: str) -> int:
    values = np.asarray(result.get("n_updates"))
    if values.size != 1:
        raise ValueError(f"{framework} n_updates must contain one value.")
    value = float(values.flat[0])
    if not np.isfinite(value) or not value.is_integer() or value <= 0.0:
        raise ValueError(f"{framework} n_updates must be a positive integer.")
    return int(value)


def _validate_result(result: dict, framework: str) -> int:
    """Reject incomplete or stale benchmark records before plotting."""
    n_updates = _update_count(result, framework)
    if framework == "EPyMARL":
        validate_completed_epymarl_result(
            result,
            n_agents=N_AGENTS,
            n_updates=n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            ppo_epochs=PPO_EPOCHS,
            data_pipeline=EPYMARL_DATA_PIPELINE,
            epymarl_config=EXPECTED_EPYMARL_CONFIG,
            q_nstep=EPYMARL_Q_NSTEP,
            fleet_contract=COMPARISON_FLEET_CONTRACT,
            return_contract=COMPARISON_RETURN_CONTRACT,
            config_contract=BENCHMARK_CONFIG_CONTRACT,
            seed=SEED,
            hidden_dim=HIDDEN_DIM,
        )
    elif framework == "SAGEflex":
        validate_completed_sageflex_result(
            result,
            n_agents=N_AGENTS,
            n_updates=n_updates,
            n_envs=N_ENVS,
            n_steps=N_STEPS,
            ppo_epochs=PPO_EPOCHS,
            data_pipeline=SAGEFLEX_DATA_PIPELINE,
            timing_contract=SAGEFLEX_TIMING_CONTRACT,
            fleet_contract=COMPARISON_FLEET_CONTRACT,
            return_contract=COMPARISON_RETURN_CONTRACT,
            config_contract=BENCHMARK_CONFIG_CONTRACT,
            seed=SEED,
            hidden_dim=HIDDEN_DIM,
        )
        validate_matched_distnet_return_metrics(
            result,
            n_updates=n_updates,
        )
    else:
        raise ValueError("framework must be exactly 'EPyMARL' or 'SAGEflex'.")
    return n_updates


def _smooth(y: np.ndarray, w: int = 20) -> np.ndarray:
    w = min(w, max(1, len(y) // 5))
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y)):
        out[i] = y[max(0, i - w + 1) : i + 1].mean()
    return out


def _jax_return(jax: dict) -> np.ndarray:
    """Reconstruct the matched team return from learner-native metrics."""
    validate_matched_distnet_return_metrics(
        jax,
        n_updates=int(np.asarray(jax["cost"]).size),
    )
    battery_max_power = np.asarray(
        [battery["max_power"] for battery in DISTNET_BATTERIES],
        dtype=np.float64,
    )  # float64 (N_AGENTS,)
    mean_power_scale = float(
        np.mean(battery_max_power) * DISTNET_CAPACITY_SCALE
    )
    cost = np.asarray(jax["cost"], dtype=np.float64).ravel()  # float64 (U,)
    vio_soc_step = np.asarray(
        jax["vio_soc_step"], dtype=np.float64
    ).ravel()  # float64 (U,)
    vio_soc_end = np.asarray(
        jax["vio_soc_end"], dtype=np.float64
    ).ravel()  # float64 (U,)
    vio_voltage = np.asarray(
        jax["vio_voltage"], dtype=np.float64
    ).ravel()  # float64 (U,)
    total_lagrangian = (
        cost / mean_power_scale * 200.0
        + BENCHMARK_CONSTRAINT_PENALTY
        * (vio_soc_step + vio_soc_end + N_AGENTS * vio_voltage)
    )
    return -total_lagrangian / 1000.0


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
        print(
            "Run the IEEE13 N=5 benchmark first, or pass the correct "
            "--ep-tag/--jax-tag."
        )
        sys.exit(1)
    try:
        ep_n = _validate_result(ep, "EPyMARL")
        jax_n = _validate_result(jax, "SAGEflex")
    except (KeyError, TypeError, ValueError) as exc:
        print(f"Refusing to plot incompatible benchmark results: {exc}")
        sys.exit(2)

    ep_total = float(np.asarray(ep["total_time"]).flat[0])
    ep_tpu = ep_total / ep_n
    ep_config = _scalar_text(ep, "epymarl_config")

    if ep_n != jax_n:
        print(
            "Refusing to plot mismatched update counts:\n"
            f"  EPyMARL tag {args.ep_tag!r}: n_updates={ep_n}\n"
            f"  SAGEflex tag {args.jax_tag!r}: n_updates={jax_n}\n"
            "Pass matching --ep-tag and --jax-tag values."
        )
        sys.exit(3)

    jax_train = float(np.asarray(jax["train_only_time"]).flat[0])
    jax_jit = float(np.asarray(jax["jit_time"]).flat[0])
    jax_overhead = float(np.asarray(jax["process_overhead_time"]).flat[0])
    jax_total = float(np.asarray(jax["total_time"]).flat[0])
    jax_tpu = jax_total / jax_n
    speedup = ep_total / jax_total

    env_steps_per_update = N_ENVS * N_STEPS

    ep_raw = np.asarray(ep["return_mean"], dtype=np.float64)  # (U,)
    ep_steps = np.asarray(
        ep["return_mean_steps"], dtype=np.float64
    )  # (U,)
    ep_updates_before_rollout = (
        ep_steps / env_steps_per_update - 1
    )  # float64 (U,)

    jax_raw = _jax_return(jax)
    jax_updates_before_rollout = np.arange(
        jax_n,
        dtype=np.int64,
    )  # int64 (U,)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    all_vals = np.concatenate([ep_raw, jax_raw])
    y_lo = float(np.percentile(all_vals, 2)) - 0.03
    y_hi = float(np.percentile(all_vals, 98)) + 0.03

    ax.plot(
        ep_updates_before_rollout,
        ep_raw,
        alpha=0.16,
        color="tab:red",
        lw=1,
    )
    ax.plot(
        ep_updates_before_rollout,
        _smooth(ep_raw, 20),
        color="tab:red",
        lw=2.5,
        label=f"EPyMARL {ep_config}",
    )
    ax.plot(
        jax_updates_before_rollout,
        jax_raw,
        alpha=0.16,
        color="tab:blue",
        lw=1,
    )
    ax.plot(
        jax_updates_before_rollout,
        _smooth(jax_raw, 20),
        color="tab:blue",
        lw=2.5,
        label="SAGEflex",
    )

    ax.axhline(y=0.0, color="gray", linestyle=":", lw=1, alpha=0.5)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Completed updates before rollout", fontsize=11)
    ax.set_ylabel(
        f"Total team return [sum over {N_AGENTS} agents]", fontsize=12
    )
    ax.set_title("IPPO training curve - IEEE13 DistNet, N=5 batteries", fontsize=12)
    ax.set_ylim(y_lo, y_hi)
    ax.legend(fontsize=9.5)
    ax.grid(alpha=0.3, which="both")
    ax.text(
        0.02,
        0.04,
        "Point 0 evaluates the initial policy; each later point is the\n"
        "rollout collected after that many completed learner updates.\n"
        "Both curves use the matched team Lagrangian return contract.\n"
        f"Tags: EPyMARL={args.ep_tag}, SAGEflex={args.jax_tag}",
        transform=ax.transAxes,
        fontsize=8.5,
        color="gray",
        va="bottom",
    )

    ax = axes[1]
    bars = ax.bar(
        ["EPyMARL\n(PyTorch)", "SAGEflex\n(JAX)"],
        [ep_total, jax_total],
        color=["tab:red", "tab:blue"],
        width=0.45,
    )
    ax.set_ylabel("Process wall-clock time (s)", fontsize=12)
    ax.set_title(
        f"{ep_n} gradient updates x {N_ENVS} envs x {N_STEPS} steps\n"
        f"-> {speedup:.1f}x process-wall speedup (N=5)",
        fontsize=11,
    )
    plot_height = max(ep_total, jax_total)
    label_offset = max(plot_height * 0.015, 0.05)
    labels = (
        f"{ep_total:.1f} s",
        f"{jax_total:.1f} s\n"
        f"overhead {jax_overhead:.1f} + JIT {jax_jit:.1f} + train {jax_train:.1f}",
    )
    for bar, val, label in zip(bars, [ep_total, jax_total], labels):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + label_offset,
            label,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0.0, plot_height * 1.22)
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
    print(f"  EPyMARL : {ep_total:.1f}s process wall | {ep_tpu:.3f}s/update")
    print(f"             config={ep_config}")
    print(
        f"  SAGEflex: {jax_total:.2f}s process wall "
        f"({jax_overhead:.2f}s overhead + {jax_jit:.2f}s JIT + "
        f"{jax_train:.2f}s train) | {jax_tpu:.4f}s/update"
    )
    print(f"  Speedup : {speedup:.1f}x process wall")
    print(
        f"  Final smoothed return - SAGEflex: {_smooth(jax_raw, 20)[-1]:.3f} "
        f"EPyMARL: {_smooth(ep_raw, 20)[-1]:.3f}"
    )


if __name__ == "__main__":
    main()
