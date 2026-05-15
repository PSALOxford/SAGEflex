"""
Plot N=3 IPPO comparison: SAGEflex (JAX) vs EPyMARL (PyTorch).

Left panel : training curves — absolute team return vs wall-clock time (symlog scale).
             Both curves share the same y-axis so convergence quality is directly
             comparable.  SAGEflex x-axis shows training time only.
Right panel: wall-clock time bar chart (SAGEflex = training + compilation/JIT).

Usage:
    python benchmarks/epymarl/plot_n3.py
Output:
    benchmarks/epymarl/results/n3_comparison.png
"""
from __future__ import annotations
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent
RESULTS_DIR   = BENCHMARK_DIR / "results"


def _load(tag: str) -> dict | None:
    path = RESULTS_DIR / f"{tag}.npz"
    if not path.exists():
        print(f"  [missing] {path}")
        return None
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def _smooth(y: np.ndarray, w: int = 20) -> np.ndarray:
    """Causal moving average — no future leakage."""
    w = min(w, max(1, len(y) // 5))
    out = np.full_like(y, np.nan, dtype=float)
    for i in range(len(y)):
        out[i] = y[max(0, i - w + 1) : i + 1].mean()
    return out


def main():
    ep  = _load("ep_ippo_n3")
    jax = _load("jax_ippo_n3")
    if ep is None or jax is None:
        print("Run run_benchmark.py first to generate ep_ippo_n3 and jax_ippo_n3.")
        sys.exit(1)

    # ── timing ────────────────────────────────────────────────────────────────
    summary_path = RESULTS_DIR / "timing_summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}

    ep_total = float(ep["total_time"].flat[0])
    ep_n     = int(ep["n_updates"].flat[0])
    ep_tpu   = ep_total / max(ep_n, 1)
    ep_config = str(np.asarray(ep.get("epymarl_config", np.array(["ippo"]))).flat[0])

    jax_n   = int(jax["n_updates"].flat[0])
    jax_sum = summary.get("jax_ippo_n3", {})
    jax_total_field = float(jax["total_time"].flat[0])
    if "train_only_time" in jax:
        jax_train = float(jax["train_only_time"].flat[0])
    else:
        jax_train = float(jax_sum.get("train_only_time_s", jax_total_field))
    if "jit_time" in jax:
        jax_jit = float(jax["jit_time"].flat[0])
    else:
        jax_jit = float(jax_sum.get("jit_time_s", max(0.0, jax_total_field - jax_train)))
    if "train_only_time" in jax or "jit_time" in jax or "jit_time_s" in jax_sum:
        jax_total = jax_train + jax_jit
    else:
        jax_total = jax_total_field
    jax_train_tpu = jax_train / max(jax_n, 1)
    jax_tpu   = jax_total / max(jax_n, 1)
    speedup   = ep_tpu / max(jax_tpu, 1e-9)

    esp    = int(np.asarray(ep["env_steps_per_update"]).flat[0])
    n_envs = esp // 96

    # ── EPyMARL return curve ──────────────────────────────────────────────────
    # total_return_mean: sum over 3 agents of per-agent episode return
    ep_raw   = np.asarray(ep["return_mean"]).ravel()
    ep_steps = np.asarray(ep["return_mean_steps"]).ravel()
    if len(ep_raw) > ep_n:
        ep_raw = ep_raw[:ep_n]
        ep_steps = ep_steps[:ep_n]
    ep_upd   = ep_steps / esp
    ep_time  = ep_upd * ep_tpu
    ep_time  = np.concatenate(([0.0], ep_time))
    ep_raw   = np.concatenate(([ep_raw[0]], ep_raw))

    # ── SAGEflex: reconstruct total team return from logged cost + vio_* ─────
    # cost         = mean_envs(sum_T(sum_agents(raw_GBP)))
    # vio_soc_step = mean_envs(sum_T(mean_agents(norm_soc_vio)))
    # vio_soc_end  = mean_envs(sum_T(mean_agents(norm_end_soc_vio)))
    # vio_substation = mean_envs(sum_T(norm_substation_vio))
    #
    # Mirrors SAGEflex reward:
    #   reward_t = -(norm_cost_per_agent + 50*vio_step + 50*vio_end + 50*vio_sub) / 1000
    # total_team_return = sum_agents(per_agent_episode_return)
    N_AGENTS         = int(jax["n_agents"].flat[0])
    MEAN_POWER_SCALE = (3.5 + 4.0 + 3.2) / 3

    jax_cost = np.asarray(jax["cost"]).ravel()
    jax_vs   = np.asarray(jax["vio_soc_step"]).ravel()
    jax_ve   = np.asarray(jax["vio_soc_end"]).ravel()
    jax_vsub = np.asarray(jax["vio_substation"]).ravel()

    norm_cost_per_agent = (jax_cost / N_AGENTS) / MEAN_POWER_SCALE * 200
    penalties_per_agent = (jax_vs + jax_ve + jax_vsub) * 50
    jax_raw  = -(norm_cost_per_agent + penalties_per_agent) / 1000 * N_AGENTS
    jax_upd  = np.arange(1, len(jax_raw) + 1)
    jax_time = jax_upd * jax_train_tpu
    jax_time = np.concatenate(([0.0], jax_time))
    jax_raw  = np.concatenate(([jax_raw[0]], jax_raw))

    # ── plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # left: absolute team return vs wall-clock time (symlog scale, shared y-axis)
    ax = axes[0]

    # shared y range
    all_vals = np.concatenate([ep_raw, jax_raw])
    y_lo = float(np.percentile(all_vals, 2)) - 0.02
    y_hi = float(np.percentile(all_vals, 98)) + 0.02

    ax.plot(ep_time,  ep_raw,               alpha=0.15, color="tab:red",  lw=1)
    ax.plot(ep_time,  _smooth(ep_raw,  20),  color="tab:red",  lw=2.5,
            label=f"EPyMARL {ep_config} ({ep_tpu:.2f} s/update, {ep_total:.0f}s total)")
    ax.plot(jax_time, jax_raw,               alpha=0.15, color="tab:blue", lw=1)
    ax.plot(jax_time, _smooth(jax_raw, 20),  color="tab:blue", lw=2.5,
            label=f"SAGEflex ({jax_train_tpu*1000:.1f} ms/update train, "
                  f"{jax_train:.1f}s train)")

    ax.axvline(x=jax_time[-1], color="tab:blue", linestyle="--", lw=1.2, alpha=0.6,
               label=f"SAGEflex done at {jax_time[-1]:.2f}s")
    ax.axhline(y=0, color="gray", linestyle=":", lw=1, alpha=0.5)

    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Training wall-clock time (s, starts at 0; compilation excluded)",
                  fontsize=11)
    ax.set_ylabel("Total team return  [sum over 3 agents]", fontsize=12)
    ax.set_title("IPPO training curve — N=3 agents (HEMS battery)", fontsize=12)
    ax.set_ylim(y_lo, y_hi)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3, which="both")
    ax.text(
        0.02, 0.04,
        "Absolute return on shared y-axis — directly comparable.\n"
        f"EPyMARL: {ep_config} total_return_mean (sum over 3 agents).\n"
        "SAGEflex curve excludes compilation; right bar includes it.",
        transform=ax.transAxes, fontsize=8.5, color="gray", va="bottom",
    )

    # right: wall-clock bar (SAGEflex = training + compilation/JIT)
    ax = axes[1]
    bars = ax.bar(
        ["EPyMARL\n(PyTorch)", "SAGEflex\n(JAX, incl. JIT)"],
        [ep_total, jax_total],
        color=["tab:red", "tab:blue"],
        width=0.45,
    )
    ax.set_ylabel("End-to-end wall-clock time (s)", fontsize=12)
    ax.set_title(
        f"{ep_n} gradient updates  ×  {n_envs} envs  ×  96 steps\n"
        f"→  {speedup:.0f}× speedup  (N=3 agents, incl. JIT)",
        fontsize=11,
    )
    for bar, val in zip(bars, [ep_total, jax_total]):
        ax.text(
            bar.get_x() + bar.get_width() / 2, val + max(ep_total * 0.01, 0.5),
            f"{val:.1f} s", ha="center", va="bottom",
            fontsize=13, fontweight="bold",
        )
    ax.text(
        bars[1].get_x() + bars[1].get_width() / 2,
        jax_total + max(ep_total * 0.08, 2.0),
        f"incl. {jax_jit:.1f}s compilation/JIT",
        ha="center",
        va="bottom",
        fontsize=10,
        color="tab:blue",
    )
    ax.grid(axis="y", alpha=0.3)

    plt.suptitle(
        "SAGEflex (JAX) vs EPyMARL (PyTorch) — IPPO, N=3 battery agents",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()

    out = RESULTS_DIR / "n3_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {out}")
    print(f"  EPyMARL : {ep_total:.1f}s total  |  {ep_tpu:.3f}s/update")
    print(f"             config={ep_config}")
    print(f"  SAGEflex: {jax_total:.2f}s total "
          f"({jax_train:.2f}s train + {jax_jit:.2f}s JIT)  "
          f"|  {jax_tpu:.4f}s/update incl. JIT")
    print(f"  Speedup : {speedup:.0f}× (end-to-end time per update)")
    print(f"  Final return — SAGEflex: {_smooth(jax_raw, 20)[-1]:.3f}  "
          f"EPyMARL: {_smooth(ep_raw, 20)[-1]:.3f}")


if __name__ == "__main__":
    main()
