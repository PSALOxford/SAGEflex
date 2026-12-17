"""Compact held-out dispatch with HV nodes excluded from display only."""

from functools import partial
import jax.numpy as jnp
from sageflex.viz_tools.dispatch import build_power_bins
from benchmarks.case_study_4.learning_curves import save_plot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def record_dispatch(
    previous,
    current,
    time_step,
    actions,
    telemetry,
    *,
    env,
    groups,
    power_bins,
    phase_rows,
    raw_power,
):
    fraction = telemetry["device_net_load_kW"] / env.max_power_list
    voltage = telemetry["distribution_bus_voltage_pu"]
    records = dict(
        power_fraction=power_bins(fraction),
        phase_voltage_min=jnp.stack([jnp.min(voltage[rows]) for rows in phase_rows]),
        phase_voltage_max=jnp.stack([jnp.max(voltage[rows]) for rows in phase_rows]),
        cost=jnp.sum(time_step.costs.raw_agent) + time_step.costs.raw_global_extra,
        voltage_violation=time_step.constraints.normalised_global_violations["voltage"],
        network_converged=telemetry["network_solver_converged"],
        network_residual=telemetry["network_solver_residual"],
        battery_soc=jnp.sum(current.stored_energy_kWh[groups[0]], dtype=jnp.float64)
        / jnp.sum(env.capacity_list[groups[0]], dtype=jnp.float64),
        temperature=jnp.mean(current.indoor_temperature_degC[groups[1]]),
        generation_kW=-jnp.sum(
            telemetry["device_net_load_kW"][groups[2]], dtype=jnp.float64
        ),
    )
    if raw_power:
        records["control_net_power_fraction"] = fraction[env.controllable_indices]
    return records


def dispatch_recorder(env, *, raw_power=False):
    """Reduce display arrays on device; retain every device in the physics."""
    groups = [
        np.asarray(env.device_indices_by_type[name])
        for name in ("battery", "heat_pump", "gen")
    ]
    power_bins, counts = build_power_bins(groups)
    feeder = env.network.feeder
    names = np.asarray(feeder.pf_model.case["node_names"], dtype=str)[3:]
    monitored = np.asarray(feeder.energised_phase_indices)
    displayed = monitored[~np.char.startswith(names[monitored], "HVMV_SUB_HSB.")]
    phases = np.asarray(feeder.phase_ids)
    phase_rows = [
        jnp.asarray(displayed[phases[displayed] == phase]) for phase in range(3)
    ]

    return (
        partial(
            record_dispatch,
            env=env,
            groups=groups,
            power_bins=power_bins,
            phase_rows=phase_rows,
            raw_power=raw_power,
        ),
        counts,
    )


def plot_dispatch(arrays, metrics, output):
    from benchmarks.paper_style import STYLE

    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(5.5, 7.1))
    grid = fig.add_gridspec(
        6,
        2,
        height_ratios=[1.3, 0.75] * 3,
        left=0.14,
        right=0.985,
        bottom=0.09,
        top=0.895,
        hspace=0.48,
        wspace=0.23,
    )
    colors = ("#438779", "#a6576c", "#587eae")
    hours = np.arange(96) / 4
    lo = min(
        float(arrays[f"day{d}_{m}_phase_voltage_min"].min())
        for d in (8, 17, 25)
        for m in ("Naive", "GradMAP")
    )
    hi = max(
        float(arrays[f"day{d}_{m}_phase_voltage_max"].max())
        for d in (8, 17, 25)
        for m in ("Naive", "GradMAP")
    )
    for row, day in enumerate((8, 17, 25)):
        counts = metrics["dispatch_days"][str(day)]["control_counts"]
        cuts = np.cumsum([0] + [min(n, 512) for n in counts])
        for col, method in enumerate(("Naive", "GradMAP")):
            stem = f"day{day}_{method}"
            heat = arrays[stem + "_heatmap"]
            ax = fig.add_subplot(grid[2 * row, col])
            voltage = fig.add_subplot(grid[2 * row + 1, col])
            blocks = [heat[a:b] for a, b in zip(cuts[:-1], cuts[1:])]
            image = ax.imshow(
                np.concatenate(blocks[::-1]),
                origin="upper",
                aspect="auto",
                extent=(0, 24, 0, 3),
                cmap="RdBu_r",
                vmin=-1,
                vmax=1,
                interpolation="nearest",
                rasterized=True,
            )
            ax.set_title(f"Day {day}: {method}", pad=3)
            ax.set_yticks(
                [0.5, 1.5, 2.5],
                ["Battery", "Heat pump", "Generator"] if col == 0 else ["", "", ""],
            )
            ax.set_xticks([])
            for y in (1, 2):
                ax.axhline(y, color=".5", lw=0.3)
            lower, upper = (
                arrays[stem + "_phase_voltage_min"],
                arrays[stem + "_phase_voltage_max"],
            )
            for phase, color in enumerate(colors):
                voltage.fill_between(
                    hours,
                    lower[:, phase],
                    upper[:, phase],
                    color=color,
                    alpha=0.13,
                    lw=0,
                )
                voltage.plot(hours, lower[:, phase], color=color, lw=0.65)
                voltage.plot(hours, upper[:, phase], color=color, lw=0.65)
            for bound in (0.9, 1.1):
                voltage.axhline(bound, color=".5", ls="--", lw=0.6)
            voltage.set(
                xlim=(0, 24),
                ylim=(min(0.9, lo) - 0.01, max(1.1, hi) + 0.01),
                xticks=[0, 6, 12, 18, 24],
            )
            if col == 0:
                voltage.set_ylabel("Voltage (pu)")
            if row == 2:
                voltage.set_xlabel("Time (h)")
    cax = fig.add_axes([0.3, 0.955, 0.5, 0.012])
    bar = fig.colorbar(
        image, cax=cax, orientation="horizontal", ticks=[-1, -0.5, 0, 0.5, 1]
    )
    bar.set_label("Applied net power / rating", labelpad=2)
    cax.xaxis.set_label_position("top")
    fig.legend(
        handles=[
            Line2D([], [], color=c, label=f"Phase {p}") for c, p in zip(colors, "ABC")
        ],
        loc="lower center",
        bbox_to_anchor=(0.56, 0.005),
        ncol=3,
        frameon=False,
    )
    if output is None:
        return fig
    save_plot(fig, output, "arc_dispatch_days_08_17_25")
