"""Compact physical dispatch plots from one standard rollout trace."""

from __future__ import annotations


from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import jax
import jax.numpy as jnp

from sageflex.networks.distribution import DistributionNetwork
from sageflex.networks.transmission_distribution import (
    TransmissionDistributionNetwork,
)

from sageflex.evaluation.rollouts import RolloutTrace
from sageflex.viz_tools.network_series import substation_power_series


_MAX_INDIVIDUAL_TRACES = 8


def build_power_bins(device_groups, bins_per_group=512):
    """Build a JAX recorder for fixed display groups, without changing physics.

    ``device_groups`` contains one ordered integer index array per resource
    type. The returned callable maps a device vector ``(D,)`` to bin means
    ``(sum(B_group),)``. It composes with jit, scan and vmap. The second return
    value gives the number of devices per bin. With x64 enabled, sums use
    float64 and return float32, as in :func:`block_mean_heatmap`.
    Group order and uneven bin boundaries match the host plotting function.
    """
    bins = []
    for indices in device_groups:
        indices = np.asarray(indices, dtype=np.int32)
        boundaries = np.linspace(0, len(indices), min(len(indices), bins_per_group) + 1,
                                 dtype=int)
        bins.extend(indices[first:last] for first, last in zip(boundaries[:-1], boundaries[1:]))
    counts = np.asarray([len(indices) for indices in bins], dtype=np.int32)
    # Each group has at most two bin widths. Gather exact-width rows, avoiding
    # both a per-device scan output and padding a million-element vector.
    by_width = []
    for width in np.unique(counts):
        positions = np.flatnonzero(counts == width)
        by_width.append((jnp.asarray(positions), jnp.asarray(np.stack([bins[i] for i in positions]))))

    def summarize(power_fraction):
        means = jnp.zeros(len(bins), dtype=jnp.float32)
        for positions, indices in by_width:
            averaged = jnp.mean(power_fraction[indices], axis=1,
                                dtype=jnp.float64 if jax.config.x64_enabled else jnp.float32)
            means = means.at[positions].set(averaged.astype(jnp.float32))
        return means

    return summarize, counts


def block_mean_heatmap(power_fraction, counts, bins_per_type=512):
    """Bin recorded device power for display without changing simulation rows.

    Parameters
    ----------
    power_fraction : ndarray, shape (T, D)
        Applied import-positive power divided by each device's rating.
    counts : sequence of int
        Sizes of contiguous display groups, summing to D.
    bins_per_type : int, default 512
        Maximum displayed rows per group. Empty groups add no rows.

    Returns
    -------
    means : float32 ndarray, shape (sum(B_group), T)
        Unweighted mean within each fixed contiguous bin.
    bin_counts : integer ndarray, shape (sum(B_group),)
        Number of devices represented by each displayed row. Use these
        weights when aggregating bins. Raw device powers remain unchanged.
    """
    start = 0
    panels = []
    bin_counts = []
    for count in counts:
        block = power_fraction[:, start : start + count]
        if count:
            boundaries = np.linspace(0, count, min(count, bins_per_type) + 1, dtype=int)
            panels.append(
                np.stack(
                    [
                        np.mean(block[:, first:last], axis=1, dtype=np.float64)
                        for first, last in zip(boundaries[:-1], boundaries[1:])
                    ]
                )
            )
            bin_counts.append(np.diff(boundaries))
        start += count
    return np.concatenate(panels).astype(np.float32), np.concatenate(bin_counts)


def _plot_population(
    ax: Any,
    time: np.ndarray,
    trajectories: np.ndarray,
    labels: Sequence[str],
    *,
    intervals: bool = False,
    population: str = "",
) -> None:
    """Show individuals for small groups, otherwise the range and quantiles."""
    if trajectories.shape[1] <= _MAX_INDIVIDUAL_TRACES:
        for column, label in enumerate(labels):
            if intervals:
                ax.stairs(trajectories[:, column], time, baseline=None, label=label)
            else:
                ax.step(
                    time,
                    trajectories[:, column],
                    where="post",
                    label=label,
                    marker="o",
                    markevery=[-1],
                    markersize=4,
                    clip_on=False,
                )
        return
    if intervals:
        trajectories = np.concatenate((trajectories, trajectories[-1:]), axis=0)
    low, median, high = np.quantile(trajectories, (0.1, 0.5, 0.9), axis=1)
    prefix = f"{population} " if population else ""
    line = ax.step(
        time,
        median,
        where="post",
        label=f"{prefix}median (n={trajectories.shape[1]})",
        marker=None if intervals else "o",
        markevery=[-1],
        markersize=4,
        clip_on=False,
    )[0]
    color = line.get_color()
    ax.fill_between(
        time,
        trajectories.min(axis=1),
        trajectories.max(axis=1),
        step="post",
        color=color,
        alpha=0.08,
        label=f"{prefix}min–max",
    )
    ax.fill_between(
        time,
        low,
        high,
        step="post",
        color=color,
        alpha=0.22,
        label=f"{prefix}10–90%",
    )


def _device_indices(env: Any, device_type: str) -> tuple[int, ...]:
    return tuple(
        index
        for index, configured_type in enumerate(env.device_types_list)
        if configured_type == device_type
    )


def _plot_device_power(
    ax: Any,
    env: Any,
    interval_edges: np.ndarray,
    device_power: np.ndarray,
    indices: tuple[int, ...],
    *,
    title: str,
    ylabel: str = "Power (kW)",
) -> None:
    _plot_population(
        ax,
        interval_edges,
        device_power[:, indices],
        [env.device_display_names[index] for index in indices],
        intervals=True,
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def _shared_tariff_plot(
    ax: Any,
    agents: Sequence[str],
    interval_edges: np.ndarray,
    import_price: np.ndarray,
    export_price: np.ndarray,
) -> None:
    shared = np.allclose(import_price, import_price[:, :1]) and np.allclose(
        export_price, export_price[:, :1]
    )
    if shared:
        ax.stairs(import_price[:, 0], interval_edges, baseline=None, label="import")
        ax.stairs(export_price[:, 0], interval_edges, baseline=None, label="export")
    else:
        for name, prices in (("import", import_price), ("export", export_price)):
            _plot_population(
                ax,
                interval_edges,
                prices,
                [f"{agent} {name}" for agent in agents],
                intervals=True,
                population=name,
            )
    ax.set_title("Electricity tariff")
    ax.set_ylabel("GBP/kWh")


def _plot_system_panel(
    ax: Any,
    *,
    env: Any,
    interval_edges: np.ndarray,
    device_net_load: np.ndarray,
    agent_net_load: np.ndarray,
    substation_p_kW: np.ndarray,
) -> None:
    # Use actual meter contributions for every type, including custom
    # passive devices. All curves use consumption-positive power.
    for device_type in dict.fromkeys(env.device_types_list):
        indices = _device_indices(env, device_type)
        label = {
            "demand": "agent base demand",
            "solar": "PV (− generation)",
            "battery": "battery (+ charge)",
            "heat_pump": "heat-pump load",
            "gen": "generator (− generation)",
        }.get(device_type, f"{device_type} power")
        ax.stairs(
            np.sum(device_net_load[:, indices], axis=1),
            interval_edges,
            baseline=None,
            label=label,
        )
    network_exchange = substation_p_kW - agent_net_load.sum(axis=1)
    if not np.allclose(network_exchange, 0.0, atol=1e-5):
        ax.stairs(
            network_exchange,
            interval_edges,
            baseline=None,
            label="network demand and losses",
        )
    ax.stairs(
        substation_p_kW,
        interval_edges,
        baseline=None,
        color="black",
        linewidth=2.0,
        label="grid import",
    )
    network = env.network
    if hasattr(network, "substation_import_limit_kW"):
        ax.axhline(
            float(network.substation_import_limit_kW),
            color="red",
            linestyle="--",
            label="network import rating",
        )
    if hasattr(network, "substation_export_limit_kW"):
        ax.axhline(
            -float(network.substation_export_limit_kW),
            color="green",
            linestyle="--",
            label="network export rating",
        )
    ax.set_title("System power and grid exchange")
    ax.set_ylabel("Power (kW)")


def _plot_battery_soc_panel(
    ax: Any,
    *,
    env: Any,
    telemetry: dict[str, np.ndarray],
    state_hours: np.ndarray,
    battery_indices: tuple[int, ...],
) -> None:
    stored_energy_kWh = np.asarray(telemetry["soc_kWh"], dtype=np.float32)
    capacities = np.asarray(env.capacity_list)[list(battery_indices)]
    soc_percent = 100.0 * (stored_energy_kWh[:, battery_indices] / capacities)
    _plot_population(
        ax,
        state_hours,
        soc_percent,
        [env.device_display_names[index] for index in battery_indices],
    )
    targets = (
        np.asarray(
            [
                float(
                    np.asarray(env.all_device_instances[index].end_soc_target).reshape(
                        -1
                    )[0]
                )
                for index in battery_indices
            ]
        )
        * 100.0
        / capacities
    )
    if len(battery_indices) > _MAX_INDIVIDUAL_TRACES:
        ax.axhline(targets.min(), linestyle=":", color="black", label="min end target")
        ax.axhline(targets.max(), linestyle=":", color="gray", label="max end target")
    else:
        for line, target in zip(tuple(ax.lines), targets, strict=True):
            ax.axhline(target, color=line.get_color(), linestyle=":", alpha=0.65)
    ax.axhline(
        0.0, color="gray", linestyle="--", linewidth=0.8, label="physical limits"
    )
    ax.axhline(100.0, color="gray", linestyle="--", linewidth=0.8)
    # Unclipped experiments may leave the physical range; show those violations.
    ax.set_ylim(
        min(-3.0, float(soc_percent.min()) - 3.0),
        max(103.0, float(soc_percent.max()) + 3.0),
    )
    ax.set_title("Battery SOC (dotted: end target)")
    ax.set_ylabel("SOC (%)")


def _plot_indoor_temperature_panel(
    ax: Any,
    *,
    env: Any,
    telemetry: dict[str, np.ndarray],
    state_hours: np.ndarray,
    heat_pump_indices: tuple[int, ...],
) -> None:
    indoor_temperature = np.asarray(telemetry["indoor_temp_degC"], dtype=np.float32)
    _plot_population(
        ax,
        state_hours,
        indoor_temperature[:, heat_pump_indices],
        [env.device_display_names[index] for index in heat_pump_indices],
    )
    setpoints = np.asarray(env.hp_setpoint_list)[list(heat_pump_indices)]
    deadbands = np.asarray(env.hp_deadband_list)[list(heat_pump_indices)]
    if len(heat_pump_indices) > _MAX_INDIVIDUAL_TRACES:
        ax.axhline(
            (setpoints - deadbands).min(),
            linestyle=":",
            color="black",
            label="lowest comfort limit",
        )
        ax.axhline(
            (setpoints + deadbands).max(),
            linestyle=":",
            color="gray",
            label="highest comfort limit",
        )
        ax.set_title("Indoor temperature (device-specific comfort limits)")
    else:
        for line, setpoint, deadband in zip(
            ax.lines, setpoints, deadbands, strict=True
        ):
            ax.axhspan(
                setpoint - deadband,
                setpoint + deadband,
                color=line.get_color(),
                alpha=0.06,
            )
        ax.set_title("Indoor temperature (shading: comfort band)")
    ax.set_ylabel("Temperature (°C)")


def plot_dispatch(
    env: Any,
    rollout: RolloutTrace,
    *,
    save_path: str | Path,
    title: str,
    agents: Sequence[str] | None = None,
) -> Path:
    """Plot selected agents, or population summaries above eight traces.

    Selection changes only the individual panels; the system panel and the
    recorded rollout always retain the complete population.
    """

    output_path = Path(save_path)
    telemetry = rollout.telemetry

    num_steps = rollout.num_steps

    interval_edges = np.arange(num_steps + 1, dtype=np.float32) * float(env.dt)
    state_hours = interval_edges[1:]
    device_power = np.asarray(telemetry["device_action_power_kW"], dtype=np.float32)
    device_net_load = np.asarray(telemetry["device_net_load_kW"], dtype=np.float32)
    agent_net_load = np.asarray(telemetry["agent_net_load_kW"], dtype=np.float32)
    substation_p_kW = np.asarray(telemetry["substation_power_kW"], dtype=np.float32)

    network_converged = np.asarray(
        telemetry.get("network_solver_converged", np.ones(num_steps, dtype=bool)),
        dtype=bool,
    )
    distribution_converged = np.asarray(
        telemetry.get("distribution_power_flow_converged", network_converged),
        dtype=bool,
    )
    substation_p_kW = substation_power_series(telemetry)

    selected_agents = tuple(env.agents if agents is None else agents)
    if not selected_agents or set(selected_agents) - set(env.agents):
        raise ValueError(f"agents must select names from {tuple(env.agents)}.")
    agent_indices = [env.agents.index(agent) for agent in selected_agents]

    def selected_devices(device_type: str) -> tuple[int, ...]:
        return tuple(
            index
            for index in _device_indices(env, device_type)
            if int(env.device_to_agent[index]) in agent_indices
        )

    battery_indices = selected_devices("battery")
    heat_pump_indices = selected_devices("heat_pump")
    generator_indices = selected_devices("gen")
    panels: list[Callable[[Any], None]] = []

    system_panel = partial(
        _plot_system_panel,
        env=env,
        interval_edges=interval_edges,
        device_net_load=device_net_load,
        agent_net_load=agent_net_load,
        substation_p_kW=substation_p_kW,
    )

    panels.append(system_panel)

    def agent_load_panel(ax: Any) -> None:
        _plot_population(
            ax,
            interval_edges,
            agent_net_load[:, agent_indices],
            selected_agents,
            intervals=True,
        )
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title("Agent meter net load (+ import, − export)")
        ax.set_ylabel("Power (kW)")

    panels.append(agent_load_panel)

    if battery_indices:
        panels.append(
            lambda ax: _plot_device_power(
                ax,
                env,
                interval_edges,
                device_power,
                battery_indices,
                title="Battery dispatch (+ charge, − discharge)",
            )
        )

        battery_soc_panel = partial(
            _plot_battery_soc_panel,
            env=env,
            telemetry=telemetry,
            state_hours=state_hours,
            battery_indices=battery_indices,
        )

        panels.append(battery_soc_panel)

    if heat_pump_indices:
        panels.append(
            lambda ax: _plot_device_power(
                ax,
                env,
                interval_edges,
                device_power,
                heat_pump_indices,
                title="Heat-pump dispatch",
                ylabel="Electrical power (kW)",
            )
        )

        indoor_temperature_panel = partial(
            _plot_indoor_temperature_panel,
            env=env,
            telemetry=telemetry,
            state_hours=state_hours,
            heat_pump_indices=heat_pump_indices,
        )

        panels.append(indoor_temperature_panel)

    if generator_indices:
        panels.append(
            lambda ax: _plot_device_power(
                ax,
                env,
                interval_edges,
                device_power,
                generator_indices,
                title="Local-generator dispatch",
            )
        )

    parameters = env.environment_parameters
    if isinstance(env.network, DistributionNetwork):
        distributions = (env.network,)
    elif isinstance(env.network, TransmissionDistributionNetwork):
        distributions = env.network.distributions
    else:
        distributions = ()
    voltage_bands = {
        (block.feeder.v_min, block.feeder.v_max) for block in distributions
    }
    # A single envelope has meaningful limits only when the feeders share them.
    if len(voltage_bands) == 1:
        distribution_v_min, distribution_v_max = next(iter(voltage_bands))

        def distribution_voltage_panel(ax: Any) -> None:
            minimum = np.nanmin(
                np.stack([telemetry[f"v_min_{phase}_pu"] for phase in "ABC"]),
                axis=0,
            )
            maximum = np.nanmax(
                np.stack([telemetry[f"v_max_{phase}_pu"] for phase in "ABC"]),
                axis=0,
            )
            ax.plot(
                state_hours,
                np.where(distribution_converged, minimum, np.nan),
                marker="o",
                markersize=3,
                clip_on=False,
                label="minimum",
            )
            ax.plot(
                state_hours,
                np.where(distribution_converged, maximum, np.nan),
                marker="o",
                markersize=3,
                clip_on=False,
                label="maximum",
            )
            ax.axhline(
                distribution_v_min, color="red", linestyle="--", label="lower limit"
            )
            ax.axhline(
                distribution_v_max, color="red", linestyle=":", label="upper limit"
            )
            ax.set_title("Distribution voltage (all phases)")
            ax.set_ylabel("Voltage (pu)")

        panels.append(distribution_voltage_panel)

    if "transmission_constraint_voltage_min_pu" in telemetry:
        if isinstance(env.network, TransmissionDistributionNetwork):
            transmission_v_min = env.network.transmission.v_min
            transmission_v_max = env.network.transmission.v_max
        else:
            transmission_v_min = parameters.transmission_v_min
            transmission_v_max = parameters.transmission_v_max

        def transmission_voltage_panel(ax: Any) -> None:
            converged = np.asarray(
                telemetry["transmission_solver_converged"], dtype=bool
            )
            for bound in ("min", "max"):
                voltage = telemetry[f"transmission_constraint_voltage_{bound}_pu"]
                ax.plot(
                    state_hours,
                    np.where(converged, voltage, np.nan),
                    marker="o",
                    markersize=3,
                    clip_on=False,
                    label=bound,
                )
            ax.axhline(
                float(transmission_v_min),
                color="red",
                linestyle="--",
                label="lower limit",
            )
            ax.axhline(
                float(transmission_v_max),
                color="red",
                linestyle=":",
                label="upper limit",
            )
            ax.set_title("Transmission voltage (constrained buses)")
            ax.set_ylabel("Voltage (pu)")

        panels.append(transmission_voltage_panel)

    if (
        isinstance(env.network, TransmissionDistributionNetwork)
        and len(env.network.distributions) > 1
    ):

        def feeder_power_panel(ax: Any) -> None:
            for index, name in enumerate(env.network.feeder_names):
                converged = np.asarray(telemetry["feeder_converged"])[:, index]
                power = np.asarray(telemetry["feeder_p_kW"])[:, index]
                ax.stairs(
                    np.where(converged, power, np.nan),
                    interval_edges,
                    baseline=None,
                    label=name,
                )
            ax.set_title("Feeder imports (before transmission scaling)")
            ax.set_ylabel("Active power (kW)")

        def feeder_voltage_panel(ax: Any) -> None:
            for index, name in enumerate(env.network.feeder_names):
                converged = np.asarray(telemetry["feeder_converged"])[:, index]
                minimum = np.asarray(telemetry["feeder_voltage_min_pu"])[:, index]
                maximum = np.asarray(telemetry["feeder_voltage_max_pu"])[:, index]
                (line,) = ax.plot(
                    state_hours,
                    np.where(converged, minimum, np.nan),
                    marker="o",
                    markersize=3,
                    clip_on=False,
                    label=f"{name} min",
                )
                ax.plot(
                    state_hours,
                    np.where(converged, maximum, np.nan),
                    marker="o",
                    markersize=3,
                    clip_on=False,
                    color=line.get_color(),
                    linestyle=":",
                    label=f"{name} max",
                )
                if len(voltage_bands) > 1:
                    feeder = env.network.distributions[index].feeder
                    ax.axhline(
                        feeder.v_min,
                        color=line.get_color(),
                        linestyle="--",
                        label=f"{name} limits",
                    )
                    ax.axhline(feeder.v_max, color=line.get_color(), linestyle="--")
            if len(voltage_bands) == 1:
                ax.axhline(
                    distribution_v_min, color="red", linestyle="--", label="lower limit"
                )
                ax.axhline(
                    distribution_v_max, color="red", linestyle="--", label="upper limit"
                )
            ax.set_title("Voltage range by feeder")
            ax.set_ylabel("Voltage (pu)")

        panels.extend((feeder_power_panel, feeder_voltage_panel))

    if "transmission_line_loading" in telemetry:

        def transmission_current_panel(ax: Any) -> None:
            converged = np.asarray(
                telemetry["transmission_solver_converged"], dtype=bool
            )
            loading = np.asarray(telemetry["transmission_line_loading"]).max(
                axis=(1, 2)
            )
            ax.stairs(
                np.where(converged, loading, np.nan),
                interval_edges,
                baseline=None,
                label="worst branch end",
            )
            ax.axhline(1.0, color="red", linestyle="--", label="current limit")
            ax.set_title("Transmission current loading (both ends)")
            ax.set_ylabel("Current / branch-end limit")

        panels.append(transmission_current_panel)
    elif "transmission_lineflow_actual_MVA" in telemetry:

        def transmission_line_panel(ax: Any) -> None:
            converged = np.asarray(
                telemetry["transmission_solver_converged"], dtype=bool
            )
            line_flow = telemetry["transmission_lineflow_actual_MVA"]
            ax.stairs(
                np.where(converged, line_flow, np.nan),
                interval_edges,
                baseline=None,
                label="maximum line flow",
            )
            limit = (
                env.network.transmission.line_mva_limit
                if isinstance(env.network, TransmissionDistributionNetwork)
                else parameters.transmission_line_mva_limit
            )
            if limit is not None and limit > 0:
                ax.axhline(float(limit), color="red", linestyle="--", label="MVA limit")
            ax.set_title("Transmission line flow")
            ax.set_ylabel("Apparent power (MVA)")

        panels.append(transmission_line_panel)

    def tariff_panel(ax: Any) -> None:
        _shared_tariff_plot(
            ax,
            selected_agents,
            interval_edges,
            np.asarray(telemetry["import_price_GBP_per_kWh"], dtype=np.float32)[
                :, agent_indices
            ],
            np.asarray(telemetry["export_price_GBP_per_kWh"], dtype=np.float32)[
                :, agent_indices
            ],
        )

    panels.append(tariff_panel)

    column_count = 2
    row_count = (len(panels) + column_count - 1) // column_count
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(15.0, 4.2 * row_count),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    flat_axes = axes.ravel()
    for ax, panel in zip(flat_axes, panels, strict=False):
        panel(ax)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(float(interval_edges[0]), float(interval_edges[-1]))
        ax.set_xlabel("Time in test episode (hours)")
        ax.tick_params(axis="x", labelbottom=True)
        handles, labels = ax.get_legend_handles_labels()
        if labels:
            ax.legend(
                handles,
                labels,
                loc="upper left",
                bbox_to_anchor=(0.0, -0.22),
                ncol=3 if len(labels) > 6 else 2,
                fontsize=8,
            )
    for ax in flat_axes[len(panels) :]:
        ax.set_visible(False)

    figure_title = title.strip()
    failed_steps = np.count_nonzero(~network_converged)
    if failed_steps:
        figure_title += (
            f"\nPower flow did not converge: {failed_steps}/{num_steps} steps"
            " (affected measurements omitted)."
        )
    fig.suptitle(figure_title, fontsize=15)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path.resolve()
