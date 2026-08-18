"""Compact physical dispatch plots from one standard rollout trace."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .rollouts import RolloutTrace


def _profile_by_agent(
    env: Any,
    group_name: str,
    history: np.ndarray,
) -> np.ndarray:
    """Aggregate compact profile rows into their owning agent meters."""
    values = np.asarray(history, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(
            f"{group_name} telemetry must have shape (T, N_profile), "
            f"got {values.shape}."
        )
    group = env.episode_provider.profile_plan.group(group_name)
    if values.shape[1] != len(group.requirement.targets):
        raise ValueError(
            f"{group_name} telemetry has {values.shape[1]} profile rows; "
            f"expected {len(group.requirement.targets)}."
        )
    by_agent = np.zeros((values.shape[0], env.num_agents), dtype=np.float32)
    for profile_index, owner_index in enumerate(group.owner_indices):
        by_agent[:, int(owner_index)] += values[:, profile_index]
    return by_agent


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
    for device_index in indices:
        ax.stairs(
            device_power[:, device_index],
            interval_edges,
            label=env.device_display_names[device_index],
        )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)


def _shared_tariff_plot(
    ax: Any,
    env: Any,
    interval_edges: np.ndarray,
    import_price: np.ndarray,
    export_price: np.ndarray,
) -> None:
    shared = np.allclose(import_price, import_price[:, :1]) and np.allclose(
        export_price, export_price[:, :1]
    )
    if shared:
        ax.stairs(import_price[:, 0], interval_edges, label="import")
        ax.stairs(export_price[:, 0], interval_edges, label="export")
    else:
        for agent_index, agent in enumerate(env.agents):
            ax.stairs(
                import_price[:, agent_index],
                interval_edges,
                label=f"{agent} import",
            )
            ax.stairs(
                export_price[:, agent_index],
                interval_edges,
                linestyle="--",
                label=f"{agent} export",
            )
    ax.set_title("Electricity tariff")
    ax.set_ylabel("GBP/kWh")
    ax.legend(fontsize=9)


def plot_dispatch(
    env: Any,
    rollout: RolloutTrace,
    *,
    save_path: str | Path,
    title: str,
) -> Path:
    """Save one readable agent/device dispatch figure in physical units."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string.")
    output_path = Path(save_path)
    telemetry = rollout.telemetry
    required = {
        "device_action_power_kW",
        "agent_net_load_kW",
        "import_price_GBP_per_kWh",
        "export_price_GBP_per_kWh",
        "substation_power_kW",
    }
    missing = sorted(required - set(telemetry))
    if missing:
        raise ValueError(f"Dispatch telemetry is missing required fields: {missing}.")

    num_steps = rollout.num_steps
    if num_steps < 1:
        raise ValueError("A dispatch rollout must contain at least one active step.")
    interval_edges = (
        np.arange(num_steps + 1, dtype=np.float32) * float(env.dt)
    )
    state_hours = interval_edges[1:]
    device_power = np.asarray(
        telemetry["device_action_power_kW"], dtype=np.float32
    )
    agent_net_load = np.asarray(
        telemetry["agent_net_load_kW"], dtype=np.float32
    )
    substation_power = np.asarray(
        telemetry["substation_power_kW"], dtype=np.float32
    )
    expected_device_shape = (num_steps, env.num_devices)
    expected_agent_shape = (num_steps, env.num_agents)
    if device_power.shape != expected_device_shape:
        raise ValueError(
            "device_action_power_kW must have shape "
            f"{expected_device_shape}, got {device_power.shape}."
        )
    if agent_net_load.shape != expected_agent_shape:
        raise ValueError(
            f"agent_net_load_kW must have shape {expected_agent_shape}, "
            f"got {agent_net_load.shape}."
        )
    if substation_power.shape != (num_steps,):
        raise ValueError(
            f"substation_power_kW must have shape ({num_steps},), "
            f"got {substation_power.shape}."
        )

    battery_indices = _device_indices(env, "battery")
    heat_pump_indices = _device_indices(env, "heat_pump")
    generator_indices = _device_indices(env, "gen")
    panels: list[Callable[[Any], None]] = []
    profile_groups = env.episode_provider.profile_plan.group_names

    def system_panel(ax: Any) -> None:
        if "demand" in profile_groups and "demand_kW" in telemetry:
            demand = _profile_by_agent(env, "demand", telemetry["demand_kW"])
            ax.stairs(
                demand.sum(axis=1),
                interval_edges,
                label="base demand",
            )
        if "solar" in profile_groups and "solar_kW" in telemetry:
            solar = _profile_by_agent(env, "solar", telemetry["solar_kW"])
            ax.stairs(
                solar.sum(axis=1),
                interval_edges,
                label="PV generation",
            )
        for device_type in dict.fromkeys(env.device_types_list):
            spec = env.device_specs_by_type[device_type]
            if not spec.controllable:
                continue
            indices = _device_indices(env, device_type)
            label = {
                "battery": "battery (+ charge)",
                "heat_pump": "heat-pump load",
                "gen": "local generation",
            }.get(device_type, f"{device_type} power")
            ax.stairs(
                np.sum(device_power[:, indices], axis=1),
                interval_edges,
                label=label,
            )
        ax.stairs(
            substation_power,
            interval_edges,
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
                label="import limit",
            )
        if hasattr(network, "substation_export_limit_kW"):
            ax.axhline(
                -float(network.substation_export_limit_kW),
                color="green",
                linestyle="--",
                label="export limit",
            )
        ax.set_title("System power and grid exchange")
        ax.set_ylabel("Power (kW)")
        ax.legend(ncol=2, fontsize=9)

    panels.append(system_panel)

    def agent_load_panel(ax: Any) -> None:
        for agent_index, agent in enumerate(env.agents):
            ax.stairs(
                agent_net_load[:, agent_index],
                interval_edges,
                label=agent,
            )
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title("Agent meter net load (+ import, − export)")
        ax.set_ylabel("Power (kW)")
        ax.legend(fontsize=9)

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

        def battery_soc_panel(ax: Any) -> None:
            soc = np.asarray(telemetry["soc_kWh"], dtype=np.float32)
            for device_index in battery_indices:
                capacity = float(env.capacity_list[device_index])
                block = env.all_device_instances[device_index]
                target = float(np.asarray(block.end_soc_target).reshape(-1)[0])
                line = ax.plot(
                    state_hours,
                    100.0 * soc[:, device_index] / capacity,
                    drawstyle="steps-post",
                    label=env.device_display_names[device_index],
                )[0]
                ax.axhline(
                    100.0 * target / capacity,
                    color=line.get_color(),
                    linestyle=":",
                    alpha=0.65,
                )
            ax.set_ylim(-3.0, 103.0)
            ax.set_title("Battery SOC (dotted: end target)")
            ax.set_ylabel("SOC (%)")
            ax.legend(fontsize=9)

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

        def indoor_temperature_panel(ax: Any) -> None:
            indoor_temperature = np.asarray(
                telemetry["indoor_temp_degC"], dtype=np.float32
            )
            for device_index in heat_pump_indices:
                setpoint = float(env.hp_setpoint_list[device_index])
                deadband = float(env.hp_deadband_list[device_index])
                line = ax.plot(
                    state_hours,
                    indoor_temperature[:, device_index],
                    drawstyle="steps-post",
                    label=env.device_display_names[device_index],
                )[0]
                ax.axhspan(
                    setpoint - deadband,
                    setpoint + deadband,
                    color=line.get_color(),
                    alpha=0.06,
                )
            ax.set_title("Indoor temperature (shading: comfort band)")
            ax.set_ylabel("Temperature (°C)")
            ax.legend(fontsize=9)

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

    def tariff_panel(ax: Any) -> None:
        _shared_tariff_plot(
            ax,
            env,
            interval_edges,
            np.asarray(
                telemetry["import_price_GBP_per_kWh"], dtype=np.float32
            ),
            np.asarray(
                telemetry["export_price_GBP_per_kWh"], dtype=np.float32
            ),
        )

    panels.append(tariff_panel)

    column_count = 2
    row_count = (len(panels) + column_count - 1) // column_count
    fig, axes = plt.subplots(
        row_count,
        column_count,
        figsize=(15.0, 3.7 * row_count),
        sharex=True,
        squeeze=False,
    )
    flat_axes = axes.ravel()
    for ax, panel in zip(flat_axes, panels, strict=False):
        panel(ax)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(float(interval_edges[0]), float(interval_edges[-1]))
        ax.set_xlabel("Time in test episode (hours)")
    for ax in flat_axes[len(panels) :]:
        ax.set_visible(False)

    fig.suptitle(title.strip(), fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path.resolve()
