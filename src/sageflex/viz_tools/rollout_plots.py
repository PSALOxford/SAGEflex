"""Plot device histories and network measurements from a collected rollout."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from sageflex.networks.distribution import DistributionNetwork
from sageflex.networks.transmission_distribution import TransmissionDistributionNetwork

from sageflex.viz_tools.network_series import substation_power_series

if TYPE_CHECKING:
    from sageflex.evaluation.rollouts import RolloutTrace


def _profile_history_by_owner(env, group_name, profile_history):
    """Aggregate exact ``(N_target, T)`` profile rows for host-side plotting."""
    history = np.asarray(profile_history, dtype=np.float32)
    if history.ndim != 2:
        raise ValueError(
            f"{group_name} profile history must have rank two, got {history.shape}."
        )
    if group_name not in env.episode_provider.profile_plan.group_names:
        if history.shape[0] != 0:
            raise ValueError(
                f"Absent profile group {group_name!r} has {history.shape[0]} rows."
            )
        return np.zeros((env.num_agents, history.shape[1]), dtype=np.float32)
    group = env.episode_provider.profile_plan.group(group_name)
    if history.shape[0] != len(group.requirement.targets):
        raise ValueError(
            f"{group_name} profile history has {history.shape[0]} rows; expected "
            f"{len(group.requirement.targets)}."
        )
    by_owner = np.zeros((env.num_agents, history.shape[1]), dtype=np.float32)
    np.add.at(by_owner, group.owner_indices, history)
    return by_owner


def _plot_device_state(
    ax: Any,
    env: Any,
    telemetry: dict[str, np.ndarray],
    device_index: int,
    timesteps: np.ndarray,
) -> None:
    """Draw stored energy or temperature with the device's physical limits."""
    device_type = env.device_types_list[device_index]
    T = len(timesteps)
    if device_type == "battery":
        soc_hist = np.asarray(telemetry["soc_kWh"], dtype=np.float32).T
        ax.step(timesteps, soc_hist[device_index, :T], where="post", label="SoC")
        capacity = float(env.capacity_list[device_index])
        ax.axhline(capacity, color="r", linestyle="--", label="Max SoC")
        ax.axhline(0.0, color="g", linestyle="--", label="Min SoC")
        if device_index == 0:
            ax.set_ylabel("SoC (kWh)")
    elif device_type == "heat_pump":
        indoor_temp_hist = np.asarray(telemetry["indoor_temp_degC"], dtype=np.float32).T
        ax.step(
            timesteps,
            indoor_temp_hist[device_index, :T],
            where="post",
            label="Indoor Temp",
        )
        setpoint = float(env.hp_setpoint_list[device_index])
        deadband = float(env.hp_deadband_list[device_index])
        ax.axhline(setpoint, color="r", linestyle="--", label="Setpoint")
        ax.axhline(
            setpoint + deadband, color="gray", linestyle="--", label="Upper Band"
        )
        ax.axhline(
            setpoint - deadband, color="gray", linestyle="--", label="Lower Band"
        )
        if device_index == 0:
            ax.set_ylabel("Indoor Temp (degC)")
    else:
        ax.text(
            0.5,
            0.5,
            "NA",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=16,
            color="gray",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    if device_type != "gen":
        ax.grid(True)


def _plot_device_action(
    ax: Any,
    env: Any,
    device_index: int,
    timesteps: np.ndarray,
    power_hist: np.ndarray,
) -> None:
    """Draw realised device power and its model-specific action limits."""
    device_type = env.device_types_list[device_index]
    T = len(timesteps)
    if device_type == "battery":
        power_limit = float(env.max_power_list[device_index])
        minimum_power = -power_limit
        maximum_power = power_limit
    elif device_type == "heat_pump":
        maximum_power = float(env.max_power_list[device_index])
        minimum_power = 0.0
    elif device_type == "gen":
        generator = env.all_device_instances[device_index]
        minimum_power = float(jnp.asarray(generator.p_min).reshape(-1)[0])
        maximum_power = float(jnp.asarray(generator.p_max).reshape(-1)[0])
    else:
        minimum_power = None
        maximum_power = None
    if minimum_power is not None and maximum_power is not None:
        ax.axhline(
            maximum_power,
            color="r",
            linestyle="--",
            label="Max Power",
        )
        ax.axhline(
            minimum_power,
            color="g",
            linestyle="--",
            label="Min Power",
        )
        ax.step(
            timesteps,
            power_hist[device_index, :T],
            where="post",
            label="Actual Power",
            zorder=3,
        )
    elif env.device_specs_by_type[device_type].controllable:
        ax.step(
            timesteps,
            power_hist[device_index, :T],
            where="post",
            label="Actual Power",
            zorder=3,
        )
        ax.legend()
    else:
        ax.text(
            0.5,
            0.5,
            "Non-controllable device",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="gray",
        )
    if device_index == 0:
        ax.set_ylabel("Power (kW)")
    ax.grid(True)


def plot_rollout(
    env: Any,
    rollout: RolloutTrace,
    *,
    save_path: str | Path | None = None,
) -> None:
    """Plot devices and network summaries, retaining each feeder's voltage limits."""
    telemetry = rollout.telemetry
    network_converged = np.asarray(
        telemetry["network_solver_converged"],
        dtype=bool,
    )
    distribution_converged = np.asarray(
        telemetry.get("distribution_power_flow_converged", network_converged),
        dtype=bool,
    )
    # Telemetry is time-major ``(T, axis...)``; plotting uses ``(axis, T)``.
    power_hist = np.asarray(telemetry["device_action_power_kW"], dtype=np.float32).T
    import_price_hist = np.asarray(
        telemetry["import_price_GBP_per_kWh"], dtype=np.float32
    ).T
    export_price_hist = np.asarray(
        telemetry["export_price_GBP_per_kWh"], dtype=np.float32
    ).T
    substation_power_hist = substation_power_series(telemetry)
    # Failed iterates remain in telemetry for diagnosis, not in operating curves.
    (
        v_min_A_hist,
        v_max_A_hist,
        v_min_B_hist,
        v_max_B_hist,
        v_min_C_hist,
        v_max_C_hist,
    ) = (
        np.where(
            distribution_converged,
            np.asarray(telemetry[name], dtype=np.float32),
            np.nan,
        )
        for name in (
            "v_min_A_pu",
            "v_max_A_pu",
            "v_min_B_pu",
            "v_max_B_pu",
            "v_min_C_pu",
            "v_max_C_pu",
        )
    )
    transmission_voltage_min_hist = telemetry.get(
        "transmission_constraint_voltage_min_pu"
    )
    transmission_voltage_max_hist = telemetry.get(
        "transmission_constraint_voltage_max_pu"
    )
    transmission_lineflow_actual_mva_hist = telemetry.get(
        "transmission_lineflow_actual_MVA"
    )
    transmission_voltage_vio_hist = (
        rollout.time_steps.constraints.raw_global_violations.get(
            "transmission_voltage_pu"
        )
    )
    timesteps = np.arange(power_hist.shape[-1])
    T = len(timesteps)
    device_count = int(env.num_devices)
    demand_by_owner = (
        _profile_history_by_owner(
            env,
            "demand",
            np.asarray(telemetry["demand_kW"], dtype=np.float32).T,
        )
        if env.device_type_counts.get("demand", 0)
        else np.zeros((env.num_agents, T), dtype=np.float32)
    )
    solar_by_owner = (
        _profile_history_by_owner(
            env,
            "solar",
            np.asarray(telemetry["solar_kW"], dtype=np.float32).T,
        )
        if env.device_type_counts.get("solar", 0)
        else np.zeros((env.num_agents, T), dtype=np.float32)
    )
    network = env.network
    has_substation_panel = "substation" in env.global_constraint_names
    if has_substation_panel and (
        not hasattr(network, "substation_import_limit_kW")
        or not hasattr(network, "substation_export_limit_kW")
    ):
        raise TypeError(
            "The 'substation' task contract requires network import/export "
            "capacity attributes."
        )
    if isinstance(network, TransmissionDistributionNetwork):
        distribution_network = (
            network.distributions[0] if len(network.distributions) == 1 else None
        )
    elif isinstance(network, DistributionNetwork):
        distribution_network = network
    else:
        distribution_network = None
    has_transmission_panel = (
        transmission_voltage_min_hist is not None
        and transmission_voltage_max_hist is not None
        and transmission_lineflow_actual_mva_hist is not None
    )
    if distribution_network is None:
        network_v_min = np.nan
        network_v_max = np.nan
    else:
        network_v_min = float(distribution_network.feeder.v_min)
        network_v_max = float(distribution_network.feeder.v_max)

    matplotlib.rcParams.update({"font.size": 13})

    network_rows = 2 if has_transmission_panel else 1
    network_columns = 1 if has_substation_panel else 3
    if has_transmission_panel:
        network_columns = 4
    fig = plt.figure(
        figsize=(
            4.0 * max(device_count, network_columns),
            13 + 2.6 * (network_rows - 1),
        )
    )
    gs = fig.add_gridspec(
        4 + network_rows,
        device_count,
        height_ratios=[1, 1, 1, 1] + [1.2] * network_rows,
    )
    axes = np.empty((4, device_count), dtype=object)

    for row_index in range(4):
        for device_index in range(device_count):
            axes[row_index, device_index] = fig.add_subplot(gs[row_index, device_index])

    for device_index in range(device_count):
        device_title = env.device_display_names[device_index]
        owner_index = int(env.device_to_agent[device_index])

        ax = axes[0, device_index]
        ax.plot(
            timesteps,
            import_price_hist[owner_index, :T],
            label="Import Price",
        )
        ax.plot(
            timesteps,
            export_price_hist[owner_index, :T],
            label="Export Price",
        )
        ax.set_title(device_title)
        if device_index == 0:
            ax.set_ylabel("Price (£/kWh)")
            ax.legend()
        ax.grid(True)

        ax = axes[1, device_index]
        ax.plot(timesteps, solar_by_owner[owner_index, :T], label="Solar")
        ax.plot(timesteps, demand_by_owner[owner_index, :T], label="Demand")
        if device_index == 0:
            ax.set_ylabel("Power (kW)")
            ax.legend()
        ax.grid(True)

        _plot_device_state(
            axes[2, device_index],
            env,
            telemetry,
            device_index,
            timesteps,
        )
        _plot_device_action(
            axes[3, device_index],
            env,
            device_index,
            timesteps,
            power_hist,
        )

    for agent_index, device_indices in enumerate(env.agent_device_indices):
        left_ax = axes[0, int(device_indices[0])]
        right_ax = axes[0, int(device_indices[-1])]
        left = left_ax.get_position().x0
        right = right_ax.get_position().x1
        center = 0.5 * (left + right)
        fig.text(
            center,
            0.985,
            env.agents[agent_index],
            ha="center",
            va="top",
            fontsize=17,
            fontweight="bold",
        )

    if has_substation_panel:
        ax_sub = fig.add_subplot(gs[4, :])
        ax_sub.step(
            timesteps,
            substation_power_hist[:T],
            where="post",
            color="steelblue",
            label="Substation Power",
        )
        import_limit = float(network.substation_import_limit_kW)
        export_limit = float(network.substation_export_limit_kW)
        ax_sub.axhline(
            import_limit,
            color="r",
            linestyle="--",
            label=f"Max Import ({import_limit:.1f} kW)",
        )
        ax_sub.axhline(
            -export_limit,
            color="g",
            linestyle="--",
            label=f"Max Export ({export_limit:.1f} kW)",
        )
        ax_sub.axhline(0, color="gray", linestyle=":", linewidth=0.8)
        ax_sub.set_ylabel("Substation Power (kW)")
        ax_sub.set_xlabel("Time step")
        ax_sub.legend(loc="upper right")
        ax_sub.grid(True)
    elif (
        isinstance(network, TransmissionDistributionNetwork)
        and len(network.distributions) > 1
    ):
        # A population-wide envelope cannot identify which feeder's limits apply.
        voltage_gs = gs[4, :].subgridspec(1, len(network.distributions))
        for index, (name, distribution) in enumerate(
            zip(
                network.feeder_names,
                network.distributions,
                strict=True,
            )
        ):
            ax_voltage = fig.add_subplot(voltage_gs[0, index])
            converged = np.asarray(telemetry["feeder_converged"])[:T, index]
            minimum = np.where(
                converged,
                np.asarray(telemetry["feeder_voltage_min_pu"])[:T, index],
                np.nan,
            )
            maximum = np.where(
                converged,
                np.asarray(telemetry["feeder_voltage_max_pu"])[:T, index],
                np.nan,
            )
            ax_voltage.fill_between(
                timesteps, minimum, maximum, color="blue", alpha=0.2
            )
            marker = "o" if np.count_nonzero(converged) == 1 else None
            ax_voltage.plot(
                timesteps, minimum, marker=marker, color="blue", label="minimum"
            )
            ax_voltage.plot(
                timesteps,
                maximum,
                marker=marker,
                color="blue",
                linestyle=":",
                label="maximum",
            )
            ax_voltage.axhline(
                distribution.feeder.v_min,
                color="r",
                linestyle="--",
                label="lower limit",
            )
            ax_voltage.axhline(
                distribution.feeder.v_max,
                color="r",
                linestyle="--",
                label="upper limit",
            )
            ax_voltage.set_title(f"{name} voltage (all phases)")
            ax_voltage.set_ylabel("Voltage (pu)")
            ax_voltage.set_xlabel("Time step")
            ax_voltage.legend(loc="best")
            ax_voltage.grid(True)
    else:
        voltage_gs = gs[4, :].subgridspec(1, 3, wspace=0.5)
        ax_volt_a = fig.add_subplot(voltage_gs[0, 0])
        ax_volt_b = fig.add_subplot(voltage_gs[0, 1])
        ax_volt_c = fig.add_subplot(voltage_gs[0, 2])

        ax_volt_a.fill_between(
            timesteps,
            v_min_A_hist[:T],
            v_max_A_hist[:T],
            color="blue",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_a.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_a.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_a.set_ylabel("Phase A (pu)")
        ax_volt_a.set_xlabel("Time step")
        ax_volt_a.grid(True)

        ax_volt_b.fill_between(
            timesteps,
            v_min_B_hist[:T],
            v_max_B_hist[:T],
            color="green",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_b.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_b.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_b.set_ylabel("Phase B (pu)")
        ax_volt_b.set_xlabel("Time step")
        ax_volt_b.grid(True)

        ax_volt_c.fill_between(
            timesteps,
            v_min_C_hist[:T],
            v_max_C_hist[:T],
            color="orange",
            alpha=0.3,
            label="Voltage Range",
        )
        ax_volt_c.axhline(network_v_min, color="r", linestyle="--")
        ax_volt_c.axhline(network_v_max, color="r", linestyle="--")
        ax_volt_c.set_ylabel("Phase C (pu)")
        ax_volt_c.set_xlabel("Time step")
        ax_volt_c.grid(True)
        if T == 1 or np.count_nonzero(distribution_converged) == 1:
            # A lone valid sample has zero area, including before a failed solve.
            sample_index = int(np.argmax(distribution_converged))
            for axis, minimum, maximum, color in (
                (ax_volt_a, v_min_A_hist, v_max_A_hist, "blue"),
                (ax_volt_b, v_min_B_hist, v_max_B_hist, "green"),
                (ax_volt_c, v_min_C_hist, v_max_C_hist, "orange"),
            ):
                axis.plot(
                    [timesteps[sample_index]] * 2,
                    [minimum[sample_index], maximum[sample_index]],
                    "o-",
                    color=color,
                )

    if has_transmission_panel:
        transmission_gs = gs[5, :].subgridspec(1, 4, wspace=0.5)
        ax_trans_v = fig.add_subplot(transmission_gs[0, 0])
        ax_trans_flow = fig.add_subplot(transmission_gs[0, 1])
        ax_trans_vio = fig.add_subplot(transmission_gs[0, 2])
        ax_trans_flow_vio = fig.add_subplot(transmission_gs[0, 3])

        if not isinstance(network, TransmissionDistributionNetwork):
            raise TypeError(
                "Transmission histories require a TransmissionDistributionNetwork."
            )
        transmission_converged = np.asarray(
            telemetry["transmission_solver_converged"],
            dtype=bool,
        )
        transmission_voltage_min_hist = np.where(
            transmission_converged,
            transmission_voltage_min_hist,
            np.nan,
        )
        transmission_voltage_max_hist = np.where(
            transmission_converged,
            transmission_voltage_max_hist,
            np.nan,
        )
        transmission_voltage_vio_hist = np.where(
            transmission_converged,
            transmission_voltage_vio_hist,
            np.nan,
        )
        trans_v_min_limit = float(network.transmission.v_min)
        trans_v_max_limit = float(network.transmission.v_max)
        if network.transmission.line_constraint == "current":
            line_actual = np.asarray(telemetry["transmission_line_loading"])[:T].max(
                axis=(1, 2)
            )
            line_limit = 1.0
            line_unit = "I / I_limit"
            line_name = "Current loading"
        else:
            line_actual = transmission_lineflow_actual_mva_hist[:T]
            line_limit = float(network.transmission.line_mva_limit)
            line_unit = "MVA"
            line_name = "Lineflow"
        line_actual = np.where(transmission_converged, line_actual, np.nan)
        transmission_lineflow_vio = np.where(
            transmission_converged,
            np.maximum(line_actual - line_limit, 0.0) if line_limit > 0 else 0.0,
            np.nan,
        )

        ax_trans_v.fill_between(
            timesteps,
            transmission_voltage_min_hist[:T],
            transmission_voltage_max_hist[:T],
            color="purple",
            alpha=0.25,
            label="Voltage range",
        )
        if T == 1 or np.count_nonzero(transmission_converged) == 1:
            sample_index = int(np.argmax(transmission_converged))
            ax_trans_v.plot(
                [timesteps[sample_index]] * 2,
                [
                    transmission_voltage_min_hist[sample_index],
                    transmission_voltage_max_hist[sample_index],
                ],
                "o-",
                color="purple",
            )
        ax_trans_v.axhline(trans_v_min_limit, color="r", linestyle="--")
        ax_trans_v.axhline(trans_v_max_limit, color="r", linestyle="--")
        ax_trans_v.set_title("Transmission PQ Voltage Constraint")
        ax_trans_v.set_ylabel("PQ bus V (pu)")
        ax_trans_v.set_xlabel("Time step")
        ax_trans_v.legend(loc="best")
        ax_trans_v.grid(True)

        ax_trans_flow.step(
            timesteps,
            line_actual,
            where="post",
            color="teal",
            label=f"Max {line_name.lower()}",
        )
        if line_limit > 0:
            ax_trans_flow.axhline(
                line_limit,
                color="r",
                linestyle="--",
                label=f"Limit ({line_limit:.1f} {line_unit})",
            )
        ax_trans_flow.set_title(f"Transmission {line_name} Constraint")
        ax_trans_flow.set_ylabel(line_unit)
        ax_trans_flow.set_xlabel("Time step")
        ax_trans_flow.legend(loc="best")
        ax_trans_flow.grid(True)

        ax_trans_vio.step(
            timesteps,
            transmission_voltage_vio_hist[:T],
            where="post",
            color="purple",
            label="Voltage violation (pu)",
        )
        ax_trans_vio.set_title("Voltage Violation")
        ax_trans_vio.set_ylabel("Violation (pu)")
        ax_trans_vio.set_xlabel("Time step")
        ax_trans_vio.legend(loc="best")
        ax_trans_vio.grid(True)

        ax_trans_flow_vio.step(
            timesteps,
            transmission_lineflow_vio,
            where="post",
            color="teal",
            label=f"{line_name} violation ({line_unit})",
        )
        ax_trans_flow_vio.set_title(f"{line_name} Violation")
        ax_trans_flow_vio.set_ylabel(f"Violation ({line_unit})")
        ax_trans_flow_vio.set_xlabel("Time step")
        ax_trans_flow_vio.legend(loc="best")
        ax_trans_flow_vio.grid(True)

    for axis in fig.axes:
        for line in axis.lines:
            if (
                len(line.get_xdata()) == 1
                or np.count_nonzero(np.isfinite(line.get_ydata())) == 1
            ):
                line.set_marker("o")

    failed_steps = int(np.count_nonzero(~network_converged))
    if failed_steps:
        fig.text(
            0.5,
            0.01,
            f"Power flow did not converge ({failed_steps} step(s)).\n"
            "Failed network values omitted.",
            ha="center",
            va="bottom",
            color="#b91c1c",
            fontsize=11,
        )
    plt.tight_layout(rect=(0, 0.05 if failed_steps else 0, 1, 0.965))
    if save_path is not None:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
        print(f"\nGrouped rollout plot saved to {output_path}")
    plt.show()
