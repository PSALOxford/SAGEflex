"""Animate recorded dispatch without running the environment again."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from sageflex.envs.networks.distribution import DistributionNetwork
from sageflex.envs.networks.transmission_distribution import TransmissionDistributionNetwork

from .grid import _add_device_history, _build_tree_layout, _device_marker, _history_clip, _save_animation, animate_rollout_grid, build_grid_layout
from .rollouts import RolloutTrace


@dataclass(frozen=True)
class AnimationTopology:
    """Host-side drawing coordinates, not a solver input.

    ``positions`` has shape (nodes, 2). ``edges`` contains physical node-index
    pairs. ``agent_nodes`` maps each agent, in ``env.agents`` order, to its
    connection node. Coordinates have no physical unit. Custom environments
    can supply this record without inheriting a network class.
    """

    positions: np.ndarray
    edges: tuple[tuple[int, int], ...]
    agent_nodes: tuple[int, ...]
    labels: tuple[str, ...]
    device_nodes: tuple[int, ...] = ()


def _layout(names, edges, *, x, y, width, height):
    adjacency = {str(index): set() for index in range(len(names))}
    for first, second in edges:
        adjacency[str(first)].add(str(second))
        adjacency[str(second)].add(str(first))
    layout = _build_tree_layout(adjacency, ["0"])
    positions = np.array([layout[str(index)] for index in range(len(names))])
    positions -= positions.min(axis=0)
    positions /= np.maximum(np.ptp(positions, axis=0), 1.0)
    return positions * [width, height] + [x, y]


def build_animation_topology(env: Any) -> AnimationTopology:
    """Draw built-in physical grids, or an agent ownership tree for other envs.

    Unknown network types are not interpreted as electrical topology. Supply
    ``topology=AnimationTopology(...)`` to draw their physical connections.
    """
    from sageflex.envs.networks.distribution import DistributionNetwork
    from sageflex.envs.networks.transmission_distribution import (
        TransmissionDistributionNetwork,
    )

    network = getattr(env, "network", None)
    coupled = isinstance(network, TransmissionDistributionNetwork)
    if not coupled and not isinstance(network, DistributionNetwork):
        agent_x = np.linspace(0.15, 0.85, len(env.agents))
        positions = [[0.5, 0.88], *[[x, 0.64] for x in agent_x]]
        edges = [(0, index + 1) for index in range(len(env.agents))]
        labels = ["Agent grouping (not electrical topology)", *tuple(env.agents)]
        device_nodes = []
        if hasattr(env, "device_types_list"):
            for agent_index in range(len(env.agents)):
                devices = np.flatnonzero(np.asarray(env.device_to_agent) == agent_index)
                for x, device in zip(np.linspace(-0.1, 0.1, len(devices)), devices, strict=True):
                    device_nodes.append((int(device), len(positions)))
                    edges.append((agent_index + 1, len(positions)))
                    positions.append([agent_x[agent_index] + x, 0.40])
                    labels.append("")
        return AnimationTopology(
            np.asarray(positions), tuple(edges), tuple(range(1, len(env.agents) + 1)),
            tuple(labels), tuple(node for _, node in sorted(device_nodes)),
        )

    positions, edges, labels = [], [], []
    agent_nodes = np.zeros(len(env.agents), dtype=int)
    if coupled:
        transmission = network.transmission
        transmission_edges = list(zip(
            np.asarray(transmission.branch_from).tolist(),
            np.asarray(transmission.branch_to).tolist(), strict=True,
        ))
        count = len(transmission.p_inj_base)
        # The mesh keeps every branch. Coordinates are schematic, not geographic.
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        positions.extend(np.column_stack((
            0.5 + 0.43 * np.cos(angles), 0.83 + 0.14 * np.sin(angles),
        )))
        edges.extend(transmission_edges)
        labels.extend([""] * count)
        feeders = network.distributions
        connections = np.atleast_1d(transmission.connection_bus_index)
    else:
        feeders = (network,)
        connections = ()

    for feeder_index, block in enumerate(feeders):
        model = block.feeder.pf_model
        names = tuple(model.bus_df["name"].astype(str))
        indices = {name: index for index, name in enumerate(names)}
        feeder_edges = []
        for table in (model.line_df, model.transformer_df):
            for _, row in table.iterrows():
                if str(row["busA"]) in indices and str(row["busB"]) in indices:
                    feeder_edges.append((indices[str(row["busA"])], indices[str(row["busB"])]))
        offset = len(positions)
        width = 0.90 / len(feeders)
        positions.extend(_layout(
            names, feeder_edges, x=0.05 + feeder_index * width,
            y=0.12, width=width * 0.9, height=0.43 if coupled else 0.75,
        ))
        edges.extend((first + offset, second + offset) for first, second in feeder_edges)
        labels.extend([""] * len(names))
        labels[offset] = network.feeder_names[feeder_index] if coupled else "Substation"
        if coupled:
            edges.append((int(connections[feeder_index]), offset))
        global_agents = np.asarray(network.agent_indices[feeder_index]) if coupled else np.arange(len(env.agents))
        agent_nodes[global_agents] = offset + 1 + np.asarray(block.meter_to_bus) // 3
    return AnimationTopology(np.asarray(positions), tuple(edges), tuple(agent_nodes), tuple(labels))


def animate_rollout(
    env: Any,
    rollout: RolloutTrace,
    *,
    topology: AnimationTopology | None = None,
    title: str = "Policy dispatch",
    show_device_history: bool = False,
    save_path: str | Path | None = None,
    fps: int = 8,
    frame_stride: int = 1,
    dpi: int = 110,
    show: bool = True,
) -> FuncAnimation:
    """Animate one host-resident trace from any SAGEflex environment.

    Standard telemetry adds agent power, device-type dispatch and voltage
    ranges. Without it, the plot shows agent rewards and normalized constraint
    violations. All arrays are time-major; topology and color limits stay fixed.
    Time labels refer to the end of each transition, in hours. Skipped display
    frames do not change the trace or plotted histories. This host-side function
    is not JIT compatible and performs file I/O only when ``save_path`` is set.
    GIF and MP4 exports use the same encoder as ``animate_rollout_grid``.
    Built-in grids use the tutorial renderer and require a trace collected with
    ``include_grid_telemetry=True``. A supplied topology uses the generic view.
    ``show_device_history`` adds three fixed panels: capacity-weighted battery
    SOC (%), mean indoor temperature (°C), and total generator output (kW).
    Absent device types leave blank panels; additional types add no panels.
    """
    if fps <= 0 or frame_stride < 1:
        raise ValueError("fps and frame_stride must be positive.")
    if rollout.num_steps == 0:
        raise ValueError("Animation needs at least one recorded transition.")
    if topology is None and isinstance(
        getattr(env, "network", None), (DistributionNetwork, TransmissionDistributionNetwork),
    ):
        if "distribution_bus_voltage_pu" not in rollout.telemetry:
            raise ValueError("Collect this grid trace with include_grid_telemetry=True.")
        return animate_rollout_grid(
            env, rollout, save_path=save_path, fps=fps, dpi=dpi, show=show,
            frame_stride=frame_stride, title=title,
            show_device_history=show_device_history,
            show_bus_labels=len(build_grid_layout(env).bus_names) <= 30,
        )
    topology = build_animation_topology(env) if topology is None else topology
    positions = np.asarray(topology.positions, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("topology.positions must have shape (nodes, 2).")
    if len(topology.agent_nodes) != len(env.agents):
        raise ValueError("topology.agent_nodes must contain one node per agent.")
    if not np.all(np.isfinite(positions)) or len(topology.labels) != len(positions):
        raise ValueError("Topology needs finite coordinates and one label per node.")
    for indices in (np.asarray(topology.agent_nodes), np.asarray(topology.edges), np.asarray(topology.device_nodes)):
        if indices.size and (not np.issubdtype(indices.dtype, np.integer)
                             or np.any(indices < 0) or np.any(indices >= len(positions))):
            raise ValueError("Topology indices must be integers in [0, node_count).")
    if topology.edges and np.asarray(topology.edges).shape != (len(topology.edges), 2):
        raise ValueError("topology.edges must contain node-index pairs.")
    telemetry = rollout.telemetry
    converged = np.asarray(telemetry.get("network_solver_converged", np.ones(rollout.num_steps, dtype=bool)))
    power = telemetry.get("agent_net_load_kW")
    signals = np.asarray(power) if power is not None else np.column_stack([
        rollout.time_steps.rewards[name] for name in env.agents
    ])
    if signals.shape != (rollout.num_steps, len(env.agents)):
        raise ValueError("Agent signals must have shape (time, agents).")
    magnitude = max(float(np.nanmax(np.abs(signals))), 1e-6)
    has_device_signals = power is not None and bool(topology.device_nodes) and "device_net_load_kW" in telemetry
    if has_device_signals:
        device_signals = np.asarray(telemetry["device_net_load_kW"])
        if device_signals.shape != (rollout.num_steps, len(topology.device_nodes)):
            raise ValueError("device_net_load_kW must match topology.device_nodes.")
        magnitude = max(magnitude, float(np.nanmax(np.abs(device_signals))))
    times = (np.arange(rollout.num_steps) + 1) * float(env.dt)
    household = has_device_signals and not any("voltage" in name for name in telemetry)
    fig = plt.figure(figsize=(15.5, 9.2), facecolor="white", layout=None if household else "constrained")
    if household:
        axes = {"network": fig.add_axes((0.06, 0.39, 0.88, 0.43)),
                "voltage": fig.add_axes((0.07, 0.085, 0.39, 0.15)),
                "power": fig.add_axes((0.56, 0.085, 0.39, 0.15))}
        axes["resources"] = axes["power"]
    else:
        axes = fig.subplot_mosaic([["network", "network", "network"], ["power", "resources", "voltage"]],
                                  height_ratios=[4.1, 1.2])
    network_ax = axes["network"]
    network_ax.set_facecolor("white")
    if topology.edges:
        network_ax.add_collection(LineCollection(
            positions[np.asarray(topology.edges)], colors="#9BA8B6", linewidths=1.0,
        ))
    network_ax.scatter(*positions.T, s=13, color="#CBD5E1", zorder=2)
    anchors = positions[np.asarray(topology.agent_nodes)]
    # Separate coincident agent meters without changing their connection nodes.
    agent_positions = anchors.copy()
    for node in set(topology.agent_nodes):
        indices = np.flatnonzero(np.asarray(topology.agent_nodes) == node)
        if len(indices) == 1:
            continue
        angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
        agent_positions[indices] += np.column_stack((np.cos(angles), np.sin(angles))) * 0.025
    network_ax.add_collection(LineCollection(
        np.stack((anchors, agent_positions), axis=1), colors="#A8B4C2",
        linewidths=0.6, linestyles="dotted",
    ))
    agents = network_ax.scatter(*agent_positions.T, c=signals[0], s=140,
                               cmap="PiYG_r", norm=TwoSlopeNorm(0, -magnitude, magnitude),
                               edgecolor="#334155", linewidth=0.5, zorder=3)
    devices = []
    if has_device_signals:
        for kind in dict.fromkeys(env.device_types_list):
            mask = np.asarray(env.device_types_list) == kind
            artist = network_ax.scatter(*positions[np.asarray(topology.device_nodes)[mask]].T,
                                       c=device_signals[0, mask], s=190, marker=_device_marker(kind),
                                       cmap=agents.cmap, norm=agents.norm, edgecolor="#0f172a",
                                       linewidth=0.9, zorder=3, label=kind.replace("_", " ").title())
            devices.append((artist, mask))
        if household:
            for node, kind in zip(topology.device_nodes, env.device_types_list, strict=True):
                network_ax.annotate(kind.replace("_", " ").title(), positions[node],
                                    xytext=(0, -21), textcoords="offset points",
                                    ha="center", fontsize=9, color="#475569")
        if household:
            fig.legend(*network_ax.get_legend_handles_labels(), loc="upper center",
                       bbox_to_anchor=(0.5, 0.875), ncol=len(devices), frameon=False)
        else:
            network_ax.legend(loc="upper left")
    for position, label in zip(positions, topology.labels, strict=True):
        if label:
            network_ax.annotate(label, position, xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=8)
    network_ax.autoscale_view()
    network_ax.margins(0.08)
    network_ax.set_axis_off()
    if household:
        fig.colorbar(agents, cax=fig.add_axes((0.32, 0.33, 0.36, 0.013)), orientation="horizontal",
                     label="Net power (kW): + import / − export")
        heading = fig.text(0.07, 0.965, title, fontsize=19)
        status = fig.text(0.07, 0.925, "", fontsize=10)
    else:
        fig.colorbar(agents, ax=network_ax, shrink=0.65, pad=0.02,
                     label="Net power (kW): + import / − export" if power is not None else "Agent reward")
        heading = network_ax.set_title(title, fontsize=16, pad=24)
        status = network_ax.text(0, -0.03, "", transform=network_ax.transAxes, fontsize=9)

    axes["power"].plot(times, signals.sum(axis=1), color="#0B1D36", label="Sum of agents")
    axes["power"].set(title="Agent exchange" if power is not None else "Reward",
                      ylabel="kW" if power is not None else "Reward")
    if power is not None and "substation_power_kW" in telemetry:
        from .network_series import substation_power_series
        axes["power"].plot(times, substation_power_series(telemetry), color="#00A3DD", label="Substation")
    if "device_net_load_kW" in telemetry and hasattr(env, "device_types_list"):
        device_power = np.asarray(telemetry["device_net_load_kW"])
        colors = {"battery": "#0B1D36", "heat_pump": "#00A3DD", "solar": "#22A65A", "demand": "#788798", "gen": "#7C3AED"}
        for kind in dict.fromkeys(env.device_types_list):
            indices = [index for index, name in enumerate(env.device_types_list) if name == kind]
            axes["resources"].plot(times, device_power[:, indices].sum(axis=1), label=kind,
                                   color=colors.get(kind))
        axes["resources"].set(title="Device net power", ylabel="kW")
    else:
        for name, violations in rollout.time_steps.constraints.normalised_global_violations.items():
            axes["resources"].plot(times, np.asarray(violations), label=name)
        axes["resources"].set(title="Normalized violations", ylabel="Magnitude")
    voltage_ax = axes["voltage"]
    voltage_pairs = (
        ("transmission_constraint_voltage_min_pu", "transmission_constraint_voltage_max_pu", "Transmission"),
    )
    for low, high, label in voltage_pairs:
        if low in telemetry and high in telemetry:
            valid = np.asarray(telemetry.get("transmission_solver_converged", converged))
            voltage_ax.fill_between(times, np.where(valid, telemetry[low], np.nan),
                                    np.where(valid, telemetry[high], np.nan), alpha=0.25, label=label)
    if {"feeder_voltage_min_pu", "feeder_voltage_max_pu", "feeder_converged"} <= telemetry.keys():
        for index in range(np.shape(telemetry["feeder_voltage_min_pu"])[1]):
            valid = np.asarray(telemetry["feeder_converged"])[:, index]
            voltage_ax.fill_between(times,
                                    np.where(valid, telemetry["feeder_voltage_min_pu"][:, index], np.nan),
                                    np.where(valid, telemetry["feeder_voltage_max_pu"][:, index], np.nan),
                                    alpha=0.2, label=f"Feeder {index + 1}")
    elif isinstance(getattr(env, "network", None), DistributionNetwork) and all(
        f"v_{bound}_{phase}_pu" in telemetry for bound in ("min", "max") for phase in "ABC"
    ):
        valid = np.asarray(telemetry.get("distribution_power_flow_converged", converged))
        low = np.nanmin(np.column_stack([telemetry[f"v_min_{phase}_pu"] for phase in "ABC"]), axis=1)
        high = np.nanmax(np.column_stack([telemetry[f"v_max_{phase}_pu"] for phase in "ABC"]), axis=1)
        voltage_ax.fill_between(times, np.where(valid, low, np.nan),
                                np.where(valid, high, np.nan), alpha=0.25, label="Distribution")
    if voltage_ax.collections:
        voltage_ax.set(title="Voltage envelope", ylabel="p.u.")
    else:
        if "soc_kWh" in telemetry and hasattr(env, "device_types_list"):
            indices = [index for index, kind in enumerate(env.device_types_list) if kind == "battery"]
            voltage_ax.plot(times, np.asarray(telemetry["soc_kWh"])[:, indices].sum(axis=1), label="All batteries")
            voltage_ax.set(title="Stored energy", ylabel="kWh")
        else:
            for name, violations in rollout.time_steps.constraints.normalised_global_violations.items():
                voltage_ax.plot(times, np.asarray(violations), label=name)
            for name, violations in rollout.time_steps.constraints.normalised_agent_violations.items():
                voltage_ax.plot(times, np.asarray(violations).mean(axis=1), label=f"{name} (agent mean)")
            voltage_ax.set(title="Normalized violations", ylabel="Magnitude")
    history_clips = []
    for ax in dict.fromkeys(axes[name] for name in ("power", "resources", "voltage")):
        ax.set_xlabel("Episode time (h)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="upper left", ncol=3 if household else 1, frameon=False)
        history_clips.append(_history_clip(ax, [*ax.lines, *ax.collections]))

    if show_device_history:
        history_clips.extend(_add_device_history(fig, env, rollout, times))

    def draw(frame):
        agents.set_array(signals[frame])
        for artist, mask in devices:
            artist.set_array(device_signals[frame, mask])
        for clip in history_clips:
            clip.x1 = times[frame]
        heading.set_text(f"{title}  ·  {times[frame]:05.2f} h")
        status.set_text(f"{len(env.agents)} agents · step {frame + 1}/{rollout.num_steps}"
                        + (" · SOLVER FAILED" if not converged[frame] else ""))
        status.set_color("#B91C1C" if not converged[frame] else "#475569")
        return agents, heading, status

    frames = sorted(set(range(0, rollout.num_steps, frame_stride)) | {rollout.num_steps - 1})
    animation = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps, blit=False)
    if save_path is not None:
        _save_animation(animation, Path(save_path), fps=fps, dpi=dpi)
    if show:
        plt.show()
    return animation


def animate_run(
    run_directory: str | Path,
    *,
    save_path: str | Path,
    evaluation_seed: int = 1001,
    episode_index: int = 0,
    topology: AnimationTopology | None = None,
    fps: int = 8,
    frame_stride: int = 1,
    dpi: int = 110,
    show: bool = False,
    show_device_history: bool = False,
) -> FuncAnimation:
    """Replay the selected policy on one test episode and animate its trace.

    This is a deterministic independent-episode replay, not a full evaluation.
    The saved source, dataset and policy identities are checked before replay.
    Use ``sageflex evaluate`` for aggregate held-out performance. The return
    value is a Matplotlib animation; retain it for notebook display.
    """
    import json

    from sageflex.experiments.artifacts import RunBundle
    from sageflex.experiments.runtime import build_experiment
    from sageflex.experiments.saved_run import (
        load_selected_policy, resolve_config_path, verify_run_compatibility,
    )
    from sageflex.utils.config_loader import load_config
    from .rollouts import collect_policy_rollout

    bundle = RunBundle.open(run_directory)
    config_path = resolve_config_path(bundle.path)
    config = load_config(config_path)
    dataset = json.loads((bundle.path / "dataset.json").read_text())["dataset"]
    with build_experiment(
        config, purpose="evaluation", config_path=config_path,
        data_path=dataset["local_path"], saved_split_episode_ids=dataset["split_episode_ids"],
    ) as runtime:
        verify_run_compatibility(bundle, runtime)
        policy, _, _ = load_selected_policy(bundle, runtime)
        rollout = collect_policy_rollout(
            runtime.environment, policy, evaluation_seed=evaluation_seed,
            episode_index=episode_index, deterministic=True,
            include_grid_telemetry=topology is None and isinstance(
                runtime.environment.network, (DistributionNetwork, TransmissionDistributionNetwork),
            ),
        )
        return animate_rollout(
            runtime.environment, rollout, topology=topology,
            title=config.environment.__name__,
            show_device_history=show_device_history,
            save_path=save_path, fps=fps, frame_stride=frame_stride, dpi=dpi, show=show,
        )
