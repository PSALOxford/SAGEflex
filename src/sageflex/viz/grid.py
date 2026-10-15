"""Render distribution-grid animations from an already collected rollout."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from PIL import Image

from sageflex.envs.networks.distribution import DistributionNetwork
from sageflex.envs.networks.transmission_distribution import (
    TransmissionDistributionNetwork,
)

from .rollouts import RolloutTrace


@dataclass(frozen=True, slots=True)
class GridLayout:
    """Host-side topology arrays used by every animation frame.

    ``bus_positions`` and ``device_positions`` are float32 ``(B, 2)`` and
    ``(D, 2)`` arrays. ``line_current_limits`` is float32 ``(L,)`` and the
    device-to-bus mapping is int32 ``(D,)``.
    """

    bus_names: tuple[str, ...]
    bus_positions: np.ndarray
    line_bus_pairs: tuple[tuple[int, int], ...]
    line_current_limits: np.ndarray
    transformer_bus_pairs: tuple[tuple[int, int], ...]
    device_bus_indices: np.ndarray
    device_positions: np.ndarray


@dataclass(frozen=True, slots=True)
class RolloutNetworkTrace:
    """Time-indexed display arrays derived from recorded telemetry.

    Device load and voltage arrays are float32 ``(D, T)``. Bus voltage and
    line-current arrays are float32 ``(T, B)`` and ``(T, L, 3)`` respectively;
    the remaining arrays are float32 ``(T,)``. Failed feeder solves have NaN
    voltage/current entries; device loads and original telemetry are retained.
    """

    device_net_loads: np.ndarray
    bus_voltages: np.ndarray
    phase_voltage_min: np.ndarray
    phase_voltage_max: np.ndarray
    device_voltages: np.ndarray
    line_currents: np.ndarray
    max_line_current: np.ndarray


class _FixedPalettePillowWriter(PillowWriter):
    """Encode every GIF frame with one palette so fixed legends do not flicker."""

    def finish(self) -> None:
        palette = self._frames[0].convert("RGB").quantize(
            colors=256,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        frames = [
            frame.convert("RGB").quantize(
                palette=palette,
                dither=Image.Dither.NONE,
            )
            for frame in self._frames
        ]
        frames[0].save(
            self.outfile,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / self.fps),
            loop=0,
            optimize=False,
        )


def _distribution_network(env) -> DistributionNetwork:
    """Return the typed feeder network selected when the environment was built."""
    network = env.network
    if isinstance(network, TransmissionDistributionNetwork):
        network = network.distribution
    if not isinstance(network, DistributionNetwork):
        raise ValueError(
            "Grid rollout animation requires a DistributionNetwork or "
            "TransmissionDistributionNetwork."
        )
    if not hasattr(env, "device_net_indices"):
        raise ValueError(
            "Grid rollout animation requires `env.device_net_indices` to map devices "
            "onto network buses."
        )
    return network


def _build_tree_layout(
    adjacency: dict[str, set[str]],
    root_nodes: list[str],
) -> dict[str, tuple[float, float]]:
    children: dict[str, list[str]] = defaultdict(list)
    depths: dict[str, int] = {}
    visited: set[str] = set()

    root_node_set = set(root_nodes)
    ordered_roots = list(root_nodes)
    ordered_roots.extend(node for node in sorted(adjacency) if node not in root_node_set)

    for root in ordered_roots:
        if root in visited:
            continue
        depths[root] = 0
        visited.add(root)
        queue = deque([root])
        while queue:
            node = queue.popleft()
            neighbours = sorted(adjacency[node])
            for neighbour in neighbours:
                if neighbour in visited:
                    continue
                visited.add(neighbour)
                depths[neighbour] = depths[node] + 1
                children[node].append(neighbour)
                queue.append(neighbour)

    y_positions: dict[str, float] = {}
    leaf_cursor = [0.0]

    def _assign_y(node: str) -> float:
        node_children = children.get(node, [])
        if not node_children:
            y_positions[node] = leaf_cursor[0]
            leaf_cursor[0] += 1.0
            return y_positions[node]
        child_y = [_assign_y(child) for child in node_children]
        y_positions[node] = float(np.mean(child_y))
        return y_positions[node]

    for root in ordered_roots:
        if root in y_positions:
            continue
        _assign_y(root)
        leaf_cursor[0] += 1.0

    return {
        node: (float(depths.get(node, 0)), -float(y_positions.get(node, 0.0)))
        for node in adjacency
    }


def build_grid_layout(env) -> GridLayout:
    """
    Build a stable layout once.
    """
    network = _distribution_network(env).feeder

    bus_df = network.pf_model.bus_df
    line_df = network.pf_model.line_df
    transformer_df = getattr(network.pf_model, "transformer_df", None)
    bus_names = tuple(str(name) for name in bus_df["name"].tolist())
    bus_name_to_index = {
        name: bus_index for bus_index, name in enumerate(bus_names)
    }

    adjacency: dict[str, set[str]] = {name: set() for name in bus_names}
    line_bus_pairs: list[tuple[int, int]] = []
    line_current_limits: list[float] = []
    transformer_bus_pairs: list[tuple[int, int]] = []
    for _, line in line_df.iterrows():
        bus_a = str(line["busA"])
        bus_b = str(line["busB"])
        if bus_a not in bus_name_to_index or bus_b not in bus_name_to_index:
            continue
        adjacency[bus_a].add(bus_b)
        adjacency[bus_b].add(bus_a)
        line_bus_pairs.append((bus_name_to_index[bus_a], bus_name_to_index[bus_b]))
        line_current_limits.append(float(network.line_amp_limit))

    if transformer_df is not None and not transformer_df.empty:
        for _, transformer in transformer_df.iterrows():
            bus_a = str(transformer["busA"])
            bus_b = str(transformer["busB"])
            if bus_a not in bus_name_to_index or bus_b not in bus_name_to_index:
                continue
            adjacency[bus_a].add(bus_b)
            adjacency[bus_b].add(bus_a)
            transformer_bus_pairs.append((bus_name_to_index[bus_a], bus_name_to_index[bus_b]))

    root_name = bus_names[0]
    bus_positions_map = _build_tree_layout(adjacency, [root_name])
    bus_positions = np.asarray(
        [bus_positions_map[name] for name in bus_names],
        dtype=np.float32,
    )
    device_net_indices = np.asarray(env.device_net_indices, dtype=np.int32).reshape(-1)
    device_bus_indices = (device_net_indices // 3) + 1
    device_positions = np.zeros((int(env.num_devices), 2), dtype=np.float32)
    devices_by_bus: dict[int, list[int]] = defaultdict(list)
    for device_index, bus_index in enumerate(device_bus_indices.tolist()):
        devices_by_bus[int(bus_index)].append(device_index)

    for bus_index, device_indices in devices_by_bus.items():
        base_x, base_y = bus_positions[int(bus_index)]
        phase_angles = np.linspace(-0.75, 0.75, len(device_indices), dtype=np.float32)
        for offset_index, device_index in enumerate(device_indices):
            angle = phase_angles[offset_index]
            radius = 0.35 + 0.08 * (offset_index % 2)
            phase_index = int(device_net_indices[device_index] % 3)
            phase_bias = (phase_index - 1) * 0.12
            device_positions[device_index, 0] = base_x + radius
            device_positions[device_index, 1] = base_y + phase_bias + angle * 0.45

    return GridLayout(
        bus_names=bus_names,
        bus_positions=bus_positions,
        line_bus_pairs=tuple(line_bus_pairs),
        line_current_limits=np.asarray(line_current_limits, dtype=np.float32),
        transformer_bus_pairs=tuple(transformer_bus_pairs),
        device_bus_indices=device_bus_indices.astype(np.int32),
        device_positions=device_positions,
    )


def _compute_device_net_loads(env, rollout: RolloutTrace) -> np.ndarray:
    """Read the exact contribution saved during the original environment step."""
    device_net_loads = np.asarray(
        rollout.telemetry["device_net_load_kW"],
        dtype=np.float32,
    ).T
    if device_net_loads.shape != (env.num_devices, rollout.num_steps):
        raise ValueError(
            "rollout device net-load history must have shape (D, T); got "
            f"{device_net_loads.shape}."
        )
    return device_net_loads


def _worst_bus_voltage_magnitudes(network, v_mag: np.ndarray) -> np.ndarray:
    """Select the worst phase by limit violation, then distance from 1 p.u."""
    bus_count = len(network.pf_model.bus_df)
    bus_voltages = np.full((bus_count,), np.nan, dtype=np.float32)
    bus_voltages[0] = 1.0
    energised_phase_indices = set(
        np.asarray(network.energised_phase_indices, dtype=np.int32).tolist()
    )

    for bus_index in range(1, bus_count):
        phase_slice = slice((bus_index - 1) * 3, bus_index * 3)
        phase_indices = range(phase_slice.start, phase_slice.stop)
        valid_mask = np.asarray(
            [phase_index in energised_phase_indices for phase_index in phase_indices],
            dtype=bool,
        )
        phase_values = np.asarray(v_mag[phase_slice], dtype=np.float32)
        if np.any(valid_mask):
            phase_voltages = phase_values[valid_mask]
            violations = np.maximum(
                np.maximum(network.v_min - phase_voltages, phase_voltages - network.v_max),
                0.0,
            )
            worst_phase = np.lexsort((np.abs(phase_voltages - 1.0), violations))[-1]
            bus_voltages[bus_index] = float(phase_voltages[worst_phase])
    return bus_voltages


def _phase_voltage_span(network, v_mag: np.ndarray) -> tuple[float, float]:
    phase_voltages = np.asarray(v_mag, dtype=np.float32).reshape(-1)
    energised_phase_indices = np.asarray(
        network.energised_phase_indices, dtype=np.int32
    ).reshape(-1)
    if energised_phase_indices.size:
        valid_phase_voltages = phase_voltages[energised_phase_indices]
    else:
        valid_phase_voltages = phase_voltages
    if valid_phase_voltages.size == 0:
        return 1.0, 1.0
    return (
        float(min(np.min(valid_phase_voltages), 1.0)),
        float(max(np.max(valid_phase_voltages), 1.0)),
    )


def _max_line_current_magnitudes(network, i_mag: np.ndarray) -> np.ndarray:
    line_count = len(network.pf_model.line_df)
    line_currents = np.asarray(i_mag, dtype=np.float32)
    expected_shape = (line_count, 3)
    if line_currents.shape != expected_shape:
        raise ValueError(
            f"line current telemetry must have shape {expected_shape}; got "
            f"{line_currents.shape}."
        )
    return np.max(line_currents, axis=1).astype(np.float32)


def build_network_trace(
    env,
    rollout: RolloutTrace,
) -> RolloutNetworkTrace:
    """Build display arrays, masking failed solves without altering telemetry."""
    network = _distribution_network(env)
    network = network.feeder
    device_net_loads = _compute_device_net_loads(env, rollout)
    telemetry = rollout.telemetry
    converged = np.asarray(
        telemetry.get(
            "distribution_power_flow_converged", telemetry["network_solver_converged"],
        ),
        dtype=bool,
    )
    bus_voltage_pu = np.asarray(
        telemetry["distribution_bus_voltage_pu"], dtype=np.float32
    )
    line_current_A = np.asarray(
        telemetry["distribution_line_current_A"], dtype=np.float32
    )
    meter_voltage_pu = np.asarray(
        telemetry["distribution_meter_voltage_pu"], dtype=np.float32
    )
    num_lines = len(network.pf_model.line_df)
    expected_shapes = {
        "distribution_bus_voltage_pu": (
            rollout.num_steps,
            int(network.base_sl.shape[0]),
        ),
        "distribution_line_current_A": (rollout.num_steps, num_lines, 3),
        "distribution_meter_voltage_pu": (rollout.num_steps, env.num_agents),
    }
    actual_shapes = {
        "distribution_bus_voltage_pu": bus_voltage_pu.shape,
        "distribution_line_current_A": line_current_A.shape,
        "distribution_meter_voltage_pu": meter_voltage_pu.shape,
    }
    for name, expected_shape in expected_shapes.items():
        if actual_shapes[name] != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}; got "
                f"{actual_shapes[name]}."
            )

    bus_voltages = np.asarray(
        [_worst_bus_voltage_magnitudes(network, values) for values in bus_voltage_pu],
        dtype=np.float32,
    )
    phase_voltage_span = np.asarray(
        [_phase_voltage_span(network, values) for values in bus_voltage_pu],
        dtype=np.float32,
    )
    device_to_agent = np.asarray(env.device_to_agent, dtype=np.int32)
    device_voltages = meter_voltage_pu[:, device_to_agent].T
    max_line_current = (
        np.max(line_current_A, axis=(1, 2)).astype(np.float32)
        if line_current_A.size
        else np.zeros((rollout.num_steps,), dtype=np.float32)
    )
    return RolloutNetworkTrace(
        device_net_loads=device_net_loads,
        bus_voltages=np.where(converged[:, None], bus_voltages, np.nan),
        phase_voltage_min=np.where(converged, phase_voltage_span[:, 0], np.nan),
        phase_voltage_max=np.where(converged, phase_voltage_span[:, 1], np.nan),
        device_voltages=np.where(converged[None, :], device_voltages, np.nan),
        line_currents=np.where(converged[:, None, None], line_current_A, np.nan),
        max_line_current=np.where(converged, max_line_current, np.nan),
    )


def _device_marker(device_type: str) -> str:
    if device_type == "battery":
        return "s"
    if device_type == "heat_pump":
        return "D"
    if device_type == "gen":
        return "^"
    return "o"


def _save_animation(anim: FuncAnimation, save_path: Path, fps: int, dpi: int) -> None:
    suffix = save_path.suffix.lower()
    if suffix == ".gif":
        writer = _FixedPalettePillowWriter(fps=fps)
    elif suffix in {".mp4", ".m4v"}:
        writer = FFMpegWriter(fps=fps)
    else:
        raise ValueError(
            "Animation output must end with `.gif`, `.mp4`, or `.m4v` "
            f"(got {save_path})."
        )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(save_path), writer=writer, dpi=dpi)


def _prepare_display_positions(
    layout: GridLayout,
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[tuple[tuple[float, float], tuple[float, float]], ...],
    tuple[tuple[tuple[float, float], tuple[float, float]], ...],
]:
    bus_positions = np.array(layout.bus_positions, dtype=np.float32, copy=True)
    device_positions = np.array(layout.device_positions, dtype=np.float32, copy=True)

    if device_positions.size:
        all_positions = np.vstack([bus_positions, device_positions])
    else:
        all_positions = bus_positions

    center = np.mean(all_positions, axis=0, keepdims=True)
    bus_positions = bus_positions - center
    device_positions = device_positions - center

    x_span = float(np.ptp(bus_positions[:, 0])) if bus_positions.shape[0] > 1 else 1.0
    y_span = float(np.ptp(bus_positions[:, 1])) if bus_positions.shape[0] > 1 else 1.0
    x_span = max(x_span, 1.0)
    y_span = max(y_span, 1.0)

    # Tree layouts are often much taller than they are wide; widen them so the
    # network fills the canvas more naturally when drawn with an equal aspect.
    x_scale = min(2.6, max(1.4, 0.6 * y_span / x_span))
    overall_scale = 1.15
    bus_positions[:, 0] *= x_scale
    device_positions[:, 0] *= x_scale
    bus_positions *= overall_scale
    device_positions *= overall_scale

    line_segments = tuple(
        (
            tuple(bus_positions[from_bus_index]),
            tuple(bus_positions[to_bus_index]),
        )
        for from_bus_index, to_bus_index in layout.line_bus_pairs
    )
    transformer_segments = tuple(
        (
            tuple(bus_positions[from_bus_index]),
            tuple(bus_positions[to_bus_index]),
        )
        for from_bus_index, to_bus_index in layout.transformer_bus_pairs
    )
    return bus_positions, device_positions, line_segments, transformer_segments


def animate_rollout_grid(
    env,
    rollout: RolloutTrace,
    save_path: str | Path | None = None,
    fps: int = 4,
    dpi: int = 140,
    interval: int | None = None,
    show: bool = True,
    show_bus_labels: bool = True,
    show_device_labels: bool = False,
) -> FuncAnimation:
    """
    Animate how the physical feeder state evolves over a rollout.

    Compute the layout and draw static plot elements once. At each frame,
    update only the elements that show time-dependent values.
    """
    network = _distribution_network(env).feeder
    layout = build_grid_layout(env)
    trace = build_network_trace(env, rollout)
    (
        bus_positions,
        device_positions,
        display_line_segments,
        display_transformer_segments,
    ) = _prepare_display_positions(layout)
    timesteps = np.arange(trace.bus_voltages.shape[0], dtype=np.int32)
    line_current_limits = np.maximum(layout.line_current_limits.astype(np.float32), 1e-6)
    line_current_by_line = np.asarray(
        [_max_line_current_magnitudes(network, line_current) for line_current in trace.line_currents],
        dtype=np.float32,
    )
    line_loading_ratios = line_current_by_line / line_current_limits[None, :]
    valid_line_ratios = line_loading_ratios[np.isfinite(line_loading_ratios)]
    line_ratio_max = float(valid_line_ratios.max(initial=1.0))
    max_line_loading_ratio = (
        np.max(line_loading_ratios, axis=1).astype(np.float32)
        if line_loading_ratios.size
        else np.zeros((len(timesteps),), dtype=np.float32)
    )
    interval = int(interval if interval is not None else max(1, int(round(1000 / max(fps, 1)))))

    # With no valid solves, only the color scale uses the configured limits.
    # Failed bus/line values stay masked and are rendered in neutral gray.
    valid_voltages = trace.bus_voltages[np.isfinite(trace.bus_voltages)]
    voltage_min = float(valid_voltages.min(initial=network.v_min))
    voltage_max = float(valid_voltages.max(initial=network.v_max))
    bus_cmap = plt.get_cmap("coolwarm").with_extremes(bad="#cbd5e1")
    line_cmap = plt.get_cmap("RdYlGn_r").with_extremes(bad="#9ca3af")
    power_abs_max = float(
        max(
            np.max(np.abs(trace.device_net_loads)) if trace.device_net_loads.size else 1.0,
            1.0,
        )
    )
    power_norm = Normalize(vmin=-power_abs_max, vmax=power_abs_max)
    line_norm = Normalize(vmin=0.0, vmax=line_ratio_max)

    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[4.1, 1.2], hspace=0.24, wspace=0.18)
    ax_grid = fig.add_subplot(gs[0, :])
    ax_voltage = fig.add_subplot(gs[1, 0])
    ax_power = fig.add_subplot(gs[1, 1])
    bus_df = network.pf_model.bus_df
    slack_bus_mask = np.asarray(
        [str(load_type).upper() == "S" for load_type in bus_df["load_type"].tolist()],
        dtype=bool,
    )
    other_bus_mask = ~slack_bus_mask
    bus_norm = Normalize(vmin=voltage_min, vmax=voltage_max)

    line_collection = LineCollection(
        display_line_segments,
        linewidths=2.5,
        alpha=0.95,
        cmap=line_cmap,
        norm=line_norm,
        zorder=1,
    )
    if line_loading_ratios.size:
        line_collection.set_array(line_loading_ratios[0])
    ax_grid.add_collection(line_collection)

    if display_transformer_segments:
        transformer_collection = LineCollection(
            display_transformer_segments,
            colors="#9ca3af",
            linewidths=4.0,
            alpha=0.95,
            zorder=2,
        )
        ax_grid.add_collection(transformer_collection)

    connector_segments = [
        (
            tuple(bus_positions[int(layout.device_bus_indices[device_index])]),
            tuple(device_positions[device_index]),
        )
        for device_index in range(int(env.num_devices))
    ]
    connector_collection = LineCollection(
        connector_segments,
        colors="#c9d1d9",
        linewidths=1.4,
        linestyles="dashed",
        alpha=0.8,
        zorder=1,
    )
    ax_grid.add_collection(connector_collection)

    other_bus_scatter = ax_grid.scatter(
        bus_positions[other_bus_mask, 0],
        bus_positions[other_bus_mask, 1],
        c=trace.bus_voltages[0, other_bus_mask],
        cmap=bus_cmap,
        plotnonfinite=True,
        norm=bus_norm,
        s=140,
        marker="o",
        edgecolors="#1f2933",
        linewidths=1.1,
        zorder=3,
    )
    slack_bus_scatter = ax_grid.scatter(
        bus_positions[slack_bus_mask, 0],
        bus_positions[slack_bus_mask, 1],
        c=trace.bus_voltages[0, slack_bus_mask],
        cmap=bus_cmap,
        plotnonfinite=True,
        norm=bus_norm,
        s=240,
        marker="*",
        edgecolors="#0f172a",
        linewidths=1.2,
        zorder=4,
    )

    device_artists: dict[str, Any] = {}
    device_masks: dict[str, np.ndarray] = {}
    for device_type in sorted(set(env.device_types_list)):
        type_mask = np.asarray(
            [curr_type == device_type for curr_type in env.device_types_list],
            dtype=bool,
        )
        if not np.any(type_mask):
            continue
        device_masks[device_type] = type_mask
        device_artists[device_type] = ax_grid.scatter(
            device_positions[type_mask, 0],
            device_positions[type_mask, 1],
            c=trace.device_net_loads[type_mask, 0],
            cmap="PiYG_r",
            norm=power_norm,
            s=130,
            marker=_device_marker(device_type),
            edgecolors="#0f172a",
            linewidths=0.9,
            zorder=4,
        )

    if show_bus_labels:
        for bus_index, bus_name in enumerate(layout.bus_names):
            ax_grid.text(
                bus_positions[bus_index, 0] + 0.16,
                bus_positions[bus_index, 1] + 0.12,
                bus_name,
                fontsize=9,
                color="#334155",
                ha="left",
                va="center",
                fontweight="medium",
            )

    if show_device_labels:
        for device_index, label in enumerate(env.device_display_names):
            ax_grid.text(
                device_positions[device_index, 0] + 0.08,
                device_positions[device_index, 1] + 0.06,
                label,
                fontsize=7,
                color="#475569",
            )

    ax_grid.set_title("Rollout Grid Animation", fontsize=16, pad=10.0)
    ax_grid.set_aspect("equal")
    ax_grid.set_axis_off()
    plotted_positions = (
        np.vstack([bus_positions, device_positions])
        if device_positions.size
        else bus_positions
    )
    x_min, y_min = np.min(plotted_positions, axis=0)
    x_max, y_max = np.max(plotted_positions, axis=0)
    x_pad = max(0.45, 0.06 * float(x_max - x_min))
    y_pad = max(0.45, 0.06 * float(y_max - y_min))
    ax_grid.set_xlim(float(x_min - x_pad), float(x_max + x_pad))
    ax_grid.set_ylim(float(y_min - y_pad), float(y_max + y_pad))

    bus_mappable = ScalarMappable(norm=bus_norm, cmap="coolwarm")
    bus_mappable.set_array(np.array([], dtype=np.float32))
    voltage_colorbar = fig.colorbar(bus_mappable, ax=ax_grid, shrink=0.78, pad=0.01)
    voltage_colorbar.set_label("Worst-phase bus voltage (p.u.)")
    sample_device_artist = next(iter(device_artists.values()), None)
    if sample_device_artist is not None:
        power_mappable = ScalarMappable(norm=power_norm, cmap="PiYG_r")
        power_mappable.set_array(np.array([], dtype=np.float32))
        power_colorbar = fig.colorbar(power_mappable, ax=ax_grid, shrink=0.78, pad=0.065)
        power_colorbar.set_label("Device Net Load (kW)")
    if line_loading_ratios.size:
        line_mappable = ScalarMappable(norm=line_norm, cmap="RdYlGn_r")
        line_mappable.set_array(np.array([], dtype=np.float32))
        line_colorbar = fig.colorbar(line_mappable, ax=ax_grid, shrink=0.78, pad=0.12)
        line_colorbar.set_label("Line Loading (I / I_max)")

    bus_voltage_min = trace.phase_voltage_min
    bus_voltage_max = trace.phase_voltage_max
    ax_voltage.fill_between(
        timesteps,
        bus_voltage_min,
        bus_voltage_max,
        color="#93c5fd",
        alpha=0.5,
        label="Bus voltage span",
    )
    valid_voltage_steps = np.flatnonzero(np.isfinite(bus_voltage_min))
    if valid_voltage_steps.size == 1:
        sample_index = int(valid_voltage_steps[0])
        ax_voltage.plot(
            [timesteps[sample_index]] * 2,
            [bus_voltage_min[sample_index], bus_voltage_max[sample_index]],
            "o-", color="#93c5fd", markersize=3,
        )
    ax_voltage.axhline(network.v_min, color="#dc2626", linestyle="--", linewidth=1.0)
    ax_voltage.axhline(network.v_max, color="#dc2626", linestyle="--", linewidth=1.0)
    voltage_marker = ax_voltage.axvline(0, color="#0f172a", linewidth=1.2)
    ax_voltage.set_title("Voltage Envelope")
    ax_voltage.set_xlabel("Time step")
    ax_voltage.set_ylabel("Voltage (p.u.)")
    ax_voltage.set_xlim(-0.5, len(timesteps) - 0.5)
    ax_voltage.grid(True, alpha=0.25)
    ax_voltage.legend(loc="lower right")

    network_converged = np.asarray(
        rollout.telemetry["network_solver_converged"], dtype=bool,
    )
    substation_hist = np.where(
        network_converged,
        np.asarray(rollout.telemetry["substation_power_kW"], dtype=np.float32).reshape(-1),
        np.nan,
    )
    ax_power.plot(
        timesteps,
        substation_hist,
        color="#2563eb",
        linewidth=1.7,
        marker="o" if np.count_nonzero(network_converged) == 1 else None,
        markersize=3,
        label="Substation power",
    )
    ax_power.plot(
        timesteps,
        trace.max_line_current,
        color="#f97316",
        linewidth=1.4,
        marker="o" if valid_voltage_steps.size == 1 else None,
        markersize=3,
        label="Max line current",
    )
    power_marker = ax_power.axvline(0, color="#0f172a", linewidth=1.2)
    ax_power.set_title("Global Network Load")
    ax_power.set_xlabel("Time step")
    ax_power.set_ylabel("kW / A")
    ax_power.set_xlim(-0.5, len(timesteps) - 0.5)
    ax_power.grid(True, alpha=0.25)
    ax_power.legend(loc="upper right")

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            markerfacecolor="#cbd5e1",
            markeredgecolor="#0f172a",
            markeredgewidth=1.2,
            markersize=12,
            linewidth=0,
            label="Slack Bus",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor="#cbd5e1",
            markeredgecolor="#1f2933",
            markeredgewidth=1.1,
            markersize=9,
            linewidth=0,
            label="Other Bus",
        ),
    ]
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            marker=_device_marker(device_type),
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#0f172a",
            markersize=9,
            linewidth=0,
            label=device_type.replace("_", " ").title(),
        )
        for device_type in sorted(set(env.device_types_list))
    )
    if legend_handles:
        ax_grid.legend(handles=legend_handles, loc="lower left", frameon=True)

    title_text = fig.text(0.5, 0.965, "", ha="center", va="center", fontsize=13)
    metrics_text = fig.text(0.5, 0.935, "", ha="center", va="center", fontsize=10, color="#334155")

    def _update(frame_index: int):
        if np.any(other_bus_mask):
            other_bus_scatter.set_array(trace.bus_voltages[frame_index, other_bus_mask])
        if np.any(slack_bus_mask):
            slack_bus_scatter.set_array(trace.bus_voltages[frame_index, slack_bus_mask])
        if line_loading_ratios.size:
            line_collection.set_array(line_loading_ratios[frame_index])
        for device_type, device_artist in device_artists.items():
            type_mask = device_masks[device_type]
            device_artist.set_array(trace.device_net_loads[type_mask, frame_index])

        voltage_marker.set_xdata([frame_index, frame_index])
        power_marker.set_xdata([frame_index, frame_index])

        title_text.set_text(
            f"Data Day {rollout.episode_index} | Step {frame_index + 1}/{len(timesteps)}"
        )
        if network_converged[frame_index]:
            metrics_text.set_text(
                "Bus V range "
                f"[{bus_voltage_min[frame_index]:.3f}, {bus_voltage_max[frame_index]:.3f}] p.u. | "
                f"Substation {substation_hist[frame_index]:.2f} kW | "
                f"Max line current {trace.max_line_current[frame_index]:.2f} A | "
                f"Max loading {max_line_loading_ratio[frame_index]:.2f}x"
            )
            metrics_text.set_color("#334155")
        else:
            metrics_text.set_text("Power flow did not converge; failed network values omitted.")
            metrics_text.set_color("#b91c1c")
        artists = [
            other_bus_scatter,
            slack_bus_scatter,
            line_collection,
            voltage_marker,
            power_marker,
            title_text,
            metrics_text,
        ]
        artists.extend(device_artists.values())
        return artists

    anim = FuncAnimation(
        fig,
        _update,
        frames=len(timesteps),
        interval=interval,
        blit=False,
        repeat=True,
    )

    if save_path is not None:
        save_path = Path(save_path)
        _save_animation(anim, save_path, fps=fps, dpi=dpi)
        print(f"\nGrid rollout animation saved to {save_path}")

    if show:
        plt.show()

    return anim
