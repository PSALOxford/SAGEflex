from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


@dataclass(frozen=True)
class GridLayout:
    bus_names: tuple[str, ...]
    bus_positions: np.ndarray
    line_bus_pairs: tuple[tuple[int, int], ...]
    line_segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    line_current_limits: np.ndarray
    transformer_bus_pairs: tuple[tuple[int, int], ...]
    transformer_segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    device_bus_indices: np.ndarray
    device_positions: np.ndarray


@dataclass(frozen=True)
class RolloutNetworkTrace:
    device_net_loads: np.ndarray
    bus_voltages: np.ndarray
    phase_voltage_min: np.ndarray
    phase_voltage_max: np.ndarray
    device_voltages: np.ndarray
    line_currents: np.ndarray
    signed_line_currents: np.ndarray
    max_line_current: np.ndarray


def _require_powerflow_grid_env(env) -> None:
    if not hasattr(env, "network") or not hasattr(env.network, "pf_model"):
        raise ValueError(
            "Grid rollout animation requires an environment with "
            "`env.network.pf_model`, such as DistNetEnv."
        )
    if not hasattr(env, "device_net_indices"):
        raise ValueError(
            "Grid rollout animation requires `env.device_net_indices` to map devices "
            "onto network buses."
        )


def _build_tree_layout(adjacency: dict[str, set[str]], root_nodes: list[str]) -> dict[str, tuple[float, float]]:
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
    _require_powerflow_grid_env(env)

    bus_df = env.network.pf_model.bus_df
    line_df = env.network.pf_model.line_df
    transformer_df = getattr(env.network.pf_model, "transformer_df", None)
    bus_names = tuple(str(name) for name in bus_df["name"].tolist())
    bus_name_to_idx = {name: idx for idx, name in enumerate(bus_names)}

    adjacency: dict[str, set[str]] = {name: set() for name in bus_names}
    line_bus_pairs: list[tuple[int, int]] = []
    line_current_limits: list[float] = []
    transformer_bus_pairs: list[tuple[int, int]] = []
    pf_model = env.network.pf_model
    raw_line_limits = np.asarray(
        getattr(
            pf_model,
            "i_abs_max",
            getattr(
                getattr(env, "env_params", None),
                "line_amp_limit",
                getattr(env, "line_amp_limit", 300.0),
            ),
        ),
        dtype=np.float32,
    )

    def _line_limit_for_idx(line_idx: int) -> float:
        if raw_line_limits.ndim == 0:
            return float(raw_line_limits)
        if raw_line_limits.ndim == 1:
            if raw_line_limits.shape[0] == len(line_df):
                return float(raw_line_limits[line_idx])
            phase_count = max(1, raw_line_limits.size // max(len(line_df), 1))
            return float(np.max(raw_line_limits.reshape(len(line_df), phase_count)[line_idx]))
        if raw_line_limits.shape[0] == len(line_df):
            return float(np.max(raw_line_limits[line_idx]))
        return float(np.max(raw_line_limits.reshape(len(line_df), -1)[line_idx]))

    def _add_topology_edge(bus_a: str, bus_b: str) -> bool:
        if bus_a not in bus_name_to_idx or bus_b not in bus_name_to_idx:
            return False
        adjacency[bus_a].add(bus_b)
        adjacency[bus_b].add(bus_a)
        return True

    for _, line in line_df.iterrows():
        bus_a = str(line["busA"])
        bus_b = str(line["busB"])
        if not _add_topology_edge(bus_a, bus_b):
            continue
        line_bus_pairs.append((bus_name_to_idx[bus_a], bus_name_to_idx[bus_b]))
        line_current_limits.append(_line_limit_for_idx(len(line_current_limits)))

    if transformer_df is not None and not transformer_df.empty:
        for _, transformer in transformer_df.iterrows():
            bus_a = str(transformer["busA"])
            bus_b = str(transformer["busB"])
            if not _add_topology_edge(bus_a, bus_b):
                continue
            transformer_bus_pairs.append((bus_name_to_idx[bus_a], bus_name_to_idx[bus_b]))

    root_name = bus_names[0]
    bus_positions_map = _build_tree_layout(adjacency, [root_name])
    bus_positions = np.asarray(
        [bus_positions_map[name] for name in bus_names],
        dtype=np.float32,
    )
    line_segments = tuple(
        (
            tuple(bus_positions[from_idx]),
            tuple(bus_positions[to_idx]),
        )
        for from_idx, to_idx in line_bus_pairs
    )
    transformer_segments = tuple(
        (
            tuple(bus_positions[from_idx]),
            tuple(bus_positions[to_idx]),
        )
        for from_idx, to_idx in transformer_bus_pairs
    )

    device_net_indices = np.asarray(env.device_net_indices, dtype=np.int32).reshape(-1)
    device_bus_indices = (device_net_indices // 3) + 1
    device_positions = np.zeros((int(env.num_devices), 2), dtype=np.float32)
    devices_by_bus: dict[int, list[int]] = defaultdict(list)
    for device_idx, bus_idx in enumerate(device_bus_indices.tolist()):
        devices_by_bus[int(bus_idx)].append(device_idx)

    for bus_idx, device_indices in devices_by_bus.items():
        base_x, base_y = bus_positions[int(bus_idx)]
        phase_angles = np.linspace(-0.75, 0.75, len(device_indices), dtype=np.float32)
        for offset_idx, device_idx in enumerate(device_indices):
            angle = phase_angles[offset_idx]
            radius = 0.35 + 0.08 * (offset_idx % 2)
            phase_idx = int(device_net_indices[device_idx] % 3)
            phase_bias = (phase_idx - 1) * 0.12
            device_positions[device_idx, 0] = base_x + radius
            device_positions[device_idx, 1] = base_y + phase_bias + angle * 0.45

    return GridLayout(
        bus_names=bus_names,
        bus_positions=bus_positions,
        line_bus_pairs=tuple(line_bus_pairs),
        line_segments=line_segments,
        line_current_limits=np.asarray(line_current_limits, dtype=np.float32),
        transformer_bus_pairs=tuple(transformer_bus_pairs),
        transformer_segments=transformer_segments,
        device_bus_indices=device_bus_indices.astype(np.int32),
        device_positions=device_positions,
    )


def _compute_device_net_loads(env, rollout: dict[str, np.ndarray]) -> np.ndarray:
    demand = np.asarray(rollout["demand_hist"], dtype=np.float32)
    solar = np.asarray(rollout["solar_hist"], dtype=np.float32)
    power = np.asarray(rollout["power_hist"], dtype=np.float32)

    if demand.shape != solar.shape or demand.shape != power.shape:
        raise ValueError(
            "rollout demand/solar/power histories must share shape "
            f"(got {demand.shape}, {solar.shape}, {power.shape})."
        )

    device_net_loads = demand - solar
    for device_idx, device_type in enumerate(env.device_types_list):
        if device_type == "gen":
            device_net_loads[device_idx] = device_net_loads[device_idx] - power[device_idx]
        else:
            device_net_loads[device_idx] = device_net_loads[device_idx] + power[device_idx]
    return device_net_loads.astype(np.float32)


def _collapse_bus_voltages(env, v_mag: np.ndarray) -> np.ndarray:
    bus_count = len(env.network.pf_model.bus_df)
    bus_voltages = np.full((bus_count,), np.nan, dtype=np.float32)
    bus_voltages[0] = 1.0
    non_zero_idx = set(np.asarray(env.network.non_zero_idx, dtype=np.int32).tolist())

    for bus_idx in range(1, bus_count):
        phase_slice = slice((bus_idx - 1) * 3, bus_idx * 3)
        phase_indices = range(phase_slice.start, phase_slice.stop)
        valid_mask = np.asarray(
            [phase_idx in non_zero_idx for phase_idx in phase_indices],
            dtype=bool,
        )
        phase_values = np.asarray(v_mag[phase_slice], dtype=np.float32)
        if np.any(valid_mask):
            bus_voltages[bus_idx] = float(np.mean(phase_values[valid_mask]))
    return bus_voltages


def _reshape_line_quantity(line_values: np.ndarray, line_count: int) -> np.ndarray:
    if line_count == 0:
        return np.zeros((0, 1), dtype=np.asarray(line_values).dtype)

    values = np.asarray(line_values)
    if values.ndim == 0:
        return np.full((line_count, 1), values, dtype=values.dtype)
    if values.ndim == 1:
        phase_count = max(1, values.size // line_count)
        return values.reshape(line_count, phase_count)
    if values.shape[0] == line_count:
        return values.reshape(line_count, -1)
    if values.shape[-1] == line_count:
        return np.moveaxis(values, -1, 0).reshape(line_count, -1)
    return values.reshape(line_count, -1)


def _phase_voltage_span(env, v_mag: np.ndarray) -> tuple[float, float]:
    phase_voltages = np.asarray(v_mag, dtype=np.float32).reshape(-1)
    non_zero_idx = np.asarray(env.network.non_zero_idx, dtype=np.int32).reshape(-1)
    if non_zero_idx.size:
        valid_phase_voltages = phase_voltages[non_zero_idx]
    else:
        valid_phase_voltages = phase_voltages
    if valid_phase_voltages.size == 0:
        return 1.0, 1.0
    return (
        float(min(np.min(valid_phase_voltages), 1.0)),
        float(max(np.max(valid_phase_voltages), 1.0)),
    )


def _collapse_line_currents(env, i_mag: np.ndarray) -> np.ndarray:
    line_count = len(env.network.pf_model.line_df)
    if line_count == 0:
        return np.zeros((0,), dtype=np.float32)
    line_currents = _reshape_line_quantity(np.asarray(i_mag, dtype=np.float32), line_count)
    return np.max(line_currents, axis=1).astype(np.float32)


def _collapse_signed_line_currents(
    env,
    v_flat: np.ndarray,
    i_lines: np.ndarray,
) -> np.ndarray:
    line_count = len(env.network.pf_model.line_df)
    if line_count == 0:
        return np.zeros((0,), dtype=np.float32)

    line_idx_from = np.asarray(env.network.pf_model.line_idx_from, dtype=np.int32).reshape(-1)
    v_bus_all = np.asarray(v_flat).reshape(-1, 3)
    v_from_by_line = v_bus_all[line_idx_from]
    i_by_line = _reshape_line_quantity(i_lines, line_count)
    i_mag = np.abs(i_by_line)
    dominant_phase = np.argmax(i_mag, axis=1)
    line_idx = np.arange(line_count)
    collapsed_mag = i_mag[line_idx, dominant_phase]

    # Use the sending-end complex power V_from * conj(I_line) on the dominant
    # phase to decide whether power flows from busA -> busB or the reverse.
    s_from_by_line = v_from_by_line * np.conj(i_by_line)
    direction_metric = np.real(s_from_by_line[line_idx, dominant_phase])
    direction_sign = np.sign(direction_metric)
    direction_sign = np.where(np.abs(direction_metric) > 1e-6, direction_sign, 0.0)
    direction_sign = np.where(collapsed_mag > 1e-6, direction_sign, 0.0)
    return (collapsed_mag * direction_sign).astype(np.float32)


def reconstruct_rollout_network_trace(
    env,
    rollout: dict[str, np.ndarray],
    data_idx: int = 0,
) -> RolloutNetworkTrace:
    """
    Re-run the network block from rollout histories to recover full-grid traces.
    """
    _require_powerflow_grid_env(env)

    device_net_loads = _compute_device_net_loads(env, rollout)
    bus_voltage_hist: list[np.ndarray] = []
    phase_voltage_min_hist: list[float] = []
    phase_voltage_max_hist: list[float] = []
    device_voltage_hist: list[np.ndarray] = []
    line_current_hist: list[np.ndarray] = []
    signed_line_current_hist: list[np.ndarray] = []
    max_line_current_hist: list[float] = []
    network = env.network
    pf_model = network.pf_model
    pf_method = getattr(env, "pf_method", None)
    device_q_over_p = jnp.asarray(env.device_q_over_p, dtype=jnp.float32)

    for timestep in range(device_net_loads.shape[1]):
        device_loads_kw = device_net_loads[:, timestep]
        device_loads_kw_jax = jnp.asarray(device_loads_kw, dtype=jnp.float32)
        device_loads_va = (
            device_loads_kw_jax
            + 1j * device_q_over_p * device_loads_kw_jax
        ) * 1000.0

        S_L = network.base_sl.at[network.agent_net_indices].add(device_loads_va).astype(jnp.complex128)
        S_W = network.base_sw.at[network.agent_net_indices].add(device_loads_va * network.agent_is_wye).astype(jnp.complex128)
        S_D = network.base_sd.at[network.agent_net_indices].add(device_loads_va * network.agent_is_del).astype(jnp.complex128)

        if pf_method == "no_grad":
            pf_out = pf_model.zbus_pf_jax(S_L, S_W, S_D)
        else:
            pf_out = pf_model.zbus_pf_jax_imp(S_L, S_W, S_D, method=pf_method)

        v_flat, _, _, _, _, i_lines, _ = jax.device_get(pf_out)
        v_mag_np = np.asarray(np.abs(np.asarray(v_flat)[3:]) / network.v_slack, dtype=np.float32)
        i_lines_np = np.asarray(i_lines)
        i_mag_np = np.abs(i_lines_np).astype(np.float32).reshape(-1)
        v_local_np = v_mag_np[np.asarray(network.agent_net_indices, dtype=np.int32)].reshape(-1)

        bus_voltage_hist.append(_collapse_bus_voltages(env, v_mag_np))
        phase_voltage_min, phase_voltage_max = _phase_voltage_span(env, v_mag_np)
        phase_voltage_min_hist.append(phase_voltage_min)
        phase_voltage_max_hist.append(phase_voltage_max)
        device_voltage_hist.append(v_local_np)
        line_current_hist.append(i_mag_np)
        signed_line_current_hist.append(_collapse_signed_line_currents(env, np.asarray(v_flat), i_lines_np))
        max_line_current_hist.append(float(np.max(i_mag_np)) if i_mag_np.size else 0.0)

    return RolloutNetworkTrace(
        device_net_loads=device_net_loads,
        bus_voltages=np.asarray(bus_voltage_hist, dtype=np.float32),
        phase_voltage_min=np.asarray(phase_voltage_min_hist, dtype=np.float32),
        phase_voltage_max=np.asarray(phase_voltage_max_hist, dtype=np.float32),
        device_voltages=np.asarray(device_voltage_hist, dtype=np.float32).T,
        line_currents=np.asarray(line_current_hist, dtype=np.float32),
        signed_line_currents=np.asarray(signed_line_current_hist, dtype=np.float32),
        max_line_current=np.asarray(max_line_current_hist, dtype=np.float32),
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
        writer = PillowWriter(fps=fps)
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
            tuple(bus_positions[from_idx]),
            tuple(bus_positions[to_idx]),
        )
        for from_idx, to_idx in layout.line_bus_pairs
    )
    transformer_segments = tuple(
        (
            tuple(bus_positions[from_idx]),
            tuple(bus_positions[to_idx]),
        )
        for from_idx, to_idx in layout.transformer_bus_pairs
    )
    return bus_positions, device_positions, line_segments, transformer_segments


def _build_line_arrow_geometry(
    line_segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    line_count = len(line_segments)
    midpoints = np.zeros((line_count, 2), dtype=np.float32)
    unit_vectors = np.zeros((line_count, 2), dtype=np.float32)
    arrow_lengths = np.zeros((line_count,), dtype=np.float32)

    for line_idx, (start, end) in enumerate(line_segments):
        start_xy = np.asarray(start, dtype=np.float32)
        end_xy = np.asarray(end, dtype=np.float32)
        segment_vec = end_xy - start_xy
        segment_length = float(np.linalg.norm(segment_vec))
        midpoints[line_idx] = 0.5 * (start_xy + end_xy)
        if segment_length <= 1e-6:
            continue
        unit_vectors[line_idx] = segment_vec / segment_length
        arrow_lengths[line_idx] = np.clip(segment_length * 0.34, 0.18, 0.62)

    return midpoints, unit_vectors, arrow_lengths


def _line_arrow_vectors(
    line_midpoints: np.ndarray,
    line_unit_vectors: np.ndarray,
    line_arrow_lengths: np.ndarray,
    signed_line_currents: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.array(line_midpoints, dtype=np.float32, copy=True)
    vectors = np.zeros_like(line_unit_vectors, dtype=np.float32)
    if offsets.size == 0:
        return offsets, vectors

    current_sign = np.sign(np.asarray(signed_line_currents, dtype=np.float32).reshape(-1))
    active_mask = np.abs(current_sign) > 0.0
    if np.any(active_mask):
        vectors[active_mask] = (
            line_unit_vectors[active_mask]
            * line_arrow_lengths[active_mask, None]
            * current_sign[active_mask, None]
        )
        offsets[active_mask] = line_midpoints[active_mask] - 0.5 * vectors[active_mask]
    return offsets, vectors


def animate_rollout_grid(
    env,
    rollout: dict[str, np.ndarray],
    data_idx: int = 0,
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

    The codes compute a layout once, draw static artists once, then only update
    the data-bearing artists at each frame.
    """
    _require_powerflow_grid_env(env)
    layout = build_grid_layout(env)
    trace = reconstruct_rollout_network_trace(env, rollout, data_idx=data_idx)
    bus_positions, device_positions, display_line_segments, display_transformer_segments = _prepare_display_positions(
        layout
    )
    timesteps = np.arange(trace.bus_voltages.shape[0], dtype=np.int32)
    line_current_limits = np.maximum(layout.line_current_limits.astype(np.float32), 1e-6)
    line_current_by_line = np.asarray(
        [_collapse_line_currents(env, curr) for curr in trace.line_currents],
        dtype=np.float32,
    )
    line_loading_ratios = line_current_by_line / line_current_limits[None, :]
    line_ratio_max = float(max(1.0, np.nanmax(line_loading_ratios))) if line_loading_ratios.size else 1.0
    max_line_loading_ratio = (
        np.max(line_loading_ratios, axis=1).astype(np.float32)
        if line_loading_ratios.size
        else np.zeros((len(timesteps),), dtype=np.float32)
    )
    interval = int(interval if interval is not None else max(1, int(round(1000 / max(fps, 1)))))

    voltage_min = float(
        min(
            np.nanmin(trace.bus_voltages),
            getattr(env.network, "v_min", 0.95),
        )
    )
    voltage_max = float(
        max(
            np.nanmax(trace.bus_voltages),
            getattr(env.network, "v_max", 1.05),
        )
    )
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
    bus_df = env.network.pf_model.bus_df
    slack_bus_mask = np.asarray(
        [str(load_type).upper() == "S" for load_type in bus_df["load_type"].tolist()],
        dtype=bool,
    )
    other_bus_mask = ~slack_bus_mask
    bus_norm = Normalize(vmin=voltage_min, vmax=voltage_max)
    line_midpoints, line_unit_vectors, line_arrow_lengths = _build_line_arrow_geometry(display_line_segments)

    line_collection = LineCollection(
        display_line_segments,
        linewidths=2.5,
        alpha=0.95,
        cmap="RdYlGn_r",
        norm=line_norm,
        zorder=1,
    )
    if line_loading_ratios.size:
        line_collection.set_array(line_loading_ratios[0])
    ax_grid.add_collection(line_collection)

    initial_signed_currents = (
        trace.signed_line_currents[0]
        if trace.signed_line_currents.size
        else np.zeros((len(display_line_segments),), dtype=np.float32)
    )
    line_arrow_offsets, line_arrow_vectors = _line_arrow_vectors(
        line_midpoints,
        line_unit_vectors,
        line_arrow_lengths,
        initial_signed_currents,
    )
    line_arrow_quiver = ax_grid.quiver(
        line_arrow_offsets[:, 0],
        line_arrow_offsets[:, 1],
        line_arrow_vectors[:, 0],
        line_arrow_vectors[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="#0f172a",
        width=0.005,
        headwidth=4.2,
        headlength=5.0,
        headaxislength=4.6,
        pivot="tail",
        zorder=2.3,
        alpha=0.9,
    )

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
            tuple(bus_positions[int(layout.device_bus_indices[device_idx])]),
            tuple(device_positions[device_idx]),
        )
        for device_idx in range(int(env.num_devices))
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
        cmap="coolwarm",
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
        cmap="coolwarm",
        norm=bus_norm,
        s=240,
        marker="*",
        edgecolors="#0f172a",
        linewidths=1.2,
        zorder=4,
    )

    device_artists: dict[str, Any] = {}
    for device_type in sorted(set(env.device_types_list)):
        type_mask = np.asarray(
            [curr_type == device_type for curr_type in env.device_types_list],
            dtype=bool,
        )
        if not np.any(type_mask):
            continue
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
        for bus_idx, bus_name in enumerate(layout.bus_names):
            ax_grid.text(
                bus_positions[bus_idx, 0] + 0.16,
                bus_positions[bus_idx, 1] + 0.12,
                bus_name,
                fontsize=9,
                color="#334155",
                ha="left",
                va="center",
                fontweight="medium",
            )

    if show_device_labels:
        for device_idx, label in enumerate(env.device_display_names):
            ax_grid.text(
                device_positions[device_idx, 0] + 0.08,
                device_positions[device_idx, 1] + 0.06,
                label,
                fontsize=7,
                color="#475569",
            )

    ax_grid.set_title("Rollout Grid Animation", fontsize=16, pad=10.0)
    ax_grid.set_aspect("equal")
    ax_grid.set_axis_off()
    plotted_positions = np.vstack([bus_positions, device_positions]) if device_positions.size else bus_positions
    x_min, y_min = np.min(plotted_positions, axis=0)
    x_max, y_max = np.max(plotted_positions, axis=0)
    x_pad = max(0.45, 0.06 * float(x_max - x_min))
    y_pad = max(0.45, 0.06 * float(y_max - y_min))
    ax_grid.set_xlim(float(x_min - x_pad), float(x_max + x_pad))
    ax_grid.set_ylim(float(y_min - y_pad), float(y_max + y_pad))

    bus_mappable = ScalarMappable(norm=bus_norm, cmap="coolwarm")
    bus_mappable.set_array(np.array([], dtype=np.float32))
    voltage_colorbar = fig.colorbar(bus_mappable, ax=ax_grid, shrink=0.78, pad=0.01)
    voltage_colorbar.set_label("Bus Voltage (p.u.)")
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
    ax_voltage.axhline(getattr(env.network, "v_min", 0.95), color="#dc2626", linestyle="--", linewidth=1.0)
    ax_voltage.axhline(getattr(env.network, "v_max", 1.05), color="#dc2626", linestyle="--", linewidth=1.0)
    voltage_marker = ax_voltage.axvline(0, color="#0f172a", linewidth=1.2)
    ax_voltage.set_title("Voltage Envelope")
    ax_voltage.set_xlabel("Time step")
    ax_voltage.set_ylabel("Voltage (p.u.)")
    ax_voltage.grid(True, alpha=0.25)
    ax_voltage.legend(loc="best")

    substation_hist = np.asarray(rollout["substation_power_hist"], dtype=np.float32).reshape(-1)
    ax_power.plot(timesteps, substation_hist, color="#2563eb", linewidth=1.7, label="Substation power")
    ax_power.plot(
        timesteps,
        trace.max_line_current,
        color="#f97316",
        linewidth=1.4,
        label="Max line current",
    )
    power_marker = ax_power.axvline(0, color="#0f172a", linewidth=1.2)
    ax_power.set_title("Global Network Load")
    ax_power.set_xlabel("Time step")
    ax_power.set_ylabel("kW / A")
    ax_power.grid(True, alpha=0.25)
    ax_power.legend(loc="best")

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

    def _update(frame_idx: int):
        if np.any(other_bus_mask):
            other_bus_scatter.set_array(trace.bus_voltages[frame_idx, other_bus_mask])
        if np.any(slack_bus_mask):
            slack_bus_scatter.set_array(trace.bus_voltages[frame_idx, slack_bus_mask])
        if line_loading_ratios.size:
            line_collection.set_array(line_loading_ratios[frame_idx])
        if trace.signed_line_currents.size:
            line_arrow_offsets, line_arrow_vectors = _line_arrow_vectors(
                line_midpoints,
                line_unit_vectors,
                line_arrow_lengths,
                trace.signed_line_currents[frame_idx],
            )
            line_arrow_quiver.set_offsets(line_arrow_offsets)
            line_arrow_quiver.set_UVC(line_arrow_vectors[:, 0], line_arrow_vectors[:, 1])
        for device_type, device_artist in device_artists.items():
            type_mask = np.asarray(
                [curr_type == device_type for curr_type in env.device_types_list],
                dtype=bool,
            )
            device_artist.set_array(trace.device_net_loads[type_mask, frame_idx])

        voltage_marker.set_xdata([frame_idx, frame_idx])
        power_marker.set_xdata([frame_idx, frame_idx])

        title_text.set_text(
            f"Data Day {int(data_idx)} | Step {frame_idx + 1}/{len(timesteps)}"
        )
        metrics_text.set_text(
            "Bus V range "
            f"[{bus_voltage_min[frame_idx]:.3f}, {bus_voltage_max[frame_idx]:.3f}] p.u. | "
            f"Substation {substation_hist[frame_idx]:.2f} kW | "
            f"Max line current {trace.max_line_current[frame_idx]:.2f} A | "
            f"Max loading {max_line_loading_ratio[frame_idx]:.2f}x"
        )
        artists = [
            other_bus_scatter,
            slack_bus_scatter,
            line_collection,
            line_arrow_quiver,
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
