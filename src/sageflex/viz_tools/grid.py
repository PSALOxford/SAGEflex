"""Render distribution and coupled-grid animations from recorded rollouts."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox, TransformedBbox
from PIL import Image

from sageflex.networks.distribution import DistributionNetwork
from sageflex.networks.transmission_distribution import (
    TransmissionDistributionNetwork,
)

from sageflex.evaluation.rollouts import RolloutTrace
from sageflex.viz_tools.network_series import substation_power_series


_RESOURCE_MARKERS = {"battery": "o", "heat_pump": "s", "gen": "^"}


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
    slack_bus_indices: tuple[int, ...] = (0,)
    voltage_bounds: tuple[tuple[str, float, float], ...] = ()
    has_case_coordinates: bool = False


@dataclass(frozen=True, slots=True)
class RolloutNetworkTrace:
    """Time-indexed display arrays derived from recorded telemetry.

    Device load and voltage arrays are float32 ``(D, T)``. Bus voltage and
    line-current arrays are float32 ``(T, B)`` and ``(T, L, 3)`` respectively.
    Coupled-grid currents are ``(T, L)`` maxima over phases or branch ends.
    Optional loading ratios are ``(T, L)``; transmission ratios use each end's
    own ampere limit, or the configured MVA limit. Failed solves have NaN
    voltage/current entries; device loads and original telemetry are retained.
    """

    device_net_loads: np.ndarray
    bus_voltages: np.ndarray
    phase_voltage_min: np.ndarray
    phase_voltage_max: np.ndarray
    device_voltages: np.ndarray
    line_currents: np.ndarray
    max_line_current: np.ndarray
    line_loading_ratios: np.ndarray | None = None


class _FixedPalettePillowWriter(PillowWriter):
    """Encode every GIF frame with one palette so fixed legends do not flicker."""

    def finish(self) -> None:
        # Progressive histories are absent from frame zero. Reserve their line
        # colors explicitly so GIF quantization cannot merge later curves.
        line_colors = list(
            dict.fromkeys(
                tuple(round(channel * 255) for channel in to_rgb(line.get_color()))
                for axis in self.fig.axes
                for line in axis.lines
            )
        )[:64]
        sampled_colors = 256 - len(line_colors)
        palette = (
            self._frames[0]
            .convert("RGB")
            .quantize(
                colors=sampled_colors,
                method=Image.Quantize.MEDIANCUT,
                dither=Image.Dither.NONE,
            )
        )
        palette.putpalette(
            palette.getpalette()[: sampled_colors * 3]
            + [channel for color in line_colors for channel in color]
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
    ordered_roots.extend(
        node for node in sorted(adjacency) if node not in root_node_set
    )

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
    if isinstance(env.network, TransmissionDistributionNetwork):
        return _build_coupled_layout(env.network, env.device_to_agent, env.device_types_list)
    return _build_feeder_layout(
        _distribution_network(env).feeder, np.asarray(env.device_net_indices),
        device_types=env.device_types_list,
    )


def _build_feeder_layout(network, device_net_indices, *, device_types=None) -> GridLayout:

    bus_df = network.pf_model.bus_df
    line_df = network.pf_model.line_df
    transformer_df = getattr(network.pf_model, "transformer_df", None)
    bus_names = tuple(str(name) for name in bus_df["name"].tolist())
    bus_name_to_index = {name: bus_index for bus_index, name in enumerate(bus_names)}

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
            transformer_bus_pairs.append(
                (bus_name_to_index[bus_a], bus_name_to_index[bus_b])
            )

    root_name = bus_names[0]
    case_positions = getattr(network.pf_model, "bus_positions", None)
    if case_positions is None:
        bus_positions_map = _build_tree_layout(adjacency, [root_name])
        bus_positions = np.asarray([bus_positions_map[name] for name in bus_names], dtype=np.float32)
    else:
        bus_positions = np.asarray(case_positions, dtype=np.float32)
    device_net_indices = np.asarray(device_net_indices, dtype=np.int32).reshape(-1)
    device_phases = np.asarray(network.phase_ids)[device_net_indices]
    device_bus_indices = np.asarray(network.phase_bus_indices)[device_net_indices]
    device_positions = np.zeros((len(device_net_indices), 2), dtype=np.float32)
    labels = np.full(len(device_net_indices), "meter") if device_types is None else np.asarray(device_types)
    resource_types = [label for label in _RESOURCE_MARKERS if label in labels]
    resource_types.extend(label for label in np.unique(labels) if label not in _RESOURCE_MARKERS)
    devices_by_bus: dict[int, list[int]] = defaultdict(list)
    for device_index, bus_index in enumerate(device_bus_indices.tolist()):
        devices_by_bus[int(bus_index)].append(device_index)

    for bus_index, device_indices in devices_by_bus.items():
        base_x, base_y = bus_positions[int(bus_index)]
        if case_positions is not None:
            direction = network.pf_model.bus_directions[bus_index]
            # MV ports have no service-branch direction. Draw their resources
            # along separate primary-phase rays, without moving physical buses.
            phase_vectors = np.asarray([[-.92, -.4], [-.05, 1.], [.92, -.4]])
            for phase in (0, 1, 2):
                indices = [index for index in device_indices if device_phases[index] == phase]
                ray = direction if np.any(direction) else phase_vectors[phase]
                ray = ray / np.linalg.norm(ray)
                perpendicular = np.array([-ray[1], ray[0]])
                indices = np.asarray(indices, dtype=np.int32)
                for track, label in enumerate(resource_types):
                    selected = indices[labels[indices] == label]
                    anchor = bus_positions[bus_index] + .002 * ray + (track - 1) * .0021 * perpendicular
                    device_positions[selected] = anchor + .001 * (np.arange(len(selected))[:, None] + 1) * ray
            continue
        phase_angles = np.linspace(-0.75, 0.75, len(device_indices), dtype=np.float32)
        for offset_index, device_index in enumerate(device_indices):
            angle = phase_angles[offset_index]
            radius = 0.35 + 0.08 * (offset_index % 2)
            phase_index = int(device_phases[device_index])
            phase_bias = (phase_index - 1) * 0.12
            device_positions[device_index, 0] = base_x + radius
            device_positions[device_index, 1] = base_y + phase_bias + angle * 0.45

    if len(bus_names) > 40 and case_positions is None:
        positions = _spread_network_positions(
            len(bus_names) + len(device_net_indices),
            line_bus_pairs
            + transformer_bus_pairs
            + [
                (int(bus), len(bus_names) + device)
                for device, bus in enumerate(device_bus_indices)
            ],
        )
        bus_positions = positions[: len(bus_names)]
        device_positions = positions[len(bus_names) :]

    return GridLayout(
        bus_names=bus_names,
        bus_positions=bus_positions,
        line_bus_pairs=tuple(line_bus_pairs),
        line_current_limits=np.asarray(line_current_limits, dtype=np.float32),
        transformer_bus_pairs=tuple(transformer_bus_pairs),
        device_bus_indices=device_bus_indices.astype(np.int32),
        device_positions=device_positions,
        slack_bus_indices=tuple(np.flatnonzero(bus_df["load_type"].str.upper() == "S")),
        voltage_bounds=(("Distribution", network.v_min, network.v_max),),
        has_case_coordinates=case_positions is not None,
    )


def _network_from_config(config, agent_names):
    """Build only the networks and meter connections needed for the drawing."""
    from sageflex.env_tools.feeder import build_distribution_feeders
    from sageflex.envs import DistNetEnv, TransDistNetEnv
    from sageflex.envs.trans_distnet_env import EnvironmentParameters
    from sageflex.networks.transmission import TransmissionNetwork

    options = config.environment_options
    if options.get("network") is not None:
        return options["network"]
    # The first device with an explicit connection sets the site meter.
    meter_to_bus = [
        next((int(d["net_index"]) for d in site["devices"] if d.get("net_index") is not None), None)
        for site in config.agent_configs
    ]
    feeder_options = dict(
        network_name=config.network_name, num_meters=len(agent_names),
        seed=options.get("network_seed", 42), meter_to_bus=meter_to_bus,
    )
    if issubclass(config.environment, DistNetEnv):
        return DistributionNetwork.create(**feeder_options)
    if not issubclass(config.environment, TransDistNetEnv):
        raise TypeError("plot_network requires a DistNetEnv or TransDistNetEnv configuration.")

    feeders = options.get("distribution_feeders")
    if feeders is None:
        distributions = (DistributionNetwork.create(**feeder_options),)
        meter_indices = None
    else:
        distributions, indices = zip(
            *build_distribution_feeders(feeder_options, feeders, agent_names), strict=True
        )
        meter_indices = tuple(np.asarray(rows, dtype=np.int32) for rows in indices)
    parameters = options.get("environment_parameters", EnvironmentParameters())
    transmission = TransmissionNetwork.create(
        case_name=options.get("transmission_case", "case14"),
        distribution_power_scale=1.0,  # A drawing needs no power calibration.
        connection_bus=(
            options.get("transmission_connection_bus", 10) if feeders is None
            else tuple(feeder.transmission_bus for feeder in feeders)
        ),
        line_constraint=parameters.transmission_line_constraint,
        line_current_limits_A=parameters.transmission_line_current_limits_A,
    )
    return TransmissionDistributionNetwork.create(
        distributions=distributions, transmission=transmission,
        meter_indices=meter_indices,
        feeder_names=None if feeders is None else tuple(feeder.name for feeder in feeders),
    )


def _draw_coupled_lines(ax, layout, transmission):
    """Label feeder connections and mark the unique lowest explicit current limit."""
    xy = layout.bus_positions
    ax.add_collection(LineCollection(xy[list(layout.line_bus_pairs)], colors="slategray", zorder=1))
    ax.add_collection(LineCollection(xy[list(layout.transformer_bus_pairs)], colors="teal",
                                     linestyles="--", zorder=1))
    buses = dict.fromkeys(np.atleast_1d(transmission.connection_bus_index), (-16, -11))
    if transmission.current_limit_source == "explicit_amperes":
        ratings = np.min(np.asarray(transmission.line_current_limits_A), axis=1)
        lowest = np.flatnonzero(ratings == ratings.min())
        if len(lowest) == 1:
            pair = layout.line_bus_pairs[lowest[0]]
            ax.plot(*xy[list(pair)].T, color="crimson", lw=3)
            left, right = sorted(pair, key=lambda bus: xy[bus, 0])
            buses[left], buses[right] = (-19, -4), (4, 7)
    for bus, offset in buses.items():
        ax.annotate(layout.bus_names[bus][1:], xy[bus], xytext=offset, textcoords="offset points")


def plot_network(network, *, meter_types=None, ax=None):
    """Draw a distribution feeder or a coupled transmission and distribution grid.

    Parameters
    ----------
    network : DistributionNetwork, TransmissionDistributionNetwork or configuration
        A built network or a configuration from ``sageflex.load_config``.
        No power-flow solve, dataset, or GPU is needed.
    meter_types : sequence of str, shape (num_meters,), optional
        Resource labels in meter order, for example ``battery``, ``heat_pump``,
        or ``gen``. Omitting labels draws circles for all meters. Colors show
        upstream primary A/B/C; shapes show resource types.
    ax : matplotlib.axes.Axes, optional
        Drawing axes. Creates a white square figure when omitted.

    Returns
    -------
    ax : matplotlib.axes.Axes
        Axes containing the complete bus graph and every configured meter.

    Notes
    -----
    For explicit transmission current limits, red marks the line with the
    lowest limit if that line is unique. It does not indicate an overload.
    IEEE8500 retains the GradMA native backbone and
    schematic expanded LV branches. Symbol offsets are not physical distances.
    Other bundled feeders use the existing schematic layout.
    """
    agent_names = ()
    if not isinstance(network, (DistributionNetwork, TransmissionDistributionNetwork)):
        agent_names = tuple(site["agent_name"] for site in network.agent_configs)
        network = _network_from_config(network, agent_names)
    meter_buses = np.asarray(network.meter_to_bus)
    labels = np.full(len(meter_buses), "meter") if meter_types is None else np.asarray(meter_types)
    coupled = isinstance(network, TransmissionDistributionNetwork)
    if coupled:
        layout = _build_coupled_layout(network, np.arange(len(labels)), labels)
        phase_ids = np.concatenate([d.feeder.phase_ids for d in network.distributions])[meter_buses]
    else:
        layout = _build_feeder_layout(network.feeder, meter_buses, device_types=meter_types)
        phase_ids = np.asarray(network.feeder.phase_ids)[meter_buses]
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 9), facecolor="white")
    ax.set_facecolor("white")
    positions = layout.bus_positions
    if coupled:
        _draw_coupled_lines(ax, layout, network.transmission)
    else:
        edges = np.asarray(layout.line_bus_pairs + layout.transformer_bus_pairs)
        width = 1.2 if agent_names and len(positions) <= 40 else .35
        ax.add_collection(LineCollection(positions[edges], colors="#909ca9" if width > 1 else "#b3bac2",
                                         linewidths=width, zorder=1))
    resource_positions = layout.device_positions
    markers = _RESOURCE_MARKERS
    resource_types = [label for label in markers if label in labels]
    resource_types.extend(label for label in np.unique(labels) if label not in markers)
    colors = ("#0084bf", "#00a82d", "#ed233b")
    connectors = []
    for bus in np.unique(layout.device_bus_indices):
        indices = np.flatnonzero(layout.device_bus_indices == bus)
        if layout.has_case_coordinates:
            for phase in np.unique(phase_ids[indices]):
                phase_indices = indices[phase_ids[indices] == phase]
                for label in resource_types:
                    selected = phase_indices[labels[phase_indices] == label]
                    if len(selected):
                        connectors.append([positions[bus], resource_positions[selected[0]]])
        else:
            connectors.extend([positions[bus], resource_positions[index]] for index in indices)
    if connectors:
        ax.add_collection(LineCollection(connectors, colors="#c3c8ce", linewidths=.2, zorder=2))
    for label in resource_types:
        for phase, color in enumerate(colors):
            selected = (labels == label) & (phase_ids == phase)
            ax.scatter(*resource_positions[selected].T, s=.5 if len(labels) > 10000 else 8,
                       marker=markers.get(label, "o"), color=color, linewidths=0, zorder=3)
    ax.scatter(*positions.T, s=.5 if len(positions) > 1000 else 8, c="#78838e", linewidths=0, zorder=4)
    for root in layout.slack_bus_indices:
        ax.scatter(*positions[root], s=100, marker="*", facecolors="none", edgecolors="#202124", zorder=5)
        label = "Slack" if coupled and root < len(network.transmission.bus_ids) else "PCC"
        ax.annotate(label, positions[root], xytext=(6 if coupled else -4, -8 if label == "Slack" else 7),
                    textcoords="offset points", ha="left" if coupled else "right", fontfamily="serif")
    if 0 < len(agent_names) <= 20:
        for name, bus, point in zip(agent_names, layout.device_bus_indices, resource_positions):
            bus_name = layout.bus_names[bus].split(":")[-1]
            ax.annotate(f"{name}: {bus_name}", point, xytext=(5, 3), textcoords="offset points",
                        weight="bold", color="#175c77")
        ax.margins(.13)
    handles = [Line2D([], [], color=color, marker="o", ls="none", label=f"Phase {phase}")
               for phase, color in zip("ABC", colors)]
    resource_handles = [Line2D([], [], color="#444444", marker=markers.get(label, "o"), ls="none",
                                label="Generator" if label == "gen" else label.replace("_", " ").capitalize())
                        for label in resource_types]
    # Matplotlib fills legend columns first. Pair each phase/resource vertically.
    handles = [handle for pair in zip_longest(handles, resource_handles) for handle in pair if handle is not None]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.04), ncol=3, frameon=False,
              prop={"family": "serif", "size": 9})
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def _spread_network_positions(node_count, edges):
    """Fit graph distances in two dimensions for a readable, stable drawing.

    These host-only coordinates do not change the physical topology. A fixed
    starting layout makes repeated exports independent of simulation seeds.
    """
    from scipy.optimize import minimize
    from scipy.sparse.csgraph import connected_components, shortest_path

    if node_count == 1:
        return np.zeros((1, 2), dtype=np.float32)
    adjacency = np.zeros((node_count, node_count), dtype=np.float64)
    for first, second in edges:
        adjacency[first, second] = adjacency[second, first] = 1.0
    component_count, components = connected_components(adjacency, directed=False)
    if component_count > 1:
        positions = np.empty((node_count, 2), dtype=np.float32)
        cursor = 0.0
        groups = sorted(
            (
                np.flatnonzero(components == component)
                for component in range(component_count)
            ),
            key=len,
            reverse=True,
        )
        for nodes in groups:
            local_indices = {int(node): index for index, node in enumerate(nodes)}
            local_edges = [
                (local_indices[a], local_indices[b])
                for a, b in edges
                if a in local_indices and b in local_indices
            ]
            local_positions = _spread_network_positions(len(nodes), local_edges)
            local_positions[:, 0] += cursor - local_positions[:, 0].min()
            positions[nodes] = local_positions
            cursor = local_positions[:, 0].max() + 2.0
        return positions
    distances = shortest_path(adjacency, directed=False)
    inverse_distances = np.divide(
        1.0, distances, out=np.zeros_like(distances), where=distances > 0
    )
    angle = np.linspace(0, 2 * np.pi, node_count, endpoint=False)
    initial_positions = np.column_stack((np.cos(angle), np.sin(angle)))
    initial_positions *= np.max(distances) / 2

    def distance_error(flat_positions):
        positions = flat_positions.reshape(node_count, 2)
        separation = positions[:, None, :] - positions[None, :, :]
        lengths = np.sqrt(np.sum(separation**2, axis=2) + 1e-12)
        errors = lengths * inverse_distances - 1.0
        np.fill_diagonal(errors, 0.0)
        gradient = 2 * np.sum(
            (errors * inverse_distances / lengths)[:, :, None] * separation, axis=1
        )
        return 0.5 * np.sum(errors**2), gradient.reshape(-1)

    fitted = minimize(
        distance_error,
        initial_positions.reshape(-1),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-8},
    )
    positions = fitted.x.reshape(node_count, 2)
    positions -= positions.mean(axis=0)
    # Align the longest direction horizontally, without changing distances.
    _, axes = np.linalg.eigh(positions.T @ positions)
    return (positions @ axes[:, ::-1]).astype(np.float32)


def _build_coupled_layout(network, device_to_agent, device_types) -> GridLayout:
    """Place the transmission mesh above separate feeder trees."""
    transmission = network.transmission
    names = [f"T{bus}" for bus in np.asarray(transmission.bus_ids)]
    lines = list(
        zip(
            np.asarray(transmission.branch_from).tolist(),
            np.asarray(transmission.branch_to).tolist(),
            strict=True,
        )
    )
    positions = _spread_network_positions(len(names), lines)
    positions -= positions.min(axis=0)
    positions /= np.maximum(np.ptp(positions, axis=0), 1.0)
    feeder_count = len(network.distributions)
    positions = positions * [feeder_count * 5.0 - 1.0, 3.5] + [0.0, 7.0]
    position_groups = [positions]
    transformers = []
    limits = [np.full(len(lines), np.nan, dtype=np.float32)]
    slack_indices = list(np.asarray(transmission.slack_idx))
    voltage_bounds = [("Transmission", transmission.v_min, transmission.v_max)]
    device_to_agent = np.asarray(device_to_agent)
    device_positions = np.zeros((len(device_to_agent), 2), dtype=np.float32)
    device_bus_indices = np.zeros(len(device_to_agent), dtype=np.int32)
    connections = np.atleast_1d(transmission.connection_bus_index)
    feeder_columns = np.argsort(np.argsort(positions[connections, 0]))
    for index, (distribution, agent_indices) in enumerate(
        zip(network.distributions, network.meter_indices, strict=True)
    ):
        agent_indices = np.asarray(agent_indices)
        device_indices = np.flatnonzero(np.isin(device_to_agent, agent_indices))
        local_agents = {int(agent): local for local, agent in enumerate(agent_indices)}
        device_phases = np.asarray(distribution.meter_to_bus)[
            [local_agents[int(device_to_agent[device])] for device in device_indices]
        ]
        feeder = _build_feeder_layout(
            distribution.feeder, device_phases,
            device_types=np.asarray(device_types)[device_indices],
        )
        # Include device connections when spacing each feeder's local cluster.
        bus_count = len(feeder.bus_names)
        if feeder.has_case_coordinates:
            coordinates = np.vstack([feeder.bus_positions, feeder.device_positions])
        else:
            coordinates = _spread_network_positions(
                bus_count + len(device_indices),
                list(feeder.line_bus_pairs)
                + list(feeder.transformer_bus_pairs)
                + [
                    (int(bus), bus_count + device)
                    for device, bus in enumerate(feeder.device_bus_indices)
                ],
            )
        # Put the feeder reference bus at the top of its cluster.
        root_direction = coordinates[0] - coordinates.mean(axis=0)
        angle = np.pi / 2 - np.arctan2(root_direction[1], root_direction[0])
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        coordinates = coordinates @ rotation
        minimum = coordinates.min(axis=0)
        span = np.maximum(np.ptp(coordinates, axis=0), 1.0)
        scale = np.array([4.2, 5.0]) / span
        origin = np.array([feeder_columns[index] * 5.0, 0.0])
        coordinates = (coordinates - minimum) * scale + origin
        position_groups.append(coordinates[:bus_count])
        device_positions[device_indices] = coordinates[bus_count:]
        offset = len(names)
        device_bus_indices[device_indices] = feeder.device_bus_indices + offset
        label = network.feeder_names[index]
        names.extend(f"{label}:{name}" for name in feeder.bus_names)
        lines.extend((a + offset, b + offset) for a, b in feeder.line_bus_pairs)
        transformers.extend(
            (a + offset, b + offset) for a, b in feeder.transformer_bus_pairs
        )
        transformers.append((int(connections[index]), offset))
        limits.append(feeder.line_current_limits)
        slack_indices.extend(offset + bus for bus in feeder.slack_bus_indices)
        voltage_bounds.append(
            (label, distribution.feeder.v_min, distribution.feeder.v_max)
        )
    return GridLayout(
        tuple(names),
        np.concatenate(position_groups),
        tuple(lines),
        np.concatenate(limits),
        tuple(transformers),
        device_bus_indices,
        device_positions,
        tuple(slack_indices),
        tuple(voltage_bounds),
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
    phases_by_bus = defaultdict(list)
    phase_bus_indices = np.asarray(network.phase_bus_indices)
    for index in energised_phase_indices:
        phases_by_bus[int(phase_bus_indices[index])].append(index)

    for bus_index in range(1, bus_count):
        valid_indices = phases_by_bus[bus_index]
        if valid_indices:
            phase_voltages = np.asarray(v_mag[valid_indices], dtype=np.float32)
            violations = np.maximum(
                np.maximum(
                    network.v_min - phase_voltages, phase_voltages - network.v_max
                ),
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


def build_network_trace(
    env,
    rollout: RolloutTrace,
) -> RolloutNetworkTrace:
    """Build display arrays, masking failed solves without altering telemetry."""
    if isinstance(env.network, TransmissionDistributionNetwork):
        return _build_coupled_trace(env, rollout)
    network = _distribution_network(env)
    network = network.feeder
    device_net_loads = _compute_device_net_loads(env, rollout)
    telemetry = rollout.telemetry
    converged = np.asarray(
        telemetry.get(
            "distribution_power_flow_converged",
            telemetry["network_solver_converged"],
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
                f"{name} must have shape {expected_shape}; got {actual_shapes[name]}."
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


def _build_coupled_trace(env, rollout) -> RolloutNetworkTrace:
    """Keep feeder and transmission masks separate; normalize each branch end."""
    network = env.network
    telemetry = rollout.telemetry
    transmission = network.transmission
    transmission_valid = np.asarray(telemetry["transmission_solver_converged"], bool)
    transmission_voltage = np.where(
        transmission_valid[:, None], telemetry["transmission_bus_voltage_pu"], np.nan
    )
    bus_voltages = [transmission_voltage]
    voltage_min = [np.min(transmission_voltage, axis=1)]
    voltage_max = [np.max(transmission_voltage, axis=1)]
    if transmission.line_constraint == "current":
        currents = np.asarray(telemetry["transmission_line_current_A"])
        transmission_loading = np.max(
            currents / np.asarray(transmission.line_current_limits_A)[None, :, :],
            axis=2,
        )
    else:
        line_flow = np.asarray(telemetry["transmission_line_flow_MVA"])
        transmission_loading = (
            line_flow / transmission.line_mva_limit
            if transmission.line_mva_limit > 0
            else np.full(line_flow.shape, np.nan)
        )
        currents = telemetry.get("transmission_line_current_A")
    loading = [np.where(transmission_valid[:, None], transmission_loading, np.nan)]
    if currents is None:
        transmission_current = np.full(transmission_loading.shape, np.nan)
    else:
        transmission_current = np.where(
            transmission_valid[:, None], np.max(currents, axis=2), np.nan
        )
    line_currents = [transmission_current]
    device_to_agent = np.asarray(env.device_to_agent)
    device_voltages = np.asarray(telemetry["distribution_meter_voltage_pu"])[
        :, device_to_agent
    ].T.copy()
    phase_offset = line_offset = 0
    for index, (distribution, agents) in enumerate(
        zip(network.distributions, network.meter_indices, strict=True)
    ):
        feeder = distribution.feeder
        phase_count = int(feeder.base_sl.shape[0])
        line_count = len(feeder.pf_model.line_df)
        valid = np.asarray(telemetry["feeder_converged"])[:, index]
        phases = np.asarray(telemetry["distribution_bus_voltage_pu"])[
            :, phase_offset : phase_offset + phase_count
        ]
        currents = np.asarray(telemetry["distribution_line_current_A"])[
            :, line_offset : line_offset + line_count
        ]
        bus_voltages.append(
            np.where(
                valid[:, None],
                np.asarray(
                    [_worst_bus_voltage_magnitudes(feeder, phase) for phase in phases]
                ),
                np.nan,
            )
        )
        span = np.asarray([_phase_voltage_span(feeder, phase) for phase in phases])
        voltage_min.append(np.where(valid, span[:, 0], np.nan))
        voltage_max.append(np.where(valid, span[:, 1], np.nan))
        maximum_current = np.where(valid[:, None], np.max(currents, axis=2), np.nan)
        line_currents.append(maximum_current)
        loading.append(maximum_current / feeder.line_amp_limit)
        devices = np.isin(device_to_agent, np.asarray(agents))
        device_voltages[devices] = np.where(
            valid[None, :], device_voltages[devices], np.nan
        )
        phase_offset += phase_count
        line_offset += line_count
    line_currents = np.concatenate(line_currents, axis=1)

    # An entirely failed frame remains NaN, without nanmin/nanmax warnings.
    def finite_extreme(arrays, *, minimum=False):
        stacked = np.asarray(arrays)
        finite = np.isfinite(stacked)
        fill = np.inf if minimum else -np.inf
        reduce = np.min if minimum else np.max
        extrema = reduce(np.where(finite, stacked, fill), axis=0)
        return np.where(np.any(finite, axis=0), extrema, np.nan)

    return RolloutNetworkTrace(
        _compute_device_net_loads(env, rollout),
        np.concatenate(bus_voltages, axis=1),
        finite_extreme(voltage_min, minimum=True),
        finite_extreme(voltage_max),
        device_voltages,
        line_currents,
        finite_extreme(line_currents.T),
        np.concatenate(loading, axis=1),
    )


def _device_marker(device_type: str, *, case_coordinates: bool = False) -> str:
    if case_coordinates:
        return _RESOURCE_MARKERS.get(device_type, "o")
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
    if len(layout.voltage_bounds) > 1 or layout.has_case_coordinates:
        x_scale = 1.0  # Coupled layouts already spread feeders horizontally.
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


def _history_clip(axis, artists):
    """Reveal recorded history without changing its full-episode axis limits."""
    axis.set_xlim(axis.get_xlim())
    axis.set_ylim(axis.get_ylim())
    left = axis.get_xlim()[0]
    bounds = Bbox.from_extents(left, 0, left, 1)
    clip = TransformedBbox(bounds, axis.get_xaxis_transform())
    for artist in artists:
        artist.set_clip_box(clip)
    return bounds


def _add_device_history(fig, env, rollout, times):
    """Add three fixed aggregate panels; absent device types leave blank panels."""
    width, height = fig.get_size_inches()
    scale = height / (height + 2.6)
    legend_boxes = [
        legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        for legend in fig.legends
    ]
    fig.set_layout_engine(None)
    fig.set_size_inches(width, height + 2.6)
    for axis in fig.axes:
        left, bottom, panel_width, panel_height = axis.get_position().bounds
        axis.set_position(
            (left, 1 - scale + bottom * scale, panel_width, panel_height * scale)
        )
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, 1 - scale + y * scale))
    for legend, box in zip(fig.legends, legend_boxes, strict=True):
        legend.set_bbox_to_anchor(
            (box.x0, 1 - scale + box.y0 * scale, box.width, box.height * scale),
            transform=fig.transFigure,
        )
    clips = []
    kinds = np.asarray(getattr(env, "device_types_list", ()))
    for column, (kind, title, unit) in enumerate(
        (
            ("battery", "Aggregate battery SOC", "SOC (%)"),
            ("heat_pump", "Mean indoor temperature", "Temperature (°C)"),
            ("gen", "Total generator output", "Power (kW)"),
        )
    ):
        axis = fig.add_axes((0.07 + column * 0.31, 0.055, 0.26, 0.115))
        axis.set_title(title, fontsize=12)
        axis.spines[["top", "right"]].set_visible(False)
        indices = np.flatnonzero(kinds == kind)
        if not indices.size:
            axis.set_xticks([])
            axis.set_yticks([])
            continue
        if kind == "battery":
            capacity = np.asarray(env.capacity_list)[indices].sum()
            series = (
                100
                * np.asarray(rollout.telemetry["soc_kWh"])[:, indices].sum(axis=1)
                / capacity
            )
        elif kind == "heat_pump":
            series = np.asarray(rollout.telemetry["indoor_temp_degC"])[:, indices].mean(
                axis=1
            )
        else:
            series = -np.asarray(rollout.telemetry["device_net_load_kW"])[
                :, indices
            ].sum(axis=1)
        axis.plot(
            times,
            series,
            color=("#2563eb", "#d97706", "#059669")[column],
            linewidth=1.6,
        )
        axis.set(
            xlabel="Time step"
            if np.issubdtype(times.dtype, np.integer)
            else "Episode time (h)",
            ylabel=unit,
            xlim=(times[0] - 0.01, times[-1] + 0.01),
        )
        axis.grid(alpha=0.2)
        axis.tick_params(labelsize=9)
        clips.append(_history_clip(axis, axis.lines))
    return clips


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
    frame_stride: int = 1,
    title: str = "Rollout Grid Animation",
    show_device_history: bool = False,
) -> FuncAnimation:
    """
    Animate physical distribution or coupled-grid state over a rollout.

    Compute the layout and draw static plot elements once. At each frame,
    update only the elements that show time-dependent values.
    ``frame_stride`` skips display frames, not simulation steps. Transmission
    lines use their configured current or apparent-power loading limits.
    ``show_device_history`` adds capacity-weighted battery SOC, mean heat-pump
    indoor temperature, and total generator output. Missing types stay blank.
    """
    layout = build_grid_layout(env)
    trace = build_network_trace(env, rollout)
    (
        bus_positions,
        device_positions,
        display_line_segments,
        display_transformer_segments,
    ) = _prepare_display_positions(layout)
    timesteps = np.arange(trace.bus_voltages.shape[0], dtype=np.int32)
    line_current_limits = np.maximum(
        layout.line_current_limits.astype(np.float32), 1e-6
    )
    line_loading_ratios = trace.line_loading_ratios
    if line_loading_ratios is None:
        line_loading_ratios = (
            np.max(trace.line_currents, axis=2) / line_current_limits[None, :]
        )
    valid_line_ratios = line_loading_ratios[np.isfinite(line_loading_ratios)]
    line_ratio_max = float(valid_line_ratios.max(initial=1.0))
    max_line_loading_ratio = (
        np.max(
            np.where(np.isfinite(line_loading_ratios), line_loading_ratios, -np.inf),
            axis=1,
        )
        if line_loading_ratios.size
        else np.zeros((len(timesteps),), dtype=np.float32)
    )
    max_line_loading_ratio = np.where(
        np.isfinite(max_line_loading_ratio), max_line_loading_ratio, np.nan
    )
    interval = int(
        interval if interval is not None else max(1, int(round(1000 / max(fps, 1))))
    )

    # With no valid solves, only the color scale uses the configured limits.
    # Failed bus/line values stay masked and are rendered in neutral gray.
    valid_voltages = trace.bus_voltages[np.isfinite(trace.bus_voltages)]
    voltage_min = float(
        valid_voltages.min(initial=min(bound[1] for bound in layout.voltage_bounds))
    )
    voltage_max = float(
        valid_voltages.max(initial=max(bound[2] for bound in layout.voltage_bounds))
    )
    bus_cmap = plt.get_cmap("coolwarm").with_extremes(bad="#cbd5e1")
    line_cmap = plt.get_cmap("RdYlGn_r").with_extremes(bad="#9ca3af")
    power_abs_max = float(
        max(
            np.max(np.abs(trace.device_net_loads))
            if trace.device_net_loads.size
            else 1.0,
            1.0,
        )
    )
    power_norm = Normalize(vmin=-power_abs_max, vmax=power_abs_max)
    line_norm = Normalize(vmin=0.0, vmax=line_ratio_max)

    fig = plt.figure(figsize=(15.5, 9.2), facecolor="white")
    ax_grid = fig.add_axes((0.06, 0.40, 0.88, 0.43))
    ax_voltage = fig.add_axes((0.07, 0.085, 0.39, 0.15))
    ax_power = fig.add_axes((0.56, 0.085, 0.39, 0.15))
    fig.suptitle(title, x=0.07, y=0.985, ha="left", fontsize=19)
    slack_bus_mask = np.zeros(len(layout.bus_names), dtype=bool)
    slack_bus_mask[list(layout.slack_bus_indices)] = True
    other_bus_mask = ~slack_bus_mask
    bus_norm = Normalize(vmin=voltage_min, vmax=voltage_max)
    display_count = len(layout.bus_names) + int(env.num_devices)
    marker_scale = max(0.18, 40.0 / display_count) if display_count > 80 else 1.0
    marker_edge_width = 0.6 if marker_scale < 1.0 else 1.1

    line_collection = LineCollection(
        display_line_segments,
        linewidths=1.7 if marker_scale < 1.0 else 2.5,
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
            linewidths=2.0,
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
        s=140 * marker_scale,
        marker="o",
        edgecolors="#1f2933",
        linewidths=marker_edge_width,
        zorder=3,
    )
    slack_bus_scatter = ax_grid.scatter(
        bus_positions[slack_bus_mask, 0],
        bus_positions[slack_bus_mask, 1],
        c=trace.bus_voltages[0, slack_bus_mask],
        cmap=bus_cmap,
        plotnonfinite=True,
        norm=bus_norm,
        s=240 * marker_scale,
        marker="*",
        edgecolors="#0f172a",
        linewidths=marker_edge_width,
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
            s=130 * marker_scale,
            marker=_device_marker(device_type, case_coordinates=layout.has_case_coordinates),
            edgecolors="#0f172a",
            linewidths=0.55 if marker_scale < 1.0 else 0.9,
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

    ax_grid.set_aspect("auto")
    ax_grid.set_axis_off()
    if isinstance(env.network, TransmissionDistributionNetwork):
        ax_grid.text(
            0,
            1.02,
            "TRANSMISSION",
            transform=ax_grid.transAxes,
            fontsize=9,
            color="#64748b",
        )
        for index in layout.slack_bus_indices:
            if ":" in layout.bus_names[index]:
                ax_grid.annotate(
                    f"Feeder {layout.bus_names[index].split(':')[0]}",
                    bus_positions[index],
                    xytext=(0, 13),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                    color="#475569",
                )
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
    voltage_colorbar = fig.colorbar(
        bus_mappable,
        cax=fig.add_axes((0.08, 0.33, 0.23, 0.013)),
        orientation="horizontal",
    )
    voltage_colorbar.set_label("Worst-phase bus voltage (p.u.)")
    sample_device_artist = next(iter(device_artists.values()), None)
    if sample_device_artist is not None:
        power_mappable = ScalarMappable(norm=power_norm, cmap="PiYG_r")
        power_mappable.set_array(np.array([], dtype=np.float32))
        power_colorbar = fig.colorbar(
            power_mappable,
            cax=fig.add_axes((0.39, 0.33, 0.23, 0.013)),
            orientation="horizontal",
        )
        power_colorbar.set_label("Device Net Load (kW)")
    if line_loading_ratios.size:
        line_mappable = ScalarMappable(norm=line_norm, cmap="RdYlGn_r")
        line_mappable.set_array(np.array([], dtype=np.float32))
        line_colorbar = fig.colorbar(
            line_mappable,
            cax=fig.add_axes((0.70, 0.33, 0.23, 0.013)),
            orientation="horizontal",
        )
        mixed_limits = (
            isinstance(env.network, TransmissionDistributionNetwork)
            and env.network.transmission.line_constraint == "mva"
        )
        line_colorbar.set_label(
            "Line loading (I/I_max; transmission S/S_max)"
            if mixed_limits
            else "Line Loading (I / I_max)"
        )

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
            "o-",
            color="#93c5fd",
            markersize=3,
        )
    voltage_history = [*ax_voltage.collections, *ax_voltage.lines]
    unique_bounds = sorted(
        {(lower, upper) for _, lower, upper in layout.voltage_bounds}
    )
    for lower, upper in unique_bounds:
        names = ", ".join(
            name for name, lo, hi in layout.voltage_bounds if (lo, hi) == (lower, upper)
        )
        ax_voltage.axhline(
            lower,
            color="#dc2626",
            linestyle="--",
            linewidth=1.0,
            label=f"{names} limits" if len(unique_bounds) > 1 else None,
        )
        ax_voltage.axhline(upper, color="#dc2626", linestyle="--", linewidth=1.0)
    ax_voltage.set_title("Voltage Envelope")
    ax_voltage.set_xlabel("Time step")
    ax_voltage.set_ylabel("Voltage (p.u.)")
    ax_voltage.set_xlim(-0.5, len(timesteps) - 0.5)
    ax_voltage.grid(True, alpha=0.25)
    ax_voltage.legend(loc="lower right")

    network_converged = np.asarray(
        rollout.telemetry["network_solver_converged"],
        dtype=bool,
    )
    substation_hist = substation_power_series(rollout.telemetry).reshape(-1)
    current_label = (
        "Max recorded line current"
        if isinstance(env.network, TransmissionDistributionNetwork)
        and "transmission_line_current_A" not in rollout.telemetry
        else "Max line current"
    )
    ax_power.plot(
        timesteps,
        substation_hist,
        color="#2563eb",
        linewidth=1.7,
        marker="o" if np.count_nonzero(np.isfinite(substation_hist)) == 1 else None,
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
        label=current_label,
    )
    ax_power.set_title("Global Network Load")
    ax_power.set_xlabel("Time step")
    ax_power.set_ylabel("kW / A")
    ax_power.set_xlim(-0.5, len(timesteps) - 0.5)
    ax_power.grid(True, alpha=0.25)
    ax_power.legend(loc="upper right")
    voltage_clip = _history_clip(ax_voltage, voltage_history)
    power_clip = _history_clip(ax_power, ax_power.lines)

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
            marker=_device_marker(device_type, case_coordinates=layout.has_case_coordinates),
            color="w",
            markerfacecolor="#94a3b8",
            markeredgecolor="#0f172a",
            markersize=9,
            linewidth=0,
            label=device_type.replace("_", " ").title(),
        )
        for device_type in sorted(set(env.device_types_list))
    )
    if isinstance(env.network, TransmissionDistributionNetwork) and (
        env.network.transmission.line_constraint == "mva"
        and env.network.transmission.line_mva_limit <= 0
    ):
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color="#9ca3af",
                linewidth=2.5,
                label="Transmission loading: no limit set",
            )
        )
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.875),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=9,
            columnspacing=1.5,
        )

    title_text = fig.text(0.95, 0.965, "", ha="right", va="center", fontsize=11)
    metrics_text = fig.text(
        0.07, 0.925, "", ha="left", va="center", fontsize=10, color="#475569"
    )
    for axis in (ax_voltage, ax_power):
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=9)
    device_history_clips = (
        _add_device_history(fig, env, rollout, timesteps) if show_device_history else []
    )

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

        voltage_clip.x1 = frame_index
        power_clip.x1 = frame_index
        for clip in device_history_clips:
            clip.x1 = frame_index

        title_text.set_text(
            f"Data Day {rollout.episode_index} | Step {frame_index + 1}/{len(timesteps)}"
        )
        if network_converged[frame_index]:
            metrics_text.set_text(
                "Bus V range "
                f"[{bus_voltage_min[frame_index]:.3f}, {bus_voltage_max[frame_index]:.3f}] p.u. | "
                f"Substation {substation_hist[frame_index]:.2f} kW | "
                f"{current_label} {trace.max_line_current[frame_index]:.2f} A | "
                f"Max loading {max_line_loading_ratio[frame_index]:.2f}x"
            )
            metrics_text.set_color("#334155")
        else:
            metrics_text.set_text(
                "Power flow did not converge; failed network values omitted."
            )
            metrics_text.set_color("#b91c1c")
        artists = [
            other_bus_scatter,
            slack_bus_scatter,
            line_collection,
            title_text,
            metrics_text,
        ]
        artists.extend(device_artists.values())
        return artists

    anim = FuncAnimation(
        fig,
        _update,
        frames=sorted(
            set(range(0, len(timesteps), frame_stride)) | {len(timesteps) - 1}
        ),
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
