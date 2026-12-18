"""Render distribution and coupled-grid animations from recorded rollouts."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from functools import partial
from itertools import zip_longest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

from sageflex.evaluation.rollouts import RolloutTrace
from sageflex.networks.distribution import DistributionNetwork
from sageflex.networks.transmission_distribution import (
    TransmissionDistributionNetwork,
)
from sageflex.viz_tools.animation import (
    DX,
    GREEN,
    INK,
    MUTED,
    ORANGE,
    TX,
    _animate_dispatch,
    _battery,
    _line,
    _text,
    _voltage_panel,
)

VOLTAGE = LinearSegmentedColormap.from_list("voltage", ["#548ac1", "white", "#ce652e"]).with_extremes(
    bad="#c6cdd1"
)
LOADING = LinearSegmentedColormap.from_list("loading", ["#a1b1bc", "#133653"]).with_extremes(bad="#a7adac")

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
    # Coupled traces retain the two physical layers for separate history axes.
    transmission_line_count: int = 0
    transmission_voltage_range: tuple[np.ndarray, np.ndarray] | None = None
    distribution_voltage_range: tuple[np.ndarray, np.ndarray] | None = None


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
        transmission_line_count=loading[0].shape[1],
        transmission_voltage_range=(voltage_min[0], voltage_max[0]),
        distribution_voltage_range=(
            finite_extreme(voltage_min[1:], minimum=True),
            finite_extreme(voltage_max[1:]),
        ),
    )


def _prepare_display_positions(layout: GridLayout) -> tuple[np.ndarray, np.ndarray]:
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

    return bus_positions, device_positions


# Fixed drawing coordinates apply only to the standard IEEE13 connectivity.
_IEEE13 = {
    "650": (125, 390),
    "632": (290, 390),
    "633": (474, 223),
    "634": (673, 223),
    "645": (474, 315),
    "646": (673, 315),
    "671": (474, 480),
    "680": (673, 390),
    "684": (673, 480),
    "611": (844, 422),
    "652": (844, 538),
    "692": (673, 628),
    "675": (844, 628),
}
_ROUTES = {
    ("650", "632"): [],
    ("632", "633"): [(378, 302), (378, 245), (400, 223)],
    ("632", "645"): [(347, 390), (422, 315)],
    ("645", "646"): [],
    ("632", "671"): [(380, 480)],
    ("671", "680"): [(564, 390)],
    ("671", "684"): [],
    ("684", "611"): [(731, 422)],
    ("684", "652"): [(731, 538)],
    ("671", "692"): [(560, 566), (560, 605), (583, 628)],
    ("692", "675"): [],
}


def _uses_schematic(layout, kinds):
    names = layout.bus_names
    if len(names) != 13 or set(names) != set(_IEEE13) or set(kinds) - {"battery", "solar", "demand"}:
        return False
    lines = {frozenset((names[u], names[v])) for u, v in layout.line_bus_pairs}
    meters = [names[k] for k in layout.device_bus_indices[kinds == "battery"]]
    return (
        lines == {frozenset(pair) for pair in _ROUTES}
        and {frozenset((names[u], names[v])) for u, v in layout.transformer_bus_pairs}
        == {frozenset(("633", "634"))}
        and bool(meters)
        and set(meters) <= {"632", "633", "634", "680", "671", "652", "692", "675"}
        and all(meters.count(k) <= 2 for k in meters)
    )


def _network_positions(ax, layout, devices, scale):
    """Fit the actual grid coordinates into one area per network layer."""
    buses, ports = _prepare_display_positions(layout)
    names = layout.bus_names
    n = len(names)
    xy = np.vstack((buses, ports))

    def place(indices, x, y, w, h):
        points = xy[indices]
        fraction = (points - points.min(axis=0)) / np.maximum(np.ptp(points, axis=0), 1e-7)
        xy[indices] = [x, y + h] + fraction * [w, -h]

    if scale is None:
        place([*range(n), *(n + devices)], 62, 211, 787, 355)
        _text(ax, 48, 170, "Distribution network", 22, bold=True)
        _text(
            ax,
            863,
            170,
            f"{n} buses   ·   {len(layout.line_bus_pairs)} lines",
            19,
            MUTED,
            align="right",
        )
    else:
        _text(ax, 48, 170, "Transmission network", 21, bold=True)
        _text(
            ax,
            863,
            170,
            f"Distribution network scaling ×{scale}",
            18,
            MUTED,
            align="right",
        )
        tx = [i for i, name in enumerate(names) if ":" not in name]
        place(tx, 68, 202, 771, 112)
        ties = sorted(
            ((u, v) for u, v in layout.transformer_bus_pairs if u in tx and v not in tx),
            key=lambda pair: buses[pair[1], 0],
        )
        width = 840 / len(ties)
        for col, (u, v) in enumerate(ties):
            stem = names[v].split(":")[0]
            members = [j for j, name in enumerate(names) if name.startswith(stem + ":")]
            owned = [n + k for k in devices if layout.device_bus_indices[k] in members]
            left = 38 + col * width
            place(members + owned, left + 22, 431, width - 44, 145)
            center = left + width / 2
            ax.add_patch(Rectangle((left + 5, 351), width - 10, 59, ec="none", fc="white", zorder=2))
            label = "Distribution network " + stem.removeprefix("feeder_")
            _text(
                ax,
                center,
                375,
                label,
                min(19, (width - 12) / (0.58 * len(label))),
                align="center",
                bold=True,
            )
            _text(
                ax,
                center,
                399,
                "Bus " + names[u].removeprefix("T"),
                18,
                MUTED,
                align="center",
            )
    for u, v in layout.transformer_bus_pairs:
        tie = (":" in names[u]) != (":" in names[v])
        _line(ax, xy[[u, v]], dashed=tie)
    for i in devices:
        _line(ax, xy[[layout.device_bus_indices[i], n + i]], width=1.1, dashed=True)
    return xy[:n], xy[n:], [xy[[u, v]] for u, v in layout.line_bus_pairs]


def _schematic(ax, layout, devices):
    names = layout.bus_names
    buses = np.array([_IEEE13[name] for name in names])
    ports = np.zeros_like(layout.device_positions)
    segments = []
    for u, v in layout.line_bus_pairs:
        a, b = names[u], names[v]
        if (a, b) not in _ROUTES:
            a, b = b, a
        segments.append([_IEEE13[a], *_ROUTES[a, b], _IEEE13[b]])
    _line(ax, [(474, 223), (673, 223)], INK)
    for x in (565, 581):
        ax.add_patch(Circle((x, 223), 13, fc="white", ec=MUTED, lw=1.4, zorder=2))
    ax.add_patch(Circle((65, 390), 21, fc="white", ec=INK, lw=1.5))
    x = np.linspace(-13, 13, 26)
    _line(ax, np.column_stack([65 + x, 390 + 7 * np.sin(x * np.pi / 13)]), INK, 2)
    _line(ax, [(86, 390), (125, 390)], INK, 2)
    for i, name in enumerate(names):
        battery = devices[layout.device_bus_indices[devices] == i]
        if not len(battery):
            continue
        x, y = buses[i]
        right = name == "680"
        bx = x + (95 if right else -26 if name == "671" else 0)
        by = y + (
            -60
            if name in ("632", "633", "634", "652")
            else (0 if len(battery) == 1 else -62)
            if right
            else 60
        )
        if len(battery) == 1:
            ports[battery[0]] = bx, by
            _line(ax, [(x, y), (bx, by)], dashed=True)
        else:
            mid = by + 30 if right else (y + by) / 2
            _line(ax, [(x, y), (bx, y), (bx, mid)], dashed=True)
            _line(
                ax,
                [(bx - 29, by), (bx - 29, mid), (bx + 29, mid), (bx + 29, by)],
                dashed=True,
            )
            ports[battery] = [(bx - 29, by), (bx + 29, by)]
    _text(ax, 48, 180, "Battery operation", 22, bold=True)
    return buses, ports, segments


def _grid(env, layout, trace, ratios, schematic, show_bus_labels, show_device_labels, ax):
    kinds = np.asarray(env.device_types_list)
    devices = np.flatnonzero(np.isin(kinds, ["battery", "gen", "heat_pump"]))
    coupled = trace.transmission_line_count > 0
    scale = None
    if coupled:
        scale = ", ".join(f"{v:g}" for v in np.unique(env.network.transmission.distribution_power_scale))
    buses, ports, segments = (
        _schematic(ax, layout, devices) if schematic else _network_positions(ax, layout, devices, scale)
    )
    lines = LineCollection(segments, zorder=1, capstyle="round")
    ax.add_collection(lines)
    slack = np.isin(np.arange(len(buses)), layout.slack_bus_indices)
    radius = 11 if schematic else 6.2 if coupled else 3.5
    nodes = []
    for mask, symbol in [(slack, "s"), (~slack, "o")]:
        nodes.append(
            (
                mask,
                ax.scatter(
                    *buses[mask].T,
                    s=(1.44 * radius) ** 2,
                    marker=symbol,
                    ec=INK,
                    lw=1.3 if schematic else 0.8,
                    zorder=3,
                ),
            )
        )
    if show_bus_labels:
        for name, (x, y) in zip(layout.bus_names, buses, strict=True):
            below = schematic and name in (
                "650",
                "632",
                "633",
                "634",
                "645",
                "646",
                "684",
                "680",
                "652",
            )
            _text(
                ax,
                x - (37 if name == "652" else 13 if name == "671" else 0),
                y + (-18 if name == "652" else 42 if below else -23 if schematic else -9),
                name,
                21 if schematic else 13,
                align="center",
            )
    if show_device_labels:
        for k in devices:
            x, y = ports[k]
            _text(ax, x, y - 15, str(env.device_display_names[k]), 13, align="center")
    # A large generator should not make a smaller battery look idle.
    peak_power = np.max(np.abs(trace.device_net_loads), axis=1, keepdims=True)
    power = trace.device_net_loads / np.maximum(peak_power, 1e-8)
    battery_icons = []
    symbols = []
    if set(kinds) & {"gen", "heat_pump"}:
        for kind, marker, color in [
            ("battery", "s", GREEN),
            ("heat_pump", "D", "#91579b"),
            ("gen", "^", "#806127"),
        ]:
            idx = np.flatnonzero(kinds == kind)
            if not idx.size:
                continue
            points = ax.scatter(
                *ports[idx].T,
                marker=marker,
                s=88 if coupled else 29,
                ec=color,
                lw=0.9,
                zorder=4,
            )
            symbols.append((kind, idx, points, color))
        for x, kind, label, marker, col in [
            (59, "battery", "Charging", "s", GREEN),
            (232, "battery", "Discharging", "s", ORANGE),
            (446, "heat_pump", "Heat pumps", "D", "#91579b"),
            (683, "gen", "Generators", "^", "#806127"),
        ]:
            if kind in kinds:
                ax.scatter(x, 623, marker=marker, c=col, s=93)
                _text(
                    ax,
                    x + 18,
                    630,
                    label if kind == "battery" else f"{label} ({sum(kinds == kind)})",
                    18,
                )
    elif len(devices):
        battery_icons = [(k, _battery(ax, *ports[k], 1 if schematic else 0.7)) for k in devices]
        for i, (v, label) in enumerate([(1, "Charging"), (-1, "Discharging"), (0, "Near zero")]):
            x, y = (66, 217 + 42 * i) if schematic else (80 + 274 * i, 622)
            _battery(ax, x, y, 0.84)(v)
            _text(ax, x + 38, y + 7, label, 20)
    if schematic:
        _text(ax, 48, 565, "Line maxima", 22, bold=True)
        _line(ax, [(48, 582), (310, 582)])
        _text(ax, 48, 614, "Loading", 21)
        _text(ax, 48, 656, "Current", 21)
        load = _text(ax, 308, 614, "", 21, align="right")
        current = _text(ax, 308, 656, "", 21, align="right")
    else:
        _line(ax, [(48, 659), (864, 659)])
        _text(ax, 48, 698, "Line maxima", 21, bold=True)
        current = _text(ax, 260, 698, "", 21)
        load = _text(ax, 583, 698, "", 21)
    _line(ax, [(48, 732), (865, 732)])
    _text(ax, 48, 772, "Node voltage (p.u.)", 21, bold=True)
    _text(ax, 491, 772, "Line loading", 21, bold=True)
    for i, t in enumerate([0.0, 0.5, 1.0]):
        x = 61 + 122 * i
        ax.add_patch(Circle((x, 810), 11, fc=VOLTAGE(t), ec=INK, lw=1.1))
        _text(ax, x + 22, 817, f"{0.9 + 0.2 * t:.2f}", 20)
        x = 493 + 125 * i
        _line(ax, [(x, 810), (x + 36, 810)], LOADING(t**0.7), 1.8 + 3.8 * t)
        _text(ax, x + 51, 817, f"{100 * t:.0f}%", 20)

    def update(i):
        for mask, artist in nodes:
            artist.set_facecolors(VOLTAGE((trace.bus_voltages[i, mask] - 0.9) / 0.2))
        ratio = ratios[i]
        lines.set_color(LOADING(ratio**0.7))
        lines.set_linewidths(0.72 * (1.8 + 3.8 * np.nan_to_num(ratio)))
        for k, icon in battery_icons:
            icon(power[k, i])
        for kind, idx, points, color in symbols:
            values = power[idx, i]
            fill = np.where(
                abs(values) < 0.015,
                "#f0f2f2",
                np.where(values < 0, ORANGE, GREEN) if kind == "battery" else color,
            )
            points.set_facecolor(fill)
            if kind == "battery":
                points.set_edgecolor(np.where(abs(values) < 0.015, MUTED, fill))
        amps = trace.max_line_current[i]
        peak = np.max(ratio[np.isfinite(ratio)], initial=-np.inf) * 100
        current.set_text(
            ("" if schematic else "Current   ") + (f"{amps:.1f} A" if np.isfinite(amps) else "—")
        )
        reading = f"{peak:.1f}%" if 99 <= peak < 100 else f"{peak:.0f}%"
        load.set_text(("" if schematic else "Loading   ") + (reading if np.isfinite(peak) else "—"))

    return update


def animate_rollout_grid(
    env,
    rollout: RolloutTrace,
    save_path: str | Path | None = None,
    fps: int = 4,
    dpi: int = 140,
    interval: int | None = None,
    show: bool = True,
    show_bus_labels: bool | None = None,
    show_device_labels: bool = False,
    frame_stride: int = 1,
    title: str = "Policy dispatch",
    peak_hours: tuple[float, float] | None = None,
) -> FuncAnimation:
    """
    Animate physical distribution or coupled-grid state over a rollout.

    Compute the layout and draw static plot elements once. At each frame,
    update only the elements that show time-dependent values.
    ``frame_stride`` skips display frames, not simulation steps. Transmission
    lines use their configured current or apparent-power loading limits.
    Coupled systems show voltage ranges and peak loading for each layer.
    By default, bus labels appear on networks with at most 30 buses.
    """
    layout = build_grid_layout(env)
    trace = build_network_trace(env, rollout)
    if show_bus_labels is None:
        show_bus_labels = len(layout.bus_names) <= 30
    kinds = np.asarray(env.device_types_list)
    right = []
    schematic = _uses_schematic(layout, kinds)
    ratios = trace.line_loading_ratios
    if ratios is None:
        ratios = np.max(trace.line_currents, axis=2) / np.maximum(layout.line_current_limits, 1e-6)
    draw_map = partial(
        _grid,
        env,
        layout,
        trace,
        ratios,
        schematic,
        show_bus_labels,
        show_device_labels,
    )

    def peak(values):
        peaks = np.fmax.reduce(values, axis=1, initial=np.nan)
        return peaks * 100

    split = trace.transmission_line_count
    if split:
        heading = "Dispatch across transmission and distribution"
        networks = env.network.distributions
        network = (
            f"{env.network.transmission.case_name.capitalize()} and {len(networks)} distribution networks"
        )
        if all(d.feeder.network_name == "ieee13" for d in networks):
            network = network.replace("distribution networks", "IEEE 13-bus distribution networks")

        right.append(
            _voltage_panel(
                "Node voltage range (Tx)",
                trace.transmission_voltage_range,
                TX,
                layout.voltage_bounds[0][1:],
            )
        )
        # The extrema can belong to different networks at each step.
        # A shared limit is meaningful only when every network agrees.
        dx_bounds = {tuple(bound[1:]) for bound in layout.voltage_bounds[1:]}
        right.append(
            _voltage_panel(
                "Node voltage range (Dx)",
                trace.distribution_voltage_range,
                DX,
                next(iter(dx_bounds)) if len(dx_bounds) == 1 else (),
            )
        )
        loading = [
            (peak(ratios[:, :split]), TX, "Tx "),
            (peak(ratios[:, split:]), DX, "Dx "),
        ]
    else:
        heading = (
            "Battery dispatch on the IEEE 13-bus distribution network"
            if schematic
            else "Distribution network dispatch"
        )
        network = "" if schematic else env.network.feeder.network_name.upper()
        if network == "IEEE123":
            heading = "Dispatch on the IEEE 123-bus distribution network"
        right.append(
            _voltage_panel(
                "Node voltage range",
                (trace.phase_voltage_min, trace.phase_voltage_max),
                "#515d72",
                layout.voltage_bounds[0][1:],
            )
        )
        loading = [(peak(ratios), ORANGE, "")]
    top = 10 * np.ceil(np.fmax.reduce(ratios.ravel(), initial=1.1) * 10)
    right.append(
        (
            "Peak line loading",
            loading,
            "%",
            (0, top),
            {"ticks": [0, 50, 100], "limits": [100]},
        )
    )
    return _animate_dispatch(
        env,
        rollout,
        draw_map,
        right,
        heading=heading,
        network=network,
        title=title,
        peak_hours=peak_hours,
        save_path=save_path,
        fps=fps,
        frame_stride=frame_stride,
        dpi=dpi,
        show=show,
        interval=interval,
    )
