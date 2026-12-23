"""Draw independently sampled feeder fleets and their shared HV connection."""

from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from sageflex.viz_tools.grid import _build_feeder_layout


def plot_topology(fleet_path, output, *, width_inches=3.25):
    from visualisation.paper_style import STYLE

    output.mkdir(parents=True, exist_ok=True)
    with np.load(files("sageflex.networks").joinpath("cases/ieee8500/network.npz")) as archive:
        a = {k: archive[k] for k in archive.files}
    names = a["bus_names"]
    hv = int(np.flatnonzero(np.char.upper(names) == "HVMV_SUB_HSB")[0])
    model = SimpleNamespace(
        bus_df=pd.DataFrame(
            {"name": names, "load_type": ["S"] + ["PQ"] * (len(names) - 1)}
        ),
        line_df=pd.DataFrame(
            {
                "busA": names[a["line_bus_pairs"][:, 0]],
                "busB": names[a["line_bus_pairs"][:, 1]],
            }
        ),
        transformer_df=pd.DataFrame(
            {
                "busA": names[a["transformer_bus_pairs"][:, 0]],
                "busB": names[a["transformer_bus_pairs"][:, 1]],
            }
        ),
        bus_positions=a["bus_positions"],
        bus_directions=a["bus_directions"],
    )
    primary_phase = a["bus_primary_phase"][a["node_bus"][3:]] - 1
    feeder = SimpleNamespace(
        pf_model=model,
        phase_ids=primary_phase,
        phase_bus_indices=a["node_bus"][3:],
        line_amp_limit=300.0,
        v_min=0.9,
        v_max=1.1,
    )
    with np.load(fleet_path) as fleet:
        all_meters = fleet["local_net_index"].copy()
    feeder_count, agents_per_feeder = all_meters.shape
    meters = all_meters[0]
    counts = [agents_per_feeder // 3 + (index < agents_per_feeder % 3) for index in range(3)]
    types = np.repeat(["battery", "heat_pump", "gen"], counts)
    layout = _build_feeder_layout(feeder, meters, device_types=types)
    positions = layout.bus_positions
    center = (positions.min(0) + positions.max(0)) / 2
    span = max(np.ptp(positions, axis=0))
    bus = (positions - center) / span
    devices = (layout.device_positions - center) / span
    phase = primary_phase[meters]
    pairs = np.concatenate([a["line_bus_pairs"], a["transformer_bus_pairs"]])
    # Source and shared HV buses occur once; copied feeders retain their other edges.
    private_pairs = pairs[~np.any(np.isin(pairs, [0, hv]), axis=1)]
    hv_neighbours = np.unique(pairs[np.any(pairs == hv, axis=1)])
    hv_neighbours = hv_neighbours[(hv_neighbours != hv) & (hv_neighbours != 0)]
    colors = ("#0077cc", "#00a832", "#ed1740")
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(width_inches, width_inches * 0.65), facecolor="white")
    ax = fig.add_axes([0, 0, 0.555, 0.855])
    detail = fig.add_axes([0.606, 0.12, 0.39, 0.60])
    shared = np.array([-0.1, 0.95])
    source = shared + np.array([-0.70, 0])
    layouts = [(np.zeros(2), 1.5, np.pi / 2)]
    # Rotate the entire drawing so the same outer network faces the inset.
    for ring, (count, radius) in enumerate(
        zip([8, 17, 25, 32, 37], [1.9, 3.6, 5.3, 7.0, 8.7])
    ):
        for angle in (
            np.linspace(0, 2 * np.pi, count, endpoint=False)
            + (ring % 2) * 0.09
            + np.pi / 2
        ):
            layouts.append(
                (
                    radius * np.array([np.cos(angle), np.sin(angle)]),
                    1.5,
                    angle + np.pi / 2,
                )
            )
    layouts = layouts[:feeder_count]
    zoom_index = max(range(len(layouts)), key=lambda index: layouts[index][0][0])
    connections = []
    for index, (offset, scale, angle) in enumerate(layouts):
        local_layout = _build_feeder_layout(
            feeder, all_meters[index], device_types=types
        )
        devices = (local_layout.device_positions - center) / span
        phase = primary_phase[all_meters[index]]
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        b = bus @ rotation.T * scale + offset
        d = devices @ rotation.T * scale + offset
        if index == zoom_index:
            zoom_bus = bus @ rotation.T
            zoom_devices = devices @ rotation.T
            zoom_phase = phase.copy()
            zoom_device_bus_indices = local_layout.device_bus_indices.copy()
            bounds = np.vstack([b, d])
            zoom_min = bounds.min(axis=0) - 0.08
            zoom_max = bounds.max(axis=0) + 0.08
        for neighbour in hv_neighbours:
            connections.append([shared, b[neighbour]])
        ax.add_collection(
            LineCollection(
                b[private_pairs],
                colors="#414b56",
                linewidths=0.035,
                alpha=1.0,
                zorder=2,
                rasterized=True,
            )
        )
        for label, marker in [("battery", "o"), ("heat_pump", "s"), ("gen", "^")]:
            for p, color in enumerate(colors):
                selected = (types == label) & (phase == p)
                ax.scatter(
                    *d[selected].T,
                    s=0.024,
                    marker=marker,
                    c=color,
                    linewidths=0,
                    alpha=1.0,
                    zorder=3,
                    rasterized=True,
                )
    ax.add_collection(
        LineCollection(
            connections, colors="#64717e", linewidths=0.12, alpha=0.6, zorder=0
        )
    )
    ax.plot(*np.stack([source, shared]).T, c="#404b56", lw=0.5, zorder=4)
    ax.scatter(
        *source,
        marker="*",
        s=13,
        facecolor="white",
        edgecolor="#233449",
        linewidths=0.6,
        zorder=5,
    )
    ax.scatter(*shared, s=4, c="#233449", zorder=5)
    ax.add_patch(
        Rectangle(
            zoom_min,
            *(zoom_max - zoom_min),
            fill=False,
            edgecolor="#64717e",
            lw=0.45,
            zorder=7,
        )
    )
    detail_pairs = private_pairs
    detail.add_collection(
        LineCollection(
            zoom_bus[detail_pairs],
            colors="#606b77",
            linewidths=0.17,
            zorder=1,
            rasterized=True,
        )
    )
    detail.add_collection(
        LineCollection(
            np.stack([zoom_bus[zoom_device_bus_indices], zoom_devices], axis=1),
            colors="#b2bac2",
            linewidths=0.08,
            zorder=2,
            rasterized=True,
        )
    )
    phase = zoom_phase
    for label, marker in [("battery", "o"), ("heat_pump", "s"), ("gen", "^")]:
        for p, color in enumerate(colors):
            selected = (types == label) & (phase == p)
            detail.scatter(
                *zoom_devices[selected].T,
                s=0.48,
                marker=marker,
                c=color,
                linewidths=0,
                zorder=3,
                rasterized=True,
            )
    detail.autoscale()
    detail.set_aspect("equal")
    detail.axis("off")
    left, right = detail.get_xlim()
    for neighbour in hv_neighbours:
        x, y = zoom_bus[neighbour]
        detail.plot([left, x], [y, y], color="#404b56", lw=0.5, zorder=4)
    detail.set_xlim(left, right)
    detail.text(0.0, 1.04, "To shared HV", transform=detail.transAxes, fontsize=7.6, va="bottom")
    detail.add_patch(
        Rectangle(
            (0, 0),
            1,
            1,
            transform=detail.transAxes,
            fill=False,
            edgecolor="#64717e",
            lw=0.45,
            clip_on=False,
        )
    )
    for y, corner in ((zoom_min[1], 0), (zoom_max[1], 1)):
        fig.add_artist(
            ConnectionPatch(
                xyA=(zoom_max[0], y),
                coordsA=ax.transData,
                xyB=(0, corner),
                coordsB=detail.transAxes,
                color="#64717e",
                lw=0.45,
                zorder=0,
            )
        )
    handles = [
        Line2D([], [], color=c, marker="o", ls="", label="Phase " + p, markersize=4)
        for p, c in zip("ABC", colors)
    ]
    handles += [
        Line2D([], [], color="#555555", marker=m, ls="", label=t, markersize=4)
        for t, m in [("Battery", "o"), ("Heat pump", "s"), ("Generator", "^")]
    ]
    handles = [handles[i] for i in (0, 3, 1, 4, 2, 5)]
    handles.extend([
        Line2D([], [], color="#233449", marker="*", ls="", markerfacecolor="white",
               label="Slack source", markersize=6),
        Line2D([], [], color="#233449", marker="o", ls="", label="Shared HV", markersize=4),
    ])
    fig.legend(
        handles=handles,
        ncol=4, fontsize=7.6, handlelength=1, handletextpad=0.35,
        columnspacing=0.9, labelspacing=0.14, borderaxespad=0, borderpad=0.1,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=False,
    )
    extent = max(np.linalg.norm(offset) for offset, _, _ in layouts) + 1.1
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    ax.axis("off")
    for extension in ("png", "pdf"):
        fig.savefig(
            output / f"ieee8500_{feeder_count}_concentric.{extension}",
            dpi=900 if extension == "pdf" else 360,
            facecolor="white",
        )
    plt.close(fig)
    return output
