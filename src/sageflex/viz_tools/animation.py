"""Animate recorded dispatch without running the environment again."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import get_font_names
from matplotlib.patches import Circle, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox, TransformedBbox
from PIL import Image

from sageflex.evaluation.rollouts import RolloutTrace
from sageflex.networks.copper_plate import CopperPlateNetwork
from sageflex.networks.distribution import DistributionNetwork
from sageflex.networks.transmission_distribution import TransmissionDistributionNetwork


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


# Design coordinates are hundredths of an inch. Matplotlib scales the entire
# figure, including topology markers and text, with the requested export dpi.
INK = "#192229"
MUTED = "#49555a"
BLUE = "#204c78"
GREEN = "#00796c"
ORANGE = "#b6511b"
PURPLE = "#704979"
TX = "#8e4529"
DX = "#256989"
GRID = "#dce1e3"
SANS = "Arial" if "Arial" in get_font_names() else "DejaVu Sans"
SERIF = "Times New Roman" if "Times New Roman" in get_font_names() else "DejaVu Serif"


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


def _save_animation(anim: FuncAnimation, save_path: Path, fps: int, dpi: int) -> None:
    suffix = save_path.suffix.lower()
    if suffix == ".gif":
        writer = _FixedPalettePillowWriter(fps=fps)
    elif suffix in {".mp4", ".m4v"}:
        writer = FFMpegWriter(fps=fps)
    else:
        raise ValueError(f"Animation output must end with `.gif`, `.mp4`, or `.m4v` (got {save_path}).")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(save_path), writer=writer, dpi=dpi)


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


def _text(ax, x, y, label, size=20, color=INK, *, bold=False, align="left", family=SANS):
    return ax.text(
        x,
        y,
        label,
        ha=align,
        va="baseline",
        fontsize=size * 0.72,
        fontfamily=family,
        fontweight="bold" if bold else "normal",
        color=color,
        zorder=8,
    )


def _line(ax, points, color="#879aa7", width=1.5, dashed=False):
    return ax.plot(
        *np.array(points).T,
        color=color,
        lw=width * 0.72,
        linestyle=(0, (3, 3)) if dashed else "-",
        zorder=1,
    )[0]


def _clock(hours):
    minute = round(60 * hours)
    return f"{minute // 60:02d}:{minute % 60:02d}"


def _power_limits(series, limits=()):
    low = min(0, *limits, float(np.nanmin(series)))
    high = max(0, *limits, float(np.nanmax(series)))
    span = max(high - low, 0.1)
    step = 10 ** np.floor(np.log10(span))
    step *= 0.25 if span / step < 2.1 else 0.5 if span / step <= 5 else 1
    return np.floor(low / step) * step, np.ceil(high / step) * step if low != high else step


def _history(
    fig,
    page,
    box,
    hours,
    title,
    curves,
    unit,
    bounds,
    *,
    limits=(),
    ticks=None,
    end_state=False,
    times=False,
    shade=(),
):
    """Keep the full day faint and reveal its measured prefix with a moving clip."""
    left, x, right, y, bottom = box
    height = page.get_ylim()[0]
    axis = fig.add_axes([x / 1440, 1 - bottom / height, (right - x) / 1440, (bottom - y) / height])
    duration = hours[-1]
    time = hours[1:] if end_state else hours[:-1]
    lo, hi = bounds
    axis.set_xlim(0, duration)
    axis.set_ylim(lo, hi)
    axis.set_xticks(np.linspace(0, duration, 5))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda t, _: _clock(t)))
    axis.set_yticks(ticks if ticks is not None else [lo, 0 if lo < 0 < hi else (lo + hi) / 2, hi])
    axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}" if unit == "p.u." else f"{v:g}"))
    axis.tick_params(length=0, labelsize=11.3, pad=5, colors=MUTED, labelbottom=times)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontfamily(SANS)
    axis.spines[["top", "right"]].set_visible(False)
    for edge in ("left", "bottom"):
        axis.spines[edge].set_color("#899497")
    axis.grid(axis="x", ls=(0, (3, 4)), color=GRID, lw=0.7)
    axis.grid(axis="y", color=GRID, lw=0.7)
    for start, stop in shade:
        axis.axvspan(start, stop, color="#fcf1e1", lw=0)
    for limit in limits:
        axis.axhline(limit, ls=(0, (5, 4)), color="#bb6a4d", lw=1)
    voltage = unit == "p.u."
    price = unit == "p/kWh"
    _text(page, left, y - 23, title, 20 if voltage or price else 21, bold=True)
    highlighted = []
    markers = []
    readouts = []
    if voltage:
        low, high = (curve[0] for curve in curves)
        axis.fill_between(time, low, high, color=curves[0][1], alpha=0.09)
        highlighted.append(axis.fill_between(time, low, high, color=curves[0][1], alpha=0.12))
    for j, (values, color, prefix) in enumerate(curves):
        if price:
            axis.stairs(values, hours, baseline=None, color=color, lw=1.8)
        else:
            axis.plot(time, values, color=color, alpha=0.36, lw=1.4)
            highlighted.append(axis.plot(time, values, color=color, lw=1.9, label=prefix or title)[0])
        markers.append(axis.plot([], [], "o", color=color, mec="white", ms=7, clip_on=False, zorder=6)[0])
        if not voltage or j == 0:
            offset = 0 if voltage or len(curves) == 1 or j else 142 if price else 111
            readouts.append(
                _text(
                    page,
                    right - offset,
                    y - 23,
                    "",
                    18 if len(curves) > 1 else 21,
                    color if prefix else INK,
                    align="right",
                    bold=bool(prefix),
                )
            )
    clip = _history_clip(axis, highlighted)
    cursor = axis.axvline(0, color=INK, lw=0.85)

    def update(i):
        clip.x1 = time[i]
        cursor.set_xdata([time[i]] * 2)
        for mark, (values, _, _) in zip(markers, curves, strict=True):
            mark.set_data([time[i]], [values[i]])
        if voltage:
            readouts[0].set_text(f"{low[i]:.3f}–{high[i]:.3f} p.u." if np.isfinite(low[i]) else "—")
            return
        for readout, (values, _, prefix) in zip(readouts, curves, strict=True):
            value = values[i]
            if not np.isfinite(value):
                reading = "—"
            elif not unit:
                reading = f"{value:.3g}"
            elif price:
                reading = f"{value:.1f}"
            elif unit == "%":
                reading = (
                    f"{value:.1f}%"
                    if 99 <= value < 100 and title == "Peak line loading"
                    else f"{value:.0f}%"
                )
            else:
                reading = f"{value:.2f} °C" if unit == "°C" else f"{value:.1f} kW"
            readout.set_text(prefix + reading)

    return update


def _battery(ax, x, y, scale=1):
    w, h = 38 * scale, 26 * scale
    body = Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white", lw=1.6, zorder=4)
    tip = Rectangle((x + w / 2, y - h * 0.2), 4 * scale, h * 0.4, zorder=4)
    ax.add_patch(body)
    ax.add_patch(tip)
    arrow = ax.plot([], [], lw=1.7, zorder=5)[0]

    def update(p):
        direction = 1 if p > 0.015 else -1 if p < -0.015 else 0
        color = GREEN if direction == 1 else ORANGE if direction == -1 else "#7c868c"
        body.set_edgecolor(color)
        tip.set_facecolor(color)
        arrow.set_color(color)
        if direction:
            arrow.set_data(
                x + scale * np.array([0, 0, -6, 0, 6]),
                y + direction * scale * np.array([-8, 8, 2, 8, 2]),
            )
        else:
            arrow.set_data([x - 6 * scale, x + 6 * scale], [y, y])

    return update


def _homes(env, power, net, row_height, extra, ax):
    """Draw every device on its owner's branch of a single shared PCC."""
    owners = np.asarray(env.device_to_agent)
    agents = env.agents
    kinds = env.device_types_list
    count = len(agents)
    columns = min(3, count)
    peak = np.maximum(np.abs(power).max(axis=0), 1e-8)
    _text(ax, 49, 176, "Device power (kW)", 22, bold=True)
    _text(ax, 863, 176, "Import  +     /     Export  −", 19, MUTED, align="right")
    ax.add_patch(Circle((456, 168), 18, fc="white", ec=INK, lw=1.5))
    x = np.linspace(-12, 12, 25)
    _line(ax, np.column_stack([456 + x, 168 + 6 * np.sin(x * np.pi / 12)]), INK, 2)
    _line(ax, [(456, 186), (456, 225)], INK, 2)
    ax.add_patch(Circle((456, 225), 9, fc="white", ec=INK, lw=1.6, zorder=4))
    _text(ax, 474, 214, "Shared PCC", 19, bold=True)
    names = {
        "battery": "Battery",
        "gen": "Generator",
        "solar": "Solar PV",
        "demand": "Load",
        "heat_pump": "Heat pump",
    }
    flows = [(ax.plot(456, 204, "v", ms=8, zorder=5)[0], net.sum(axis=1))]
    rows = []
    batteries = []
    for i, agent in enumerate(agents):
        w = 831 / columns - 17
        left = 49 + (w + 17) * (i % columns)
        top = 264 + (i // columns) * row_height
        h = row_height - 60
        cx = left + w / 2
        flows.append((ax.plot(cx, top - 19, "v", ms=8, zorder=5)[0], net[:, i]))
        _line(
            ax,
            [(456, 225), (cx, 225), (cx, top)]
            if i < columns
            else [(456, 225), (35, 225), (35, top - 39), (cx, top - 39), (cx, top)],
            "#657782",
            1.8,
        )
        ax.add_patch(Rectangle((left, top), w, h, fc="#fbfdff", ec="#91a4b4", lw=1.1, zorder=0))
        label = str(agent).removeprefix("agent_home_")
        if len(label) == 1:
            label = "Home " + label
        _text(
            ax,
            cx,
            top + 34,
            label.replace("_", " ")[:19],
            20,
            bold=True,
            align="center",
        )
        devices = np.flatnonzero(owners == i)
        step = (h - 91) / max(len(devices), 1)
        _line(
            ax,
            [
                (cx, top),
                (cx, top + 10),
                (left + 16, top + 10),
                (left + 16, top + 46 + step * (len(devices) - 0.5)),
            ],
        )
        for j, k in enumerate(devices):
            y = top + 46 + step * (j + 0.5)
            x = left + 49
            _line(ax, [(left + 16, y), (x - 15, y)])
            kind = kinds[k]
            if kind == "battery":
                _battery_update = _battery(ax, x, y, 0.78)
                batteries.append((_battery_update, power[:, k] / peak[k]))
            else:
                color = {"heat_pump": PURPLE, "gen": "#806127", "solar": "#99650d"}.get(kind, "#38546b")
                if kind == "solar":
                    ax.add_patch(
                        Polygon(
                            [
                                (x - 10, y - 10),
                                (x + 10, y - 10),
                                (x + 15, y + 9),
                                (x - 15, y + 9),
                            ],
                            fc="#fff7e0",
                            ec=color,
                        )
                    )
                    for dx in (-4, 4):
                        _line(ax, [(x + dx, y - 10), (x + dx, y + 9)], color)
                    _line(ax, [(x - 13, y), (x + 13, y)], color)
                else:
                    ax.add_patch(Circle((x, y), 14, fc="white", ec=color, lw=1.3))
                    if kind == "heat_pump":
                        for angle in np.arange(4) * np.pi / 2:
                            ax.add_patch(
                                Circle(
                                    (x + 6 * np.cos(angle), y + 6 * np.sin(angle)),
                                    4,
                                    color=color,
                                )
                            )
                    else:
                        _text(
                            ax,
                            x,
                            y + 6,
                            "G" if kind == "gen" else "×",
                            19,
                            color,
                            bold=True,
                            align="center",
                        )
            _text(ax, left + 78, y + 6, names.get(kind, kind), 18)
            rows.append((_text(ax, left + w - 13, y + 6, "", 18, align="right"), power[:, k]))
        _line(ax, [(left + 16, top + h - 40), (left + w - 16, top + h - 40)])
        _text(ax, left + 17, top + h - 15, "Total net power", 18, bold=True)
        rows.append(
            (
                _text(ax, left + w - 13, top + h - 15, "", 19, bold=True, align="right"),
                net[:, i],
            )
        )
    y = 648 + extra - max(0, 24 * count - 132)
    _text(ax, 48, y - 30, "Total net power by home", 22, bold=True)
    for x, color, label in [
        (490, ORANGE, "Export"),
        (606, "#e6eaec", "Zero"),
        (709, GREEN, "Import"),
    ]:
        ax.add_patch(Rectangle((x, y - 46), 18, 17, color=color))
        _text(ax, x + 27, y - 31, label, 18)
    height = min(42, max(24, 132 / count))
    cmap = LinearSegmentedColormap.from_list("net", [ORANGE, "#eff1f1", GREEN])
    colors = cmap(0.5 + 0.5 * np.sign(net) * np.sqrt(np.abs(net) / max(0.01, np.abs(net).max())))
    width = 679 / len(net)
    for i, agent in enumerate(agents):
        yy = y + i * height
        _text(
            ax,
            49,
            yy + height / 2 + 5,
            "Home " + str(agent).removeprefix("agent_home_")
            if len(str(agent)) == 1 or str(agent).startswith("agent_home_")
            else str(agent)[:14],
            17,
        )
        ax.imshow(
            colors[None, :, i, :],
            extent=(182, 861, yy + height - 3, yy),
            aspect="auto",
            interpolation="nearest",
        )
    cursor = Rectangle((182, y - 4), width, count * height + 5, fill=False, ec=INK, lw=1.3)
    ax.add_patch(cursor)
    for t in range(5):
        _text(
            ax,
            182 + 679 * t / 4,
            y + height * count + 27,
            _clock(t * env.dt * len(net) / 4),
            17,
            MUTED,
            align="center",
        )

    def update(i):
        for icon, values in batteries:
            icon(values[i])
        for arrow, values in flows:
            arrow.set_visible(abs(values[i]) >= 0.05)
            arrow.set_marker("v" if values[i] > 0 else "^")
            arrow.set_color(GREEN if values[i] > 0 else ORANGE)
        for artist, values in rows:
            v = values[i]
            artist.set_text(f"{v:.1f}" if abs(v) >= 0.05 else "0.0")
            artist.set_color(ORANGE if v < -0.05 else GREEN if v > 0.05 else INK)
        cursor.set_x(182 + i * width)

    return update


def _panel(label, values, color, unit, bounds, **opts):
    return (label, [(values, color, "")], unit, bounds, opts)


def _voltage_panel(label, span, color, limits=()):
    low, high = span
    a, b = limits or (0.9, 1.1)
    domain = (
        min(0.92, a - 0.01, np.fmin.reduce(low, initial=0.92) - 0.009),
        max(1.09, b + 0.01, np.fmax.reduce(high, initial=1.09) + 0.009),
    )
    return (
        label,
        [(low, color, ""), (high, color, "")],
        "p.u.",
        domain,
        {"ticks": [a, 1, b], "limits": limits},
    )


def _ownership_topology(env):
    """Connect each device to its owner when electrical coordinates are unavailable."""
    count = len(env.agents)
    agent_x = (np.arange(count) + 0.5) / count
    positions = [[0.5, 1.0], *[[x, 0.5] for x in agent_x]]
    edges = [(0, index + 1) for index in range(count)]
    labels = ["Agent grouping", *env.agents]
    device_nodes = []
    if hasattr(env, "device_to_agent"):
        for index, x in enumerate(agent_x):
            devices = np.flatnonzero(np.asarray(env.device_to_agent) == index)
            offsets = ((np.arange(len(devices)) + 0.5) / max(len(devices), 1) - 0.5) / count
            for offset, device in zip(offsets, devices, strict=True):
                device_nodes.append((device, len(positions)))
                edges.append((index + 1, len(positions)))
                positions.append([x + offset, 0.0])
                labels.append(env.device_types_list[device].replace("_", " ").title())
    return AnimationTopology(
        np.asarray(positions),
        tuple(edges),
        tuple(range(1, count + 1)),
        tuple(labels),
        tuple(node for _, node in sorted(device_nodes)),
    )


def _custom_map(topology, tel, signals, page):
    """Draw the supplied topology or the agent ownership tree."""
    power = tel.get("agent_net_load_kW")
    points = np.asarray(topology.positions, dtype=float)
    span = np.ptp(points, axis=0)
    scale = min(np.array([690, 440]) / np.where(span > 0, span, 1e-10))
    positions = (points - points.min(axis=0) - span / 2) * [scale, -scale] + [456, 472]
    for first, second in topology.edges:
        _line(page, positions[[first, second]])
    page.scatter(*positions.T, s=72, color="#bac5cc", zorder=2)
    for (x, y), label in zip(positions, topology.labels, strict=True):
        if label:
            _text(page, x, y - 30, label, 19, align="center")
    anchors = positions[np.asarray(topology.agent_nodes)]
    meters = anchors.copy()
    # Offsets separate agents connected to the same physical node.
    for node in set(topology.agent_nodes):
        indices = np.flatnonzero(np.asarray(topology.agent_nodes) == node)
        if len(indices) > 1:
            angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
            meters[indices] += np.column_stack((np.cos(angles), np.sin(angles))) * 20
    page.add_collection(
        LineCollection(np.stack((anchors, meters), axis=1), colors=MUTED, linestyles="dotted")
    )
    series = [(page.scatter(*meters.T, s=182, ec=INK, zorder=4), signals)]
    if power is not None and topology.device_nodes and "device_net_load_kW" in tel:
        coords = positions[np.asarray(topology.device_nodes)]
        series.append(
            (
                page.scatter(*coords.T, marker="s", s=130, ec=INK, zorder=4),
                np.asarray(tel["device_net_load_kW"]),
            )
        )
    magnitude = max(1e-6, *(np.abs(values).max() for _, values in series))
    cmap = LinearSegmentedColormap.from_list("dispatch", [ORANGE, "white", GREEN])
    _text(page, 48, 175, "Net power (kW)" if power is not None else "Agent reward", 22, bold=True)
    for index, value in enumerate((-magnitude, 0, magnitude)):
        x = 145 + 265 * index
        page.scatter(x, 785, color=cmap(0.5 * index), ec=INK, s=142)
        _text(page, x + 24, 792, f"{value:.3g}", 19)

    def update(i):
        for artist, values in series:
            artist.set_facecolors(cmap(0.5 + 0.5 * values[i] / magnitude))

    return update


def _custom_panels(env, rollout, signals):
    tel = rollout.telemetry
    power = tel.get("agent_net_load_kW")
    totals = signals.sum(axis=1)
    title = "Total net power" if power is not None else "Total reward"
    right = [_panel(title, totals, BLUE, "kW" if power is not None else "", _power_limits(totals))]
    converged = tel.get("network_solver_converged", np.ones(rollout.num_steps, bool))
    if {"transmission_constraint_voltage_min_pu", "transmission_constraint_voltage_max_pu"} <= tel.keys():
        valid = tel.get("transmission_solver_converged", converged)
        tx = [
            np.where(valid, tel[f"transmission_constraint_voltage_{bound}_pu"], np.nan)
            for bound in ("min", "max")
        ]
        right.append(_voltage_panel("Node voltage range (Tx)", tx, TX))
    if {"feeder_voltage_min_pu", "feeder_voltage_max_pu", "feeder_converged"} <= tel.keys():
        valid = tel["feeder_converged"]
        dx = [
            op.reduce(np.where(valid, tel[f"feeder_voltage_{bound}_pu"], np.nan), axis=1)
            for op, bound in ((np.fmin, "min"), (np.fmax, "max"))
        ]
        right.append(_voltage_panel("Node voltage range (Dx)", dx, DX))
    elif isinstance(getattr(env, "network", None), DistributionNetwork) and all(
        f"v_{bound}_{phase}_pu" in tel for bound in ("min", "max") for phase in "ABC"
    ):
        valid = tel.get("distribution_power_flow_converged", converged)
        dx = [
            np.where(valid, op.reduce([tel[f"v_{bound}_{phase}_pu"] for phase in "ABC"]), np.nan)
            for op, bound in ((np.fmin, "min"), (np.fmax, "max"))
        ]
        right.append(_voltage_panel("Node voltage range", dx, DX))
    if power is None:
        constraints = rollout.time_steps.constraints
        violations = dict(constraints.normalised_global_violations)
        for name, values in constraints.normalised_agent_violations.items():
            violations[f"Mean {name}"] = np.mean(values, axis=1)
        for name, values in violations.items():
            right.append(
                _panel(f"Violation ({name})", np.asarray(values), ORANGE, "", _power_limits(values))
            )
    return right


def _device_panels(env, rollout, peak_hours):
    """Compute per-interval powers and end-of-interval states for installed devices."""
    tel = rollout.telemetry
    kinds = np.asarray(getattr(env, "device_types_list", ()), dtype=str)
    power = tel.get("device_net_load_kW")
    right, bottom = [], []
    shade = [] if peak_hours is None else [peak_hours]
    if {"import_price_GBP_per_kWh", "export_price_GBP_per_kWh"} <= tel.keys():
        prices = [
            100 * np.asarray(tel[name + "_price_GBP_per_kWh"]).reshape(rollout.num_steps, -1)
            for name in ("import", "export")
        ]
        shared = all(np.allclose(p, p[:, :1]) for p in prices)
        buy, sell = [p.mean(axis=1) for p in prices]
        a, b = _power_limits(np.stack((buy, sell)))
        price_ticks = [0, b / 2, b] if a < 0 and -a < b / 4 else None
        right.append(
            (
                ("Tariff" if shared else "Mean tariff") + " (p/kWh)",
                [(buy, BLUE, "Import "), (sell, "#9d561c", "Export ")],
                "p/kWh",
                (a, max(b, 1)),
                {"shade": shade, "ticks": price_ticks},
            )
        )

    if "battery" in kinds and "soc_kWh" in tel:
        mask = kinds == "battery"
        energy = np.asarray(tel["soc_kWh"])[:, mask].sum(axis=1)
        soc = 100 * energy / np.asarray(env.capacity_list)[mask].sum()
        right.append(_panel("Mean battery SOC", soc, GREEN, "%", (0, 100), end_state=True))
    if "gen" in kinds and power is not None:
        output = -np.asarray(power)[:, kinds == "gen"].sum(axis=1)
        bottom.append(_panel("Total generator output", output, PURPLE, "kW", _power_limits(output)))
    if "heat_pump" in kinds and power is not None:
        heat = np.asarray(power)[:, kinds == "heat_pump"].sum(axis=1)
        bottom.append(_panel("Total heat pump power", heat, GREEN, "kW", _power_limits(heat), shade=shade))
    if "heat_pump" in kinds and "indoor_temp_degC" in tel:
        temp = np.asarray(tel["indoor_temp_degC"])[:, kinds == "heat_pump"].mean(axis=1)
        a = np.floor(min(19, temp.min() + 1e-5))
        b = np.ceil(max(21, temp.max() - 1e-5))
        bottom.append(
            _panel(
                "Mean indoor temperature",
                temp,
                ORANGE,
                "°C",
                (a - 0.1, b + 0.1),
                ticks=[a, (a + b) / 2, b],
                shade=shade,
                end_state=True,
            )
        )
    return right, bottom


def _animate_dispatch(
    env,
    rollout,
    draw_map,
    right,
    *,
    heading,
    network,
    title,
    peak_hours,
    save_path,
    fps,
    frame_stride,
    dpi,
    show,
    interval=None,
    extra=0,
):
    """Share the timeline, history axes and export path across all network types."""
    count = rollout.num_steps
    hours = np.arange(count + 1) * float(env.dt)
    kinds = np.asarray(getattr(env, "device_types_list", ()), dtype=str)
    n = len(env.agents)
    device_right, bottom = _device_panels(env, rollout, peak_hours)
    right.extend(device_right)

    # Custom traces may supply a separate series for each constraint.
    # Reserve at least 72 drawing units per plot in addition to its heading.
    gap = 54 if len(right) > 4 else 65
    extra = max(extra, len(right) * (72 + gap) - gap - 599)
    height = (1080 if bottom else 864) + extra
    fig = plt.figure(figsize=(14.4, height / 100), dpi=100, facecolor="white")
    page = fig.add_axes([0, 0, 1, 1], xlim=(0, 1440), ylim=(height, 0))
    page.set_axis_off()
    update_map = draw_map(page)
    _text(page, 46, 60, heading, min(43, 2110 / len(heading)), family=SERIF)
    batteries = sum(kinds == "battery")
    labels = [
        title,
        network,
        f"{n} site" + ("s" if n != 1 else ""),
        (f"{batteries} batteries" if batteries != 1 else "1 battery") if batteries else "",
        "Hourly intervals" if env.dt == 1 else f"{round(60 * env.dt)}-minute intervals",
    ]
    subtitle = "   ·   ".join(label for label in labels if label)
    _text(page, 48, 98, subtitle, min(21, 2020 / len(subtitle)), MUTED)
    clock = _text(page, 1392, 60, "", 39, align="right")
    step = _text(page, 1392, 97, "", 21, MUTED, align="right")
    _line(page, [(48, 122), (1392, 122)], MUTED)
    _line(page, [(909, 157), (909, 825 + extra)], "#bcc4c8")
    if bottom:
        _line(page, [(48, 853 + extra), (1392, 853 + extra)], "#bcc4c8")
    histories = []
    pitch = (599 + extra + gap) / len(right)
    for j, (label, curves, unit, domain, options) in enumerate(right):
        y = 199 + j * pitch
        histories.append(
            _history(
                fig,
                page,
                (949, 1017, 1385, y, y + pitch - gap),
                hours,
                label,
                curves,
                unit,
                domain,
                times=j == len(right) - 1,
                **options,
            )
        )
    for j, (label, curves, unit, domain, options) in enumerate(bottom):
        w = (1340 - 46 * (len(bottom) - 1)) / len(bottom)
        left = 48 + j * (w + 46)
        histories.append(
            _history(
                fig,
                page,
                (left, left + 67, left + w, 924 + extra, 1023 + extra),
                hours,
                label,
                curves,
                unit,
                domain,
                times=True,
                **options,
            )
        )
    tel = rollout.telemetry
    if "network_solver_converged" in tel:
        converged = tel["network_solver_converged"]
    else:
        converged = np.ones(count, dtype=bool)
        for key in (
            "transmission_solver_converged",
            "distribution_power_flow_converged",
            "feeder_converged",
        ):
            if key in tel:
                converged &= np.asarray(tel[key]).reshape(count, -1).all(axis=1)

    def draw(i):
        clock.set_text(_clock(hours[i]))
        step.set_text(f"Step {i + 1} of {count}" if converged[i] else "SOLVER FAILED")
        step.set_color(MUTED if converged[i] else "#b91c1c")
        update_map(i)
        for update in histories:
            update(i)

    frames = sorted(set(range(0, count, frame_stride)) | {count - 1})
    draw(0)
    animation = FuncAnimation(fig, draw, frames=frames, interval=interval or 1000 / fps, blit=False)

    if save_path is not None:
        _save_animation(animation, Path(save_path), fps, dpi)
    if show:
        plt.show()
    return animation


def animate_rollout(
    env: Any,
    rollout: RolloutTrace,
    *,
    topology: AnimationTopology | None = None,
    title: str = "Policy dispatch",
    peak_hours: tuple[float, float] | None = None,
    save_path: str | Path | None = None,
    fps: int = 8,
    frame_stride: int = 1,
    dpi: int = 110,
    show: bool = True,
) -> FuncAnimation:
    """Animate a recorded rollout without rerunning its policy or physics.

    Parameters
    ----------
    env : SAGEflexEnv
        Environment defining device ownership, timestep and optional grid model.
    rollout : RolloutTrace
        Host-resident time-major trace. Standard power telemetry enables
        physical dispatch panels; otherwise rewards and normalized violations
        are shown. Built-in grid rendering requires grid telemetry.
    topology : AnimationTopology, optional
        Explicit drawing layout. ``None`` derives built-in electrical topology
        or agent/device ownership. A supplied topology uses the generic view.
    title : str, default 'Policy dispatch'
        Label identifying the policy.
    save_path : str or pathlib.Path, optional
        GIF or MP4 destination. ``None`` writes no file. MP4 requires FFmpeg.
    fps : int, default 8
        Display frames per second; does not change physical time.
    frame_stride : int, default 1
        Show every nth frame without dropping recorded history samples.
    dpi : int, default 110
        Export resolution in dots per inch.
    show : bool, default True
        Display the figure interactively.
    peak_hours : tuple of float, optional
        Shade the indicated start and end hours on price and heat plots.

    Returns
    -------
    animation : matplotlib.animation.FuncAnimation
        Retain this object while displaying or exporting the animation.

    Notes
    -----
    Host-side Matplotlib code, not JIT-compatible. Does not mutate the trace.
    The topology and colour limits stay fixed. Panels follow installed
    devices and available telemetry. The clock marks interval starts.
    SOC and temperature markers show states at the ends of the intervals.
    To collect grid measurements, request
    ``include_grid_telemetry=True`` during rollout collection.
    """

    network = getattr(env, "network", None)
    if topology is None and isinstance(network, (DistributionNetwork, TransmissionDistributionNetwork)):
        from sageflex.viz_tools.grid import animate_rollout_grid

        return animate_rollout_grid(
            env,
            rollout,
            title=title,
            peak_hours=peak_hours,
            save_path=save_path,
            fps=fps,
            dpi=dpi,
            show=show,
            frame_stride=frame_stride,
        )

    tel = rollout.telemetry
    extra = 0
    if (
        topology is None
        and isinstance(network, CopperPlateNetwork)
        and {"device_net_load_kW", "agent_net_load_kW", "substation_power_kW"} <= tel.keys()
    ):
        kinds = np.asarray(env.device_types_list)
        power = np.asarray(tel["device_net_load_kW"])
        n = len(env.agents)
        row = max(350, 155 + 43 * np.bincount(env.device_to_agent, minlength=n).max())
        extra = ((n + 2) // 3) * row - 350 + max(0, 24 * n - 132)
        right = []
        heading = "Household dispatch and PCC power"
        network_name = "HEMS"
        draw_map = partial(_homes, env, power, np.asarray(tel["agent_net_load_kW"]), row, extra)
        pcc = np.asarray(tel["substation_power_kW"])
        limits = [
            -float(env.network.substation_export_limit_kW),
            float(env.network.substation_import_limit_kW),
        ]
        right.append(
            _panel(
                "Total PCC power",
                pcc,
                BLUE,
                "kW",
                _power_limits(pcc, limits),
                limits=limits,
            )
        )
        if "solar" in kinds:
            solar = -np.minimum(power[:, kinds == "solar"], 0).sum(axis=1)
            right.append(_panel("Total solar output", solar, "#997121", "kW", _power_limits(solar)))

    else:
        heading = "Policy dispatch"
        network_name = ""
        if title == heading:
            title = ""
        signals = (
            np.asarray(tel["agent_net_load_kW"])
            if "agent_net_load_kW" in tel
            else np.column_stack([rollout.time_steps.rewards[name] for name in env.agents])
        )
        draw_map = partial(_custom_map, topology or _ownership_topology(env), tel, signals)
        right = _custom_panels(env, rollout, signals)
    return _animate_dispatch(
        env,
        rollout,
        draw_map,
        right,
        heading=heading,
        network=network_name,
        title=title,
        peak_hours=peak_hours,
        save_path=save_path,
        fps=fps,
        frame_stride=frame_stride,
        dpi=dpi,
        show=show,
        extra=extra,
    )
