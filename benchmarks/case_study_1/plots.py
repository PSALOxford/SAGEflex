"""Paper-sized CS1 figures derived only from saved experiment records."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
COLOURS = {"sageflex": "#32688e", "epymarl": "#ba7345"}
LABELS = {"sageflex": "SAGEflex", "epymarl": "EPyMARL (CPU, B=10)"}


def plot_scaling(records, output_dir):
    """Show both sweeps, keeping incomplete cases separate from measured curves."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
             "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
             "axes.spines.top": False, "axes.spines.right": False,
             "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.2}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.35), layout="constrained")
        metrics = ["process_agent_transitions_per_second", "steady_agent_transitions_per_second"]
        for column, sweep in enumerate(("agent_scaling", "environment_scaling")):
            for row, metric in enumerate(metrics):
                ax = axes[row, column]
                requested_coordinates = []
                for framework in ("sageflex", "epymarl"):
                    points = []
                    for record in records:
                        if record["framework"] != framework:
                            continue
                        for location in record["sweeps"]:
                            if location["name"] == sweep:
                                coordinate = location["num_agents"] if column == 0 else location["num_envs"]
                                points.append((coordinate, record))
                                requested_coordinates.append(coordinate)
                    points.sort(key=lambda point: point[0])
                    completed = [(x, record[metric]) for x, record in points
                                 if record["status"] == "completed" and record[metric] is not None]
                    if completed:
                        x, y = zip(*completed, strict=True)
                        ax.plot(x, y, "o-", markersize=3, color=COLOURS[framework], label=LABELS[framework])
                    # A timeout prefix is useful diagnostics, never a completed-curve point.
                    partial = [(x, record[metric]) for x, record in points
                               if record["status"] == "timeout" and record[metric] is not None]
                    if partial:
                        x, y = zip(*partial, strict=True)
                        ax.scatter(x, y, marker="x", s=16, color=COLOURS[framework])
                    failed = [str(x) for x, record in points if record["status"] != "completed"]
                    if failed:
                        status_label = (
                            "EPyMARL: timed out" if framework == "epymarl" else
                            "SAGEflex: incomplete B=" + ",".join(failed)
                        )
                        annotation_x = 0.97 if column else 0.03
                        annotation_y = (0.15 if column else 0.97) - 0.09 * (framework == "epymarl")
                        ax.text(annotation_x, annotation_y, status_label,
                                transform=ax.transAxes, va="top", fontsize=6,
                                ha="right" if column else "left")
                ax.set_xscale("log")
                ax.set_yscale("log")
                if requested_coordinates:
                    ax.set_xlim(min(requested_coordinates) / 1.1,
                                max(requested_coordinates) * 1.1)
                ax.set_xlabel("Agents, N" if column == 0 else "SAGEflex environments, B")
                ax.set_ylabel(("Process" if row == 0 else "Steady") + " agent\ntransitions s$^{-1}$")
                ax.text(-0.17, 1.04, f"({chr(97 + row * 2 + column)})",
                        transform=ax.transAxes, fontweight="bold")
                ax.tick_params(direction="out", length=3)
        handles = [Line2D([], [], color=COLOURS[name], marker="o", markersize=3,
                          label=LABELS[name]) for name in COLOURS]
        handles.append(Line2D([], [], color="0.4", marker="x", linestyle="none",
                              label="Timeout prefix"))
        fig.legend(handles=handles, loc="outside upper center", ncol=3, frameon=False)
        for extension in ("pdf", "png"):
            fig.savefig(output_dir / f"transnet_scaling.{extension}", dpi=300,
                        bbox_inches="tight", pad_inches=0.025)

        compile_fig, compile_axes = plt.subplots(1, 2, figsize=(5.5, 2.1), layout="constrained")
        for column, sweep in enumerate(("agent_scaling", "environment_scaling")):
            points, partial_points = [], []
            requested_coordinates, failed_coordinates = [], []
            for record in records:
                if record["framework"] != "sageflex":
                    continue
                for location in record["sweeps"]:
                    if location["name"] == sweep:
                        x = location["num_agents"] if column == 0 else location["num_envs"]
                        requested_coordinates.append(x)
                        if record["status"] == "failed":
                            failed_coordinates.append(x)
                        if record["compile_first_update_seconds"] is None:
                            continue
                        if record["status"] == "completed":
                            points.append((x, record["compile_first_update_seconds"]))
                        elif record["status"] == "timeout":
                            partial_points.append((x, record["compile_first_update_seconds"]))
            if points:
                x, y = zip(*sorted(points), strict=True)
                compile_axes[column].plot(x, y, "o-", markersize=3, color=COLOURS["sageflex"])
            if partial_points:
                x, y = zip(*sorted(partial_points), strict=True)
                compile_axes[column].scatter(x, y, marker="x", s=16, color=COLOURS["sageflex"])
            compile_axes[column].set_xscale("log")
            if requested_coordinates:
                compile_axes[column].set_xlim(min(requested_coordinates) / 1.1,
                                              max(requested_coordinates) * 1.1)
            if failed_coordinates:
                compile_axes[column].text(0.03, 0.97,
                    "Incomplete: " + ", ".join(str(x) for x in failed_coordinates),
                    transform=compile_axes[column].transAxes, va="top", fontsize=6)
            compile_axes[column].set_xlabel("Agents, N" if column == 0 else "SAGEflex environments, B")
            compile_axes[column].set_ylabel("Compile + first update (s)")
            compile_axes[column].text(-0.17, 1.04, f"({chr(97 + column)})",
                                      transform=compile_axes[column].transAxes, fontweight="bold")
        for extension in ("pdf", "png"):
            compile_fig.savefig(output_dir / f"transnet_compilation.{extension}", dpi=300,
                                bbox_inches="tight", pad_inches=0.025)
    return fig, compile_fig
