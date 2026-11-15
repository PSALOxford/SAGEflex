"""Section3.2 static figures from saved boundary and network-scaling records."""

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

BOUNDARIES = ("host_bridge", "split_device", "step", "rollout", "update", "trainer")
COLOURS = {"host_bridge": "#9b5265", "split_device": "#7c6b98", "step": "#8295a5",
           "rollout": "#b18462", "update": "#32688e", "trainer": "#438575"}
LABELS = {"host_bridge": "Host bridge", "split_device": "Split GPU", "step": "Step JIT",
          "rollout": "Rollout JIT", "update": "Update JIT", "trainer": "Trainer JIT"}
MARKERS = {"host_bridge": "p", "split_device": "v", "step": "o", "rollout": "s", "update": "^", "trainer": "D"}
LINE_STYLES = {"host_bridge": "-.", "split_device": "--", "step": "-", "rollout": "--", "update": ":", "trainer": "-"}
STYLE = {"font.family": "Times New Roman", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
         "axes.spines.top": False, "axes.spines.right": False,
         "pdf.fonttype": 42, "ps.fonttype": 42, "lines.linewidth": 1.2,
         "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
         "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
         "mathtext.cal": "Times New Roman:italic", "mathtext.sf": "Times New Roman",
         "mathtext.tt": "Times New Roman",
         "mathtext.fallback": None}


def seed_statistics(records, environment, boundary, metric):
    """Average timing repeats inside each seed before summarising three seeds."""
    points = defaultdict(list)
    expected_seeds = {record["seed"] for record in records
                      if record["environment"] == environment and record["boundary"] == boundary}
    for record in records:
        if (record["environment"] == environment and record["boundary"] == boundary
                and record["status"] == "completed" and record[metric] is not None):
            points[record["num_envs"]].append(record[metric])
    return [(batch, float(np.mean(samples)), float(np.std(samples, ddof=1)) if len(samples) > 1 else 0.)
            for batch, samples in sorted(points.items()) if len(samples) == len(expected_seeds)]


def save_figure(figure, output, name):
    with plt.rc_context(STYLE):
        for extension in ("pdf", "png"):
            figure.savefig(Path(output) / f"{name}.{extension}", dpi=300,
                           bbox_inches="tight", pad_inches=0.025)


def plot_jit_boundaries(records, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 4.25), layout="constrained", sharex="col")
        metrics = ("mean_update_seconds", "env_transitions_per_second")
        for column, environment in enumerate(("HEMS", "DistNetEnv")):
            selected = [record for record in records if record["environment"] == environment]
            batches = sorted({record["num_envs"] for record in selected})
            network = selected[0]["network"]
            for row, metric in enumerate(metrics):
                axis = axes[row, column]
                for boundary in BOUNDARIES:
                    points = seed_statistics(records, environment, boundary, metric)
                    if not points: continue
                    batch, means, deviations = map(np.asarray, zip(*points, strict=True))
                    axis.plot(batch, means, marker=MARKERS[boundary],
                              linestyle=LINE_STYLES[boundary], markersize=3.5,
                              markerfacecolor="none" if boundary in ("split_device", "rollout", "update") else COLOURS[boundary],
                              zorder={"host_bridge": 2, "split_device": 3, "step": 4, "rollout": 7, "update": 6, "trainer": 5}[boundary],
                              color=COLOURS[boundary], label=LABELS[boundary])
                    axis.fill_between(batch, np.maximum(means-deviations, np.finfo(float).tiny),
                                      means+deviations, color=COLOURS[boundary], alpha=0.12, linewidth=0)
                axis.set_xscale("log"); axis.set_yscale("log")
                axis.set_xticks(batches, [str(batch) for batch in batches])
                axis.xaxis.set_minor_formatter(NullFormatter())
                axis.set_xlim(min(batches)/1.1, max(batches)*1.1)
                axis.set_xlabel("Number of parallel envs" if row == 1 else "")
                axis.set_ylabel("Time per update (s)" if row == 0 else "Env steps / s")
                axis.text(0.0, 1.04, f"({chr(97+row*2+column)})", transform=axis.transAxes, fontweight="bold")
                if row == 0: axis.set_title("HEMS" if environment == "HEMS" else network.upper())
                axis.tick_params(direction="out", length=3)
                incomplete = sorted({record["num_envs"] for record in selected if record["status"] != "completed"})
                if incomplete:
                    axis.text(0.97, 0.04, "Incomplete B=" + ",".join(map(str, incomplete)),
                              transform=axis.transAxes, ha="right", fontsize=6)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False,
                      columnspacing=0.9, handlelength=1.6, handletextpad=0.4)
        save_figure(figure, output, "jit_boundaries")
        compilation, panels = plt.subplots(1, 2, figsize=(5.5, 2.1), layout="constrained")
        for column, environment in enumerate(("HEMS", "DistNetEnv")):
            for boundary in BOUNDARIES:
                points = seed_statistics(records, environment, boundary, "compile_seconds")
                if not points: continue
                batch, means, deviations = map(np.asarray, zip(*points, strict=True))
                panels[column].errorbar(batch, means, yerr=deviations, fmt=MARKERS[boundary],
                                         linestyle=LINE_STYLES[boundary], markersize=3.5,
                                         markerfacecolor="none" if boundary in ("split_device", "rollout", "update") else COLOURS[boundary],
                                         color=COLOURS[boundary], linewidth=1.1, capsize=1.5)
            panels[column].set_xscale("log")
            batches = sorted({record["num_envs"] for record in records if record["environment"] == environment})
            panels[column].set_xticks(batches, [str(batch) for batch in batches])
            panels[column].xaxis.set_minor_formatter(NullFormatter())
            panels[column].set_xlim(min(batches)/1.1, max(batches)*1.1)
            panels[column].set_xlabel("Parallel environments, B")
            panels[column].set_ylabel("Lower +\ncompile time (s)")
            panels[column].text(0.0, 1.04, f"({chr(97+column)})", transform=panels[column].transAxes, fontweight="bold")
        compilation.legend(handles, labels, loc="outside upper center", ncol=6, frameon=False,
                           columnspacing=0.9, handlelength=1.6, handletextpad=0.4)
        save_figure(compilation, output, "jit_compilation")
    return figure, compilation


def plot_network_scaling(records, output):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    cases = sorted({record["transmission_case"] for record in records},
                   key=lambda case: next(record["network_bus_count"] for record in records if record["transmission_case"] == case))
    colours = {"sageflex": "#32688e", "epymarl": "#ba7345"}
    labels = {"sageflex": "SAGEflex (GPU1)", "epymarl": "EPyMARL (CPU)"}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, len(cases), figsize=(5.5, 3.8), layout="constrained",
                                    squeeze=False, sharey="row")
        for column, case in enumerate(cases):
            selected = [record for record in records if record["transmission_case"] == case]
            nodes = selected[0]["network_bus_count"]
            for row in range(2):
                axis = axes[row, column]
                for framework in ("sageflex", "epymarl"):
                    complete, partial = [], []
                    for record in selected:
                        if record["framework"] != framework or not record["steady_update_seconds"]: continue
                        seconds = float(np.mean(record["steady_update_seconds"]))
                        ordinate = seconds if row == 0 else record["steady_env_transitions_per_second"]
                        target = complete if record["status"] == "completed" else partial if record["status"] == "timeout" else None
                        if target is not None: target.append((record["num_agents"], ordinate))
                    if complete:
                        x,y = zip(*sorted(complete), strict=True)
                        axis.plot(x,y,"o-",markersize=3,color=colours[framework],label=labels[framework])
                    if partial:
                        x,y = zip(*sorted(partial), strict=True)
                        axis.scatter(x,y,marker="x",s=16,color=colours[framework],label=labels[framework]+" prefix")
                axis.set_xscale("log"); axis.set_yscale("log")
                axis.set_xlabel("Agents, N")
                if column == 0: axis.set_ylabel("Time per update (s)" if row == 0 else "Environment\ntransitions s$^{-1}$")
                axis.set_title(("GBnetwork" if case == "GBnetwork" else f"{nodes} buses") if row == 0 else "")
                axis.text(-0.18,1.04,f"({chr(97+row*len(cases)+column)})",transform=axis.transAxes,fontweight="bold")
        handles = [plt.Line2D([],[],color=colours[name],marker="o",markersize=3,label=labels[name]) for name in colours]
        handles.append(plt.Line2D([],[],color="0.4",marker="x",linestyle="none",label="Timeout prefix"))
        figure.legend(handles=handles,loc="outside upper center",ncol=3,frameon=False)
        save_figure(figure, output, "epymarl_network_scaling")
    return figure
