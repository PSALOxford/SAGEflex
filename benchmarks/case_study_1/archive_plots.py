"""Saved-result figures for the archived system timing and CPU worker sweep."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from benchmarks.case_study_1.jit_plots import STYLE, save_figure


CPU_COLOURS = {10: "#ba7345", 100: "#438575"}
CPU_MARKERS = {10: "o", 100: "s"}
GPU_COLOUR = "#32688e"
CASES = ("case14", "case118", "GBnetwork")
TITLES = {"case14": "14 buses", "case118": "118 buses", "GBnetwork": "GBnetwork"}


def plot_measured_work(axis, rows, coordinate, metric, colour, marker):
    """Use the same curve style for valid measurements under the fixed budget."""
    measured = sorted((row[coordinate], row[metric]) for row in rows
                      if row["status"] in {"completed", "timeout"} and row[metric] is not None)
    if measured:
        x, y = zip(*measured, strict=True)
        axis.plot(x, y, color=colour, marker=marker, markersize=3,
                  linestyle="--" if marker == "s" else "-",
                  markerfacecolor="none" if marker == "s" else colour)


def plot_worker_scaling(cpu_records, gpu_records, output):
    """Show physical throughput and endpoint GPU/CPU ratios on one row."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 3, figsize=(5.5, 2.15), layout="constrained", sharey=True)
        for column, case in enumerate(CASES):
            axis = axes[column]
            cpu = [row for row in cpu_records if row["transmission_case"] == case]
            gpu = [row for row in gpu_records if row["transmission_case"] == case
                   and row["num_envs"] == 10]
            populations = [row["num_agents"] for row in cpu + gpu]
            plot_measured_work(axis, gpu, "num_agents",
                               "archive_env_transitions_per_second", GPU_COLOUR, "D")
            endpoint = max(row["num_agents"] for row in gpu)
            endpoint_gpu = next(row for row in gpu if row["num_agents"] == endpoint)
            axis.text(0.97, 0.66, f"N={endpoint}", transform=axis.transAxes,
                      ha="right", fontsize=6.5)
            for index, workers in enumerate((10, 100)):
                selected = [row for row in cpu if row["num_envs"] == workers]
                plot_measured_work(axis, selected, "num_agents", "archive_env_transitions_per_second",
                                   CPU_COLOURS[workers], CPU_MARKERS[workers])
                endpoint_cpu = next(row for row in selected if row["num_agents"] == endpoint)
                gpu_rate = endpoint_gpu["archive_env_transitions_per_second"]
                cpu_rate = endpoint_cpu["archive_env_transitions_per_second"]
                if gpu_rate is not None and cpu_rate is not None:
                    ratio = gpu_rate / cpu_rate
                    label = f"{ratio:,.0f}" if ratio >= 100 else f"{ratio:.1f}"
                    axis.text(0.97, 0.57 - index * 0.09, f"GPU/CPU{workers}: {label}×",
                              transform=axis.transAxes, ha="right", fontsize=6.5,
                              color=CPU_COLOURS[workers])
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlim(min(populations) / 1.1, max(populations) * 1.1)
            ticks = sorted({10, 100, 1000, max(populations)})
            axis.set_xticks(ticks, [str(population) for population in ticks])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_xlabel("Number of agents")
            axis.set_title(TITLES[case])
            axis.text(0.0, 1.04, f"({chr(97 + column)})",
                      transform=axis.transAxes, fontweight="bold")
            axis.tick_params(direction="out", length=3)
        axes[0].set_ylabel("Env steps / s")
        handles = [Line2D([], [], color=GPU_COLOUR, marker="D", markersize=3,
                          label="SAGEflex: warm GPU1")]
        handles += [Line2D([], [], color=CPU_COLOURS[workers], marker=CPU_MARKERS[workers],
                           markersize=3, markerfacecolor="none" if workers == 100 else CPU_COLOURS[workers],
                           linestyle="--" if workers == 100 else "-",
                           label=f"EPyMARL: {workers} workers") for workers in (10, 100)]
        figure.legend(handles=handles, loc="outside upper center", ncol=3,
                      frameon=False, fontsize=6.5)
        save_figure(figure, output, "epymarl_workers")
    return figure


def throughput_ratios(gpu_records, cpu_records, coordinate, workers):
    """Match the CPU population/network reference to each GPU environment batch."""
    ratios = []
    for gpu in gpu_records:
        cpu = next(row for row in cpu_records
                   if row["transmission_case"] == gpu["transmission_case"]
                   and row["num_agents"] == gpu["num_agents"] and row["num_envs"] == workers)
        numerator = gpu["archive_env_transitions_per_second"]
        denominator = cpu["archive_env_transitions_per_second"]
        ratio = numerator / denominator if numerator is not None and denominator is not None else None
        status = ("failed" if "failed" in (gpu["status"], cpu["status"]) else
                  "completed" if gpu["status"] == cpu["status"] == "completed" else "timeout")
        ratios.append({coordinate: gpu[coordinate], "throughput_ratio": ratio, "status": status})
    return ratios


def plot_archive_sweeps(gpu_records, cpu_records, output):
    """Show the two GBnetwork throughput-ratio sweeps without a second row."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    agents = sorted((row for row in gpu_records if row["transmission_case"] == "GBnetwork"
                     and row["num_envs"] == 10), key=lambda row: row["num_agents"])
    batches = sorted((row for row in gpu_records if row["transmission_case"] == "GBnetwork"
                      and row["num_agents"] == 1000), key=lambda row: row["num_envs"])
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.15), layout="constrained")
        for column, (selected, coordinate) in enumerate(((agents, "num_agents"), (batches, "num_envs"))):
            axis = axes[column]
            for workers in (10, 100):
                ratios = throughput_ratios(selected, cpu_records, coordinate, workers)
                plot_measured_work(axis, ratios, coordinate, "throughput_ratio",
                                   CPU_COLOURS[workers], CPU_MARKERS[workers])
            coordinates = [row[coordinate] for row in selected]
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xticks(coordinates, [str(x) for x in coordinates])
            axis.xaxis.set_minor_formatter(NullFormatter())
            axis.set_xlim(min(coordinates) / 1.1, max(coordinates) * 1.1)
            axis.set_xlabel("Agents, N" if column == 0 else "Parallel environments, B")
            axis.set_ylabel("Environment\nthroughput ratio")
            axis.text(0.0, 1.04, f"({chr(97 + column)})",
                      transform=axis.transAxes, fontweight="bold")
        if any(row["status"] == "failed" for row in batches):
            axes[1].text(0.97, 0.04, "B=480: OOM", transform=axes[1].transAxes,
                         ha="right", fontsize=6)
        handles = [Line2D([], [], color=CPU_COLOURS[workers], marker=CPU_MARKERS[workers],
                          markersize=3, linestyle="--" if workers == 100 else "-",
                          markerfacecolor="none" if workers == 100 else CPU_COLOURS[workers],
                          label=f"Warm GPU / CPU ({workers} workers)") for workers in (10, 100)]
        figure.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False, fontsize=6.5)
        save_figure(figure, output, "archive_transnet_scaling")
    return figure
