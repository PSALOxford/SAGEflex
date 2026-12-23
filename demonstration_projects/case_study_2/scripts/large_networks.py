"""Large networks and paper statistics from the same timing records."""

from statistics import geometric_mean

NETWORKS = (
    ("ieee8500", "IEEE8500 ×1", "IEEE8500 $\\times1$", "OpenDSS"),
    ("ieee8500_multi_10", "IEEE8500 ×10", "IEEE8500 $\\times10$", "OpenDSS"),
    ("ieee8500_multi_100", "IEEE8500 ×100", "IEEE8500 $\\times100$", "OpenDSS"),
    ("case1354pegase", "PEGASE1354", "PEGASE1354", "pandapower"),
    ("GBnetwork", "GBnetwork", "GBnetwork", "pandapower"),
    ("case2869pegase", "PEGASE2869", "PEGASE2869", "pandapower"),
    ("case9241pegase", "PEGASE9241", "PEGASE9241", "pandapower"),
    ("ACTIVSg25k", "ACTIVSg25k", "ACTIVSg25k", "pandapower"),
    ("ACTIVSg70k", "ACTIVSg70k", "ACTIVSg70k", "pandapower"),
)


def paper_statistics(forward, gradients):
    """Compute speedups and gradient overheads before rounding table entries."""
    summary = {}
    joint = {
        (r["case"], r["batch"]): r["median_ms"]
        for r in gradients["timings"]
        if r["method"] == "native_gpu" and r["accepted"] == r["batch"]
    }
    for kind in ("transmission", "distribution"):
        for batch in (1, 100):
            times = {}
            for row in forward["rows"]:
                if row["kind"] == kind and row["batch_size"] == batch and row["speedup"]:
                    times.setdefault(row["network"], {})[row["option"]] = row["seconds"]
            native = "native_direct_gpu"
            entries = {name: t for name, t in times.items() if native in t}
            if not entries:
                continue
            reference = "reference_1" if batch == 1 else "reference_100"
            methods = [reference, "cudss_gpu"]
            if kind == "transmission":
                methods += ["sim-cudss", "sim-own_lu"]
            comparisons = {}
            for method in methods:
                ratios = {
                    name: t[method] / t[native] for name, t in entries.items() if method in t
                }
                if not ratios:
                    continue
                comparisons[method] = dict(
                    speedups=ratios,
                    geometric_mean=geometric_mean(ratios.values()),
                    wins=sum(r > 1 for r in ratios.values()),
                    count=len(ratios),
                )
            overhead = {
                name: 100 * (joint[name, batch] / (1000 * t[native]) - 1)
                for name, t in entries.items() if (name, batch) in joint
            }
            summary[f"{kind}-b{batch}"] = dict(
                comparisons=comparisons, gradient_overhead_percent=overhead,
                max_gradient_overhead_percent=max(overhead.values(), default=None),
            )
    errors = [
        row["max_external_fd_error"] for row in gradients["timings"]
        if row["max_external_fd_error"] is not None
    ]
    summary["max_normalised_fd_difference"] = max(errors, default=None)
    return summary


def plot_large_networks(document, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from visualisation.paper_style import STYLE, save_figure

    methods = [
        ("reference_1", "External CPU: 1 worker", "#9b5265", "o"),
        ("reference_100", "External CPU: 100 workers", "#b18462", "s"),
        ("cudss_gpu", "SAGEflex cuDSS GPU", "#448779", "D"),
    ]
    if document.get("includes_native_lu"):
        methods.append(
            ("native_direct_gpu", "SAGEflex JAX native direct GPU", "#326b9e", "^")
        )
    plotted = [
        row
        for row in document["rows"]
        if row["option"] in {method[0] for method in methods}
    ]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            1, 2, figsize=(5.5, 2.95), sharey=True, layout="constrained"
        )
        for column, reference in enumerate(("OpenDSS", "pandapower")):
            axis = axes[column]
            present = {row["network"] for row in plotted}
            networks = [
                network
                for network in NETWORKS
                if network[3] == reference and network[0] in present
            ]
            for position, (network, title, _, _) in enumerate(networks):
                rows = {
                    row["option"]: row
                    for row in plotted
                    if row["network"] == network and row["batch_size"] == 100
                }
                offsets = (
                    [-0.3, -0.1, 0.1, 0.3] if len(methods) == 4 else [-0.24, 0.0, 0.24]
                )
                for offset, (option, _, colour, _) in zip(
                    offsets, methods, strict=True
                ):
                    row = rows.get(option)
                    if row is None or row["speedup"] is None:
                        axis.text(
                            position + offset, 0.09, "×", ha="center", color=colour
                        )
                        continue
                    time_per_instance_ms = 1000 * row["seconds"] / row["batch_size"]
                    axis.bar(
                        position + offset,
                        time_per_instance_ms,
                        width=0.18 if len(methods) == 4 else 0.22,
                        color=colour,
                    )
                    if (
                        option in ("cudss_gpu", "native_direct_gpu")
                        and row["speedup"] is not None
                    ):
                        ratio = f'{row["speedup"]:.2f}×'
                        height = time_per_instance_ms * 1.45
                        if (
                            option == "native_direct_gpu"
                            and rows["cudss_gpu"]["speedup"] is not None
                        ):
                            cudss_time_per_instance_ms = (
                                1000
                                * rows["cudss_gpu"]["seconds"]
                                / rows["cudss_gpu"]["batch_size"]
                            )
                            height = max(height, cudss_time_per_instance_ms * 1.45 * 3)
                        axis.text(
                            position + offset,
                            height,
                            ratio,
                            color=colour,
                            ha="center",
                            va="bottom",
                            fontsize=6.5,
                        )
            axis.set_xticks(
                range(len(networks)),
                [
                    network[1].replace(" ", "\n") if column == 0 else network[1]
                    for network in networks
                ],
                rotation=0 if column == 0 else 25,
            )
            axis.set_yscale("log")
            axis.set_ylim(0.06, 4000)
            axis.set_yticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
            axis.tick_params(axis="y", labelleft=True)
            axis.set_ylabel("PF time (ms/instance)")
            axis.set_title(f"{reference} comparison")
            axis.text(
                0,
                1.03,
                f"({chr(97 + column)})",
                transform=axis.transAxes,
                fontweight="bold",
            )
        handles = [Patch(color=colour, label=label) for _, label, colour, _ in methods]
        figure.legend(
            handles=handles,
            ncol=len(methods),
            loc="outside upper center",
            frameon=False,
            columnspacing=0.8,
            handletextpad=0.3,
        )
        save_figure(figure, output, "large_network_comparison")
        plt.close(figure)
