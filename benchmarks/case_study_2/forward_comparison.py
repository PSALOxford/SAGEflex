"""Publish the saved forward-only OpenDSS and pandapower comparisons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from benchmarks.case_study_2.large_network_plots import NETWORKS

ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / "benchmarks/case_study_2/records/2026-11-16-primary-matched"
NOMINAL = ROOT / "benchmarks/case_study_2/records/2026-11-15-gpu0/summary.json"


def forward_records(extension_path=None, native_direct_path=None):
    """Join timings and counts for identical saved network/scenario batches."""
    manifest = json.loads((PRIMARY / "MANIFEST.json").read_text())
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((PRIMARY / name).read_bytes()).hexdigest() == digest
    measurements = json.loads((PRIMARY / "measurements.json").read_text())
    dimensions = {
        row["network"]: row["conductor_rows"] if row["kind"] == "distribution" else row["buses"]
        for row in json.loads(NOMINAL.read_text())
        if (row["conductor_rows"] if row["kind"] == "distribution" else row["buses"]) is not None
    }
    cpu = {(row["network"], row["measurement"]["batch_size"], row["measurement"]["processes"]): row
           for row in measurements["cpu"]}
    extensions = (json.loads(Path(extension_path).read_text())["points"] if extension_path is not None else [])
    if native_direct_path is not None:
        extensions.extend(json.loads(Path(native_direct_path).read_text())["points"])
    extra = {(row["network"], row["batch_size"], row["option"]): row for row in extensions}
    rows = []
    for gpu in sorted(measurements["gpu"], key=lambda row: (
            row["measurement"]["kind"], dimensions[row["measurement"]["case"]],
            row["measurement"]["case"], row["measurement"]["batch_size"])):
        measured = gpu["measurement"]
        network, batch = measured["case"], measured["batch_size"]
        reference = "OpenDSS" if measured["kind"] == "distribution" else "pandapower"
        direct_suffix = " (impY)" if measured["kind"] == "distribution" else ""
        baseline = cpu[(network, batch, 100)]["measurement"]
        comparisons = [(f"{reference}, W={workers}", workers, f"reference_{workers}", cpu[(network, batch, workers)])
                       for workers in (1, 100)]
        comparisons.append(("SAGEflex cuDSS GPU" + direct_suffix, None, "cudss_gpu", gpu))
        for solver, workers, option, saved in comparisons:
            point = saved["measurement"]
            count = (point["converged_count"] if workers is not None else
                     min(repetition["converged_count"] for repetition in point["repetitions"]))
            # The ratio is descriptive; a missing CPU model is disclosed, not filled in.
            is_comparable = (point["matched"] is True and baseline["matched"] is True
                             and count == batch and baseline["converged_count"] == batch)
            rows.append(dict(
                network=network, kind=measured["kind"], nodes=dimensions[network], batch_size=batch,
                solver=solver, workers=workers, option=option, seconds=point["median_seconds"],
                speedup=(baseline["median_seconds"] / point["median_seconds"] if is_comparable else None),
                converged_count=count, cpu_model_unrecorded=(network == "ieee8500_multi_100"),
                source_report=saved["source_report"], source_report_sha256=saved["source_report_sha256"],
            ))
        native_gpu_label = ("SAGEflex native Z GPU" if measured["kind"] == "distribution"
                            else "SAGEflex native indirect GPU")
        options = [("native_gpu", native_gpu_label), ("cpu_direct", "SAGEflex KLU direct CPU" + direct_suffix)]
        if native_direct_path is not None:
            options.extend((("native_direct_gpu", "SAGEflex native direct GPU" + direct_suffix),
                            ("native_direct_cpu", "SAGEflex native direct CPU" + direct_suffix)))
        for option, label in options:
            if extension_path is None and option in ("native_gpu", "cpu_direct"):
                continue
            point = extra[(network, batch, option)]
            is_comparable = (point["matched"] is True and baseline["matched"] is True
                             and point["converged_count"] == batch and baseline["converged_count"] == batch
                             and point["seconds"] is not None)
            rows.append(dict(network=network, kind=measured["kind"], nodes=dimensions[network],
                batch_size=batch, solver=label, workers=None, option=option, seconds=point["seconds"],
                speedup=(baseline["median_seconds"] / point["seconds"] if is_comparable else None),
                converged_count=point["converged_count"], cpu_model_unrecorded=(network == "ieee8500_multi_100"),
                source_report=point["raw_report"], source_report_sha256=point["source_sha256"],
                status=point["status"], source_selector=point["selector"]))
    sources = [PRIMARY / "measurements.json", PRIMARY / "MANIFEST.json", NOMINAL, Path(__file__)]
    if extension_path is not None:
        sources.append(Path(extension_path).resolve())
    if native_direct_path is not None:
        sources.append(Path(native_direct_path).resolve())
    return dict(
        includes_native_lu=native_direct_path is not None,
        scope="All 73 saved heterogeneous networks, B=1/100; no solver replay by this exporter.",
        has_native_direct=extension_path is not None,
        speedup_definition="External W=100 median seconds divided by this row's median seconds, for the same network and B; only complete matched batches. IEEE8500_multi_100 is an observed timing ratio with an unrecorded original CPU model, not a controlled hardware comparison.",
        count_definition="CPU: saved per-scenario aggregate. Added solvers: per-scenario convergence across five calls. Legacy cuDSS: minimum saved repeat count. Denominator B, not five times B.",
        source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        rows=rows,
    )


def appendix_tables(document):
    """Use two tables with explicit solver names and three measured columns."""
    lines = [r"\clearpage", r"\appendix", r"\section{Complete forward power-flow comparisons}",
             r"\label{app:complete-results}",
             "Tables below report every saved network at both batch sizes, using identical per-load",
             r"P/Q multipliers in $[0.8,1.2]$. $N$ is the number of nodes for distribution and",
             r"buses for transmission; $B$ is the number of scenarios. $W$ counts persistent",
             r"single-threaded CPU workers; at most $\min(W,B)$ chunks execute concurrently.",
             "Time per instance is the median of five complete-batch calls divided by $B$. External CPU timings include dispatch,",
             "solving and voltage return; SAGEflex timings synchronize complete outputs with resident",
             "inputs and factor state, excluding compilation, warm-up and transfers.",
             r"SAGEflex uses \texttt{float64}/\texttt{complex128} solver arithmetic and",
             r"\texttt{float32} public voltage outputs; external solvers retain double-precision voltages.",
             r"Speedup is $t_{\mathrm{external},W=100}/t_{\mathrm{row}}$ for the same network and $B$.",
             "Incomplete or independently unmatched batches retain time and convergence counts",
             "with no speedup. CPU counts use the recorded per-scenario aggregates; added solvers",
             "require per-scenario convergence across five calls. Legacy cuDSS counts use the",
             "minimum saved repeat count. Counts are out of scenarios, not repetitions.",
             "A dash denotes an unmeasured or unavailable quantity, never zero.", ""]
    if document["has_native_direct"]:
        lines.extend(["For distribution, SAGEflex native Z GPU uses an explicit dense Z-bus matrix.",
                      "The distribution direct solvers use the implicit Y-bus formulation (impY).",
                      "For transmission, SAGEflex native indirect GPU uses GMRES for the Newton systems.",
                      "SAGEflex KLU direct CPU uses one KLU library thread.",
                      "The additional CPU direct runs use one CPU core. Dense matrices larger than the",
                      "32 GiB study budget remain unmeasured. Partial convergence speedups are left blank.",
                      "Additional measurements are checked against saved externally validated cuDSS",
                      r"voltages ($2\times10^{-5}$ pu tolerance); no new external solves are run.", ""])
    if document.get("includes_native_lu"):
        lines.extend(["SAGEflex native direct GPU and SAGEflex native direct CPU use the same JAX sparse LU",
                      "solver for transmission Newton systems and distribution fixed-admittance systems.",
                      "Each native direct CPU measurement uses one CPU core.", ""])
        budgets = [row for row in document["rows"] if row.get("status") == "time_budget"
                   and row["option"] in ("native_direct_gpu", "native_direct_cpu")]
        if budgets:
            lines.extend(["Native direct rows that exceeded the process time budget show dashes",
                          "for unavailable measurements.", ""])
    header = r"Network & $N$ & $B$ & Solver & ms/instance & Speedup ($\times$) & Converged \\"
    for kind, reference, family in (("distribution", "OpenDSS", "Distribution"),
                                     ("transmission", "pandapower", "Transmission")):
        label = f"app:cs2-{kind}-times"
        caption = (f"{family} networks: complete forward comparison with {reference}. "
                   "Speedup is relative to the corresponding 100-worker row; convergence is reported as $C/B$. "
                   "Hardware: recorded CPU hosts use AMD EPYC 7453 28-Core processors; "
                   "GPU NVIDIA RTX PRO 5000 Blackwell (48 GB). ")
        caption += ("OpenDSS uses admittance-equivalent circuits. Asterisks mark observed timing ratios "
                    r"for IEEE8500 $\times100$, whose original CPU model was not recorded; these are not controlled hardware comparisons."
                    if kind == "distribution" else
                    r"pandapower uses prepared \texttt{newtonpf} kernels, rather than the public \texttt{runpp} entry.")
        columns = (r"@{}p{.18\linewidth}rrp{.33\linewidth}rrr@{}" if kind == "distribution" else
                   r"@{}p{.225\linewidth}rrp{.245\linewidth}rrr@{}")
        lines.extend([r"\begingroup", r"\setlength{\tabcolsep}{2.2pt}",
                      r"\renewcommand{\arraystretch}{1.08}", r"\fontsize{8}{9.2}\selectfont",
                      r"\begin{longtable}{" + columns + "}",
                      r"\caption{" + caption + r"}\label{" + label + r"}\\",
                      r"\toprule", header, r"\midrule", r"\endfirsthead",
                      r"\multicolumn{7}{l}{\textit{" + r"Table~\ref{" + label + "} continued: " + kind + ", " + reference + r" comparison}}\\",
                      r"\toprule", header, r"\midrule", r"\endhead",
                      r"\midrule\multicolumn{7}{r}{\textit{Continued on next page}}\\",
                      r"\endfoot", r"\bottomrule", r"\endlastfoot"])
        selected = [row for row in document["rows"] if row["kind"] == kind]
        for index, row in enumerate(selected):
            first = row["workers"] == 1
            last = (index + 1 == len(selected) or
                    (selected[index + 1]["network"], selected[index + 1]["batch_size"]) !=
                    (row["network"], row["batch_size"]))
            identity = ([row["network"].replace("_", r"\_"), f'{row["nodes"]:,}', str(row["batch_size"])]
                        if first else ["", "", ""])
            ratio = ("--" if row["speedup"] is None else
                     f'{row["speedup"]:.2f}' + (r"$^*$" if row["cpu_model_unrecorded"] else ""))
            solver = (reference + f', $W={row["workers"]}$' if row["workers"] is not None
                      else row["solver"])
            cells = identity + [solver, f'{1000 * row["seconds"] / row["batch_size"]:.5g}' if row["seconds"] is not None else "--",
                                ratio, f'{row["converged_count"]}/{row["batch_size"]}'
                                if row["converged_count"] is not None else "--"]
            lines.append(" & ".join(cells) + r" \\" + ("" if last else "*"))
            if last:
                lines.append(r"\addlinespace[1pt]")
        lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines) + "\n"


def forward_figures(document, output, *, catalogue_only=False):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from benchmarks.paper_style import STYLE, save_figure

    methods = [("reference_1", "External CPU: 1 worker", "#9b5265", "o"),
               ("reference_100", "External CPU: 100 workers", "#b18462", "s"),
               ("cudss_gpu", "SAGEflex cuDSS GPU", "#448779", "D")]
    if document.get("includes_native_lu"):
        methods.append(("native_direct_gpu", "SAGEflex JAX native direct GPU", "#326b9e", "^"))
    plotted = [row for row in document["rows"] if row["option"] in {method[0] for method in methods}]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(2, 2, figsize=(5.5, 4.6), sharex="col", layout="constrained")
        for row_index, batch in enumerate((1, 100)):
            for column, (kind, reference) in enumerate((("distribution", "OpenDSS"), ("transmission", "pandapower"))):
                axis = axes[row_index, column]
                for option, _, colour, marker in methods:
                    points = [row for row in plotted if row["kind"] == kind
                              and row["option"] == option and row["batch_size"] == batch
                              and row["speedup"] is not None]
                    ordered_points = sorted(points, key=lambda row: (row["nodes"], row["network"]))
                    axis.plot([row["nodes"] for row in ordered_points],
                              [1000 * row["seconds"] / batch for row in ordered_points],
                              color=colour, alpha=.22, linewidth=.65, zorder=1)
                    for row in points:
                        axis.plot(row["nodes"], 1000 * row["seconds"] / batch, marker=marker, markersize=3.5,
                                  color=colour, linestyle="none", markeredgewidth=.6,
                                  markerfacecolor=colour)
                axis.set_xscale("log")
                axis.set_yscale("log")
                if row_index == 1:
                    axis.set_xlabel("Number of nodes" if kind == "distribution" else "Number of buses")
                axis.set_ylabel("Power-flow time (ms/instance)")
                axis.tick_params(axis="y", labelleft=True)
                shown_networks = {row['network'] for row in plotted if row['kind'] == kind
                                  and row['batch_size'] == batch and row['speedup'] is not None}
                axis.set_title(f"{reference}, B={batch} ({len(shown_networks)} networks)")
                axis.text(0, 1.03, f"({chr(97 + 2 * row_index + column)})", transform=axis.transAxes, fontweight="bold")
        handles = [Line2D([], [], color=colour, marker=marker, linestyle="none",
                          markersize=3.5, label=label) for _, label, colour, marker in methods]
        figure.legend(handles=handles, ncol=len(methods), loc="outside upper center", frameon=False,
                      columnspacing=.8, handletextpad=.3)
        save_figure(figure, output, "forward_catalogue")
        plt.close(figure)
        if catalogue_only:
            return

        figure, axes = plt.subplots(1, 2, figsize=(5.5, 2.95), sharey=True, layout="constrained")
        for column, reference in enumerate(("OpenDSS", "pandapower")):
            axis = axes[column]
            networks = [network for network in NETWORKS if network[3] == reference]
            for position, (network, title, _, _) in enumerate(networks):
                rows = {row["option"]: row for row in plotted
                        if row["network"] == network and row["batch_size"] == 100}
                offsets = [-.3, -.1, .1, .3] if len(methods) == 4 else [-.24, 0., .24]
                for offset, (option, _, colour, _) in zip(offsets, methods, strict=True):
                    row = rows[option]
                    time_per_instance_ms = 1000 * row["seconds"] / row["batch_size"]
                    axis.bar(position + offset, time_per_instance_ms, width=.18 if len(methods) == 4 else .22,
                             color=colour)
                    if option in ("cudss_gpu", "native_direct_gpu") and row["speedup"] is not None:
                        ratio = f'{row["speedup"]:.2f}×' + ("*" if row["cpu_model_unrecorded"] else "")
                        height = time_per_instance_ms * 1.45
                        if option == "native_direct_gpu":
                            cudss_time_per_instance_ms = (1000 * rows["cudss_gpu"]["seconds"]
                                                         / rows["cudss_gpu"]["batch_size"])
                            height = max(height, cudss_time_per_instance_ms * 1.45 * 3)
                        axis.text(position + offset, height, ratio, color=colour,
                                  ha="center", va="bottom", fontsize=6.5)
            axis.set_xticks(range(len(networks)),
                            [network[1].replace(" ", "\n") if column == 0 else network[1] for network in networks],
                            rotation=0 if column == 0 else 25)
            axis.set_yscale("log")
            axis.set_ylim(.06, 4000)
            axis.set_yticks([.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1000"])
            axis.tick_params(axis="y", labelleft=True)
            axis.set_ylabel("PF time (ms/instance)")
            axis.set_title(f"{reference} comparison")
            axis.text(0, 1.03, f"({chr(97 + column)})", transform=axis.transAxes, fontweight="bold")
        handles = [Patch(color=colour, label=label) for _, label, colour, _ in methods]
        figure.legend(handles=handles, ncol=len(methods), loc="outside upper center", frameon=False,
                      columnspacing=.8, handletextpad=.3)
        save_figure(figure, output, "large_network_comparison")
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--extension", type=Path, help="Frozen native GPU and CPU direct measurements.")
    parser.add_argument("--native-direct", type=Path, help="Measured JAX native LU CPU and GPU rows.")
    parser.add_argument("--catalogue-only", action="store_true",
                        help="Redraw the catalogue without replacing the large-network figure.")
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    document = forward_records(args.extension, args.native_direct)
    (output / "comparison.json").write_text(json.dumps(document, indent=2) + "\n")
    with (output / "comparison.csv").open("w", newline="") as stream:
        fields = list(dict.fromkeys(key for row in document["rows"] for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(document["rows"])
    (output / "appendix.tex").write_text(appendix_tables(document))
    forward_figures(document, output, catalogue_only=args.catalogue_only)
    manifest = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(output.iterdir()) if path.name != "MANIFEST.json"}
    (output / "MANIFEST.json").write_text(json.dumps({"files": manifest}, indent=2) + "\n")
    print(json.dumps({"networks": len({row["network"] for row in document["rows"]}),
                      "rows": len(document["rows"]), "tables": 2}))


if __name__ == "__main__":
    main()
