"""Export matched measurements and draw the paper figures without simulation."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ENVIRONMENTS = ("hems", "distribution", "coupled")
TITLES = ("HEMS", "DistNetEnv", "TransDistNetEnv")
COLORS = ("#438679", "#507FAF", "#AE5068")
BATTERIES = (0, 3, 6)
plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
})


def export_measurements(records, output, hems_records=None, coupled_records=None):
    """Retain the first test day, all-day summaries and recorded learning points."""
    summary = {}
    common_profiles = None
    common_training_days = None
    run_roots = dict(hems=hems_records or records, distribution=records,
                     coupled=coupled_records or records)
    for environment in ENVIRONMENTS:
        for mode in ("limited", "ignored"):
            name = f"{environment}_{mode}"
            run = run_roots[environment] / name
            trace_paths = sorted((run / "traces").glob("test_*.npz"))
            assert len(trace_paths) == 3, (name, len(trace_paths))
            traces = [dict(np.load(path)) for path in trace_paths]
            profiles = {key: np.stack([day[key] for day in traces]) for key in
                        ("demand_kW", "solar_kW", "import_price_GBP_per_kWh", "export_price_GBP_per_kWh")}
            if common_profiles is None:
                common_profiles = profiles
            for key in profiles:
                np.testing.assert_array_equal(profiles[key], common_profiles[key])
            np.savez_compressed(output / f"{name}.npz", **traces[0])
            points = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
            receipts = [json.loads(path.read_text()) for path in sorted((run / "episode_batches").glob("*.json"))]
            assert len(receipts) == 300, name
            assert all(len(receipt["source_block_ids"]) == 500 for receipt in receipts), name
            training_days = [{key: receipt[key] for key in
                             ("source_block_ids", "key_data", "key_rule", "key_impl", "update", "episode_length")}
                             for receipt in receipts]
            if common_training_days is None:
                common_training_days = training_days
            assert training_days == common_training_days, name
            metrics = {
                "cost_GBP": float(np.mean([day["agent_cost_GBP"].sum() for day in traces])),
                "failed_steps": int(sum(np.count_nonzero(~day["network_solver_converged"]) for day in traces)),
                "terminal_deficit_kWh": float(np.mean([
                    np.maximum(600. - day["soc_kWh"][-1, BATTERIES], 0).sum() for day in traces])),
                "terminal_energy_kWh": np.mean([day["soc_kWh"][-1, BATTERIES] for day in traces], axis=0).tolist(),
            }
            for key in traces[0]:
                if key.startswith("normalized_violations_"):
                    metrics[key] = float(np.mean([day[key].sum() for day in traces]))
                elif key.startswith("agent_violations_"):
                    metrics[key] = float(np.mean([day[key].sum(axis=0).mean() for day in traces]))
            summary[name] = dict(
                run=str(run), selection=json.loads((run / "selection.json").read_text()),
                metadata=json.loads((run / "metadata.json").read_text()),
                learning=[{key: point[key] for key in ("kind", "step", "metrics")} for point in points
                          if point["kind"] == "train" or point.get("split") == "validation"],
                test=metrics,
                daily=[dict(day=index, cost_GBP=float(day["agent_cost_GBP"].sum()),
                            terminal_deficit_kWh=float(np.maximum(600. - day["soc_kWh"][-1, BATTERIES], 0).sum()),
                            terminal_energy_kWh=day["soc_kWh"][-1, BATTERIES].tolist(),
                            failed_steps=int(np.count_nonzero(~day["network_solver_converged"])),
                            worst_headroom=float(target_headroom(environment, [day]).min()),
                            normalized_violations={key.removeprefix("normalized_violations_"): float(day[key].sum())
                                for key in day if key.startswith("normalized_violations_")})
                       for index, day in enumerate(traces)],
                trace_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in trace_paths},
            )
            if environment != "hems":
                assert all(np.all(day["without_action_converged"]) for day in traces), name
                if environment == "coupled":
                    summary[name]["action_removal"] = [dict(
                        day=index, hour=hour,
                        power_kW=day["device_action_power_kW"][hour, BATTERIES].tolist(),
                        current_A=float(day["transmission_line_current_A"][hour, 28].max()),
                        current_without_A_B_C=day["without_action_current"][hour, :, 28].max(axis=-1).tolist(),
                    ) for index, day in enumerate(traces) for hour in range(24)]
        on, off = (summary[f"{environment}_{mode}"] for mode in ("limited", "ignored"))
        on_traces = [dict(np.load(path)) for path in sorted((Path(on["run"]) / "traces").glob("test_*.npz"))]
        off_traces = [dict(np.load(path)) for path in sorted((Path(off["run"]) / "traces").glob("test_*.npz"))]
        on["mean_absolute_power_change_kW"] = np.mean([
            np.abs(a["device_action_power_kW"][:, BATTERIES] - b["device_action_power_kW"][:, BATTERIES])
            for a, b in zip(on_traces, off_traces)], axis=(0, 1)).tolist()
        power_change = np.stack([a["device_action_power_kW"][:, BATTERIES] - b["device_action_power_kW"][:, BATTERIES]
                                 for a, b in zip(on_traces, off_traces)])
        margin_on, margin_off = [target_headroom(environment, traces) for traces in (on_traces, off_traces)]
        violations = margin_off < 0
        on["paired_constraint_response"] = dict(
            off_violating_intervals=int(np.count_nonzero(violations)),
            on_violating_intervals=int(np.count_nonzero(margin_on < 0)),
            off_worst_headroom=float(margin_off.min()), on_worst_headroom=float(margin_on.min()),
            mean_headroom_change_at_off_violation=(float((margin_on - margin_off)[violations].mean()) if violations.any() else None),
            mean_power_change_kW_at_off_violation=(power_change[violations].mean(axis=0).tolist() if violations.any() else None),
            intervals=[dict(day=int(day), hour=int(hour),
                            off_headroom=float(margin_off[day, hour]), on_headroom=float(margin_on[day, hour]),
                            off_power_kW=off_traces[day]["device_action_power_kW"][hour, BATTERIES].tolist(),
                            on_power_kW=on_traces[day]["device_action_power_kW"][hour, BATTERIES].tolist())
                       for day, hour in np.argwhere(violations)],
        )
        print(environment, "on", on["test"], "off", off["test"], flush=True)
    (output / "measurements.json").write_text(json.dumps(summary, indent=2) + "\n")


def target_headroom(environment, traces):
    """Smallest target-grid headroom per interval; negative means violation."""
    if environment == "hems":
        power = np.stack([day["substation_power_kW"] for day in traces])
        return np.minimum(800 - power, 600 + power)
    if environment == "distribution":
        low = np.stack([np.min([day[f"v_min_{phase}_pu"] for phase in "ABC"], axis=0) for day in traces])
        high = np.stack([np.max([day[f"v_max_{phase}_pu"] for phase in "ABC"], axis=0) for day in traces])
        return np.minimum(low - .95, 1.05 - high)
    loading = np.stack([day["transmission_line_loading"] for day in traces])
    return 1 - loading.max(axis=(-1, -2))


def save(figure, output, name):
    for extension in ("pdf", "png"):
        figure.savefig(output / f"{name}.{extension}", dpi=300, bbox_inches="tight", pad_inches=.03)
    plt.close(figure)


def plot_measurements(output):
    summary = json.loads((output / "measurements.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.3), layout="constrained")
    for column, (environment, title) in enumerate(zip(ENVIRONMENTS, TITLES)):
        points = summary[f"{environment}_limited"]["learning"]
        for split, color, style in (("train", COLORS[1], "-"), ("evaluation", COLORS[2], "--o")):
            # Step zero's training record is a discarded warm-up update, not an initial-policy rollout.
            selected = [p for p in points if p["kind"] == split and (split != "train" or p["step"] > 0)]
            for row, key in enumerate(("cost" if split == "train" else "economic_cost_mean",
                                       "normalized_constraint_violation_mean")):
                updates = [p["step"] for p in selected]
                values = np.asarray([p["metrics"][key] for p in selected])
                if split == "train":
                    # Each plotted point ends a complete five-update window.
                    values = np.convolve(values, np.ones(5) / 5, mode="valid")
                    updates = updates[4:]
                axes[row, column].plot(updates, values, style, color=color, markersize=2.5,
                    label="Training" if split == "train" else "Validation")
        axes[0, column].set_title(title)
        for row in range(2):
            axes[row, column].axvline(summary[f"{environment}_limited"]["selection"]["step"],
                                     color="#999999", linewidth=.7, linestyle=":")
            axes[row, column].set(xlabel="Learner update", xticks=(0, 150, 300))
            axes[row, column].grid(alpha=.15)
    axes[0, 0].set_ylabel("Cost (GBP/day)")
    axes[1, 0].set_ylabel("Normalized violation")
    axes[0, 0].legend(frameon=False)
    save(fig, output, "learning")

    fig = plt.figure(figsize=(6.5, 8.0), layout="constrained")
    grid = fig.add_gridspec(6, 3, height_ratios=(.55, 1, 1, 1, 1.05, 1.05))
    boundaries = np.arange(25)
    tariff = fig.add_subplot(grid[0, :])
    first = np.load(output / "hems_limited.npz")
    tariff.stairs(first["import_price_GBP_per_kWh"][:, 0], boundaries, baseline=None, color="#303030", label="Import")
    tariff.stairs(first["export_price_GBP_per_kWh"][:, 0], boundaries, baseline=None, linestyle="--", color="#888888", label="Export")
    tariff.set(ylabel="GBP/kWh", xlim=(0, 24), xticks=(0, 6, 12, 18, 24))
    tariff.legend(frameon=False, ncols=2, loc="upper left")
    axes = np.array([[fig.add_subplot(grid[row + 1, col]) for col in range(3)] for row in range(5)])
    for column, (environment, title) in enumerate(zip(ENVIRONMENTS, TITLES)):
        for mode, style, color in (("limited", "-", "#438679"), ("ignored", "--", "#777777")):
            trace = np.load(output / f"{environment}_{mode}.npz")
            for battery in range(3):
                ax = axes[battery, column]
                ax.stairs(trace["device_action_power_kW"][:, BATTERIES[battery]], boundaries,
                          baseline=None, linestyle=style, color=color)
                ax.set_ylim(-315, 315)
        for row, mode in ((3, "ignored"), (4, "limited")):
            trace = np.load(output / f"{environment}_{mode}.npz")
            ax = axes[row, column]
            ax.set_title("Target penalty off" if mode == "ignored" else "Target penalty on", fontsize=7, pad=3)
            if environment == "hems":
                power = trace["substation_power_kW"]
                ax.stairs(power, boundaries, baseline=0, fill=True, color="#5E6B7C", alpha=.16)
                ax.stairs(power, boundaries, baseline=None, color="#5E6B7C")
                for limit in (-600, 800):
                    ax.axhline(limit, color="#777777", linestyle="--", linewidth=.8)
                ax.set(ylim=(-1550, 1250), yticks=(-1500, -600, 0, 800), ylabel="PCC power (kW)")
            elif environment == "distribution":
                for phase, color in zip("ABC", COLORS):
                    low, high = trace[f"v_min_{phase}_pu"], trace[f"v_max_{phase}_pu"]
                    ax.stairs(high, boundaries, baseline=low, fill=True, color=color, alpha=.12)
                    ax.stairs(low, boundaries, baseline=None, color=color, linewidth=.85)
                    ax.stairs(high, boundaries, baseline=None, color=color, linewidth=.85, label=f"Phase {phase}")
                highest = np.max([trace[f"v_max_{phase}_pu"] for phase in "ABC"], axis=0)
                lowest = np.min([trace[f"v_min_{phase}_pu"] for phase in "ABC"], axis=0)
                ax.stairs(np.maximum(highest, 1.05), boundaries, baseline=1.05,
                          fill=True, color="#AE5068", alpha=.3)
                ax.stairs(np.minimum(lowest, .95), boundaries, baseline=.95,
                          fill=True, color="#AE5068", alpha=.3)
                for limit in (.95, 1.05):
                    ax.axhline(limit, color="#777777", linestyle="--", linewidth=.8)
                ax.text(.98, .92, f"{lowest.min():.4f}–{highest.max():.4f}", transform=ax.transAxes,
                        ha="right", va="top", fontsize=7,
                        color="#AE5068" if highest.max() > 1.05 or lowest.min() < .95 else "#333333")
                ax.set(ylim=(.915, 1.115), yticks=(.95, 1., 1.05, 1.1), ylabel="Voltage (pu)")
            else:
                loading = 100 * trace["transmission_line_loading"]
                low, high = loading.min(axis=(1, 2)), loading.max(axis=(1, 2))
                ax.stairs(high, boundaries, baseline=low, fill=True, color="#507FAF", alpha=.16)
                ax.stairs(low, boundaries, baseline=None, color="#507FAF", linewidth=.85)
                ax.stairs(high, boundaries, baseline=None, color="#507FAF", linewidth=.85, label="All branch ends")
                ax.stairs(loading[:, 28].max(axis=-1), boundaries, baseline=None,
                          color="#AE5068", linewidth=.85, label="21–22")
                ax.stairs(np.maximum(high, 100), boundaries, baseline=100,
                          fill=True, color="#AE5068", alpha=.3)
                ax.axhline(100, color="#777777", linestyle="--", linewidth=.8)
                ax.text(.03, .08, f"max {high.max():.2f}%", transform=ax.transAxes,
                        ha="left", va="bottom", fontsize=7,
                        color="#AE5068" if high.max() > 100 else "#333333")
                ax.set(ylim=(-5, 145), yticks=(0, 50, 100), ylabel="Current / limit (%)")
        axes[0, column].set_title(title, pad=7)
        locations = (("Common PCC",) * 3 if column == 0 else
                     ("632-A (upstream)", "675-A (downstream)", "680-A (lateral)") if column == 1 else
                     ("Case30 bus 7", "Case30 bus 21", "Case30 bus 30"))
        for row, location in enumerate(locations):
            axes[row, column].text(.02, .06, location, transform=axes[row, column].transAxes,
                                   fontsize=6.5, color="#555555")
        for row in range(5):
            if row < 3:
                axes[row, column].axhline(0, color="#999999", linewidth=.65)
            axes[row, column].set(xlim=(0, 24), xticks=(0, 6, 12, 18, 24))
            if row < 4:
                axes[row, column].tick_params(labelbottom=False)
            if column == 0 and row < 3:
                axes[row, column].set_ylabel(f"Battery {'ABC'[row]} (kW)\n+ charge")
        axes[4, column].set_xlabel("Time (h)")
        if column > 0:
            axes[4, column].legend(ncols=3 if column == 1 else 2, frameon=False,
                loc="upper center", bbox_to_anchor=(.5, -.46), handlelength=.8,
                columnspacing=.5, fontsize=6)
    fig.legend([Line2D([], [], color="#438679"), Line2D([], [], color="#777777", linestyle="--")],
        ["Target grid penalty on", "Target grid penalty off"], loc="outside lower center", ncols=2, frameon=False)
    save(fig, output, "dispatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--hems-records", type=Path)
    parser.add_argument("--coupled-records", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.records:
        export_measurements(args.records, args.output, args.hems_records, args.coupled_records)
    plot_measurements(args.output)
