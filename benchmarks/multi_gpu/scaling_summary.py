"""Compare completed fixed-work GPU pairs and preserve unpaired outcomes."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics


def point_timings(report):
    updates = report["updates"]
    times = [update["seconds"] for update in updates]
    return {
        "update_seconds": statistics.median(times),
        "minimum_update_seconds": min(times),
        "maximum_update_seconds": max(times),
        "provider_and_update_seconds": statistics.median(
            update["provider_and_update_seconds"] for update in updates[1:]),
        "compile_and_discarded_warmup_seconds": report["phase_seconds"]["compile_and_discarded_warmup"],
        "recorded_setup_and_warmup_seconds": sum(report["phase_seconds"].values()),
        "measurement_count": len(times),
    }


def assert_same_work(reference, observed):
    for name in ("feeders", "agents", "nodes", "parameter_count", "script_sha256",
                 "global_parallel_envs", "global_episode_batch", "dataset",
                 "steps_per_environment_per_update", "proximal_updates",
                 "policy_updates_per_dual_update", "profile_mapping_sha256",
                 "allocation_environment", "runtime"):
        assert reference[name] == observed[name], name
    for name in ('variant', 'physical_variant', 'fleet', 'fleet_sampling',
                 'shared_weather_observation', 'gradient_anomalies', 'dual_learning_rates',
                 'support_source_sha256', 'probe_source_sha256'):
        assert reference.get(name) == observed.get(name), name
    assert [u["source_block_ids"] for u in reference["updates"]] == [
        u["source_block_ids"] for u in observed["updates"]]
    assert len(reference["updates"]) == len(observed["updates"]) == 11


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    pairs = []
    outcomes = []
    mesh_controls = []
    for job in sorted(args.results.iterdir()):
        if not job.is_dir():
            continue
        statuses = {}
        hardware_path = job / "hardware-cpu.json"
        hardware = json.loads(hardware_path.read_text()) if hardware_path.exists() else {}
        status_path = job / "exit-status.tsv"
        if status_path.exists():
            for label, status in csv.reader(status_path.open(), delimiter="\t"):
                statuses[label] = int(status)
        reports = {path.parent.name: json.loads(path.read_text())
                   for path in job.glob("*/million.json")}
        for label in sorted(statuses.keys() | reports.keys()):
            report = reports.get(label)
            outcomes.append({"job": job.name, "point": label,
                "report_available": report is not None,
                "phase": report["phase"] if report is not None else None,
                "completed_updates": len(report["updates"]) if report is not None else None,
                "exit_code": statuses.get(label)})
        for serial_path in sorted(job.glob("b*-d1/million.json")):
            parallel_path = serial_path.parent.with_name(
                serial_path.parent.name.replace("-d1", "-d2")) / "million.json"
            if not parallel_path.exists():
                continue
            serial = json.loads(serial_path.read_text())
            parallel = json.loads(parallel_path.read_text())
            if not all(report["phase"] == "complete" for report in (serial, parallel)):
                continue
            if any(statuses.get(path.parent.name) != 0 for path in (serial_path, parallel_path)):
                continue
            assert_same_work(serial, parallel)
            assert serial["selected_device_ids"] == []
            assert parallel["selected_device_ids"] == [0, 1]
            one = point_timings(serial)
            two = point_timings(parallel)
            saving = one["update_seconds"] - two["update_seconds"]
            extra_setup = two["recorded_setup_and_warmup_seconds"] - one["recorded_setup_and_warmup_seconds"]
            pairs.append({"job": job.name, "agents": serial["agents"], "nodes": serial["nodes"],
                "global_B": serial["global_parallel_envs"], "global_E": serial["global_episode_batch"],
                "gpu": serial["runtime"]["jax"]["devices"][0]["kind"],
                "cpu_models": hardware.get("cpu_models", []), "node": hardware.get("hostname"),
                "hardware_reference": str(job / "job.log"),
                "serial": one, "parallel": two,
                "speedup": one["update_seconds"] / two["update_seconds"],
                "paired_update_speedups": [serial_update["seconds"] / parallel_update["seconds"]
                    for serial_update, parallel_update in zip(serial["updates"], parallel["updates"], strict=True)],
                "maximum_paired_cost_absolute_difference": max(
                    abs(serial_update["metrics"]["cost"] - parallel_update["metrics"]["cost"])
                    for serial_update, parallel_update in zip(serial["updates"], parallel["updates"], strict=True)),
                "estimated_setup_amortization_updates": max(0, math.ceil(extra_setup / saving))
                    if saving > 0 else None,
                "episode_ids_match": True, "scientific_configuration_matches": True,
                "serial_report": str(serial_path), "parallel_report": str(parallel_path)})
        for label, report in sorted(reports.items()):
            if not label.endswith("-d1mesh") or report["phase"] != "complete" or statuses.get(label) != 0:
                continue
            assert report["selected_device_ids"] == [0]
            control = {"job": job.name, "point": label, "global_B": report["global_parallel_envs"],
                "global_E": report["global_episode_batch"], "timings": point_timings(report),
                "scope": "Single physical GPU using the existing one-device mesh entry. Same-job comparisons are explicit; absent peers are not inferred."}
            for suffix, name in (("-d1", "ordinary_single"), ("-d2", "two_gpus")):
                peer_label = label.replace("-d1mesh", suffix)
                peer = reports.get(peer_label)
                if peer is not None and peer["phase"] == "complete" and statuses.get(peer_label) == 0:
                    assert_same_work(report, peer)
                    control[name] = point_timings(peer)
                    control[name + "_episode_ids_match"] = True
            mesh_controls.append(control)
    pairs.sort(key=lambda pair: (pair["job"], pair["global_B"]))
    summary = {"scope": "Same-work strong scaling on each allocated node. Both paths use identical global B/E,T96,K80,source episodes and model. Independent fresh processes; medians of11 synchronized updates after discarded warmup.",
        "provider_timing_scope": "Provider-plus-update median uses updates2-11 because update1 reuses a prefetched warmup batch.",
        "setup_scope": "Sum of recorded phases, excluding Python import and unrecorded artifact/checkpoint/logging costs. Configuration already includes early collective initialization; it is not added twice. File-system and driver caches are not reset between fresh processes, so amortization is an approximate observed-run estimate, not a controlled cold-start guarantee.",
        "claim_boundary": "Sparse observed points are not a precise or monotonic crossover. Capacity-only or failed points have no finite speedup. Equal scientific configuration does not imply exact floating-point state equality; prior large-network differences remain. No convergence/sample-efficiency speedup claim.",
        "pairs": pairs, "outcomes": outcomes, "single_device_mesh_controls": mesh_controls}
    (args.results / "strong-scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = ["GPU strong scaling: fixed scientific work", summary["scope"], "",
        "Job | Agents | B=E | SingleGPU s/update | TwoGPU s/update | Speedup"]
    for pair in pairs:
        lines.append(f"{pair['job']} | {pair['agents']} | {pair['global_B']} | "
            f"{pair['serial']['update_seconds']:.6f} | {pair['parallel']['update_seconds']:.6f} | "
            f"{pair['speedup']:.3f}x")
    lines += ["", summary["provider_timing_scope"], summary["setup_scope"], summary["claim_boundary"]]
    lines.append("Hardware:")
    for job in sorted({pair["job"] for pair in pairs}):
        pair = next(pair for pair in pairs if pair["job"] == job)
        lines.append(f"{job}: CPU {', '.join(pair['cpu_models'])}; GPU {pair['gpu']}; node {pair['node']}; topology in {pair['hardware_reference']}")
    lines.append("Single-device mesh controls:")
    for control in mesh_controls:
        lines.append(f"{control['job']} {control['point']}: mesh {control['timings']['update_seconds']:.6f}s/update; "
            f"same-job ordinary {control.get('ordinary_single', {}).get('update_seconds')}; "
            f"same-job two GPUs {control.get('two_gpus', {}).get('update_seconds')}")
    (args.results / "strong-scaling.txt").write_text("\n".join(lines) + "\n")
    if not pairs:
        return
    os.environ.setdefault("MPLCONFIGDIR", str(args.results / "matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10.5, 5.1))
    for job in sorted({pair["job"] for pair in pairs}):
        group = sorted((pair for pair in pairs if pair["job"] == job), key=lambda pair: pair["global_B"])
        agents = group[0]["agents"]
        count = f"{agents / 1_000_000:g}M" if agents >= 1_000_000 else f"{agents / 1_000:g}k"
        model = group[0]["gpu"].replace("NVIDIA ", "").replace("80GB ", "")
        label = f"{count} / {model}"
        if job.endswith("-fine") or job.endswith("-check"):
            label += " (rev.)"
        ax.plot([pair["global_B"] for pair in group], [pair["speedup"] for pair in group],
                marker="o", linewidth=1.8, label=label)
    ax.axhline(1, color="0.3", linestyle="--", linewidth=1)
    ticks = sorted({pair["global_B"] for pair in pairs})
    ax.set_xscale("log")
    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
    ax.set_xlabel("Number of parallel envs")
    ax.set_ylabel("Two-GPU speedup")
    ax.legend(frameon=False, fontsize=8, ncol=len({pair["job"] for pair in pairs}),
              loc="upper center", bbox_to_anchor=(.5, 1.16))
    ax.spines[["top", "right"]].set_visible(False)
    hardware = sorted({(" / ".join(pair["cpu_models"]), pair["gpu"]) for pair in pairs})
    caption = "B = E, T = 96, K = 80; medians of 11 post-warmup updates; default single-GPU baseline.\n"
    caption += "\n".join(f"CPU: {cpu}; GPU: {gpu}" for cpu, gpu in hardware)
    fig.text(.02, .02, caption, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, .12, 1, 1))
    for suffix in ("png", "pdf"):
        fig.savefig(args.results / f"strong-scaling.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
