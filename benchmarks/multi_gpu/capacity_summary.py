"""Report observed capacity boundaries without combining separate maxima."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from benchmarks.multi_gpu.capacity_search import classify_attempt, dimensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--target-gpu-kind", default="NVIDIA H100 80GB HBM3")
    parser.add_argument("--target-memory-mib", type=int, default=81559)
    parser.add_argument("--failure-assessment", type=Path, action="append", default=[],
        help="Add a sealed independent assessment without changing the raw controller outcome.")
    args = parser.parse_args()
    summaries = []
    names = [f"d{gpus}-{axis}" for gpus, axis in (
        (1, "parallel"), (2, "parallel"), (1, "episodes"), (2, "episodes"))]
    names += sorted(path.parent.name for path in args.results.glob("*/search.json")
                    if path.parent.name not in names)
    for name in names:
        gpus = int(name.split("-")[0][1:])
        axis = name.split("-")[1]
        directory = args.results / name
        path = directory / "search.json"
        if not path.exists():
            summaries.append({"name": name, "gpus": gpus, "axis": axis, "phase": "not_started"})
            continue
        status = json.loads(path.read_text())
        assert status["gpus"] == gpus and status["axis"] == axis
        hardware = list(csv.reader(io.StringIO(status["hardware"])))[1:]
        assert len(hardware) == gpus
        models = sorted({row[1].strip() for row in hardware})
        memory_mib = sorted({int(row[3].strip().split()[0]) for row in hardware})
        summary = {"name": name, "gpus": gpus, "axis": axis, "phase": status["phase"],
            "gpu_models": models, "total_memory_mib": memory_mib,
            "matches_target_hardware": models == [args.target_gpu_kind] and memory_mib == [args.target_memory_mib],
            "hostname": status["hostname"], "cpu_models": status["cpu_models"],
            "hardware": status["hardware"], "topology": status["topology"],
            "source_manifest_sha256": status["source_manifest_sha256"],
            "probe_sha256": status["probe_sha256"], "search_sha256": status["search_sha256"],
            "allocator": status["allocator"], "fraction": status["fraction"],
            "attempts": [{key: attempt[key] for key in (
                "label", "B", "E", "requested_updates", "kind", "completed_updates", "last_phase")}
                for attempt in status["attempts"]],
            "search_report": str(path), "search_report_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        if status["phase"] in ("observed_boundary", "confirmed_configuration"):
            confirmed = status["confirmed_maximum"] if status["phase"] == "observed_boundary" else status["confirmed_configuration"]
            adjacent = status["adjacent_oom"] if status["phase"] == "observed_boundary" else None
            if adjacent is not None:
                assert adjacent["local_count"] == confirmed["local_count"] + 1
            reports = {}
            for attempt in ([confirmed, adjacent] if adjacent is not None else [confirmed]):
                report_path = directory / attempt["label"] / "million.json"
                report = json.loads(report_path.read_text())
                log = (report_path.parent / "probe.log").read_text()
                assert classify_attempt(attempt["exit_code"], report, log) == attempt["kind"]
                assert report["script_sha256"] == status["probe_sha256"]
                assert report["selected_device_ids"] == ([] if gpus == 1 else [0, 1])
                assert dimensions(axis, attempt["local_count"], gpus) == (attempt["B"], attempt["E"])
                assert report["global_parallel_envs"] == attempt["B"]
                assert report["global_episode_batch"] == attempt["E"]
                reports[attempt["label"]] = report
            required = ("agents", "physical_devices", "nodes", "steps_per_environment_per_update",
                        "proximal_updates", "dataset")
            if any(field not in report for report in reports.values() for field in required):
                summary.update(phase="boundary_requires_review",
                    reason="A boundary attempt failed before recording the complete repeated environment.")
                summaries.append(summary)
                continue
            for report in reports.values():
                assert report["agents"] == report["physical_devices"] == 1_020_000
                assert report["nodes"] == 1_024_206
                assert report["steps_per_environment_per_update"] == 96
                assert report["proximal_updates"] == 80
                assert report["dataset"]["content_sha256"] == "48d75871d0b1e3b1ea70719851d73be03b9d5f7fbb0e91a8fd9c17959f2af8f0"
            report = reports[confirmed["label"]]
            assert confirmed["kind"] == "passed"
            if adjacent is not None:
                assert adjacent["kind"] == "gpu_oom"
            assert len(report["updates"]) == 11 and report["finite_replicated_state"]
            assert report["nonzero_final_multipliers"]
            assert all(update["cache_size"] == 1 for update in report["updates"])
            assert all(update["metrics"][name] == 0 for update in report["updates"] for name in (
                "invalid_environment_gradient_fraction", "rejected_environment_gradient_fraction"))
            peaks = {}
            with (directory / confirmed["label"] / "nvml.csv").open() as stream:
                for timestamp, uuid, memory_mib, utilization in csv.reader(stream):
                    peaks[uuid.strip()] = max(peaks.get(uuid.strip(), 0), float(memory_mib))
            summary.update(B=confirmed["B"], E=confirmed["E"],
                accumulation_groups=confirmed["E"] // confirmed["B"],
                environment_steps_per_update=confirmed["E"] * 96,
                agent_steps_per_update=confirmed["E"] * 96 * 1_020_000,
                median_update_seconds=report["median_update_seconds"],
                sampled_peak_mib_by_gpu=peaks,
                confirmed_report=str(directory / confirmed["label"] / "million.json"))
            if adjacent is not None:
                summary.update(next_oom_B=adjacent["B"], next_oom_E=adjacent["E"],
                    adjacent_oom_log=str(directory / adjacent["label"] / "probe.log"))
            else:
                summary["claim"] = "Confirmed runnable lower bound; no adjacent GPU-OOM boundary."
        summaries.append(summary)
    for path in args.failure_assessment:
        assessment = json.loads(path.read_text())
        assert assessment["status"] == "approved_device_allocation_failure_assessment" and assessment["sealed"]
        repository = Path(__file__).resolve().parents[2]
        for artifact, digest in assessment["artifact_sha256"].items():
            assert hashlib.sha256((repository / artifact).read_bytes()).hexdigest() == digest, artifact
        boundary = assessment["derived_boundary"]
        confirmed = next(s for s in summaries if s["gpus"] == boundary["gpus"]
            and s["axis"] == boundary["axis"] and s.get("B") == boundary["confirmed_B"]
            and s.get("E") == boundary["confirmed_E"]
            and s["search_report_sha256"] in assessment["artifact_sha256"].values())
        assert confirmed["phase"] in ("observed_boundary", "confirmed_configuration")
        local_count = confirmed["B"] // confirmed["gpus"] if confirmed["axis"] == "parallel" else confirmed["E"] // confirmed["gpus"]
        assert dimensions(confirmed["axis"], local_count + 1, confirmed["gpus"]) == (
            boundary["failed_adjacent_B"], boundary["failed_adjacent_E"])
        reviewed = dict(confirmed)
        reviewed.update(name=confirmed["name"] + "-assessed", phase="assessed_device_allocation_boundary",
            controller_phase=confirmed["phase"], assessment_path=str(path),
            assessment_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            next_device_allocation_failure_B=boundary["failed_adjacent_B"],
            next_device_allocation_failure_E=boundary["failed_adjacent_E"],
            claim=boundary["approved_wording"], same_physical_gpu=boundary["same_physical_gpu"])
        summaries.append(reviewed)
    scope = (f"Target: {args.target_gpu_kind}, {args.target_memory_mib} MiB per GPU. "
        "Other GPU models/capacities are kept separate and cannot certify the target boundary. "
        "Full 1,020,000-agent / 1,024,206-node GradMAP; T=96, K=80. "
        "Separate searches: physical parallel environments use E=B; effective episode batch uses B=D. "
        "A reported maximum requires eleven continuous updates and an explicit GPU OOM or independently "
        "localized device-buffer allocation failure at the next legal size. "
        "These maxima cannot be combined into one untested configuration. "
        "NVML sampling covers the whole process, including construction and compilation; "
        "sampled peaks are lower bounds on actual peak memory. "
        "Results apply to this source, allocator and actual GPU SKU, not a global hardware limit.")
    boundary_phases = ("observed_boundary", "assessed_device_allocation_boundary")
    best = []
    for gpus, axis in ((1, "parallel"), (2, "parallel"), (1, "episodes"), (2, "episodes")):
        candidates = [s for s in summaries if s["gpus"] == gpus and s["axis"] == axis
                      and "B" in s and s["matches_target_hardware"]]
        if candidates:
            best.append(max(candidates, key=lambda s: (
                s["B"] if axis == "parallel" else s["E"], s["phase"] in boundary_phases)))
    summary = {"scope": scope, "complete": len(best) == 4 and all(s["phase"] in boundary_phases for s in best),
        "best_confirmed_configurations": [s["name"] for s in best],
        "other_hardware_confirmed_configurations": [s["name"] for s in summaries
            if "B" in s and not s["matches_target_hardware"]], "boundaries": summaries}
    (args.results / "capacity.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [scope, "", "Run | GPUs | Hardware group | Allocator/fraction | State | Confirmed B | Confirmed E | Next allocation failure B/E | s/update"]
    for boundary in summaries:
        group = "target" if boundary.get("matches_target_hardware") else "other/unallocated"
        prefix = f"{boundary['name']} | {boundary['gpus']} | {group} | " + (
            f"{boundary['allocator']}/{boundary['fraction']}" if "allocator" in boundary else "unassigned") + f" | {boundary['phase']}"
        if "B" in boundary:
            upper = f"{boundary['next_oom_B']}/{boundary['next_oom_E']}" if "next_oom_B" in boundary else "unresolved"
            if "next_device_allocation_failure_B" in boundary:
                upper = f"{boundary['next_device_allocation_failure_B']}/{boundary['next_device_allocation_failure_E']} (independently assessed)"
            lines.append(prefix + f" | {boundary['B']} | {boundary['E']} | "
                f"{upper} | {boundary['median_update_seconds']:.3f}")
        else:
            lines.append(prefix + " | unresolved | unresolved | unresolved | unresolved")
    (args.results / "capacity.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
