"""Compare the paper replay with the paired measurements from PR 128."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics

import numpy as np

from scripts.interleaved import REPEATS, WARMUPS, round_orders

REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "data/sparse-solver-timings.csv.gz"
)
METHODS = {
    "pr": "native_gpu",
    "cudss": "cudss_gpu",
    "sim-own_lu": "sim-own_lu",
    "sim-cudss": "sim-cudss",
}


def validate_rounds(trace, phase):
    """Check that each timed round uses the recorded order without overlap."""
    label = f"{trace['network']}-b{trace['B']}/{phase}"
    runs = trace[phase]
    methods = runs["methods"]
    assert runs["warmup"] + runs["timed"] == round_orders(methods, label), label
    assert len(runs["warmup"]) == WARMUPS and len(runs["timed"]) == REPEATS
    last = 0
    for i, order in enumerate(runs["timed"]):
        for method in order:
            start, end = methods[method]["intervals_ns"][i]
            assert last <= start < end, (label, i, method)
            last = end
    for method, report in methods.items():
        elapsed = [b - a for a, b in report["intervals_ns"]]
        assert len(elapsed) == REPEATS
        median = statistics.median(elapsed) * 1e-6 / trace["B"]
        assert abs(median - report["ms_per_instance"]) < 1e-9, (label, method)


def pooled_times(directory, rechecks):
    """Pool all timed calls for repeated batches. Return milliseconds per batch."""
    times = {}
    if not rechecks:
        return times
    groups = [set((root / "interleaved").glob("*/trace.json")) for root in rechecks]
    names = {file.parent.name for group in groups for file in group}
    assert names and all(len(group) == len(names) for group in groups)
    for name in sorted(names):
        folders = [root / "interleaved" / name for root in (directory, *rechecks)]
        traces = [json.loads((folder / "trace.json").read_text()) for folder in folders]
        first = traces[0]
        for key in ("gpu_uuid", "network", "B", "jax", "power_sha256", "initial_sha256"):
            assert all(t.get(key) == first.get(key) for t in traces), (name, key)
        for phase in ("forward", "joint"):
            methods = first[phase]["methods"]
            for trace in traces:
                validate_rounds(trace, phase)
                assert trace[phase]["methods"].keys() == methods.keys()
            for method in methods:
                elapsed = []
                for folder, trace in zip(folders, traces, strict=True):
                    report = trace[phase]["methods"][method]
                    assert report["finite"] and not report["varied_instances"]
                    with np.load(folder / f"{phase}-{method}.npz") as arrays:
                        if trace is first:
                            mask = arrays["converged"]
                        np.testing.assert_array_equal(arrays["converged"], mask)
                    elapsed.extend(end - start for start, end in report["intervals_ns"])
                times[first["network"], first["B"], phase, method] = (
                    statistics.median(elapsed) * 1e-6
                )
    return times


def compare(directory):
    traces = {}
    intervals = []
    for path in sorted((directory / "interleaved").glob("*/trace.json")):
        trace = json.loads(path.read_text())
        case, batch = trace["network"], trace["B"]
        if trace["kind"] == "transmission":
            assert trace["fixed_start_accessed"] is False
        for phase in ("forward", "joint"):
            validate_rounds(trace, phase)
            for method, record in trace[phase]["methods"].items():
                traces[case, batch, phase, method] = trace, record
                intervals.extend(record["intervals_ns"])
    assert len({trace["gpu_uuid"] for trace, _ in traces.values()}) == 1
    intervals.sort()
    assert all(
        end <= next_start for (_, end), (next_start, _) in zip(intervals, intervals[1:])
    )
    gpu = next(iter(traces.values()))[0]["gpu"]
    with gzip.open(REFERENCE, "rt") as stream:
        for row in csv.DictReader(stream):
            phase, method, case, batch = (
                row["phase"],
                row["method"],
                row["network"],
                int(row["B"]),
            )
            if (
                row["gpu"] != gpu
                or batch not in (1, 100)
                or method not in METHODS
                or phase not in ("forward", "joint")
            ):
                continue
            key = (case, batch, phase, METHODS[method])
            if key not in traces:
                continue
            trace, record = traces.pop(key)
            old = (
                statistics.median(
                    float(row[f"batch_seconds_{i+1}"]) for i in range(REPEATS)
                )
                * 1000
                / batch
            )
            new = record["ms_per_instance"]
            note = []
            if trace["power_sha256"] != row["power_sha256"]:
                note.append("inputs")
            if (
                row["initial_sha256"]
                and trace.get("initial_sha256") != row["initial_sha256"]
            ):
                note.append("start")
            if int(row["converged"]) != record["converged"]:
                note.append("status")
            if row["batch_iterations"] and int(row["batch_iterations"]) != record.get(
                "batch_iterations"
            ):
                note.append("iterations")
            if int(row["converged"]) != batch or record["converged"] != batch:
                note.append("partial")
            if (
                record["varied_instances"]
                or not record["finite"]
                or row["finite"] != "True"
                or int(row["varied_instances"])
            ):
                note.append("unstable")
            if phase == "joint" and case.startswith("ACTIVSg"):
                note.append("objective")
            yield dict(
                network=case,
                kind=row["kind"],
                B=batch,
                phase=phase,
                method=method,
                pr_ms=old,
                rerun_ms=new,
                ratio=new / old,
                differences=" ".join(note),
            )
    # Keep every new measurement, even on a GPU or batch absent from PR 128.
    method_names = {name: label for label, name in METHODS.items()}
    for (case, batch, phase, method), (trace, record) in traces.items():
        yield dict(
            network=case, kind=trace["kind"], B=batch, phase=phase,
            method=method_names[method], pr_ms=None, rerun_ms=record["ms_per_instance"],
            ratio=None, differences="no reference",
        )


def write_rows(path, rows, fields):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    rows = list(compare(directory))
    write_rows(directory / "pr-comparison.csv", rows, list(rows[0]))
    groups = defaultdict(list)
    for row in rows:
        if not row["differences"]:
            groups[row["kind"], row["B"], row["phase"], row["method"]].append(
                row["ratio"]
            )
    summary = [
        dict(
            kind=kind,
            B=batch,
            phase=phase,
            method=method,
            count=len(ratios),
            geomean=statistics.geometric_mean(ratios),
            median=statistics.median(ratios),
            minimum=min(ratios),
            maximum=max(ratios),
        )
        for (kind, batch, phase, method), ratios in sorted(groups.items())
    ]
    write_rows(directory / "pr-summary.csv", summary, (
        "kind", "B", "phase", "method", "count", "geomean", "median", "minimum", "maximum",
    ))
    print(
        f"Comparable measurements: {sum(len(g) for g in groups.values())}/{len(rows)}"
    )
