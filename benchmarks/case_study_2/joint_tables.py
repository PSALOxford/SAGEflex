"""Qualify paired whole-batch derivatives and render the two appendix comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmarks.case_study_2.joint_direct import CATALOG, DIRECTION_SEED, METHODS, ROOT, digest

VOLTAGE_TOLERANCE = 2e-5
PAIRS = (("native_gpu", "cudss_gpu"), ("native_gpu", "klu_cpu"),
         ("native_cpu", "klu_cpu"), ("cudss_gpu", "klu_cpu"))
KINDS = ("distribution", "transmission")


def maximum(values):
    finite = [float(v) for v in values if np.isfinite(v)]
    return max(finite) if finite else None


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measurement(run, case, method, width):
    failure = None, None
    for directory in ("pf", "replay", "clean-joint/default", "clean-joint/platform"):
        path = run / directory / method / case / f"b{width}.json"
        if path.is_file():
            report = json.loads(path.read_text())
            if report.get("schema") != "per_load_v1":
                continue
            if report.get("phase") == "complete":
                return report, path
            if report.get("phase") == "failed" and directory in ("pf", "replay"):
                failure = report, path
    return failure


def reference_derivative(scenario, name, kind):
    samples = scenario["fd"][name]
    if not samples or not samples[-1]["converged"] or samples[-1]["derivative"] is None:
        return None
    last = samples[-1]["derivative"]
    if kind == "distribution":
        return last
    if len(samples) < 2 or samples[-2]["derivative"] is None or not samples[-2]["converged"]:
        return None
    previous = samples[-2]["derivative"]
    if abs(last - previous) > 2e-4 * max(1., abs(last)):
        return None
    return (4 * last - previous) / 3


def qualify(run, case, kind, width, external, rows, method):
    record, path = measurement(run, case, method, width)
    output = dict(case=case, kind=kind, batch=width, method=method, status="pending", median_ms=None,
                  differentiated_loads=None, preparation_s=None, joint_compile_s=None, first_joint_execution_s=None,
                  central_converged=0, forward_checked=0, accepted=0, fd_checks=0,
                  max_external_fd_error=None, reason=None, source=None, source_sha256=None)
    gradients = None
    valid = np.zeros(width, dtype=bool)
    sanity = []
    derivatives = []
    if record is None:
        return output, gradients, valid, sanity, derivatives
    output.update(status=record["phase"], source=str(path.relative_to(ROOT)), source_sha256=digest(path),
                  differentiated_loads=record.get("differentiated_loads"), preparation_s=record.get("preparation_s"),
                  joint_compile_s=record.get("joint_compile_s"), first_joint_execution_s=record.get("first_execution_s"))
    if record["phase"] == "failed":
        output["reason"] = record.get("failed_stage", "") + " " + record.get("error", "")
    else:
        joint = record["joint"]
        assert len(joint["samples_s"]) == record["repeats"] == 5
        assert np.isclose(joint["median_s"], np.median(joint["samples_s"]))
        output.update(median_ms=1000 * joint["median_s"], central_converged=sum(joint["converged"]))
        gradient_path = path.with_name(f"b{width}-load-gradient.npy")
        gradients = np.load(gradient_path, mmap_mode="r")
        assert gradients.shape == (width, record["differentiated_loads"])
        signs = np.random.default_rng(DIRECTION_SEED).choice((-1., 1.), size=gradients.shape[1])
        for name, projection in (("sum", gradients.sum(axis=1)), ("signed", gradients @ signs)):
            recorded = np.asarray(joint["gradient_" + name], dtype=float)
            np.testing.assert_array_equal(np.isfinite(recorded), np.isfinite(projection))
            mask = np.isfinite(projection)
            np.testing.assert_allclose(recorded[mask], projection[mask], rtol=2e-12, atol=2e-13)
    voltage_path = path.with_name(f"b{width}-voltage.npy")
    if external is None or not voltage_path.is_file() or "forward" not in record:
        return output, gradients, valid, sanity, derivatives
    report, reference_voltage = external
    assert report["multipliers_sha256"] == record["multipliers_sha256"]
    assert np.isclose(report["normalization"], record["load_normalization"], rtol=5e-15)
    voltage = np.load(voltage_path, mmap_mode="r")
    for i, reference in enumerate(report["scenarios"][:width]):
        finite = np.isfinite(voltage[i]).all() and reference["finite"]
        difference = np.abs(reference_voltage[i] - voltage[i]) if finite else None
        rated = float(difference[rows].max()) if finite else None
        all_nodes = float(difference.max()) if finite else None
        forward_ok = bool(record["forward"]["converged"][i] and reference["converged"] and
                          finite and rated <= VOLTAGE_TOLERANCE)
        objective = record["forward"]["objective"][i]
        external_objective = reference["objective"]
        obj_error = abs(objective-external_objective) if objective is not None and external_objective is not None else None
        sane = dict(case=case, batch=width, method=method, scene=i, solver_converged=record["forward"]["converged"][i],
                    external_converged=reference["converged"], rated_error_pu=rated, all_error_pu=all_nodes,
                    objective_error=obj_error, accepted=forward_ok)
        sanity.append(sane)
        if gradients is None:
            continue
        valid[i] = (forward_ok and joint["converged"][i] and joint["finite_gradient"][i] and
                    joint["objective"][i] is not None and np.isfinite(gradients[i]).all())
        if not valid[i] or gradients.shape[1] == 0:
            continue
        np.testing.assert_allclose(objective, joint["objective"][i], rtol=2e-6, atol=2e-7)
        for name in ("sum", "signed"):
            derivative = reference_derivative(reference, name, kind)
            adjoint = joint["gradient_" + name][i]
            if derivative is None or adjoint is None:
                continue
            derivatives.append(dict(case=case, batch=width, method=method, scene=i, direction=name,
                                    external=derivative, adjoint=adjoint,
                                    scaled_error=abs(derivative-adjoint)/max(1., abs(derivative))))
    output.update(forward_checked=sum(x["accepted"] for x in sanity), accepted=int(valid.sum()),
                  fd_checks=len(derivatives), max_external_fd_error=maximum([x["scaled_error"] for x in derivatives]))
    return output, gradients, valid, sanity, derivatives


def compare(case, kind, width, measured):
    comparisons = []
    for first, second in PAIRS:
        _, a, amask, _, _ = measured[first]
        _, b, bmask, _, _ = measured[second]
        indices = np.flatnonzero(amask & bmask)
        if a is not None and a.shape[1] == 0:
            indices = indices[:0]
        absolute, relative = [], []
        for i in indices:
            error = np.max(np.abs(a[i] - b[i]))
            absolute.append(error)
            relative.append(error / max(1e-12, np.max(np.abs(b[i]))))
        comparisons.append(dict(case=case, kind=kind, batch=width, method=first, reference=second,
                                count=len(indices), max_abs=maximum(absolute), max_relative=maximum(relative)))
    return comparisons


def scientific(value, digits=1):
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.{digits}e}".split("e")
    return rf"{mantissa}{{\times}}10^{{{int(exponent)}}}"


def display(value, count, expected, logarithmic=False):
    if value is None:
        return "--"
    number = scientific(value) if logarithmic else f"{value:.4g}"
    if not logarithmic and "e" in number:
        number = scientific(value, 3)
    count_note = rf"_{{{count}/{expected}}}" if count < expected else ""
    return "$" + number + count_note + "$"


def table(kind, cases, groups, metric):
    target = "complete forward and reverse evaluation" if metric == "time" else "load-gradient agreement"
    title = f"{kind.capitalize()} networks, {target}."
    head = ([r"Case", r"$N$", r"$B$", r"Native GPU", r"cuDSS GPU", r"Native CPU", r"KLU CPU"] if metric == "time" else
            [r"Case", r"$B$", r"$G/C$", r"$G/K$", r"$H/K$", r"$C/K$", r"$E_{\rm FD}$"])
    lines = [r"\begingroup", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.06}",
             r"\begin{longtable}{@{}lrrrrrr@{}}", rf"\caption{{{title} " +
             ("Entries give milliseconds per instance. " if metric == "time" else
              "The four method pairs give maximum relative errors of the full gradient vector. " +
              r"$E_{\rm FD}$ gives the largest error against the two external directional checks. ") +
             r"Subscripts give the number of eligible observations when coverage is partial.}\label{app:joint-" +
             kind + "-" + metric + r"}\\", r"\toprule", " & ".join(head) + r" \\", r"\midrule\endfirsthead",
             r"\toprule", " & ".join(head) + r" \\", r"\midrule\endhead", r"\bottomrule\endfoot"]
    for case, nodes in cases:
        for width in (1, 100):
            methods, pairs = groups[case, width]
            escaped = case.replace("_", r"\_") if width == 1 else ""
            if metric == "time":
                cells = [escaped, f"{nodes:,}" if width == 1 else "", str(width)]
                for method in ("native_gpu", "cudss_gpu", "native_cpu", "klu_cpu"):
                    row = methods[method]
                    ms_per_instance = None if row["median_ms"] is None else row["median_ms"] / width
                    cells.append(display(ms_per_instance, row["accepted"], width))
            else:
                cells = [escaped, str(width)] + [display(p["max_relative"], p["count"], width, True) for p in pairs]
                checks = sum(r["fd_checks"] for r in methods.values())
                err = maximum([r["max_external_fd_error"] for r in methods.values() if r["max_external_fd_error"] is not None])
                cells.append(display(err, checks, 2 * len(methods) * width, True))
            lines.append(" & ".join(cells) + (r" \\*" if width == 1 else r" \\"))
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines)


def render(root, destination, partial=False):
    destination.mkdir(parents=True, exist_ok=True)
    archive = json.loads(CATALOG.read_text())
    dims = json.loads((CATALOG.parents[1] / "2026-11-16-forward-only/comparison.json").read_text())
    nodes = {r["network"]: r["nodes"] for r in dims["rows"]}
    by_kind = {kind: sorted(((s["measurement"]["case"], nodes[s["measurement"]["case"]]) for s in archive["gpu"]
                     if s["measurement"]["kind"] == kind and s["measurement"]["batch_size"] == 100),
                     key=lambda row: (row[1], row[0])) for kind in KINDS}
    assert [len(by_kind[k]) for k in KINDS] == [48, 25]
    timings, pairs, sanity, directions = [], [], [], []
    groups = {}
    for kind, cases in by_kind.items():
        for case, _ in cases:
            path = root / "external" / case / "report.json"
            external = None
            if path.exists():
                external_report = json.loads(path.read_text())
                if external_report["phase"] == "complete":
                    assert len(external_report["scenarios"]) == 100
                    external = external_report, np.load(path.with_name("external-voltage.npy"), mmap_mode="r")
            if not partial and not external:
                raise ValueError(f"Missing complete independent reference for {case}")
            source = next(g for g in archive["gpu"] if g["measurement"]["case"] == case and g["measurement"]["batch_size"] == 100)
            rows = np.load(Path(source["source_report"]).with_name("voltage-rows.npy"))
            for width in (1, 100):
                measured = {m: qualify(root, case, kind, width, external, rows, m) for m in METHODS}
                summaries = {m: values[0] for m, values in measured.items()}
                if not partial and any(r["status"] == "pending" for r in summaries.values()):
                    raise ValueError(f"Missing full-vector measurement at {case} B={width}")
                comparisons = compare(case, kind, width, measured)
                timings.extend(summaries.values())
                pairs.extend(comparisons)
                for _, _, _, sane, checked in measured.values():
                    sanity.extend(sane)
                    directions.extend(checked)
                groups[case, width] = summaries, comparisons
    for name, data in (("joint-measurements", timings), ("gradient-pairs", pairs),
                       ("forward-sanity", sanity), ("external-gradient-checks", directions)):
        if data:
            write_csv(destination / f"{name}.csv", data)
    text = [r"\clearpage", r"\section{Complete forward and reverse power-flow comparisons}", r"\label{app:joint-direct}",
            r"Both experiments use the same saved power-flow inputs. The measurement archives identify the solver revision for each timing.",
            r"At each saved operating point, a separate dimensionless multiplier scales the active and reactive demand of each nonzero load together. The objective is net active injection at the slack boundary, divided by a fixed case power, plus $0.1$ times the mean energized voltage magnitude in per unit. The distribution power scale is the sum of nominal apparent load magnitudes in kVA. Transmission uses the sum of nominal bus active-load magnitudes in kW. Each scale has a floor of one in its respective unit.",
            r"A timed call returns the complete public power-flow output, objective and vector of derivatives with respect to all load multipliers. Time per instance is the median of five synchronized calls after compilation and warm-up divided by the batch size $B$. Inputs and factor state are resident on the device. Every scenario starts from the specified case voltage. The full batch is submitted in one call. SAGEflex native direct GPU ($G$) and SAGEflex cuDSS GPU ($C$) use the RTX PRO 5000 Blackwell. SAGEflex native direct CPU ($H$) and SAGEflex KLU direct CPU ($K$) each use one AMD EPYC 7453 core.",
            r"Independent OpenDSS and pandapower runs use the same heterogeneous loads. A central point is eligible when both forward solvers converge, their energized voltage magnitudes agree within $2\times10^{-5}$ pu, and the joint call converges with a finite objective and gradient. Timings with a subscript include unsuccessful scenarios. A dash indicates that the measurement or comparison is unavailable.",
            r"For a pair $A/B$, we report the maximum, over eligible paired scenarios, of $\lVert g_A-g_B\rVert_\infty / \max(10^{-12},\lVert g_B\rVert_\infty)$. Independently, we perturb all relative load multipliers along a uniform and a fixed random-sign direction. $E_{\rm FD}$ is the largest absolute discrepancy between $g^\top d$ and the external centered difference, divided by $\max(1,|D_d|)$. Both external perturbations must converge. OpenDSS uses $h=10^{-3}$. Pandapower halves this step until successive estimates agree to $2\times10^{-4}\max(1,|D_d|)$ and applies Richardson extrapolation. A direction without agreement by $h=1.25\times10^{-4}$ is excluded.",
            r"The bmatrixVal fixture has no nonzero loads. Its returned gradient is empty, so only its primal workload contributes to timing.",
            ""]
    for row in timings:
        if row["status"] == "failed":
            case = row["case"].replace("_", r"\_")
            method = {"native_gpu": "native GPU", "native_cpu": "native CPU",
                      "cudss_gpu": "cuDSS GPU", "klu_cpu": "KLU CPU"}[row["method"]]
            allocation = ("RESOURCE_EXHAUSTED" in row["reason"] or "cuDSS call failed (status 2)" in row["reason"])
            outcome = "could not allocate device memory" if allocation else "failed during execution"
            text.append(rf"For \texttt{{{case}}} at $B={row['batch']}$, the {method} joint call {outcome}.")
    for kind in KINDS:
        for metric in ("time", "accuracy"):
            text.append(table(kind, by_kind[kind], groups, metric))
    (destination / "appendix_direct_gradients.tex").write_text("\n".join(text) + "\n")
    return timings, pairs, sanity, directions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    render(args.run.resolve(), args.output.resolve(), args.partial)
