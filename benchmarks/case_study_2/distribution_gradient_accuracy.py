"""Independent OpenDSS derivatives and complete-vector gradient comparisons."""

from functools import partial
import csv
import json
import pickle
import numpy as np
from benchmarks.case_study_2.distribution_forward import (
    OpenDSSReference,
    CompactOpenDSSReference,
)
from benchmarks.case_study_2.transmission_forward import PandapowerBatchReference
from benchmarks.case_study_2.distribution_gradient_time import (
    DIRECTION_SEED,
    METHODS,
    digest,
    save,
)

VOLTAGE_TOLERANCE = 2e-5
PAIRS = (
    ("native_gpu", "cudss_gpu"),
    ("native_gpu", "klu_cpu"),
    ("native_cpu", "klu_cpu"),
    ("cudss_gpu", "klu_cpu"),
)


def external_distribution(scales, *, reference, setup, normalization, rated):
    powers = scales * setup["nominal_load_kVA"]
    compact = setup.get("representation") == "compact"
    if compact:
        reference.set_load_powers_kVA(powers)
    else:
        for name, power in zip(setup["load_names"], powers, strict=True):
            reference.engine.Loads.Name(name)
            reference.engine.Loads.kW(float(power.real))
            reference.engine.Loads.kvar(float(power.imag))
    success = reference.solve()
    measured = np.asarray(reference.engine.Circuit.YNodeVArray()).view(np.complex128)
    if compact:
        voltage = measured[reference.node_rows]
        slack_admittance = setup["admittance_S"][:3]
    else:
        voltage = np.zeros(reference.num_bus_phases, dtype=np.complex128)
        active = reference.phase_rows >= 0
        voltage[active] = measured[reference.phase_rows[active]]
        slack_admittance = reference.slack_admittance
    slack_kW = (voltage[:3] * np.conj(slack_admittance @ voltage)).real.sum() / 1000.0
    magnitudes = reference.bus_voltage_pu()
    return (
        bool(success),
        magnitudes,
        slack_kW / normalization + 0.1 * magnitudes[rated].mean(),
    )


def independent_case(inputs_directory):
    from benchmarks.case_study_2.transmission_gradient_accuracy import (
        external_transmission,
    )

    source = json.loads((inputs_directory / "case.json").read_text())
    with (inputs_directory / "setup.pkl").open("rb") as stream:
        setup = pickle.load(stream)
    with np.load(inputs_directory / "inputs.npz") as saved:
        multipliers = saved["multipliers"]
    nominal = setup["nominal_load_kVA"]
    rated = np.asarray(source["contract"]["voltage_rows"])
    normalization = source["normalization"]
    if source["kind"] == "transmission":
        reference = PandapowerBatchReference(setup)
        lookup = reference.network._pd2ppc_lookups["bus"]
        load_rows = lookup[reference.network.load.bus.to_numpy()[setup["active_loads"]]]
        solve_lookup = setup["solve_bus_lookup"]
        active = (solve_lookup >= 0) & (solve_lookup < setup["num_solve_buses"])
        order = np.empty(setup["num_solve_buses"], dtype=int)
        order[solve_lookup[active]] = lookup[active]
        selected = setup["active_loads"] & (nominal != 0)
        solve = partial(
            external_transmission,
            reference=reference,
            setup=setup,
            load_rows=load_rows,
            order=order,
            rated=rated,
            normalization=normalization,
        )
    else:
        selected = np.ones(len(nominal), bool)
        reference = (
            CompactOpenDSSReference(setup)
            if setup.get("representation") == "compact"
            else OpenDSSReference(setup["network"])
        )
        solve = partial(
            external_distribution,
            reference=reference,
            setup=setup,
            rated=rated,
            normalization=normalization,
        )
    signs = np.zeros(len(nominal))
    signs[selected] = np.random.default_rng(DIRECTION_SEED).choice(
        (-1.0, 1.0), size=selected.sum()
    )
    return (
        solve,
        multipliers,
        (selected.astype(float), signs),
        source,
        float(normalization),
    )


def measure_external_gradients(case, folder, inputs_directory):
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "report.json"
    solve, inputs, directions, source, normalization = independent_case(
        inputs_directory
    )
    report = dict(
        case=case,
        kind=source["kind"],
        multipliers_sha256=source["multipliers_sha256"],
        normalization=normalization,
        driver_sha256=digest(__file__),
        phase="scenarios",
        scenarios=[],
    )
    voltages = None
    for index, load in enumerate(inputs):
        valid, voltage, objective = solve(load)
        if voltages is None:
            voltages = np.lib.format.open_memmap(
                folder / "external-voltage.npy",
                mode="w+",
                dtype=np.float64,
                shape=(len(inputs), len(voltage)),
            )
        voltages[index] = voltage
        operating_point = dict(
            converged=valid,
            finite=bool(np.isfinite(voltage).all()),
            objective=float(objective) if np.isfinite(objective) else None,
            fd={},
        )
        for name, direction in zip(("sum", "signed"), directions, strict=True):
            samples = []
            if valid and operating_point["finite"]:
                # Use the same flat or no-load start for every perturbed external solve.
                steps = (
                    (0.001, 0.0005, 0.00025, 0.000125)
                    if source["kind"] == "transmission"
                    else (0.001,)
                )
                for step in steps:
                    plus, _, upper = solve(load * (1 + step * direction))
                    minus, _, lower = solve(load * (1 - step * direction))
                    derivative = (upper - lower) / (2 * step)
                    samples.append(
                        dict(
                            step=step,
                            converged=bool(plus and minus),
                            derivative=(
                                float(derivative) if np.isfinite(derivative) else None
                            ),
                        )
                    )
                    if len(samples) >= 2:
                        last, prev = samples[-1], samples[-2]
                        if (
                            last["converged"]
                            and prev["converged"]
                            and last["derivative"] is not None
                            and prev["derivative"] is not None
                            and abs(derivative - prev["derivative"])
                            <= 2e-4 * max(1.0, abs(derivative))
                        ):
                            break
            operating_point["fd"][name] = samples
        report["scenarios"].append(operating_point)
        if index % 10 == 0:
            voltages.flush()
            save(out, report)
    voltages.flush()
    report["phase"] = "complete"
    save(out, report)


def measurement(run, case, method, width):
    path = run / "gradients" / method / case / f"b{width}.json"
    if not path.exists():
        return None, None
    report = json.loads(path.read_text())
    return report, path


def maximum(values):
    finite = [float(v) for v in values if np.isfinite(v)]
    return max(finite) if finite else None


def reference_derivative(scenario, name, kind):
    samples = scenario["fd"][name]
    if not samples or not samples[-1]["converged"] or samples[-1]["derivative"] is None:
        return None
    last = samples[-1]["derivative"]
    if kind == "distribution":
        return last
    if (
        len(samples) < 2
        or samples[-2]["derivative"] is None
        or not samples[-2]["converged"]
    ):
        return None
    previous = samples[-2]["derivative"]
    if abs(last - previous) > 2e-4 * max(1.0, abs(last)):
        return None
    return (4 * last - previous) / 3


def qualify(run, case, kind, width, external, rows, method):
    record, path = measurement(run, case, method, width)
    output = dict(
        case=case,
        kind=kind,
        batch=width,
        method=method,
        status="pending",
        median_ms=None,
        differentiated_loads=None,
        preparation_s=None,
        joint_compile_s=None,
        first_joint_execution_s=None,
        central_converged=0,
        forward_checked=0,
        accepted=0,
        fd_checks=0,
        max_external_fd_error=None,
        reason=None,
        source=None,
        source_sha256=None,
    )
    gradients = None
    valid = np.zeros(width, dtype=bool)
    sanity = []
    derivatives = []
    if record is None:
        return output, gradients, valid, sanity, derivatives
    output.update(
        status=record["phase"],
        source=str(path),
        source_sha256=digest(path),
        differentiated_loads=record.get("differentiated_loads"),
        preparation_s=record.get("preparation_s"),
        joint_compile_s=record.get("joint_compile_s"),
        first_joint_execution_s=record.get("first_execution_s"),
    )
    if record["phase"] == "failed":
        output["reason"] = (
            record.get("failed_stage", "") + " " + record.get("error", "")
        )
    else:
        joint = record["joint"]
        assert len(joint["samples_s"]) == record["repeats"] == 5
        assert np.isclose(joint["median_s"], np.median(joint["samples_s"]))
        output.update(
            median_ms=1000 * joint["median_s"],
            central_converged=sum(joint["converged"]),
        )
        gradient_path = path.with_name(f"b{width}-load-gradient.npy")
        gradients = np.load(gradient_path, mmap_mode="r")
        assert gradients.shape == (width, record["differentiated_loads"])
        signs = np.random.default_rng(DIRECTION_SEED).choice(
            (-1.0, 1.0), size=gradients.shape[1]
        )
        for name, projection in (
            ("sum", gradients.sum(axis=1)),
            ("signed", gradients @ signs),
        ):
            recorded = np.asarray(joint["gradient_" + name], dtype=float)
            np.testing.assert_array_equal(
                np.isfinite(recorded), np.isfinite(projection)
            )
            mask = np.isfinite(projection)
            np.testing.assert_allclose(
                recorded[mask], projection[mask], rtol=2e-12, atol=2e-13
            )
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
        forward_ok = bool(
            record["forward"]["converged"][i]
            and reference["converged"]
            and finite
            and rated <= VOLTAGE_TOLERANCE
        )
        objective = record["forward"]["objective"][i]
        external_objective = reference["objective"]
        obj_error = (
            abs(objective - external_objective)
            if objective is not None and external_objective is not None
            else None
        )
        sane = dict(
            case=case,
            batch=width,
            method=method,
            scene=i,
            solver_converged=record["forward"]["converged"][i],
            external_converged=reference["converged"],
            rated_error_pu=rated,
            all_error_pu=all_nodes,
            objective_error=obj_error,
            accepted=forward_ok,
        )
        sanity.append(sane)
        if gradients is None:
            continue
        valid[i] = (
            forward_ok
            and joint["converged"][i]
            and joint["finite_gradient"][i]
            and joint["objective"][i] is not None
            and np.isfinite(gradients[i]).all()
        )
        if not valid[i] or gradients.shape[1] == 0:
            continue
        np.testing.assert_allclose(
            objective, joint["objective"][i], rtol=2e-6, atol=2e-7
        )
        for name in ("sum", "signed"):
            derivative = reference_derivative(reference, name, kind)
            adjoint = joint["gradient_" + name][i]
            if derivative is None or adjoint is None:
                continue
            derivatives.append(
                dict(
                    case=case,
                    batch=width,
                    method=method,
                    scene=i,
                    direction=name,
                    external=derivative,
                    adjoint=adjoint,
                    scaled_error=abs(derivative - adjoint) / max(1.0, abs(derivative)),
                )
            )
    output.update(
        forward_checked=sum(x["accepted"] for x in sanity),
        accepted=int(valid.sum()),
        fd_checks=len(derivatives),
        max_external_fd_error=maximum([x["scaled_error"] for x in derivatives]),
    )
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
        comparisons.append(
            dict(
                case=case,
                kind=kind,
                batch=width,
                method=first,
                reference=second,
                count=len(indices),
                max_abs=maximum(absolute),
                max_relative=maximum(relative),
            )
        )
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
    target = (
        "complete forward and reverse evaluation"
        if metric == "time"
        else "load-gradient agreement"
    )
    title = f"{kind.capitalize()} networks, {target}."
    head = (
        [
            r"Case",
            r"$N$",
            r"$B$",
            r"Native GPU",
            r"cuDSS GPU",
            r"Native CPU",
            r"KLU CPU",
        ]
        if metric == "time"
        else [r"Case", r"$B$", r"$G/C$", r"$G/K$", r"$H/K$", r"$C/K$", r"$E_{\rm FD}$"]
    )
    lines = [
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{longtable}{@{}lrrrrrr@{}}",
        rf"\caption{{{title} "
        + (
            "Entries give milliseconds per instance. "
            if metric == "time"
            else "The four method pairs give maximum relative errors of the full gradient vector. "
            + r"$E_{\rm FD}$ gives the largest error against the two external directional checks. "
        )
        + r"Subscripts give the number of eligible observations when coverage is partial.}\label{app:joint-"
        + kind
        + "-"
        + metric
        + r"}\\",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule\endfirsthead",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for case, nodes in cases:
        for width in (1, 100):
            methods, pairs = groups[case, width]
            escaped = case.replace("_", r"\_") if width == 1 else ""
            if metric == "time":
                cells = [escaped, f"{nodes:,}" if width == 1 else "", str(width)]
                for method in ("native_gpu", "cudss_gpu", "native_cpu", "klu_cpu"):
                    row = methods[method]
                    ms_per_instance = (
                        None if row["median_ms"] is None else row["median_ms"] / width
                    )
                    cells.append(display(ms_per_instance, row["accepted"], width))
            else:
                cells = [escaped, str(width)] + [
                    display(p["max_relative"], p["count"], width, True) for p in pairs
                ]
                checks = sum(r["fd_checks"] for r in methods.values())
                err = maximum(
                    [
                        r["max_external_fd_error"]
                        for r in methods.values()
                        if r["max_external_fd_error"] is not None
                    ]
                )
                cells.append(display(err, checks, 2 * len(methods) * width, True))
            lines.append(" & ".join(cells) + (r" \\*" if width == 1 else r" \\"))
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines)


def collect_gradients(root, cases):
    timings, comparisons, sanity, directions = [], [], [], []
    for case in cases:
        settings = json.loads((root / "inputs" / case / "case.json").read_text())
        kind = settings["kind"]
        report = json.loads((root / "external" / case / "report.json").read_text())
        external = report, np.load(
            root / "external" / case / "external-voltage.npy", mmap_mode="r"
        )
        rows = np.asarray(settings["contract"]["voltage_rows"])
        for width in (1, 100):
            measured = {
                method: qualify(root, case, kind, width, external, rows, method)
                for method in METHODS
            }
            timings.extend(entry[0] for entry in measured.values())
            comparisons.extend(compare(case, kind, width, measured))
            for _, _, _, checked, derivatives in measured.values():
                sanity.extend(checked)
                directions.extend(derivatives)
    document = dict(
        timings=timings,
        comparisons=comparisons,
        sanity=sanity,
        directions=directions,
        cases=[
            json.loads((root / "inputs" / case / "case.json").read_text())
            for case in cases
        ],
    )
    save(root / "gradient-comparison.json", document)
    for filename, rows in (
        ("joint-measurements", timings),
        ("gradient-pairs", comparisons),
        ("forward-sanity", sanity),
        ("external-gradient-checks", directions),
    ):
        if rows:
            with (root / f"{filename}.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return document


def table_groups(document, kind):
    cases = sorted(
        ((c["case"], c["nodes"]) for c in document["cases"] if c["kind"] == kind),
        key=lambda entry: (entry[1], entry[0]),
    )
    groups = {}
    for case, _ in cases:
        for width in (1, 100):
            methods = {
                r["method"]: r
                for r in document["timings"]
                if r["case"] == case and r["batch"] == width
            }
            pairs = [
                r
                for r in document["comparisons"]
                if r["case"] == case and r["batch"] == width
            ]
            groups[case, width] = methods, pairs
    return cases, groups


def write_table(document, output):
    cases, groups = table_groups(document, "distribution")
    text = table("distribution", cases, groups, "accuracy")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "distribution_gradient_accuracy.tex"
    path.write_text(text)
    return path
