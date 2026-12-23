"""Independent OpenDSS derivatives and complete-vector gradient comparisons."""

from functools import partial
import csv
import json
import pickle
import numpy as np
from scripts.interleaved import REPEATS as GPU_REPEATS
from scripts.distribution_forward import (
    OpenDSSReference,
    CompactOpenDSSReference,
)
from scripts.transmission_forward import PandapowerBatchReference
from scripts.distribution_gradient_time import (
    DIRECTION_SEED,
    METHODS,
    digest,
    numbers,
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
    from scripts.transmission_gradient_accuracy import (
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
        load_rows = reference.load_rows
        order = reference.voltage_rows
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


def gpu_measurement(run, case, method, width):
    """Read the full value-and-gradient call and the independent forward pass."""
    folder = run / "interleaved" / f"{case}-b{width}"
    path = folder / "trace.json"
    trace = json.loads(path.read_text())
    if method not in trace["joint"]["methods"]:
        return dict(phase="omitted", reason=trace["omitted"]), path, None, None
    timed = trace["joint"]["methods"][method]
    settings = json.loads((run / "inputs" / case / "case.json").read_text())
    with np.load(folder / f"forward-{method}.npz") as forward:
        voltage = forward["voltage"]
        converged = forward["converged"].tolist()
    with np.load(folder / f"joint-{method}.npz") as joint:
        gradient = joint["gradient"]
        signs = np.random.default_rng(DIRECTION_SEED).choice((-1.0, 1.0), size=gradient.shape[1])
        samples = [(end-start)*1e-9 for start, end in timed["intervals_ns"]]
        record = dict(
            phase="complete", differentiated_loads=gradient.shape[1], repeats=len(samples),
            multipliers_sha256=settings["multipliers_sha256"], load_normalization=settings["normalization"],
            joint_compile_s=timed["jit_s"], forward=dict(converged=converged),
            joint=dict(
                samples_s=samples, median_s=timed["ms_per_instance"] * width / 1000,
                converged=joint["converged"].tolist(), finite_gradient=np.isfinite(gradient).all(axis=1).tolist(),
                objective=numbers(joint["objective"]), gradient_sum=numbers(gradient.sum(axis=1)),
                gradient_signed=numbers(gradient @ signs),
            ),
        )
    return record, path, voltage, gradient


def qualify(run, case, kind, width, external, rows, method):
    if method.endswith("_gpu"):
        record, path, voltage, gradients = gpu_measurement(run, case, method, width)
    else:
        record, path = measurement(run, case, method, width)
        voltage = gradients = None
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
    if record["phase"] == "omitted":
        output["reason"] = record["reason"]
    elif record["phase"] == "failed":
        output["reason"] = (
            record.get("failed_stage", "") + " " + record.get("error", "")
        )
    else:
        joint = record["joint"]
        assert len(joint["samples_s"]) == record["repeats"]
        if method.endswith("_gpu"):
            assert record["repeats"] == GPU_REPEATS
        assert np.isclose(joint["median_s"], np.median(joint["samples_s"]))
        output.update(
            median_ms=1000 * joint["median_s"],
            central_converged=sum(joint["converged"]),
        )
        gradient_path = path.with_name(f"b{width}-load-gradient.npy")
        if gradients is None:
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
    if external is None or (voltage is None and not voltage_path.is_file()) or "forward" not in record:
        return output, gradients, valid, sanity, derivatives
    report, reference_voltage = external
    assert report["multipliers_sha256"] == record["multipliers_sha256"]
    assert np.isclose(report["normalization"], record["load_normalization"], rtol=5e-15)
    if voltage is None:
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
        objective = (joint if method.endswith("_gpu") else record["forward"])["objective"][i]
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
        if not valid[i] or gradients.shape[1] == 0 or case == "bmatrixVal":
            continue
        if "objective" in record["forward"]:
            np.testing.assert_allclose(objective, joint["objective"][i], rtol=2e-6, atol=2e-7)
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
        if case == "bmatrixVal" or (a is not None and a.shape[1] == 0):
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
    number = scientific(value, 2) if logarithmic else f"{value:.4g}"
    if not logarithmic and "e" in number:
        number = scientific(value, 3)
    if count < expected:
        number = rf"{{{number}}}_{{{count}/{expected}}}"
    return "$" + number + "$"


def table(kind, cases, groups, metric):
    reference = "OpenDSS" if kind == "distribution" else "pandapower"
    if metric == "time":
        methods = ("native_gpu", "cudss_gpu", "native_cpu", "klu_cpu")
        labels = ["Native GPU", "cuDSS GPU", "Native CPU", "KLU CPU"]
        if kind == "distribution":
            labels = ["impY " + name for name in labels]
        head = ["Case", "$N$", "$B$", *labels]
        title = f"Time to solve {kind} power flow and compute the load gradient, in milliseconds per instance."
        if kind == "transmission":
            title += " A subscript shows how many instances passed the accuracy checks."
        continued = "forward + reverse time (ms/instance)"
    else:
        methods = ("native_gpu", "native_cpu", "cudss_gpu", "klu_cpu")
        head = ["Case", "$B$", "JAX native GPU", "JAX native CPU", "cuDSS GPU", "KLU CPU"]
        title = (f"Maximum normalised difference between the implicit directional derivative "
                 f"from each solver and the finite difference from {reference} on {kind} networks.")
        if kind == "transmission":
            title += " Where fewer than $2B$ checks were completed, subscripts give the count out of $2B$."
        continued = f"{kind} gradient error"
    title += " The original paper used an NVIDIA RTX PRO 5000 Blackwell GPU and an AMD EPYC 7453 CPU."
    label = f"app:joint-{kind}-{metric}"
    lines = [
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.06}",
        r"\begin{longtable}{@{}l" + "r" * (len(head)-1) + r"@{}}",
        rf"\caption{{{title}}}\label{{{label}}}\\",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule\endfirsthead",
        rf"\multicolumn{{{len(head)}}}{{l}}{{\textit{{Table~\ref{{{label}}} continued: {continued}}}}}\\",
        r"\toprule",
        " & ".join(head) + r" \\",
        r"\midrule\endhead",
        r"\bottomrule\endfoot",
    ]
    for case, nodes in cases:
        for width in (1, 100):
            measured, _ = groups[case, width]
            cells = [case.replace("_", r"\_") if width == 1 else ""]
            if metric == "time":
                cells.append(f"{nodes:,}" if width == 1 else "")
            cells.append(str(width))
            for method in methods:
                row = measured[method]
                if metric == "time":
                    ms = row["median_ms"]
                    cells.append(display(None if ms is None else ms / width, row["accepted"], width))
                else:
                    error = row["max_external_fd_error"]
                    cells.append(display(error, row["fd_checks"], 2 * width, logarithmic=True))
            lines.append(" & ".join(cells) + (r" \\*" if width == 1 else r" \\"))
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    return "\n".join(lines)


def collect_gradients(root, cases, pooled=None):
    timings, comparisons, sanity, directions = [], [], [], []
    for case in cases:
        settings = json.loads((root / "inputs" / case / "case.json").read_text())
        kind = settings["kind"]
        report = json.loads((root / "external" / case / "report.json").read_text())
        assert report["phase"] == "complete" and len(report["scenarios"]) == 100, case
        assert report["multipliers_sha256"] == settings["multipliers_sha256"], case
        external = report, np.load(
            root / "external" / case / "external-voltage.npy", mmap_mode="r"
        )
        rows = np.asarray(settings["contract"]["voltage_rows"])
        for width in (1, 100):
            measured = {
                method: qualify(root, case, kind, width, external, rows, method)
                for method in METHODS
            }
            for method, (timing, *_) in measured.items():
                key = (case, width, "joint", method)
                if pooled and key in pooled:
                    timing["median_ms"] = pooled[key]
                timings.append(timing)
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
