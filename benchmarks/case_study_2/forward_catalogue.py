"""Measure matched forward batches and plot the complete network catalogue."""

import os
import time
import json
import pickle
import multiprocessing as mp
import sys
from pathlib import Path
import numpy as np


def prepare_reference(setup, ready):
    global _reference, _setup, _load_bus_rows, _voltage_rows
    _setup = setup
    if setup["kind"] == "distribution":
        if setup.get("representation") == "compact":
            from benchmarks.case_study_2.distribution_forward import (
                CompactOpenDSSReference,
            )

            _reference = CompactOpenDSSReference(setup)
        else:
            from benchmarks.case_study_2.distribution_forward import OpenDSSReference

            _reference = OpenDSSReference(setup["network"])
    else:
        from benchmarks.case_study_2.transmission_forward import (
            PandapowerBatchReference,
        )

        _reference = PandapowerBatchReference(setup)
        _load_bus_rows = _reference.load_rows
        _voltage_rows = _reference.voltage_rows
    # Compile Numba and exercise the selected reference before declaring readiness.
    solve_scenarios(np.ones((1, len(setup["nominal_load_kVA"]))))
    if ready is not None:
        ready.put(os.getpid())


def warm_reference(ready):
    """Warm an inherited OpenDSS circuit in a JAX-free fork worker."""
    solve_scenarios(np.ones((1, len(_setup["nominal_load_kVA"]))))
    ready.put(os.getpid())


def solve_scenarios(multipliers):
    """Return voltages and convergence for a contiguous chunk, in input order."""
    voltages, converged = [], []
    for scale in multipliers:
        if _setup["kind"] == "distribution":
            powers = scale * _setup["nominal_load_kVA"]
            if _setup.get("representation") == "compact":
                _reference.set_load_powers_kVA(powers)
            else:
                for name, power in zip(_setup["load_names"], powers, strict=True):
                    _reference.engine.Loads.Name(name)
                    _reference.engine.Loads.kW(float(power.real))
                    _reference.engine.Loads.kvar(float(power.imag))
            converged.append(_reference.solve())
            voltages.append(_reference.bus_voltage_pu())
        elif _setup["mode"] == "public":
            _reference.network.load.loc[:, "p_mw"] = scale * _setup["load_p_mw"]
            _reference.network.load.loc[:, "q_mvar"] = scale * _setup["load_q_mvar"]
            converged.append(_reference.solve_public())
            solved_bus = _reference.network._ppc["internal"]["bus"]
            voltages.append(solved_bus[_voltage_rows, 7].copy())
        else:
            power = _reference.nominal_power.copy()
            np.add.at(
                power,
                _load_bus_rows,
                ((1 - scale) * _setup["nominal_load_kVA"])[_setup["active_loads"]]
                / (1000 * _setup["base_mva"]),
            )
            voltage, success, *_ = _reference.solve_specified_power(power)
            converged.append(bool(success))
            voltages.append(np.abs(voltage[_voltage_rows]))
    return np.stack(voltages), np.asarray(converged)


def measure_batches(network, solve_one, powers, args):
    """Time whole-output synchronization, with device-resident inputs and factors."""
    import jax

    if args.kind == "transmission":
        starts = (network.solver.V_mag_base, network.solver.Theta_base)

        def solve(power, mag, angle, state):
            return solve_one(power, state, start=(mag, angle))

        solve_batch = jax.jit(jax.vmap(solve, in_axes=(0, None, None, 0)))
    else:
        starts = ()
        solve_batch = jax.jit(jax.vmap(solve_one))
    for batch_size in args.batch_sizes:
        start = time.perf_counter()
        batch = jax.block_until_ready(jax.device_put(powers[:batch_size]))
        transfer_seconds = time.perf_counter() - start
        states = jax.tree.map(
            lambda leaf: jax.numpy.broadcast_to(leaf, (batch_size, *leaf.shape)),
            network.initial_solver_state(),
        )
        states = jax.block_until_ready(states)
        start = time.perf_counter()
        compiled = solve_batch.lower(batch, *starts, states).compile()
        solved = jax.block_until_ready(compiled(batch, *starts, states))
        compile_first_seconds = time.perf_counter() - start
        for _ in range(args.warmups):
            solved = jax.block_until_ready(compiled(batch, *starts, solved.solver_state))
        seconds, voltage_transfers, batch_voltages, statuses = [], [], [], []
        for _ in range(args.repeats):
            start = time.perf_counter()
            solved = jax.block_until_ready(compiled(batch, *starts, solved.solver_state))
            seconds.append(time.perf_counter() - start)
            start = time.perf_counter()
            batch_voltages.append(np.asarray(solved.measurements.bus_voltage_pu).copy())
            voltage_transfers.append(time.perf_counter() - start)
            statuses.append(jax.device_get(solved.status))
        median = float(np.median(seconds))
        measurement = {
            "batch_size": batch_size,
            "seconds": seconds,
            "median_seconds": median,
            "solves_per_second": batch_size / median,
            "compile_first_seconds": compile_first_seconds,
            "input_transfer_seconds": transfer_seconds,
            "voltage_transfer_seconds": voltage_transfers,
            "converged_count": int(
                np.all([status.converged for status in statuses], axis=0).sum()
            ),
            "max_residual": float(np.max([status.residual for status in statuses])),
            "iterations_min": int(
                np.min([status.iterations for status in statuses])
            ),
            "iterations_max": int(
                np.max([status.iterations for status in statuses])
            ),
        }
        print(f"JAX B={batch_size}: {1000 * median:.3f} ms", flush=True)
        yield measurement, np.stack(batch_voltages)


def measure_external(inputs_directory, output, settings):
    """Measure persistent CPU pools; include dispatch and voltage return."""
    global _reference, _setup
    from benchmarks.case_study_2.distribution_forward import CompactOpenDSSReference

    with (inputs_directory / "setup.pkl").open("rb") as stream:
        setup = pickle.load(stream)
    with np.load(inputs_directory / "inputs.npz") as archive:
        multipliers = archive["multipliers"]
    compact = setup.get("representation") == "compact" or setup.get("mode") == "matpower"
    if compact:
        assert (
            "jax" not in sys.modules
            and len(list(Path("/proc/self/task").iterdir())) == 1
        )
        _setup = setup
        if setup.get("mode") == "matpower":
            # Share the prepared sparse matrix and compiled Numba kernels across workers.
            prepare_reference(setup, None)
        else:
            _reference = CompactOpenDSSReference(setup)
    context = mp.get_context("fork" if compact else "spawn")
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for workers in settings.workers:
        ready = context.Queue()
        started = time.perf_counter()
        initializer = warm_reference if compact else prepare_reference
        arguments = (ready,) if compact else (setup, ready)
        with context.Pool(workers, initializer, arguments) as pool:
            pids = [ready.get() for _ in range(workers)]
            preparation = time.perf_counter() - started
            for width in settings.batch_sizes:
                chunks = np.array_split(multipliers[:width], min(workers, width))
                for _ in range(settings.warmups):
                    pool.map(solve_scenarios, chunks)
                seconds, convergence = [], np.ones(width, dtype=bool)
                finite = True
                for _ in range(settings.repeats):
                    started = time.perf_counter()
                    solved = pool.map(solve_scenarios, chunks)
                    voltage = np.concatenate([entry[0] for entry in solved])
                    status = np.concatenate([entry[1] for entry in solved])
                    seconds.append(time.perf_counter() - started)
                    convergence &= status
                    finite &= bool(np.isfinite(voltage).all())
                np.save(output / f"w{workers}-b{width}-voltage.npy", voltage)
                rows.append(
                    dict(
                        processes=workers,
                        batch_size=width,
                        seconds=seconds,
                        median_seconds=float(np.median(seconds)),
                        converged_count=int(convergence.sum()),
                        finite_voltage=finite,
                        pool_setup_seconds=preparation,
                        worker_pids=pids,
                        start_method=context.get_start_method(),
                    )
                )
                (output / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
                print(
                    f"External W={workers} B={width}: {1000*np.median(seconds):.3f} ms",
                    flush=True,
                )
        ready.close()
        ready.join_thread()
    return rows


def measure_native(inputs_directory, output, option, settings):
    """Build the selected solver and time the same saved load scenarios."""
    import jax
    from types import SimpleNamespace
    from benchmarks.case_study_2.distribution_forward import distribution_case
    from benchmarks.case_study_2.transmission_forward import transmission_case

    case = json.loads((inputs_directory / "case.json").read_text())
    solver = {
        "native_gpu": (
            "native_bicgstab" if case["kind"] == "distribution" else "native_gmres"
        ),
        "cpu_direct": "sparsax_klu",
        "cudss_gpu": "spineax_cudss",
        "native_direct_gpu": "native_lu",
        "native_direct_cpu": "native_lu",
    }[option]
    representation = "newton"
    if case["kind"] == "distribution":
        representation = "explicit_zbus" if option == "native_gpu" else "implicit_zbus"
    output.mkdir(parents=True, exist_ok=True)
    # Both auxiliary solvers form a dense complex matrix (Z or Y). GMRES
    # also keeps three dense real preconditioner blocks on the GPU.
    if option == "native_gpu" and 16 * case["nodes"] ** 2 > 32 * 1024**3:
        report = dict(
            status="dense_memory_budget", rows=[], case=case["case"], option=option
        )
        (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
    options = SimpleNamespace(
        case=case["case"],
        solver=solver,
        power_flow=representation,
        batch_sizes=settings.batch_sizes,
        max_iterations=100,
        tolerance=1e-8,
        reference="prepared",
    )
    factory = distribution_case if case["kind"] == "distribution" else transmission_case
    started = time.perf_counter()
    network, solve, powers, multipliers, _, _ = factory(
        options, np.random.default_rng(case["seed"])
    )
    with np.load(inputs_directory / "inputs.npz") as archive:
        np.testing.assert_array_equal(multipliers, archive["multipliers"])
    jax.block_until_ready(network)
    preparation = time.perf_counter() - started
    settings.kind = case["kind"]
    report = dict(
        status="partial",
        case=case["case"],
        option=option,
        solver=solver,
        representation=representation,
        preparation_s=preparation,
        rows=[],
        device=str(jax.devices()[0]),
        device_kind=jax.devices()[0].device_kind,
    )
    for row, measured in measure_batches(network, solve, powers, settings):
        if case["kind"] == "transmission":
            assert "_fixed_start" not in vars(network.solver)
        np.save(output / f"b{row['batch_size']}-voltage.npy", measured)
        if not np.isfinite(row["max_residual"]):
            row["max_residual"] = None
        report["rows"].append(row)
        if len(report["rows"]) == len(settings.batch_sizes):
            report["status"] = "complete"
        (output / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    return report


def external_times(root, case, published):
    """Use measured worker times or an explicitly selected catalogue of CPU runs."""
    directory = root / "external-forward" / case
    if (directory / "report.json").exists():
        measurements = json.loads((directory / "report.json").read_text())
        return {
            (r["batch_size"], r["processes"]): (
                r["median_seconds"], r["converged_count"], r["finite_voltage"]
            ) for r in measurements
        }
    return published[case]


def forward_measurements(root, case, kind, width, trace, pooled):
    """Yield the time for a full batch, convergence and voltage magnitudes."""
    suffix = " (impY)" if kind == "distribution" else ""
    names = {
        "native_gpu": ("native_direct_gpu", "SAGEflex native direct GPU" + suffix),
        "cudss_gpu": ("cudss_gpu", "SAGEflex cuDSS GPU" + suffix),
        "sim-cudss": ("sim-cudss", "gpusim2grid cuDSS"),
        "sim-own_lu": ("sim-own_lu", r"gpusim2grid own\_lu"),
    }
    directory = root / "interleaved" / f"{case}-b{width}"
    for method, timing in trace["forward"]["methods"].items():
        with np.load(directory / f"forward-{method}.npz") as arrays:
            ms = pooled.get((case, width, "forward", method), timing["ms_per_instance"] * width)
            yield (*names[method], ms / 1000,
                   timing["converged"], arrays["voltage"])
    for option, label in (
        ("native_gpu", "SAGEflex native Z GPU" if kind == "distribution" else "SAGEflex native indirect GPU"),
        ("cpu_direct", "SAGEflex KLU direct CPU" + suffix),
        ("native_direct_cpu", "SAGEflex native direct CPU" + suffix),
    ):
        folder = root / "forward" / option / case
        report = json.loads((folder / "report.json").read_text())
        recorded = next((r for r in report["rows"] if r["batch_size"] == width), None)
        if recorded is None:
            yield option, label, None, None, None
        else:
            voltage = np.load(folder / f"b{width}-voltage.npy", mmap_mode="r")
            yield option, label, recorded["median_seconds"], recorded["converged_count"], voltage


def collect_forward(root, cases, reference_catalogue=None, pooled=None):
    """Only report speedups on complete batches with matching voltages."""
    from collections import defaultdict

    published = defaultdict(dict)
    if reference_catalogue is not None:
        for row in json.loads(reference_catalogue.read_text())["rows"]:
            if row["workers"] is not None:
                published[row["network"]][row["batch_size"], row["workers"]] = (
                    row["seconds"], row["converged_count"], row["speedup"] is not None
                )
    rows = []
    for case in cases:
        settings = json.loads((root / "inputs" / case / "case.json").read_text())
        kind = settings["kind"]
        rated = np.asarray(settings["contract"]["voltage_rows"])
        reference = "OpenDSS" if kind == "distribution" else "pandapower"
        times = external_times(root, case, published)
        for width in (1, 100):
            series = root / "interleaved" / f"{case}-b{width}"
            trace = json.loads((series / "trace.json").read_text())
            common = dict(network=case, kind=kind, nodes=settings["nodes"], batch_size=width)
            seconds_100, n, finite = times[width, 100]
            complete = n == width and finite
            for workers in (1, 100):
                seconds, count, finite = times[width, workers]
                matched = complete and count == width and finite
                rows.append(dict(common, option=f"reference_{workers}", solver=reference,
                                 workers=workers, seconds=seconds, converged_count=count,
                                 speedup=seconds_100 / seconds if matched else None))
            path = root / "external-forward" / case / f"w1-b{width}-voltage.npy"
            if not path.exists():
                path = root / "external" / case / "external-voltage.npy"
            baseline = np.load(path, mmap_mode="r")[:width]
            complete = complete and times[width, 1][1:] == (width, True)
            for option, label, seconds, count, voltage in forward_measurements(
                root, case, kind, width, trace, pooled or {}
            ):
                error = None
                if voltage is not None and complete and count == width:
                    # CPU and indirect measurements retain all five voltage arrays.
                    repeats = voltage if voltage.ndim == 3 else (voltage,)
                    error = float(np.max([
                        np.max(np.abs(actual[rated] - expected[rated]))
                        for repeat in repeats for actual, expected in zip(repeat, baseline, strict=True)
                    ]))
                    if not np.isfinite(error):
                        error = None
                rows.append(dict(common, option=option, solver=label, workers=None,
                                 seconds=seconds, converged_count=count, max_voltage_error_pu=error,
                                 speedup=seconds_100 / seconds if error is not None and error <= 2e-5 else None))
    rows.sort(key=lambda r: (r["kind"], r["nodes"], r["network"], r["batch_size"]))
    document = dict(rows=rows, includes_native_lu=True, has_native_direct=True)
    (root / "comparison.json").write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    return document


def plot_catalogue(document, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from benchmarks.paper_style import STYLE, save_figure

    methods = [
        ("reference_1", "CPU (1 worker)", "#9b5265", "o"),
        ("reference_100", "CPU (100 workers)", "#b18462", "s"),
        ("cudss_gpu", "SAGEflex cuDSS GPU", "#448779", "D"),
    ]
    if document.get("includes_native_lu"):
        methods.append(
            ("native_direct_gpu", "SAGEflex JAX native GPU", "#326b9e", "^")
        )
    if any(row["option"] == "sim-cudss" for row in document["rows"]):
        methods.append(("sim-cudss", "gpusim2grid", "#78528a", "v"))
    plotted = [
        row
        for row in document["rows"]
        if row["option"] in {method[0] for method in methods}
    ]
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            2, 2, figsize=(5.5, 4.6), sharex="col", layout="constrained"
        )
        for row_index, batch in enumerate((1, 100)):
            for column, (kind, reference) in enumerate(
                (("distribution", "OpenDSS"), ("transmission", "pandapower"))
            ):
                axis = axes[row_index, column]
                for option, _, colour, marker in methods:
                    points = [
                        row
                        for row in plotted
                        if row["kind"] == kind
                        and row["option"] == option
                        and row["batch_size"] == batch
                        and row["speedup"] is not None
                    ]
                    ordered_points = sorted(
                        points, key=lambda row: (row["nodes"], row["network"])
                    )
                    axis.plot(
                        [row["nodes"] for row in ordered_points],
                        [1000 * row["seconds"] / batch for row in ordered_points],
                        color=colour,
                        alpha=0.22,
                        linewidth=0.65,
                        zorder=1,
                    )
                    for row in points:
                        axis.plot(
                            row["nodes"],
                            1000 * row["seconds"] / batch,
                            marker=marker,
                            markersize=3.5,
                            color=colour,
                            linestyle="none",
                            markeredgewidth=0.6,
                            markerfacecolor=colour,
                        )
                axis.set_xscale("log")
                axis.set_yscale("log")
                if row_index == 1:
                    axis.set_xlabel(
                        "Number of nodes"
                        if kind == "distribution"
                        else "Number of buses"
                    )
                axis.set_ylabel("Power-flow time (ms/instance)")
                axis.tick_params(axis="y", labelleft=True)
                shown_networks = {
                    row["network"]
                    for row in plotted
                    if row["kind"] == kind
                    and row["batch_size"] == batch
                    and row["speedup"] is not None
                }
                axis.set_title(
                    f"{reference}, B={batch} ({len(shown_networks)} networks)"
                )
                axis.text(
                    0,
                    1.03,
                    f"({chr(97 + 2 * row_index + column)})",
                    transform=axis.transAxes,
                    fontweight="bold",
                )
        handles = [
            Line2D(
                [],
                [],
                color=colour,
                marker=marker,
                linestyle="none",
                markersize=3.5,
                label=label,
            )
            for _, label, colour, marker in methods
        ]
        figure.legend(
            handles=handles,
            ncol=3 if len(methods) == 5 else len(methods),
            loc="outside upper center",
            frameon=False,
            columnspacing=0.8,
            handletextpad=0.3,
        )
        if output is None:
            return figure
        save_figure(figure, output, "forward_catalogue")
        plt.close(figure)
