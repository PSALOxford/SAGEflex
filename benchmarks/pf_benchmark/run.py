"""Benchmark heterogeneous PF batches against persistent CPU processes."""

import argparse
import hashlib
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

from benchmarks.numerics.power_flow.measure import diagnostic_number, runtime_record, save_report
from .cases import distribution_case, transmission_case
from .references import prepare_reference, solve_scenarios


def measure_batches(network, solve_one, powers, args):
    """Time whole-output synchronization, with device-resident inputs and factors."""
    solve_batch = jax.jit(jax.vmap(solve_one))
    measurements, voltages = [], []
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
        compiled = solve_batch.lower(batch, states).compile()
        solved = jax.block_until_ready(compiled(batch, states))
        compile_first_seconds = time.perf_counter() - start
        for _ in range(args.warmups):
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
        seconds, voltage_transfers, batch_voltages, statuses = [], [], [], []
        for _ in range(args.repeats):
            start = time.perf_counter()
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
            seconds.append(time.perf_counter() - start)
            start = time.perf_counter()
            batch_voltages.append(np.asarray(solved.measurements.bus_voltage_pu).copy())
            voltage_transfers.append(time.perf_counter() - start)
            statuses.append(jax.device_get(solved.status))
        voltages.append(np.stack(batch_voltages))
        median = float(np.median(seconds))
        measurements.append({
            "batch_size": batch_size, "seconds": seconds, "median_seconds": median,
            "solves_per_second": batch_size / median,
            "compile_first_seconds": compile_first_seconds,
            "input_transfer_seconds": transfer_seconds,
            "voltage_transfer_seconds": voltage_transfers,
            "converged_count": int(np.all([status.converged for status in statuses], axis=0).sum()),
            "max_residual": diagnostic_number(np.max([status.residual for status in statuses])),
            "iterations_min": int(np.min([status.iterations for status in statuses])),
            "iterations_max": int(np.max([status.iterations for status in statuses])),
        })
        print(f"JAX B={batch_size}: {1000 * median:.3f} ms", flush=True)
    return measurements, voltages


def measure_cpu(setup, multipliers, jax_voltages, jax_measurements, args, voltage_rows):
    """Start fresh pools per worker count; reuse each pool across batch sizes."""
    # Spawned interpreters read these before importing NumPy, SciPy or Numba.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[variable] = "1"
    context = mp.get_context("spawn")
    measurements = []
    for workers in args.workers:
        start = time.perf_counter()
        ready = context.Queue()
        with context.Pool(workers, prepare_reference, (setup, ready)) as pool:
            pids = [ready.get() for _ in range(workers)]
            setup_seconds = time.perf_counter() - start
            for batch_size, jax_voltage, jax_timing in zip(
                args.batch_sizes, jax_voltages, jax_measurements, strict=True,
            ):
                chunks = np.array_split(multipliers[:batch_size], min(workers, batch_size))
                for _ in range(args.warmups):
                    pool.map(solve_scenarios, chunks)
                seconds = []
                all_converged = np.ones(batch_size, dtype=bool)
                error = 0.0
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    solved = pool.map(solve_scenarios, chunks)
                    voltage = np.concatenate([chunk[0] for chunk in solved])
                    converged = np.concatenate([chunk[1] for chunk in solved])
                    seconds.append(time.perf_counter() - start)
                    all_converged &= converged
                    error = np.maximum(error, np.max(np.abs(
                        voltage[:, voltage_rows] - jax_voltage[:, :, voltage_rows],
                    )))
                matched = bool(
                    np.all(all_converged) and jax_timing["converged_count"] == batch_size
                    and np.isfinite(error) and error <= args.voltage_tolerance
                )
                median = float(np.median(seconds))
                measurements.append({
                    "processes": workers, "worker_pids": pids,
                    "pool_setup_seconds": setup_seconds, "batch_size": batch_size,
                    "seconds": seconds, "median_seconds": median,
                    "solves_per_second": batch_size / median,
                    "converged_count": int(all_converged.sum()),
                    "max_voltage_error_pu": diagnostic_number(error), "matched": matched,
                    "speedup_cpu_over_jax": median / jax_timing["median_seconds"] if matched else None,
                })
                print(
                    f"CPU processes={workers} B={batch_size}: {1000 * median:.3f} ms; "
                    f"voltage error={error:.3g} pu; matched={matched}", flush=True,
                )
        ready.close()
        ready.join_thread()
    return measurements


def plot_scaling(report, path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    series = [(f"SAGEflex ({report['runtime']['backend']})", report["sageflex"])]
    for workers in report["protocol"]["cpu_processes"]:
        series.append((
            f"{report['reference']} (processes={workers})",
            [row for row in report["cpu"] if row["processes"] == workers],
        ))
    for label, rows in series:
        rows = [row for row in rows if row["matched"]]
        sizes = [row["batch_size"] for row in rows]
        axes[0].loglog(sizes, [1000 * row["median_seconds"] for row in rows], "o-", label=label)
        axes[1].loglog(sizes, [row["solves_per_second"] for row in rows], "o-")
    axes[0].set_ylabel("Batch wall time (ms)")
    axes[1].set_ylabel("Power-flow solves / s")
    for axis in axes:
        axis.set_xlabel("Batch size")
        axis.grid(alpha=0.2, which="both")
    axes[0].legend(fontsize=8)
    figure.suptitle(f"{report['case']} · matched converged scenarios only")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("distribution", "transmission"))
    parser.add_argument("--case", required=True)
    parser.add_argument("--solver", default="native_bicgstab")
    parser.add_argument("--power-flow", default="implicit_zbus", choices=("explicit_zbus", "implicit_zbus"))
    parser.add_argument("--reference", default="prepared", choices=("prepared", "public"), help="Transmission only: prepared Newton kernel or public runpp.")
    parser.add_argument("--batch-sizes", nargs="+", type=int)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 8], help="Persistent CPU processes, each with one BLAS/OpenMP thread.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1, help="Extra same-shape warmups after compilation/worker initialization.")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-iterations", type=int, default=100, help="Transmission Newton cap.")
    parser.add_argument("--tolerance", type=float, default=1e-8, help="Transmission absolute P/Q mismatch tolerance, pu.")
    parser.add_argument("--voltage-tolerance", type=float, default=2e-5, help="Maximum voltage-magnitude disagreement, pu.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for JSON, input multipliers and scaling.png.")
    args = parser.parse_args()
    if args.batch_sizes is None:
        args.batch_sizes = [1, 10, 50, 100, 300, 500, 1000]
        if args.kind == "distribution":
            args.batch_sizes += [2000, 5000]
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    build_case = distribution_case if args.kind == "distribution" else transmission_case
    network, solve, powers, multipliers, setup, contract = build_case(args, np.random.default_rng(args.seed))
    setup_seconds = time.perf_counter() - start
    np.savez_compressed(args.output / "inputs.npz", multipliers=multipliers)
    timings, voltages = measure_batches(network, solve, powers, args)
    runtime = runtime_record()
    cpu_timings = measure_cpu(setup, multipliers, voltages, timings, args, contract["voltage_rows"])
    for row in timings:
        row["matched"] = all(cpu["matched"] for cpu in cpu_timings if cpu["batch_size"] == row["batch_size"])
    root = Path(__file__).resolve().parents[2]
    runtime["source_sha256"].update({
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in Path(__file__).resolve().parent.glob("*.py")
    })
    report = {
        "case": args.case, "kind": args.kind, "runtime": runtime,
        "invocation": [sys.executable, "-m", "benchmarks.pf_benchmark.run", *sys.argv[1:]],
        "reference": "OpenDSS equivalent" if args.kind == "distribution" else f"pandapower {args.reference}",
        "protocol": {
            **contract, "seed": args.seed, "load_multiplier_range": [0.8, 1.2],
            "sampling": "independent per load and scenario; common multiplier for P/Q; smaller batches use the same prefix",
            "multipliers_sha256": hashlib.sha256(multipliers.tobytes()).hexdigest(),
            "batch_sizes": args.batch_sizes, "cpu_processes": args.workers,
            "cpu_threads_per_process": 1, "warmups": args.warmups, "repeats": args.repeats,
            "solver": args.solver, "power_flow": args.power_flow if args.kind == "distribution" else "newton_raphson",
            "derivative": "implicit (forward only measured)",
            "jax_timing": "device-resident inputs; complete PowerFlowOutput synchronized; factor state reused, no voltage warm start",
            "cpu_timing": "retained warmed solver per process; includes scenario assignment, dispatch, voltage extraction, IPC and concatenation",
            "voltage_tolerance_pu": args.voltage_tolerance,
            "speedup_boundary": "CPU process wall time / device-resident JAX time; JAX input/output transfers reported separately",
        },
        "sageflex_setup_seconds": setup_seconds, "sageflex": timings, "cpu": cpu_timings,
    }
    save_report(args.output / "results.json", report)
    plot_scaling(report, args.output / "scaling.png")
    return 0 if all(row["matched"] for row in cpu_timings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
