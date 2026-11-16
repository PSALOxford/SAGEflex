"""Benchmark heterogeneous PF batches against persistent CPU processes."""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np

from .batch_references import prepare_reference, solve_scenarios


def measure_batches(network, solve_one, powers, args):
    """Time whole-output synchronization, with device-resident inputs and factors."""
    import jax
    from benchmarks.numerics.power_flow.measure import diagnostic_number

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


def measure_cpu(setup, multipliers, jax_voltages, jax_measurements, args, voltage_rows,
                *, comparison_chunk_size=None, reference_voltage_output=None):
    """Start fresh pools per worker count; reuse each pool across batch sizes."""
    from benchmarks.numerics.power_flow.measure import diagnostic_number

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
            if sys.platform == 'linux':
                page_bytes = os.sysconf('SC_PAGE_SIZE')
                worker_rss = [int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                              * page_bytes for pid in pids]
                parent_rss = int(Path('/proc/self/statm').read_text().split()[1]) * page_bytes
            else:
                worker_rss, parent_rss = None, None
            for batch_size, jax_voltage, jax_timing in zip(
                args.batch_sizes, jax_voltages, jax_measurements, strict=True,
            ):
                chunks = np.array_split(multipliers[:batch_size], min(workers, batch_size))
                for _ in range(args.warmups):
                    pool.map(solve_scenarios, chunks)
                seconds = []
                all_converged = np.ones(batch_size, dtype=bool)
                voltage_finite = True
                error = 0.0
                all_node_error = 0.0
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    solved = pool.map(solve_scenarios, chunks)
                    voltage = np.concatenate([chunk[0] for chunk in solved])
                    converged = np.concatenate([chunk[1] for chunk in solved])
                    seconds.append(time.perf_counter() - start)
                    all_converged &= converged
                    comparison_size = batch_size if comparison_chunk_size is None else comparison_chunk_size
                    for begin in range(0,batch_size,comparison_size):
                        end = min(begin+comparison_size,batch_size)
                        voltage_finite &= bool(np.isfinite(voltage[begin:end]).all())
                        if jax_voltage is not None:
                            differences = np.abs(voltage[None,begin:end]-jax_voltage[:,begin:end])
                            all_node_error = np.maximum(all_node_error,np.max(differences))
                            error = np.maximum(error,np.max(differences[:,:,voltage_rows]))
                saved_reference = None
                if reference_voltage_output is not None and workers == 1 and batch_size == max(args.batch_sizes):
                    path = Path(reference_voltage_output)/'external-oracle-voltage.npy'
                    np.save(path,voltage)
                    with path.open('rb') as stream:
                        checksum = hashlib.file_digest(stream,'sha256').hexdigest()
                    saved_reference = dict(path=path.name,sha256=checksum,
                        shape=list(voltage.shape),dtype=str(voltage.dtype),
                        scope='Last timed one-worker external reference output; independent JAX oracle unavailable.')
                matched = None if jax_voltage is None else bool(
                    np.all(all_converged) and jax_timing["converged_count"] == batch_size
                    and np.isfinite(error) and error <= args.voltage_tolerance
                )
                median = float(np.median(seconds))
                measurements.append({
                    "processes": workers, "worker_pids": pids,
                    "worker_rss_bytes_at_ready": worker_rss,
                    "parent_rss_bytes_at_ready": parent_rss,
                    "pool_setup_seconds": setup_seconds, "batch_size": batch_size,
                    "seconds": seconds, "median_seconds": median,
                    "solves_per_second": batch_size / median,
                    "converged_count": int(all_converged.sum()),
                    'reference_converged':bool(np.all(all_converged)),
                    'reference_voltage_finite':voltage_finite,
                    'saved_external_reference':saved_reference,
                    "max_voltage_error_pu": diagnostic_number(error) if jax_voltage is not None else None, "matched": matched,
                    'max_voltage_error_all_nodes_pu':diagnostic_number(all_node_error) if jax_voltage is not None else None,
                    "speedup_cpu_over_jax": (median / jax_timing["median_seconds"]
                        if matched and jax_timing['median_seconds'] is not None else None),
                })
                print(
                    f"CPU processes={workers} B={batch_size}: {1000 * median:.3f} ms; "
                    + (f"voltage error={error:.3g} pu" if jax_voltage is not None else 'voltage error=unavailable')
                    + f"; matched={matched}", flush=True,
                )
        ready.close()
        ready.join_thread()
    return measurements


def plot_scaling(report, path):
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    unmeasured_jax = (report['protocol'].get('validation_only_chunked',False)
                      or report['protocol'].get('reference_only',False))
    series = [] if unmeasured_jax else [
        (f"SAGEflex ({report['runtime']['backend']})",report['sageflex'])]
    for workers in report["protocol"]["cpu_processes"]:
        series.append((
            f"{report['reference']} (processes={workers})",
            [row for row in report["cpu"] if row["processes"] == workers],
        ))
    for label, rows in series:
        rows = [row for row in rows if row['matched'] is True or (
            report['protocol'].get('reference_only',False)
            and row['reference_converged'] and row['reference_voltage_finite'])]
        sizes = [row["batch_size"] for row in rows]
        axes[0].loglog(sizes, [1000 * row["median_seconds"] for row in rows], "o-", label=label)
        axes[1].loglog(sizes, [row["solves_per_second"] for row in rows], "o-")
    axes[0].set_ylabel("Batch wall time (ms)")
    axes[1].set_ylabel("Power-flow solves / s")
    for axis in axes:
        axis.set_xlabel("Batch size")
        axis.grid(alpha=0.2, which="both")
    axes[0].legend(fontsize=8)
    figure.suptitle(f"{report['case']} · "+('CPU references only; no JAX comparison'
        if report['protocol'].get('reference_only',False) else 'matched converged scenarios only'))
    figure.savefig(path, dpi=180)
    plt.close(figure)


def measure_prepared_fork(setup,timings,voltages,args,voltage_rows):
    """Exec a pure CPU coordinator before it prepares and forks OpenDSS."""
    with (args.output/'reference-setup.pkl').open('wb') as stream:
        pickle.dump(setup,stream,protocol=5)
    if args.reference_only:
        mode = 'reference_only'
    elif args.oracle_batch_size is not None:
        mode = 'validation_only_chunked'
    else:
        mode = 'measured_first_repetition'
        largest = args.batch_sizes.index(max(args.batch_sizes))
        np.save(args.output/'oracle-voltage.npy',voltages[largest][0])
    protocol = dict(case=args.case,seed=args.seed,batch_sizes=args.batch_sizes,
        workers=args.workers,repeats=args.repeats,warmups=args.warmups,
        voltage_tolerance=args.voltage_tolerance,voltage_rows=voltage_rows,
        comparison_chunk_size=args.oracle_batch_size if args.oracle_batch_size is not None else 1,oracle_mode=mode,
        sageflex=[] if args.reference_only else timings)
    (args.output/'fork-protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    environment = os.environ.copy()
    for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
                     'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','NUMBA_NUM_THREADS'):
        environment[variable] = '1'
    directory = args.output/'fork-reference'
    parent_rss = (int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                  if sys.platform=='linux' else None)
    subprocess.run([sys.executable,'-m','benchmarks.case_study_2.compact_fork',
        '--inputs-dir',str(args.output),'--output',str(directory)],env=environment,check=True)
    report = json.loads((directory/'cpu.json').read_text())
    for row in report['cpu']:
        row['worker_rss_bytes_at_ready'] = [worker['memory']['rss_bytes'] for worker in row['worker_ready']]
        row['worker_pss_bytes_at_ready'] = [worker['memory']['pss_bytes'] for worker in row['worker_ready']]
        row['worker_uss_bytes_at_ready'] = [worker['memory']['uss_bytes'] for worker in row['worker_ready']]
        row['parent_rss_bytes_at_ready'] = report['parent_memory_after_preparation']['rss_bytes']
    metadata = {name:entry for name,entry in report.items() if name!='cpu'}
    metadata['raw_report_path'] = 'fork-reference/cpu.json'
    metadata['sageflex_parent_rss_bytes_before_coordinator'] = parent_rss
    return report['cpu'],metadata


def main():
    from benchmarks.numerics.power_flow.measure import runtime_record, save_report
    from .batch_cases import distribution_case, transmission_case

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("distribution", "transmission"))
    parser.add_argument("--case", required=True)
    parser.add_argument("--solver", default="native_bicgstab")
    parser.add_argument("--power-flow", default="implicit_zbus", choices=("explicit_zbus", "implicit_zbus"))
    parser.add_argument("--reference", default="prepared", choices=("prepared", "public"), help="Transmission only: prepared Newton kernel or public runpp.")
    parser.add_argument("--batch-sizes", nargs="+", type=int)
    parser.add_argument("--workers", nargs="+", type=int, default=[1, 8], help="Persistent CPU processes, each with one BLAS/OpenMP thread.")
    parser.add_argument('--reference-start-method',choices=('spawn','prepared-fork'),default='spawn',
        help='Explicit compact OpenDSS prepared-fork coordinator; default spawn is unchanged.')
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1, help="Extra same-shape warmups after compilation/worker initialization.")
    parser.add_argument("--repeats", type=int, default=1)
    oracle_mode = parser.add_mutually_exclusive_group()
    oracle_mode.add_argument('--oracle-batch-size',type=int,
        help='Validation-only independent-scenario chunks; SAGEflex timing and CPU/JAX ratios are null.')
    oracle_mode.add_argument('--reference-only',action='store_true',
        help='Explicit external CPU diagnostic without a JAX oracle; matching and CPU/JAX ratios are null.')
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
    multipliers_sha256 = hashlib.sha256(multipliers.tobytes()).hexdigest()
    oracle_validation = None
    if args.reference_only:
        timings = [dict(batch_size=size,seconds=None,median_seconds=None,solves_per_second=None,
            converged_count=None,max_residual=None,iterations_min=None,iterations_max=None)
            for size in args.batch_sizes]
        voltages = [None for _ in args.batch_sizes]
    elif args.oracle_batch_size is None:
        timings,voltages = measure_batches(network,solve,powers,args)
    else:
        from .oracle import validate_scenario_chunks
        timings,voltages,oracle_validation = validate_scenario_chunks(network,solve,powers,
            batch_sizes=args.batch_sizes,chunk_size=args.oracle_batch_size,output=args.output)
    runtime = runtime_record()
    fork_metadata = None
    if args.reference_start_method == 'prepared-fork':
        # The CPU server needs only the saved oracle and host reference setup.
        del network,solve,powers,multipliers
        cpu_timings,fork_metadata = measure_prepared_fork(setup,timings,voltages,args,
                                                        contract['voltage_rows'])
    else:
        cpu_timings = measure_cpu(setup,multipliers,voltages,timings,args,contract['voltage_rows'],
            comparison_chunk_size=args.oracle_batch_size,
            reference_voltage_output=args.output if args.reference_only else None)
    for row in timings:
        row['matched'] = None if args.reference_only else all(cpu['matched'] for cpu in cpu_timings
            if cpu['batch_size']==row['batch_size'])
    root = Path(__file__).resolve().parents[2]
    runtime["source_sha256"].update({
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), Path(__file__).with_name("batch_cases.py"), Path(__file__).with_name("batch_references.py"))
    })
    if oracle_validation is not None:
        path = Path(__file__).with_name('oracle.py')
        runtime['source_sha256'][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if setup.get('representation') == 'compact':
        path = Path(__file__).with_name('compact_opendss.py')
        runtime['source_sha256'][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    if fork_metadata is not None:
        path = Path(__file__).with_name('compact_fork.py')
        runtime['source_sha256'][str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = {
        "case": args.case, "kind": args.kind, "runtime": runtime,
        "invocation": [sys.executable, *sys.orig_argv[1:]],
        "reference": "OpenDSS equivalent" if args.kind == "distribution" else f"pandapower {args.reference}",
        "protocol": {
            **contract, "seed": args.seed, "load_multiplier_range": [0.8, 1.2],
            "sampling": "independent per load and scenario; common multiplier for P/Q; smaller batches use the same prefix",
            "multipliers_sha256": multipliers_sha256,
            "batch_sizes": args.batch_sizes, "cpu_processes": args.workers,
            "cpu_threads_per_process": 1, "warmups": args.warmups, "repeats": args.repeats,
            'validation_only_chunked': args.oracle_batch_size is not None,
            'reference_only': args.reference_only,
            'reference_start_method':args.reference_start_method,
            "worker_memory": "Linux process RSS sampled when every worker is ready; null on other platforms. Not a lifetime maximum or isolated solver working set.",
            "solver": args.solver, "power_flow": args.power_flow if args.kind == "distribution" else "newton_raphson",
            "derivative": "implicit (forward only measured)",
            "jax_timing": (None if args.reference_only or args.oracle_batch_size is not None
                else "device-resident inputs; complete PowerFlowOutput synchronized; factor state reused, no voltage warm start"),
            "cpu_timing": "retained warmed solver per process; includes scenario assignment, dispatch, voltage extraction, IPC and concatenation",
            "voltage_tolerance_pu": args.voltage_tolerance,
            "speedup_boundary": (None if args.reference_only or args.oracle_batch_size is not None
                else "CPU process wall time / device-resident JAX time; JAX input/output transfers reported separately"),
        },
        "sageflex_setup_seconds": setup_seconds, "sageflex": timings, "cpu": cpu_timings,
        'oracle_validation': oracle_validation,
        'fork_coordinator':fork_metadata,
    }
    save_report(args.output / "results.json", report)
    plot_scaling(report, args.output / "scaling.png")
    if args.reference_only:
        return 0 if all(row['reference_converged'] and row['reference_voltage_finite'] for row in cpu_timings) else 1
    return 0 if all(row["matched"] for row in cpu_timings) else 1


if __name__ == "__main__":
    raise SystemExit(main())
