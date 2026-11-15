"""Compare CPU sparse-direct candidates in the same complete PF equations.

Candidates other than sparsax are benchmark-only bindings, not SAGEflex
backends. Native solvers and explicit Z use their unchanged production paths.
For distribution candidates, only the forward Y solve is replaced; the
complete adjoint uses the production KLU implementation.
Run each row in a fresh process with an explicit CPU affinity/thread budget.
"""

import argparse
from pathlib import Path
import resource
from types import SimpleNamespace
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from sageflex.networks import DistributionNetwork, TransmissionNetwork
from .measure import diagnostic_number, runtime_record, save_report
from .opendss_reference import OpenDSSReference
from .pandapower_reference import ACCURACY_TOLERANCE_PU, PandapowerReference


def changing_matrix_solve(candidate, rows, columns, dimension, initial_coefficients):
    """Reuse symbolic analysis, but update the numerical matrix each call."""
    rows, columns = jnp.asarray(rows), jnp.asarray(columns)
    if candidate == "klujax":
        import klujax
        symbol = klujax.analyze(rows, columns, dimension)
        return lambda coefficients, rhs: klujax.solve_with_symbol(
            rows, columns, coefficients, rhs, symbol,
        )
    if candidate == "pardiso":
        import pardiso_mkl_jax as pmj
        pattern = sp.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(dimension, dimension)).tocsr()
        solver = pmj.PardisoSolver(
            jnp.asarray(pattern.indptr, dtype=jnp.int32), columns,
            matrix_type=pmj.MatrixType.REAL_NONSYMMETRIC,
        )
        # PARDISO's matching/scaling uses numerical values during analysis.
        solver.analyze(initial_coefficients)
        return solver.refactor_and_solve
    import sparsax
    return lambda coefficients, rhs: sparsax.lu_solve(rows, columns, coefficients, rhs)


def fixed_complex_solve(candidate, matrix):
    """Reuse numerical factors for a fixed complex Y matrix."""
    if candidate == "klujax":
        import klujax
        coo = matrix.tocoo()
        rows, columns = jnp.asarray(coo.row), jnp.asarray(coo.col)
        symbol = klujax.analyze(rows, columns, matrix.shape[0])
        factor = klujax.factor(rows, columns, jnp.asarray(coo.data), symbol)
        return lambda rhs: klujax.solve_with_numeric(factor, rhs, symbol)
    real_block = sp.bmat([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]], format="csr")
    real_block.eliminate_zeros()
    real_block.sort_indices()
    coo = real_block.tocoo()
    coefficients = jnp.asarray(coo.data)
    if candidate == "pardiso":
        import pardiso_mkl_jax as pmj
        solver = pmj.PardisoSolver(
            jnp.asarray(real_block.indptr, dtype=jnp.int32),
            jnp.asarray(real_block.indices, dtype=jnp.int32),
            matrix_type=pmj.MatrixType.REAL_NONSYMMETRIC,
        )
        solver.analyze(coefficients)
        solver.factorize(coefficients)
        solve = solver.solve
    else:
        import sparsax
        rows, columns = jnp.asarray(coo.row), jnp.asarray(coo.col)
        solve = lambda rhs: sparsax.lu_solve(rows, columns, coefficients, rhs)

    def complex_solve(rhs):
        answer = solve(jnp.concatenate([rhs.real, rhs.imag]))
        return answer[:matrix.shape[0]] + 1j * answer[matrix.shape[0]:]

    return complex_solve


def bind_candidate(network, candidate, family):
    """Replace only the CPU linear solve; retain production Newton/Z-bus/IFT."""
    if candidate not in ("klujax", "pardiso"):
        return
    if family == "distribution":
        model = network.feeder.pf_model
        matrix = sp.csr_matrix(model.Y_non_singular)
        model.solve_y_cpu = fixed_complex_solve(candidate, matrix)
        model.compile_pf()
        return
    solver = network.solver
    initial_coefficients = solver._direct_jacobian_values(solver.x_free_init)
    forward = changing_matrix_solve(
        candidate, solver.jacobian_rows, solver.jacobian_columns,
        len(solver.x_free_init), initial_coefficients,
    )
    transpose = changing_matrix_solve(
        candidate, solver.transpose_rows, solver.transpose_columns,
        len(solver.x_free_init), initial_coefficients[solver.transpose_value_indices],
    )
    solver.sparsax = SimpleNamespace(lu_solve=lambda rows, columns, coefficients, rhs: forward(coefficients, rhs))

    def solve_transpose(apply_transpose, rhs, root, parameters, context, converged):
        safe_root = jnp.where(converged, root, solver.x_free_init)
        coefficients = solver._direct_jacobian_values(safe_root)
        return transpose(coefficients[solver.transpose_value_indices], rhs)

    solver._direct_transpose_solve = solve_transpose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("distribution", "transmission"), required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--candidate", choices=("sparsax_klu", "klujax", "pardiso", "native_gmres", "native_bicgstab", "explicit_zbus"), required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    start = time.perf_counter()
    production_solver = args.candidate if args.candidate.startswith("native_") else "sparsax_klu"
    if args.family == "distribution":
        network = DistributionNetwork.create(
            network_name=args.case,
            distribution_power_flow="explicit_zbus" if args.candidate == "explicit_zbus" else "implicit_zbus",
            distribution_linear_solver="native_bicgstab" if args.candidate == "explicit_zbus" else production_solver,
        )
        wye, delta = network.feeder.base_sw / 1000, network.feeder.base_sd / 1000
        normalisation = float(max(np.abs(wye).sum() + np.abs(delta).sum(), 1))
        active = network.feeder.energised_phase_indices

        def solve(scale):
            return network.solve_pf(wye_load_kVA=wye * scale, delta_load_kVA=delta * scale)

        def score(pf):
            return pf.substation_p_kW / normalisation + .1 * pf.measurements.bus_voltage_pu[active].mean()
    else:
        from pandapower import networks
        source = getattr(networks, args.case)()
        network = TransmissionNetwork.from_pandapower(
            source, case_name=args.case, transmission_linear_solver=production_solver,
        )
        normalisation = float(max(np.abs(network.fixed_p_load_pu).sum() * network.base_mva * 1000, 1))
        demand_count = len(network.fixed_demand_indices)

        def solve(scale):
            p, q = network.specified_power(jnp.full((demand_count,), scale))
            return network.solve_pf(p, q)  # Default100, residual early stopping.

        def score(pf):
            return pf.substation_p_kW / normalisation + .1 * pf.measurements.bus_voltage_pu.mean()

    def objective(scale):
        return score(solve(scale))

    def objective_with_status(scale):
        solved = solve(scale)
        return score(solved), solved.status

    bind_candidate(network, args.candidate, args.family)
    setup_seconds = time.perf_counter() - start
    base_scales = jnp.float64(1) + .005 * (jnp.arange(args.batch_size) / max(args.batch_size - 1, 1) - .5)
    forward = jax.jit(jax.vmap(solve))
    derivative = jax.jit(jax.vmap(jax.value_and_grad(objective_with_status, has_aux=True)))
    start = time.perf_counter()
    forward = forward.lower(base_scales).compile()
    result = jax.block_until_ready(forward(base_scales))
    compile_forward = time.perf_counter() - start
    start = time.perf_counter()
    derivative = derivative.lower(base_scales).compile()
    jax.block_until_ready(derivative(base_scales))
    compile_derivative = time.perf_counter() - start
    timings = {}
    all_forward_converged = bool(np.all(result.status.converged))
    all_timed_gradients_finite = True
    all_gradient_forwards_converged = True
    factor_counts = {}
    for name, compiled in (("forward", forward), ("forward_gradient", derivative)):
        for step in range(args.warmups):
            jax.block_until_ready(compiled(base_scales + .0002 * step))
        if args.candidate == "sparsax_klu":
            import sparsax
            factor_counts[name + "_before"] = sparsax.factorization_count()
        seconds = []
        for step in range(args.repeats):
            scales = base_scales + .0002 * (step + args.warmups)
            start = time.perf_counter()
            outcome = jax.block_until_ready(compiled(scales))
            seconds.append(time.perf_counter() - start)
            if name == "forward":
                all_forward_converged &= bool(np.all(outcome.status.converged))
            else:
                (objectives, status), gradients = outcome
                all_gradient_forwards_converged &= bool(np.all(status.converged))
                all_timed_gradients_finite &= bool(
                    np.all(np.isfinite(objectives)) and np.all(np.isfinite(gradients))
                )
        if args.candidate == "sparsax_klu":
            factor_counts[name + "_after"] = sparsax.factorization_count()
        timings[name] = {"seconds": seconds, "median_seconds": float(np.median(seconds))}

    scales = base_scales
    ((_, gradient_status), gradients) = jax.block_until_ready(derivative(scales))
    plus, minus = forward(scales + .001), forward(scales - .001)
    finite_difference = (jax.vmap(objective)(scales + .001) - jax.vmap(objective)(scales - .001)) / .002
    scaled_error = float(np.max(np.abs(np.asarray(gradients - finite_difference)) / np.maximum(1., np.abs(finite_difference))))
    gradient_valid = bool(all_timed_gradients_finite and all_gradient_forwards_converged
        and np.all(gradient_status.converged) and np.all(np.isfinite(gradients))
        and np.all(plus.status.converged) and np.all(minus.status.converged) and scaled_error < .005)
    nominal = jax.block_until_ready(solve(jnp.float64(1)))
    sageflex_peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if args.family == "distribution":
        reference = OpenDSSReference(network)
        reference_converged = reference.solve()
        reference_voltage = reference.bus_voltage_pu()
        voltage_error = float(np.max(np.abs(np.asarray(nominal.measurements.bus_voltage_pu)[np.asarray(active)] - reference_voltage[np.asarray(active)])))
    else:
        reference = PandapowerReference(source, max_iterations=100, tolerance=1e-5)
        reference_converged = reference.solve(tolerance=ACCURACY_TOLERANCE_PU)
        voltage = np.asarray(nominal.measurements.bus_voltage_pu) * np.exp(1j * np.asarray(nominal.measurements.bus_angle_rad))
        voltage_error = float(np.max(np.abs(voltage - reference.voltage)))
    plus_reference = reference.objective(1.001, normalisation)
    plus_reference_converged = (
        bool(reference.engine.Solution.Converged())
        if args.family == "distribution" else bool(reference.converged)
    )
    minus_reference = reference.objective(.999, normalisation)
    minus_reference_converged = (
        bool(reference.engine.Solution.Converged())
        if args.family == "distribution" else bool(reference.converged)
    )
    independent_gradient = (plus_reference - minus_reference) / .002
    nominal_gradient = float(jax.grad(objective)(jnp.float64(1)))
    independent_error = abs(nominal_gradient - independent_gradient) / max(1., abs(independent_gradient))
    save_report(args.output, {
        "runtime": runtime_record(), "family": args.family, "network": args.case,
        "candidate": args.candidate, "batch_size": args.batch_size,
        "adjoint_backend": (
            "sparsax_klu" if args.family == "distribution"
            and args.candidate in ("klujax", "pardiso") else args.candidate
        ),
        "protocol": {"warmups": args.warmups, "repeats": args.repeats,
            "max_iterations": 100, "batch_scales": "1 + .005*(row/max(B-1,1)-.5)",
            "timed_scales": "batch_scales + .0002*(warmups+repeat)",
            "synchronization": "all output leaves; compile+first excluded",
            "memory": "peak RSS through SAGEflex phase, includes shared harness/imports/JAX/compilation, before independent reference construction; not factor memory alone",
            "nr_residual_tolerance_pu": 1e-5,
            "zbus_voltage_change_tolerance_V": 1e-3,
            "zbus_current_residual_tolerance_A": 1e-3,
            "pandapower_reference_tolerance_pu": ACCURACY_TOLERANCE_PU,
            "voltage_comparison_tolerance_pu": 2e-5,
            "finite_difference_step": .001, "gradient_scaled_error_tolerance": .005},
        "setup_seconds": setup_seconds,
        "compile_forward_first_seconds": compile_forward,
        "compile_gradient_first_seconds": compile_derivative,
        "timings": timings, "factorization_counts": factor_counts,
        "baseline_peak_rss_bytes": baseline_peak_rss,
        "sageflex_peak_rss_bytes": sageflex_peak_rss,
        "all_forward_converged": all_forward_converged,
        "all_timed_gradients_finite": all_timed_gradients_finite,
        "all_gradient_forwards_converged": all_gradient_forwards_converged,
        "base_batch_iterations_max": int(np.max(result.status.iterations)),
        "base_batch_residual_max": diagnostic_number(np.max(result.status.residual)),
        "gradient_valid": gradient_valid, "gradient_max_scaled_error": diagnostic_number(scaled_error),
        "reference_converged": bool(reference_converged),
        "reference_difference_converged": plus_reference_converged and minus_reference_converged,
        "reference_voltage_error_pu": diagnostic_number(voltage_error),
        "reference_gradient_scaled_error": diagnostic_number(independent_error),
        "passed": bool(all_forward_converged and gradient_valid and reference_converged
            and plus_reference_converged and minus_reference_converged
            and voltage_error < 2e-5 and independent_error < .005),
    })


if __name__ == "__main__":
    main()
