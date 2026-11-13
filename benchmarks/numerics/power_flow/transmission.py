"""Compare arbitrary pandapower balanced AC cases with SAGEflex Newton solves."""

import argparse
from pathlib import Path
import time

import jax.numpy as jnp
import numpy as np
from scipy import sparse
from pandapower import networks

from sageflex.networks import TransmissionNetwork
from .measure import diagnostic_number, measure_jax, runtime_record, save_report, wall_times
from .pandapower_reference import ACCURACY_TOLERANCE_PU, PandapowerReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--solver", default="native_gmres")
    parser.add_argument("--max-iterations", type=int, default=20)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = getattr(networks, args.case)()
    start = time.perf_counter()
    network = TransmissionNetwork.from_pandapower(
        source, case_name=args.case, transmission_linear_solver=args.solver,
    )
    setup_seconds = time.perf_counter() - start
    demand_count = len(network.fixed_demand_indices)
    power_normalisation = float(max(np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000, 1))

    def solve(scale, solver_state):
        p, q = network.specified_power(jnp.ones((demand_count,), dtype=jnp.float64) * scale)
        return network.solve_pf(
            p, q, solver_state=solver_state, max_iterations=args.max_iterations,
            convergence_tolerance=args.tolerance,
        )

    def objective(power_flow):
        return power_flow.substation_p_kW / power_normalisation + jnp.float32(0.1) * jnp.mean(power_flow.measurements.bus_voltage_pu)

    nominal, measurements = measure_jax(
        network, solve, objective, batch_size=args.batch_size,
        warmups=args.warmups, repeats=args.repeats,
    )
    start = time.perf_counter()
    reference = PandapowerReference(source, max_iterations=args.max_iterations, tolerance=args.tolerance)
    reference_setup = time.perf_counter() - start
    reference_converged = reference.solve(tolerance=ACCURACY_TOLERANCE_PU)
    reference_voltage = np.abs(reference.voltage).copy()
    voltage_error = float(np.max(np.abs(np.asarray(nominal.measurements.bus_voltage_pu[0]) - reference_voltage)))
    complex_voltage = np.asarray(nominal.measurements.bus_voltage_pu[0]) * np.exp(
        1j * np.asarray(nominal.measurements.bus_angle_rad[0]),
    )
    complex_voltage_error = float(np.max(np.abs(complex_voltage - reference.voltage)))
    pp_admittance = reference.ybus
    coordinates = np.asarray(network.solver.Ybus_real_sparse.indices)
    coefficients = np.asarray(network.solver.Ybus_real_sparse.data) + 1j * np.asarray(network.solver.Ybus_imag_sparse.data)
    ours_y = sparse.coo_matrix((coefficients, (coordinates[:, 0], coordinates[:, 1])), shape=pp_admittance.shape).tocsr()
    admittance_error = float(np.max(np.abs((ours_y - pp_admittance).data), initial=0.0))
    admittance_scale = max(1.0, float(np.max(np.abs(pp_admittance.data), initial=0.0)))
    kernel_time = wall_times(reference.solve, warmups=args.warmups, repeats=args.repeats, batch_size=args.batch_size)
    public_time = wall_times(reference.solve_public, warmups=args.warmups, repeats=args.repeats, batch_size=args.batch_size)
    difference = 1e-3
    plus = reference.objective(1 + difference, power_normalisation)
    plus_converged = bool(reference.converged)
    minus = reference.objective(1 - difference, power_normalisation)
    independent_gradient = (plus - minus) / (2 * difference)
    independent_error = None
    if measurements["gradient_finite"] and np.isfinite(independent_gradient):
        independent_error = abs(measurements["gradient_mean"] - independent_gradient) / max(1.0, abs(independent_gradient))
    matched = bool(measurements["forward_converged"] and reference_converged
        and kernel_time["all_converged"] and public_time["all_converged"]
        and complex_voltage_error <= 2e-5 and admittance_error / admittance_scale <= 1e-10)
    save_report(args.output, {
        "network": args.case, "kind": "transmission", "runtime": runtime_record(),
        "protocol": {
            "comparison": "same converted balanced AC admittance and PQ/PV/slack setpoints",
            "voltage_initialisation": "case PV/slack setpoints; 1pu PQ; zero non-slack angles",
            "pandapower_public_call": "runpp, nr, numba=True, init=flat, no Q-limit switching or distributed slack",
            "prepared_kernel": "pandapower newtonpf with its own Ybus construction; no DataFrame conversion inside timing",
            "max_iterations": args.max_iterations, "residual_tolerance_pu": args.tolerance,
            "accuracy_reference_tolerance_pu": ACCURACY_TOLERANCE_PU,
            "warmups": args.warmups, "repeats": args.repeats,
            "linear_solver": args.solver,
            "gradient_objective": "slack_P_kW / sum(abs(case_Pd_kW)) + 0.1*mean(voltage_pu)",
            "gradient_variable": "dimensionless common constant-PQ demand multiplier",
        },
        "dimensions": {"buses": len(network.bus_ids), "branches": len(network.branch_from), "pq_buses": len(network.pq_idx)},
        "sageflex": {"setup_seconds": setup_seconds, **measurements},
        "pandapower": {
            "setup_first_public_solve_seconds": reference_setup,
            "converged": reference_converged, "initial_public_converged": reference.public_converged,
            "numba_enabled": bool(reference.options["numba"]),
            "kernel": kernel_time, "public_runpp": public_time,
        },
        "agreement": {
            "max_voltage_error_pu": diagnostic_number(voltage_error),
            "max_complex_voltage_error_pu": diagnostic_number(complex_voltage_error),
            "max_admittance_entry_error": diagnostic_number(admittance_error),
            "max_admittance_scaled_error": diagnostic_number(admittance_error / admittance_scale),
            "voltage_tolerance_pu": 2e-5, "matched": matched,
        },
        "independent_gradient": {
            "central_difference": diagnostic_number(independent_gradient), "step": difference,
            "converged": plus_converged and bool(reference.converged),
            "scaled_error": independent_error, "error_tolerance": 5e-3,
            "valid": bool(independent_error is not None and independent_error <= 5e-3
                and plus_converged and reference.converged),
        },
        "speedup_kernel_over_sageflex": kernel_time["median_seconds"] / measurements["forward_median_seconds"] if matched else None,
        "speedup_public_over_sageflex": public_time["median_seconds"] / measurements["forward_median_seconds"] if matched else None,
    })


if __name__ == "__main__":
    main()
