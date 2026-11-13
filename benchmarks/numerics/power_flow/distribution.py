"""Compare a bundled three-phase feeder with matched OpenDSS equations."""

import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks import DistributionNetwork
from .measure import diagnostic_number, measure_jax, runtime_record, save_report, wall_times
from .opendss_reference import OpenDSSReference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--power-flow", default="explicit_zbus")
    parser.add_argument("--solver", default="native_gmres")
    parser.add_argument("--derivative", default="implicit")
    parser.add_argument("--load-scale", type=float, default=1.0)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    network = DistributionNetwork.create(
        network_name=args.case, feeder_base_load_scale=args.load_scale,
        distribution_power_flow=args.power_flow,
        distribution_linear_solver=args.solver,
        distribution_derivative=args.derivative,
    )
    setup_seconds = time.perf_counter() - start
    feeder = network.feeder
    active_phases = feeder.energised_phase_indices
    wye_kVA = feeder.base_sw / 1000.0
    delta_kVA = feeder.base_sd / 1000.0
    power_normalisation = float(max(np.abs(np.asarray(wye_kVA)).sum() + np.abs(np.asarray(delta_kVA)).sum(), 1))

    def solve(scale, solver_state):
        return network.solve_pf(
            solver_state=solver_state,
            wye_load_kVA=wye_kVA * scale, delta_load_kVA=delta_kVA * scale,
        )

    def objective(power_flow):
        return (
            power_flow.substation_p_kW / power_normalisation
            + jnp.float32(0.1) * jnp.mean(power_flow.measurements.bus_voltage_pu[active_phases])
        )

    nominal, measurements = measure_jax(
        network, solve, objective, batch_size=args.batch_size,
        warmups=args.warmups, repeats=args.repeats,
    )
    start = time.perf_counter()
    reference = OpenDSSReference(network)
    reference_setup = time.perf_counter() - start
    reference_converged = reference.solve()
    reference_iterations = reference.engine.Solution.Iterations()
    dss_voltage = reference.bus_voltage_pu()
    jax_voltage = np.asarray(nominal.measurements.bus_voltage_pu[0])
    voltage_error = float(np.max(np.abs(jax_voltage[np.asarray(active_phases)] - dss_voltage[np.asarray(active_phases)])))
    external_time = wall_times(
        reference.solve, batch_size=args.batch_size, warmups=args.warmups,
        repeats=args.repeats,
    )
    difference = 1e-3
    plus = reference.objective(1 + difference, power_normalisation)
    plus_converged = bool(reference.engine.Solution.Converged())
    minus = reference.objective(1 - difference, power_normalisation)
    independent_gradient = float((plus - minus) / (2 * difference))
    independent_error = None
    if measurements["gradient_finite"] and np.isfinite(independent_gradient):
        independent_error = abs(measurements["gradient_mean"] - independent_gradient) / max(1.0, abs(independent_gradient))
    matched = bool(measurements["forward_converged"] and reference_converged
        and external_time["all_converged"] and voltage_error <= 2e-5)
    report = {
        "network": args.case, "kind": "distribution", "runtime": runtime_record(),
        "protocol": {
            "comparison": "identical nodal admittance and constant-PQ wye/delta loads",
            "opendss_circuit": "admittance-equivalent; not the unmodified bundled DSS equipment model",
            "voltage_initialisation": "same uniform slack-phase voltage guess; reset before every solve",
            "opendss_control_mode": "off", "frequency_hz": 50,
            "max_iterations": min(20, feeder.pf_model.N_iter) if args.derivative == "unrolled" else feeder.pf_model.N_iter,
            "voltage_change_tolerance_V": feeder.pf_model.tol_v,
            "current_residual_tolerance_A": feeder.pf_model.tol_i,
            "opendss_max_iterations": feeder.pf_model.N_iter,
            "opendss_relative_voltage_tolerance": 1e-10,
            "warmups": args.warmups, "repeats": args.repeats,
            "distribution_derivative": args.derivative, "power_flow": args.power_flow,
            "linear_solver": args.solver, "load_scale": args.load_scale,
            "linear_solver_used_in_forward": args.power_flow == "implicit_zbus",
            "linear_solver_used_in_adjoint": args.derivative == "implicit",
            "gradient_objective": "slack_P_kW / sum(abs(case_S_kVA)) + 0.1*mean(energised_voltage_pu)",
            "gradient_variable": "dimensionless common fixed-PQ load multiplier",
        },
        "dimensions": {"buses": len(feeder.pf_model.bus_df), "energised_phases": len(active_phases), "lines": len(feeder.pf_model.line_df)},
        "sageflex": {"setup_seconds": setup_seconds, **measurements},
        "opendss": {"setup_first_solve_seconds": reference_setup, "converged": reference_converged, "iterations": reference_iterations, **external_time},
        "agreement": {"max_voltage_error_pu": diagnostic_number(voltage_error), "voltage_tolerance_pu": 2e-5, "matched": matched},
        "independent_gradient": {
            "central_difference": diagnostic_number(independent_gradient), "step": difference,
            "converged": plus_converged and bool(reference.engine.Solution.Converged()),
            "scaled_error": independent_error, "error_tolerance": 5e-3,
            "valid": bool(independent_error is not None and independent_error <= 5e-3
                and plus_converged and reference.engine.Solution.Converged()),
        },
        "speedup_opendss_over_sageflex": external_time["median_seconds"] / measurements["forward_median_seconds"] if matched else None,
    }
    save_report(args.output, report)


if __name__ == "__main__":
    main()
