"""Compare saved and current cuDSS NR implementations through public solves."""

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from pandapower import networks

from sageflex.networks import TransmissionNetwork
from sageflex.networks.transmission_nr_sparse import transmission_case_from_pandapower
from .measure import runtime_record, save_report


def compare(networks_by_version, *, batch_size, warmups, repeats):
    """Alternate synchronized calls with separate, continuously reused states."""
    scales = jnp.ones((batch_size,), dtype=jnp.float64)
    compiled, states, first_outputs, compile_seconds, custom_calls = {}, {}, {}, {}, {}
    for version, network in networks_by_version.items():
        normalization = max(
            float(np.abs(np.asarray(network.fixed_p_load_pu)).sum())
            * network.base_mva * 1000.0,
            1.0,
        )

        def solve_one(scale, state):
            p_inj, q_inj = network.specified_power(
                jnp.full(network.fixed_demand_indices.shape, scale)
            )
            return network.solve_pf(p_inj, q_inj, solver_state=state, max_iterations=20)

        def objective(scale, state):
            solved = solve_one(scale, state)
            score = (
                solved.substation_p_kW / normalization
                + 0.1 * jnp.mean(solved.measurements.bus_voltage_pu)
            )
            return score, solved

        for mode, function in (
            ("forward", solve_one),
            ("gradient", jax.value_and_grad(objective, has_aux=True)),
        ):
            key = (version, mode)
            state = jax.tree.map(
                lambda leaf: jnp.broadcast_to(leaf, (batch_size,) + leaf.shape),
                network.initial_solver_state(),
            )
            start = time.perf_counter()
            compiled[key] = jax.jit(jax.vmap(function)).lower(scales, state).compile()
            output = jax.block_until_ready(compiled[key](scales, state))
            compile_seconds[key] = time.perf_counter() - start
            first_outputs[key] = output
            solved = output if mode == "forward" else output[0][1]
            assert bool(jnp.all(solved.status.converged))
            states[key] = solved.solver_state
            custom_calls[key] = compiled[key].as_text().count("custom_call_target=")

    agreement = {}
    for mode in ("forward", "gradient"):
        old = first_outputs[("before", mode)]
        new = first_outputs[("after", mode)]
        old_flow = old if mode == "forward" else old[0][1]
        new_flow = new if mode == "forward" else new[0][1]
        for old_leaf, new_leaf in zip(
            jax.tree.leaves(old_flow.replace(solver_state=())),
            jax.tree.leaves(new_flow.replace(solver_state=())),
            strict=True,
        ):
            np.testing.assert_allclose(old_leaf, new_leaf, rtol=1e-7, atol=1e-6)
        agreement[mode + "_physical_outputs_match"] = True
        agreement[mode + "_iterations"] = np.asarray(new_flow.status.iterations).tolist()
        if mode == "gradient":
            np.testing.assert_allclose(old[1], new[1], rtol=1e-6, atol=1e-9)
            assert bool(jnp.all(jnp.isfinite(new[1])))
            agreement["gradient_max_absolute_difference"] = float(jnp.max(jnp.abs(old[1] - new[1])))
            agreement["gradient_mean"] = float(jnp.mean(new[1]))

    def execute(key):
        output = jax.block_until_ready(compiled[key](scales, states[key]))
        solved = output if key[1] == "forward" else output[0][1]
        states[key] = solved.solver_state
        return output

    timings = {}
    for mode in ("forward", "gradient"):
        for _ in range(warmups):
            for version in ("before", "after"):
                execute((version, mode))
        seconds = {"before": [], "after": []}
        for repetition in range(repeats):
            order = ("before", "after") if repetition % 2 == 0 else ("after", "before")
            for version in order:
                start = time.perf_counter()
                execute((version, mode))
                seconds[version].append(time.perf_counter() - start)
        before = float(np.median(seconds["before"]))
        after = float(np.median(seconds["after"]))
        timings[mode] = {
            "seconds": seconds,
            "before_median_ms": before * 1000.0,
            "after_median_ms": after * 1000.0,
            "after_over_before": after / before,
            "time_saved_fraction": 1.0 - after / before,
            "compile_first_seconds": {
                version: compile_seconds[(version, mode)] for version in seconds
            },
            "static_custom_call_sites": {
                version: custom_calls[(version, mode)] for version in seconds
            },
        }
    return {"batch_size": batch_size, "agreement": agreement, "timings": timings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", default=["case14", "case30", "case118", "case300"])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 300])
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # Load the exact archived baseline; no source rewriting or private-kernel ablation.
    module_name = "sageflex.networks._nr_before_lazy_adjoint"
    spec = importlib.util.spec_from_file_location(module_name, args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = baseline
    spec.loader.exec_module(baseline)
    report = {
        "baseline_sha256": hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        "protocol": {
            "interface": "TransmissionNetwork.solve_pf; full outputs including returned numerical state",
            "case_source": "pandapower balanced AC conversion, shared by both implementations",
            "operating_points": "identical nominal fixed-PQ loads; independent factor states",
            "objective": "slack_P_kW / sum(abs(Pd_kW)) + 0.1*mean(voltage_pu)",
            "derivative": "reverse-mode value_and_grad of each member's common demand multiplier",
            "max_iterations": 20, "convergence_tolerance_pu": 1e-5,
            "warmups": args.warmups, "repeats": args.repeats,
            "timing": "alternating before/after order, complete-output synchronization, setup/compilation excluded",
        },
        "records": [],
    }
    for case_name in args.cases:
        case = transmission_case_from_pandapower(getattr(networks, case_name)())
        current = TransmissionNetwork.create(
            case_name=case_name, case=case, transmission_linear_solver="spineax_cudss"
        )
        old_solver = baseline.TransmissionNRSparse(
            case.ybus, case.p_inj, case.q_inj, case.slack_idx, case.pv_idx,
            case.pq_idx, case.v_mag_init, case.theta_init, linear_solver="spineax_cudss",
        )
        # Construction enables the solver's float64 precision contract.
        report["runtime"] = runtime_record()
        for batch_size in args.batch_sizes:
            comparison = compare(
                {"before": current.replace(solver=old_solver), "after": current},
                batch_size=batch_size, warmups=args.warmups, repeats=args.repeats,
            )
            report["records"].append({"case": case_name, **comparison})
            save_report(args.output, report)
            print(case_name, "B=", batch_size, {
                mode: (timing["before_median_ms"], timing["after_median_ms"])
                for mode, timing in comparison["timings"].items()
            }, flush=True)
        jax.clear_caches()


if __name__ == "__main__":
    main()
