"""Compare phasors and a load-scale sensitivity on prepared CS2 scenarios."""

import json
from argparse import ArgumentParser
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from scripts.distribution_gradient_accuracy import independent_case
from scripts.distribution_gradient_time import prepare


def reference_voltage(external, factors, rows, is_distribution):
    """Keep the reference bus and phase ordering used by the FD checks."""
    reference = external.keywords["reference"]
    setup = external.keywords["setup"]
    if not is_distribution:
        injection = reference.nominal_power.copy()
        np.add.at(
            injection,
            reference.load_rows,
            ((1 - factors) * setup["nominal_load_kVA"])[setup["active_loads"]]
            / (1000 * setup["base_mva"]),
        )
        phasors, converged, *_ = reference.solve_specified_power(injection)
        return bool(converged), phasors[reference.voltage_rows[rows]]
    converged, _, _ = external(factors)
    phasors = np.asarray(reference.engine.Circuit.YNodeVArray()).view(np.complex128)
    if setup.get("representation") == "compact":
        indices = reference.node_rows[3:][rows]
        bases = reference.voltage_base_V[3:][rows]
    else:
        indices = reference.phase_rows[3:][rows]
        bases = reference.voltage_base_V[rows]
    assert np.all(indices >= 0)
    return converged, phasors[indices] / bases


def measure(folder: Path, case: str) -> None:
    """Compare the native CPU solver on all CS2 inputs for one network."""
    inputs = folder / "inputs" / case
    external, multipliers, directions, source, _ = independent_case(inputs)
    if not np.any(directions[0]):
        raise ValueError(f"{case} has no active base loads for a load-scale derivative.")
    network, loss, powers, loads, rows, _, details = prepare(case, "native_cpu", inputs)
    assert source["multipliers_sha256"] == details["multipliers_sha256"]
    distribution = source["kind"] == "distribution"
    state = network.initial_solver_state()

    def complex_voltage(power):
        # Phasors precede the public conversion to float32 voltage magnitudes.
        if distribution:
            model = network.feeder.pf_model
            wye, delta = (power, jnp.zeros_like(power)) if power.ndim == 1 else power
            voltage = model.zbus_pf_jax_imp(
                S_PQ_wye=wye * 1000.0,
                S_PQ_del=delta * 1000.0,
                method=network.distribution_derivative,
            )[0]
            return voltage[3:] / network.feeder.bus_voltage_base_V
        magnitude, angle, *_ = network.solver.solve_with_state(
            power.real, power.imag, state, max_iterations=100, convergence_tolerance=1e-8
        )
        return magnitude * jnp.exp(1j * angle)

    def objective(scale, power, active):
        value, flow = loss(jnp.full(active.shape, scale), power, active, state)
        return value, (flow.status.converged, flow.measurements.bus_voltage_pu[rows])

    joint = jax.value_and_grad(objective, has_aux=True)
    batch = jax.jit(jax.vmap(joint, in_axes=(None, 0, 0)))
    (values, (ok, magnitude)), gradient = jax.device_get(batch(1.0, powers, loads))
    single = jax.jit(joint)
    (value, (first_ok, first_mag)), first_gradient = jax.device_get(
        single(1.0, powers[0], loads[0])
    )
    assert first_ok and ok[0]
    voltage = np.asarray(jax.jit(jax.vmap(complex_voltage))(powers))[:, rows]
    np.testing.assert_allclose(np.abs(voltage[ok]), magnitude[ok], atol=1e-7, rtol=0.0)

    refs = [reference_voltage(external, m, rows, distribution) for m in multipliers]
    valid = np.asarray([x[0] for x in refs]) & ok
    assert valid[0], "The finite-difference operating point did not converge."
    measured = voltage[valid]
    expected = np.stack([x[1] for x in refs])[valid]
    assert (
        np.isfinite(measured).all()
        and np.isfinite(expected).all()
        and np.isfinite(gradient[valid]).all()
    )
    assert np.all(np.abs(expected) > 0)

    # Apply the same relative perturbation to P and Q of every active load.
    step = 0.001
    perturbed = [external(multipliers[0] * (1 + sign * step * directions[0])) for sign in (1, -1)]
    assert all(x[0] for x in perturbed)
    external_fd = (perturbed[0][2] - perturbed[1][2]) / (2 * step)
    record = {
        "case": case,
        "kind": source["kind"],
        "jax": jax.__version__,
        "multipliers": details["multipliers_sha256"],
        "trials": len(ok),
        "paired": int(valid.sum()),
        "sageflex_ok": int(ok.sum()),
        "reference_ok": sum(int(x[0]) for x in refs),
        "positions": len(rows),
        "voltage_dtype": str(voltage.dtype),
        "raw_magnitude_pu": float(np.max(np.abs(np.abs(measured) - np.abs(expected)))),
        "api_magnitude_pu": float(np.max(np.abs(magnitude[valid] - np.abs(expected)))),
        "angle_rad": float(np.max(np.abs(np.angle(measured * expected.conj())))),
        "complex_pu": float(np.max(np.abs(measured - expected))),
        "single_batch_voltage_pu": float(np.max(np.abs(first_mag - magnitude[0]))),
        "single_batch_objective": float(abs(value - values[0])),
        "single_batch_derivative": float(abs(first_gradient - gradient[0])),
        "derivative": float(first_gradient),
        "external_fd": float(external_fd),
        "step": step,
        "scaled_error": float(abs(first_gradient - external_fd) / max(1.0, abs(external_fd))),
    }
    if case == "case14":

        def failed(p):
            flow = network.solve_pf(
                p, jnp.asarray(powers[0].imag), max_iterations=1, convergence_tolerance=1e-12
            )
            return flow.substation_p_kW, flow.status

        (_, status), grad = jax.jit(jax.value_and_grad(failed, has_aux=True))(powers[0].real)
        record.update(
            failure_converged=bool(status.converged),
            failure_residual=float(status.residual),
            failure_has_invalid_gradient=bool(jnp.any(~jnp.isfinite(grad))),
        )
        assert not status.converged and record["failure_has_invalid_gradient"]
    print(json.dumps(record, allow_nan=False))
    (folder / f"diagnostic-{case}.json").write_text(
        json.dumps(record, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    from conf.config import CASES

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="CS2 run with locally prepared inputs")
    parser.add_argument("case", choices=[name for group in CASES.values() for name in group])
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    measure(args.run, args.case)
