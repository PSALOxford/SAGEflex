"""Whole-batch objective and implicit load-gradient timings."""

from functools import partial
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import numpy as np
from benchmarks.case_study_2.distribution_forward import distribution_case
from benchmarks.case_study_2.transmission_forward import transmission_case

ROOT = Path(__file__).resolve().parents[2]
METHODS = {
    "native_gpu": "native_lu",
    "native_cpu": "native_lu",
    "cudss_gpu": "spineax_cudss",
    "klu_cpu": "sparsax_klu",
}
STEP = 0.002
DIRECTION_SEED = 719


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, document):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(document, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def numbers(values):
    return [float(x) if np.isfinite(x) else None for x in np.ravel(values)]


def prepare(case, method, inputs_directory):
    settings = json.loads((inputs_directory / "case.json").read_text())
    kind = settings["kind"]
    args = SimpleNamespace(
        case=case,
        solver=METHODS[method],
        power_flow="implicit_zbus",
        batch_sizes=(1, 100),
        max_iterations=100,
        tolerance=1e-8,
        reference="prepared",
    )
    builder = distribution_case if kind == "distribution" else transmission_case
    network, solve, powers, multipliers, setup, contract = builder(
        args, np.random.default_rng(settings["seed"])
    )
    with np.load(inputs_directory / "inputs.npz") as saved:
        np.testing.assert_array_equal(multipliers, saved["multipliers"])
    fingerprint = hashlib.sha256(multipliers.tobytes()).hexdigest()
    rows = np.asarray(contract["voltage_rows"], dtype=np.int32)
    nominal = np.asarray(setup["nominal_load_kVA"])
    if kind == "distribution":
        feeder = network.feeder
        normalization = float(
            max(
                np.abs(np.asarray(feeder.base_sw) / 1000).sum()
                + np.abs(np.asarray(feeder.base_sd) / 1000).sum(),
                1.0,
            )
        )
        if setup.get("representation") == "compact":
            slots = (np.asarray(setup["load_indices"]),)
        else:
            slots = np.nonzero(
                np.stack((np.asarray(feeder.base_sw), np.asarray(feeder.base_sd)))
            )
        operating_loads = multipliers * nominal
        # With no base loads, use the PR's real and reactive wye perturbations.
        if case == "bmatrixVal":
            slots = (np.zeros(2 * len(rows), np.int32), np.tile(rows, 2))
            operating_loads = np.broadcast_to(
                np.repeat([1.0 + 0j, 1j], len(rows)), (len(powers), 2 * len(rows))
            )
    elif setup["mode"] == "matpower":
        slots = (setup["load_rows"],)
        operating_loads = -multipliers * nominal / (1000 * network.base_mva)
        normalization = float(max(np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000, 1.0))
    else:
        source = setup["network"]
        to_solve = dict(
            zip(
                np.asarray(network.source_bus_ids),
                np.asarray(network.source_bus_rows),
                strict=True,
            )
        )
        bus = np.asarray([to_solve[index] for index in source.load.bus], dtype=np.int32)
        active = setup["active_loads"] & (nominal != 0)
        slots = (bus[active],)
        # Load withdrawals have a negative sign in the specified bus injection.
        operating_loads = (
            -multipliers[:, active] * nominal[active] / (1000 * network.base_mva)
        )
        normalization = float(
            max(
                np.abs(np.asarray(network.fixed_p_load_pu)).sum()
                * network.base_mva
                * 1000,
                1.0,
            )
        )

    loss = partial(
        load_objective, solve=solve, slots=slots, rows=rows, normalization=normalization
    )
    reference = inputs_directory.parents[1] / "external" / case / "external-voltage.npy"
    return (
        network,
        loss,
        powers,
        operating_loads,
        rows,
        reference,
        dict(
            kind=kind,
            multipliers_sha256=fingerprint,
            load_normalization=normalization,
            unknowns=powers.shape[-1],
            differentiated_loads=operating_loads.shape[-1],
        ),
    )


def load_objective(scales, power, loads, state, *, solve, slots, rows, normalization):
    specified = power.at[slots].add((scales - 1.0) * loads)
    flow = solve(specified, state)
    objective = (
        flow.substation_p_kW / normalization
        + 0.1 * flow.measurements.bus_voltage_pu[rows].mean()
    )
    return objective, flow


def power_status(flow):
    s = flow.status
    return dict(
        converged=np.asarray(s.converged, bool).tolist(),
        iterations=np.asarray(s.iterations, int).tolist(),
        residual=numbers(s.residual),
    )


def measure_gradients(case, method, widths, folder, repeats, inputs_directory):
    import jax
    import jax.numpy as jnp
    import jaxlib

    folder.mkdir(parents=True, exist_ok=True)
    progress = folder / "progress.json"
    platform = "gpu" if method.endswith("gpu") else "cpu"
    assert jax.default_backend() == platform and len(jax.devices()) == 1
    module_names = (
        "native_lu",
        "bordered_adjoint",
        "fixed_admittance",
        "admittance_pivots",
        "linear_solvers",
        "distribution",
        "ieee8500",
        "distribution_jacobian",
        "transmission",
        "transmission_nr_sparse",
    )
    source = {
        name: digest(importlib.util.find_spec("sageflex.networks." + name).origin)
        for name in module_names
    }
    source.update(
        driver=digest(__file__),
        distribution=digest(Path(__file__).with_name("distribution_forward.py")),
        transmission=digest(Path(__file__).with_name("transmission_forward.py")),
        accuracy=digest(Path(__file__).with_name("distribution_gradient_accuracy.py")),
    )
    common = dict(
        case=case,
        method=method,
        solver=METHODS[method],
        device=str(jax.devices()[0].device_kind),
        jax=jax.__version__,
        jaxlib=jaxlib.__version__,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        schema="per_load_v1",
        source_sha256=source,
        fd_step=STEP,
        repeats=repeats,
        cache=bool(jax.config.jax_enable_compilation_cache),
    )
    save(progress, dict(phase="construction", **common))
    started = time.perf_counter()
    network, loss, powers, loads, rows, ref, metadata = prepare(
        case, method, inputs_directory
    )
    jax.block_until_ready(network)
    common.update(metadata, preparation_s=time.perf_counter() - started)
    baseline = np.load(ref, mmap_mode="r")
    starts = ()
    if metadata["kind"] == "transmission":
        starts = (network.solver.V_mag_base, network.solver.Theta_base)
        base_loss = loss
        solve = base_loss.keywords["solve"]

        def loss(x, power, loads, mag, angle, state):
            return base_loss(x, power, loads, state, solve=partial(solve, start=(mag, angle)))

    axes = (0, 0, 0) + (None,) * len(starts) + (0,)
    forward = jax.jit(jax.vmap(loss, in_axes=axes))
    joint = jax.jit(jax.vmap(jax.value_and_grad(loss, has_aux=True), in_axes=axes))
    for width in widths:
        record = dict(common, batch=width, phase="forward_compile")
        path = folder / f"b{width}.json"
        batch, load_batch = jax.block_until_ready(
            jax.device_put((powers[:width], loads[:width]))
        )
        scales = jnp.ones(load_batch.shape, jnp.float64)
        state = jax.block_until_ready(
            jax.tree.map(
                lambda leaf: jnp.broadcast_to(leaf, (width, *leaf.shape)),
                network.initial_solver_state(),
            )
        )
        record_phase(record, path, progress, "forward_compile")
        executable = None
        try:
            start = time.perf_counter()
            executable = forward.lower(scales, batch, load_batch, *starts, state).compile()
            record["forward_compile_s"] = time.perf_counter() - start
            record_phase(record, path, progress, "forward_sanity")
            val, flow = jax.block_until_ready(
                executable(scales, batch, load_batch, *starts, state)
            )
            state = flow.solver_state
            voltage = np.asarray(flow.measurements.bus_voltage_pu)
            np.save(folder / f"b{width}-voltage.npy", voltage)
            rated_errors, all_errors = [], []
            for actual, expected in zip(voltage, baseline[:width], strict=True):
                difference = np.abs(actual - expected)
                rated_errors.append(np.max(difference[rows]))
                all_errors.append(np.max(difference))
            record["forward"] = dict(
                **power_status(flow),
                objective=numbers(val),
                finite_voltage=np.isfinite(voltage).all(axis=1).tolist(),
                rated_error_pu=numbers(rated_errors),
                all_error_pu=numbers(all_errors),
            )
            del val, flow, voltage
        except Exception as exc:
            record["forward_error"] = f"{type(exc).__name__}: {exc}"

        # A failed perturbation must never suppress a measurement at the central operating point.
        try:
            record_phase(record, path, progress, "joint_compile")
            start = time.perf_counter()
            compiled = joint.lower(scales, batch, load_batch, *starts, state).compile()
            record["joint_compile_s"] = time.perf_counter() - start
            memory = compiled.memory_analysis()
            record["xla_temporary_bytes"] = memory.temp_size_in_bytes
            record["xla_output_bytes"] = memory.output_size_in_bytes
            record_phase(record, path, progress, "joint_first_execution")
            start = time.perf_counter()
            ((val, flow), grad) = jax.block_until_ready(
                compiled(scales, batch, load_batch, *starts, state)
            )
            record["first_execution_s"] = time.perf_counter() - start
            state = flow.solver_state
            del val, flow, grad
            record_phase(record, path, progress, "warmed_joint")
            times = []
            for repeat in range(repeats):
                start = time.perf_counter()
                ((val, flow), grad) = jax.block_until_ready(
                    compiled(scales, batch, load_batch, *starts, state)
                )
                times.append(time.perf_counter() - start)
                state = flow.solver_state
                if repeat == repeats - 1:
                    gradient = np.asarray(grad)
                    np.save(folder / f"b{width}-load-gradient.npy", gradient)
                    signs = np.random.default_rng(DIRECTION_SEED).choice(
                        (-1.0, 1.0), size=gradient.shape[1]
                    )
                    record["joint"] = dict(
                        **power_status(flow),
                        objective=numbers(val),
                        gradient_sum=numbers(gradient.sum(axis=1)),
                        gradient_signed=numbers(gradient @ signs),
                        finite_gradient=np.isfinite(gradient).all(axis=1).tolist(),
                        samples_s=times,
                        median_s=float(np.median(times)),
                    )
                    del gradient
                del val, flow, grad
            del compiled
        except Exception as exc:
            record.update(
                failed_stage=record["phase"], error=f"{type(exc).__name__}: {exc}"
            )
            record_phase(record, path, progress, "failed")
            raise

        record["finite_differences"] = {}
        if executable is not None:
            for name, direction in (("sum", 1.0), ("signed", jnp.asarray(signs))):
                record_phase(record, path, progress, "finite_difference_" + name)
                try:
                    values, converged = [], []
                    for shift in (STEP, -STEP):
                        val, flow = jax.block_until_ready(
                            executable(
                                scales + shift * direction, batch, load_batch, *starts, state
                            )
                        )
                        values.append(np.asarray(val, dtype=np.float64))
                        converged.append(np.asarray(flow.status.converged, dtype=bool))
                        del val, flow
                    record["finite_differences"][name] = dict(
                        derivative=numbers((values[0] - values[1]) / (2 * STEP)),
                        converged=np.logical_and(*converged).tolist(),
                    )
                except Exception as exc:
                    record["finite_differences"][name] = dict(
                        error=f"{type(exc).__name__}: {exc}"
                    )
        del batch, load_batch, scales, state, executable
        gc.collect()
        record_phase(record, path, progress, "complete")
    save(progress, dict(phase="complete", case=case, method=method))


def record_phase(record, path, progress, phase):
    record["phase"] = phase
    save(path, record)
    save(
        progress,
        dict(
            phase=phase,
            batch=record["batch"],
            case=record["case"],
            method=record["method"],
        ),
    )


def write_table(document, output):
    from benchmarks.case_study_2.distribution_gradient_accuracy import (
        table_groups,
        table,
    )

    cases, groups = table_groups(document, "distribution")
    text = table("distribution", cases, groups, "time")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "distribution_gradient_time.tex"
    path.write_text(text)
    return path
