"""Measure whole-batch power flows and implicit load derivatives on the appendix inputs."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from benchmarks.case_study_2.batch_cases import distribution_case, transmission_case

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "benchmarks/case_study_2/records/2026-11-16-primary-matched/measurements.json"
METHODS = {"native_gpu": "native_lu", "native_cpu": "native_lu",
           "cudss_gpu": "spineax_cudss", "klu_cpu": "sparsax_klu"}
STEP = .002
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


def prepare(case, method):
    import jax.numpy as jnp

    catalog = json.loads(CATALOG.read_text())
    row = next(row for row in catalog["gpu"] if row["measurement"]["case"] == case
               and row["measurement"]["batch_size"] == 100)
    path = Path(row["source_report"])
    assert digest(path) == row["source_report_sha256"]
    archived = json.loads(path.read_text())
    kind = archived["kind"]
    args = SimpleNamespace(case=case, solver=METHODS[method], power_flow="implicit_zbus",
                           batch_sizes=(1, 100), max_iterations=100, tolerance=1e-8, reference="prepared")
    builder = distribution_case if kind == "distribution" else transmission_case
    network, solve, powers, multipliers, setup, contract = builder(args, np.random.default_rng(archived["seed"]))
    with np.load(path.parent / "inputs.npz") as saved:
        np.testing.assert_array_equal(multipliers, saved["multipliers"][:len(multipliers)])
    fingerprint = hashlib.sha256(multipliers.tobytes()).hexdigest()
    assert fingerprint == archived["multipliers_sha256"]
    np.testing.assert_array_equal(np.load(path.parent / "nominal-load.npy"), setup["nominal_load_kVA"])
    rows = np.asarray(contract["voltage_rows"], dtype=np.int32)
    np.testing.assert_array_equal(rows, np.load(path.parent / "voltage-rows.npy"))
    nominal = np.asarray(setup["nominal_load_kVA"])
    if kind == "distribution":
        feeder = network.feeder
        normalization = float(max(np.abs(np.asarray(feeder.base_sw) / 1000).sum()
                                  + np.abs(np.asarray(feeder.base_sd) / 1000).sum(), 1.))
        if setup.get("representation") == "compact":
            slots = (np.asarray(setup["load_indices"]),)
        else:
            slots = np.nonzero(np.stack((np.asarray(feeder.base_sw), np.asarray(feeder.base_sd))))
        operating_loads = multipliers * nominal
    else:
        source = setup["network"]
        to_solve = dict(zip(np.asarray(network.source_bus_ids), np.asarray(network.source_bus_rows), strict=True))
        bus = np.asarray([to_solve[index] for index in source.load.bus], dtype=np.int32)
        active = setup["active_loads"] & (nominal != 0)
        slots = (bus[active],)
        # Load withdrawals have a negative sign in the specified bus injection.
        operating_loads = -multipliers[:, active] * nominal[active] / (1000 * network.base_mva)
        normalization = float(max(np.abs(np.asarray(network.fixed_p_load_pu)).sum() * network.base_mva * 1000, 1.))

    def loss(scales, power, loads, state):
        specified = power.at[slots].add((scales - 1.) * loads)
        flow = solve(specified, state)
        objective = flow.substation_p_kW / normalization + .1 * flow.measurements.bus_voltage_pu[rows].mean()
        return objective, flow

    reference_folder = Path(archived["invocation"]["oracle_directory"])
    reference = reference_folder / "oracle-voltage.npy"
    if not reference.exists():
        cpu = next(row for row in catalog["cpu"] if row["network"] == case and
                   row["measurement"]["processes"] == 1 and row["measurement"]["batch_size"] == 100)
        reference = Path(cpu["source_report"]).parent / "external-oracle-voltage.npy"
    return network, loss, powers, operating_loads, rows, reference, dict(
        kind=kind, multipliers_sha256=fingerprint, appendix_source=str(path.relative_to(ROOT)),
        voltage_reference=str(reference.relative_to(ROOT)), original_oracle=archived.get("oracle_source"),
        load_normalization=normalization, unknowns=powers.shape[-1], differentiated_loads=operating_loads.shape[-1])


def power_status(flow):
    s = flow.status
    return dict(converged=np.asarray(s.converged, bool).tolist(),
                iterations=np.asarray(s.iterations, int).tolist(), residual=numbers(s.residual))


def measure(case, method, widths, folder, repeats):
    import jax
    import jax.numpy as jnp
    import jaxlib

    folder.mkdir(parents=True, exist_ok=True)
    progress = folder / "progress.json"
    platform = "gpu" if method.endswith("gpu") else "cpu"
    assert jax.default_backend() == platform and len(jax.devices()) == 1
    module_names = ("native_lu", "bordered_adjoint", "fixed_admittance", "admittance_pivots", "linear_solvers",
                    "distribution", "ieee8500", "distribution_jacobian", "transmission", "transmission_nr_sparse")
    source = {name: digest(importlib.util.find_spec("sageflex.networks." + name).origin) for name in module_names}
    source.update(driver=digest(__file__), cases=digest(Path(__file__).with_name("batch_cases.py")),
                  compact=digest(Path(__file__).with_name("compact_opendss.py")))
    common = dict(case=case, method=method, solver=METHODS[method], device=str(jax.devices()[0].device_kind),
                  jax=jax.__version__, jaxlib=jaxlib.__version__, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  schema="per_load_v1", source_sha256=source, fd_step=STEP, repeats=repeats, cache=bool(jax.config.jax_enable_compilation_cache))
    save(progress, dict(phase="construction", **common))
    started = time.perf_counter()
    network, loss, powers, loads, rows, ref, metadata = prepare(case, method)
    jax.block_until_ready(network)
    common.update(metadata, preparation_s=time.perf_counter() - started)
    baseline = np.load(ref, mmap_mode="r")
    forward = jax.jit(jax.vmap(loss))
    joint = jax.jit(jax.vmap(jax.value_and_grad(loss, has_aux=True)))
    for width in widths:
        record = dict(common, batch=width, phase="forward_compile")
        path = folder / f"b{width}.json"
        def mark(phase):
            record["phase"] = phase
            save(path, record)
            save(progress, dict(phase=phase, batch=width, case=case, method=method))
        batch, load_batch = jax.block_until_ready(jax.device_put((powers[:width], loads[:width])))
        scales = jnp.ones(load_batch.shape, jnp.float64)
        state = jax.block_until_ready(jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (width, *leaf.shape)),
                                                  network.initial_solver_state()))
        mark("forward_compile")
        executable = None
        try:
            start = time.perf_counter()
            executable = forward.lower(scales, batch, load_batch, state).compile()
            record["forward_compile_s"] = time.perf_counter() - start
            mark("forward_sanity")
            val, flow = jax.block_until_ready(executable(scales, batch, load_batch, state))
            state = flow.solver_state
            voltage = np.asarray(flow.measurements.bus_voltage_pu)
            np.save(folder / f"b{width}-voltage.npy", voltage)
            rated_errors, all_errors = [], []
            for actual, expected in zip(voltage, baseline[:width], strict=True):
                difference = np.abs(actual - expected)
                rated_errors.append(np.max(difference[rows]))
                all_errors.append(np.max(difference))
            record["forward"] = dict(**power_status(flow), objective=numbers(val),
                finite_voltage=np.isfinite(voltage).all(axis=1).tolist(),
                rated_error_pu=numbers(rated_errors), all_error_pu=numbers(all_errors))
            del val, flow, voltage
        except Exception as exc:
            record["forward_error"] = f"{type(exc).__name__}: {exc}"

        # A failed perturbation must never suppress a measurement at the central operating point.
        try:
            mark("joint_compile")
            start = time.perf_counter()
            compiled = joint.lower(scales, batch, load_batch, state).compile()
            record["joint_compile_s"] = time.perf_counter() - start
            memory = compiled.memory_analysis()
            record["xla_temporary_bytes"] = memory.temp_size_in_bytes
            record["xla_output_bytes"] = memory.output_size_in_bytes
            mark("joint_first_execution")
            start = time.perf_counter()
            ((val, flow), grad) = jax.block_until_ready(compiled(scales, batch, load_batch, state))
            record["first_execution_s"] = time.perf_counter() - start
            state = flow.solver_state
            del val, flow, grad
            mark("warmed_joint")
            times = []
            for repeat in range(repeats):
                start = time.perf_counter()
                ((val, flow), grad) = jax.block_until_ready(compiled(scales, batch, load_batch, state))
                times.append(time.perf_counter() - start)
                state = flow.solver_state
                if repeat == repeats - 1:
                    gradient = np.asarray(grad)
                    np.save(folder / f"b{width}-load-gradient.npy", gradient)
                    signs = np.random.default_rng(DIRECTION_SEED).choice((-1., 1.), size=gradient.shape[1])
                    record["joint"] = dict(**power_status(flow), objective=numbers(val),
                        gradient_sum=numbers(gradient.sum(axis=1)), gradient_signed=numbers(gradient @ signs),
                        finite_gradient=np.isfinite(gradient).all(axis=1).tolist(),
                        samples_s=times, median_s=float(np.median(times)))
                    del gradient
                del val, flow, grad
            del compiled
        except Exception as exc:
            record.update(failed_stage=record["phase"], error=f"{type(exc).__name__}: {exc}")
            mark("failed")
            raise

        record["finite_differences"] = {}
        if executable is not None:
            for name, direction in (("sum", 1.), ("signed", jnp.asarray(signs))):
                mark("finite_difference_" + name)
                try:
                    values, converged = [], []
                    for shift in (STEP, -STEP):
                        val, flow = jax.block_until_ready(executable(scales + shift * direction, batch, load_batch, state))
                        values.append(np.asarray(val, dtype=np.float64))
                        converged.append(np.asarray(flow.status.converged, dtype=bool))
                        del val, flow
                    record["finite_differences"][name] = dict(
                        derivative=numbers((values[0] - values[1]) / (2 * STEP)),
                        converged=np.logical_and(*converged).tolist())
                except Exception as exc:
                    record["finite_differences"][name] = dict(error=f"{type(exc).__name__}: {exc}")
        del batch, load_batch, scales, state, executable
        gc.collect()
        mark("complete")
    save(progress, dict(phase="complete", case=case, method=method))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case")
    p.add_argument("method", choices=METHODS)
    p.add_argument("output", type=Path)
    p.add_argument("--batches", type=int, nargs="+", default=(1, 100))
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    measure(args.case, args.method, args.batches, args.output, args.repeats)
