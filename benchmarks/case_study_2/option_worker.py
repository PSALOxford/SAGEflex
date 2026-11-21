"""Measure one declared solver on the original heterogeneous PF scenarios."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np


def measure_option(job):
    import jax
    import jax.numpy as jnp
    from benchmarks.case_study_2.batch_cases import distribution_case, transmission_case
    from benchmarks.numerics.power_flow.measure import runtime_record

    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    option, kind = job["option"], job["kind"]
    solver = ("sparsax_klu" if option == "cpu_direct" else "spineax_cudss"
              if option == "cudss_gpu" else "native_gmres" if kind == "transmission" else "native_bicgstab")
    if option in ("native_direct_gpu", "native_direct_cpu"):
        solver = "native_lu"
    parameters = SimpleNamespace(case=job["case"], kind=kind, solver=solver,
        power_flow="explicit_zbus" if option == "native_gpu" and kind == "distribution" else "implicit_zbus",
        reference="prepared", batch_sizes=[1, 100], max_iterations=100, tolerance=1e-8)
    report = dict(case=job["case"], kind=kind, option=option, phase="construction", points=[],
                  job=job, solver=solver, power_flow=parameters.power_flow,
                  measurement_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    report_path = output / "result.json"

    def publish():
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    publish()
    started = time.perf_counter()
    if job["case"].startswith("ieee8500"):
        from benchmarks.case_study_2.compact_opendss import compact_distribution_case
        factory = compact_distribution_case
    else:
        factory = distribution_case if kind == "distribution" else transmission_case
    network, solve, powers, multipliers, _, contract = factory(parameters, np.random.default_rng(0))
    original = np.load(job["inputs"])["multipliers"]
    assert np.array_equal(multipliers, original)
    report.update(phase="measurement", construction_seconds=time.perf_counter() - started,
                  multipliers_sha256=hashlib.sha256(multipliers.tobytes()).hexdigest(),
                  runtime=runtime_record(), protocol=contract)
    publish()
    program = jax.jit(jax.vmap(solve))
    comparison_rows = np.asarray(contract["voltage_rows"])
    for selection in job["selections"]:
        indices = np.asarray(selection["indices"], dtype=np.int32)
        if not len(indices):
            report["points"].append(dict(**selection, phase="empty_subset", median_seconds=None))
            publish()
            continue
        point = dict(**selection, phase="compile", batch_size=len(indices), seconds=[], repetitions=[])
        report["points"].append(point)
        publish()
        batch = jax.block_until_ready(jax.device_put(powers[indices]))
        state = jax.block_until_ready(jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (len(indices), *leaf.shape)), network.initial_solver_state()))
        started = time.perf_counter()
        compiled = program.lower(batch, state).compile()
        solved = jax.block_until_ready(compiled(batch, state))
        point["compile_first_seconds"] = time.perf_counter() - started
        for _ in range(job["warmups"]):
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
        baseline = (np.load(selection["reference_voltage"], mmap_mode="r")[indices]
                    if selection.get("reference_voltage") is not None else None)
        for repetition in range(job["repeats"]):
            started = time.perf_counter()
            solved = jax.block_until_ready(compiled(batch, solved.solver_state))
            point["seconds"].append(time.perf_counter() - started)
            voltage = np.asarray(solved.measurements.bus_voltage_pu)
            converged = np.asarray(solved.status.converged)
            finite = np.isfinite(voltage).all(axis=-1)
            error = (np.max(np.abs(voltage[:, comparison_rows] - baseline[:, comparison_rows]), axis=-1)
                     if baseline is not None else None)
            errors = ([float(delta) if np.isfinite(delta) else None for delta in error]
                      if error is not None else None)
            point["repetitions"].append(dict(converged=converged.tolist(), finite=finite.tolist(),
                voltage_error_pu=errors))
            point.update(phase="timing", median_seconds=float(np.median(point["seconds"])))
            publish()
        path = output / (selection["label"] + "-voltage.npy")
        np.save(path, voltage)
        converged = np.all([np.asarray(row["converged"]) for row in point["repetitions"]], axis=0)
        mask = converged & np.all([np.asarray(row["finite"]) for row in point["repetitions"]], axis=0)
        point.update(phase="complete", converged_count=int(converged.sum()),
                     converged_mask=converged.tolist(), eligible_mask=mask.tolist(),
                     voltage_file=path.name, voltage_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     matched=(bool(mask.all() and all(all(delta is not None and delta <= 2e-5
                                for delta in row["voltage_error_pu"])
                                for row in point["repetitions"])) if baseline is not None else None))
        publish()
        print(f'{job["case"]} {option} {selection["label"]}: '
              f'{1000 * point["median_seconds"]:.4f} ms, {mask.sum()}/{len(indices)}', flush=True)
    report["phase"] = "complete"
    publish()


if __name__ == "__main__":
    measure_option(json.loads(Path(sys.argv[1]).read_text()))
