"""Time complete transmission forwards with independent injections and voltage starts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.networks import TransmissionNetwork
from sageflex.networks.transmission_nr_sparse import calc_mismatch


def map_environments(solve, batch, chunk_size):
    """Apply the same batch schedule to timed outputs and full-precision checks."""
    if batch == 1:
        return solve
    if chunk_size is None:
        return jax.vmap(solve)

    def solve_chunks(*members):
        return jax.lax.map(lambda member: solve(*member), members, batch_size=chunk_size)

    return solve_chunks


def run(case, backends, batch, seed, warmups, repeats, output, chunk_size=None):
    if chunk_size is not None:
        output = output / f"chunk-{chunk_size}"
    timings, statuses, states, solves, networks, setup, cold = {}, {}, {}, {}, {}, {}, {}
    for backend in backends:
        start = perf_counter()
        network = TransmissionNetwork.create(case_name=case, transmission_linear_solver=backend)
        setup[backend] = perf_counter() - start
        networks[backend] = network
        state = network.initial_solver_state()
        states[backend] = jax.tree.map(lambda x: jnp.broadcast_to(x, (batch,) + x.shape), state) if batch > 1 else state

        def forward(pi, qi, vi, ai, state, network=network):
            return network.solve_pf(pi, qi, solver_state=state, initial_voltage_pu=vi, initial_angle_rad=ai,
                                    convergence_tolerance=1e-5, max_iterations=20)

        solves[backend] = jax.jit(map_environments(forward, batch, chunk_size))
        timings[backend], statuses[backend] = [], []

    network = networks[backends[0]]
    solver = network.solver
    p, q = map(np.asarray, network.specified_power())
    shape = (batch, len(p))
    rng = np.random.default_rng(seed)
    pq = np.asarray(solver.q_idx)
    load_scale = rng.uniform(0.995, 1.005, (batch, len(pq)))
    active, reactive = np.broadcast_to(p, shape).copy(), np.broadcast_to(q, shape).copy()
    active[:, pq] *= load_scale
    reactive[:, pq] *= load_scale
    voltage = np.asarray(solver.V_mag_base) + rng.uniform(-0.003, 0.003, shape)
    angle = np.asarray(solver.Theta_base) + rng.uniform(-0.003, 0.003, shape)
    inputs = (active, reactive, voltage, angle)
    fingerprint = sha256()
    for component in inputs:
        fingerprint.update(component.tobytes())
    if batch == 1:
        inputs = tuple(component[0] for component in inputs)
    inputs = jax.block_until_ready(jax.tree.map(jnp.asarray, inputs))

    for call in range(1 + warmups + repeats):
        # Alternate which backend runs first during both warmup and measurement.
        for backend in (backends if call % 2 == 0 else backends[::-1]):
            start = perf_counter()
            flow = jax.block_until_ready(solves[backend](*inputs, states[backend]))
            elapsed = perf_counter() - start
            states[backend] = flow.solver_state
            if call == 0:
                cold[backend] = elapsed
                print(f"{case} {backend} B={batch} first forward {elapsed:.3f}s", flush=True)
            elif call > warmups:
                timings[backend].append(elapsed * 1000)
                statuses[backend].append((flow.status.converged, flow.status.residual, flow.status.iterations))

    for backend in backends:
        print(f"{case} {backend} B={batch} steady median {np.median(timings[backend]):.3f} ms", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    all_roots = []
    for backend in backends:
        timer = timings[backend]
        converged, residual, counts = (np.stack(parts) for parts in zip(*statuses[backend], strict=True))
        solver = networks[backend].solver
        # Public measurements are float32. Check and save float64 Newton roots
        # separately, keeping the measured publicly returned outputs intact.
        def root(pi, qi, vi, ai, state):
            vm, va, *_ = solver.solve_with_state(pi, qi, state, initial_voltage_pu=vi, initial_angle_rad=ai,
                                                 convergence_tolerance=1e-5, max_iterations=20)
            free = jnp.concatenate((va[solver.p_idx], vm[solver.q_idx]))
            mismatch = calc_mismatch(free, solver.V_mag_base, solver.Theta_base,
                                     solver.Ybus_real_sparse, solver.Ybus_imag_sparse,
                                     pi, qi, solver.p_idx, solver.q_idx)
            return vm, va, jnp.max(jnp.abs(mismatch))
        roots = map_environments(root, batch, chunk_size)
        vm, va, checked_residual = map(np.asarray, jax.block_until_ready(jax.jit(roots)(*inputs, states[backend])))
        all_roots.append((vm, va))
        median = float(np.median(timer))
        report = {
            "case": case, "backend": backend, "batch": batch, "buses": len(p),
            "unknowns": len(solver.x_free_init), "nnz": len(solver.jacobian_columns),
            "device": jax.devices()[0].device_kind, "jax": jax.__version__, "x64": jax.config.jax_enable_x64,
            "seed": seed, "inputs_sha256": fingerprint.hexdigest(), "paired_backends": backends,
            "chunk_size": chunk_size,
            "setup_s": setup[backend], "first_forward_s": cold[backend],
            "warmups": warmups, "repeats": repeats, "samples_ms": timer,
            "median_ms": median, "p10_ms": float(np.percentile(timer, 10)),
            "p90_ms": float(np.percentile(timer, 90)), "systems_per_s": batch * 1000 / median,
            "converged": int(np.min(np.sum(converged.reshape(repeats, batch), axis=1))),
            "max_residual_pu": float(np.max(residual)), "checked_max_residual_pu": float(np.max(checked_residual)),
            "min_iterations": int(np.min(counts)), "max_iterations": int(np.max(counts)),
        }
        stem = output / f"{case}-{backend}-b{batch}"
        np.savez(stem.with_suffix(".npz"), voltage_pu=vm, angle_rad=va, residual_pu=residual, iterations=counts)
        stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{case} {backend} B={batch} median {median:.3f} ms, residual {float(np.max(residual)):.3g}", flush=True)
    if len(all_roots) == 2:
        differences = {
            "max_voltage_pu": float(np.max(np.abs(all_roots[0][0] - all_roots[1][0]))),
            "max_angle_rad": float(np.max(np.abs(all_roots[0][1] - all_roots[1][1]))),
        }
        (output / f"{case}-comparison-b{batch}.json").write_text(json.dumps(differences, indent=2) + "\n")
        print(differences, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="case9241pegase")
    parser.add_argument("--backend", choices=("both", "native_lu", "spineax_cudss", "sparsax_klu"), default="both")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, help="Use jax.lax.map with this many environments per vmap.")
    parser.add_argument("--seed", type=int, default=418)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    backends = ["native_lu", "spineax_cudss"] if args.backend == "both" else [args.backend]
    run(args.case, backends, args.batch, args.seed, args.warmups, args.repeats, args.output, args.chunk_size)


if __name__ == "__main__":
    main()
