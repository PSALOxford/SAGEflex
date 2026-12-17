"""Time complete power flow batches on one GPU with alternating, synchronous calls."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter_ns
import uuid

import numpy as np

from benchmarks.case_study_2.distribution_gradient_time import prepare, save

WARMUPS = 6
REPEATS = 30


def round_orders(methods, label):
    """Rotate the starting method, keeping warmup separate from measurement."""
    keys = list(methods)
    if len(keys) <= 2:
        return [keys, keys[::-1]] * ((WARMUPS + REPEATS) // 2)
    rng = random.Random("SAGEflex-128/" + label)
    orders = []
    for count in (WARMUPS, REPEATS):
        for j in range(0, count, len(keys)):
            sequence = keys.copy()
            rng.shuffle(sequence)
            while orders and sequence[0] == orders[-1][-1]:
                sequence = sequence[1:] + sequence[:1]
            for i in range(min(len(keys), count - j)):
                orders.append(sequence[i:] + sequence[:i])
    return orders


def device_uuid():
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    buf = ctypes.create_string_buffer(16)
    if driver.cuDeviceGet(ctypes.byref(device), 0) or driver.cuDeviceGetUuid(
        buf, device
    ):
        raise RuntimeError("Cannot identify CUDA device 0")
    return "GPU-" + str(uuid.UUID(bytes=buf.raw))


def check_exclusive(gpu):
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    pids = {
        int(line.split(",")[1])
        for line in rows.splitlines()
        if line.split(",")[0].strip() == gpu
    }
    if pids != {os.getpid()}:
        raise RuntimeError(
            f"Expected only process {os.getpid()} on {gpu}, found {pids}"
        )


def build_network(case, inputs, method, batch):
    import jax
    import jax.numpy as jnp

    device = "cpu" if method == "native_gpu" else "gpu"
    with jax.default_device(jax.devices(device)[0]):
        net, loss, powers, loads, _, _, info = prepare(case, method, inputs / case)
        jax.block_until_ready(net)
    state = jax.tree.map(
        lambda x: jnp.broadcast_to(x, (batch, *x.shape)), net.initial_solver_state()
    )
    powers = np.ascontiguousarray(powers[:batch])
    starts = ()
    solve = loss.keywords["solve"]
    if info["kind"] == "transmission":
        # The default start can reuse the first Jacobian. Supply the same voltage
        # as dynamic JIT arguments so its factorisation is inside every timed call.
        starts = jax.device_put((net.solver.V_mag_base, net.solver.Theta_base))
        coordinates = net.solver._initial_coordinates(*starts, 100)
        np.testing.assert_array_equal(coordinates, net.solver.x_free_init)

        def solve(z, mag, ang, state):
            return net.solve_pf(
                z.real,
                z.imag,
                solver_state=state,
                initial_voltage_pu=mag,
                initial_angle_rad=ang,
                convergence_tolerance=1e-8,
                max_iterations=100,
            )

        base_loss = loss

        def loss(x, p, load, mag, ang, state):
            return base_loss(
                x, p, load, state, solve=lambda z, s: solve(z, mag, ang, s)
            )

    return net, powers, loads[:batch], solve, loss, starts, state


def jax_call(problem, phase, report):
    import jax
    import jax.numpy as jnp

    _, powers, loads, solve, loss, starts, state = problem
    p = jax.device_put(powers)
    if phase == "forward":
        fn = solve
        args = (p,)
    else:
        fn = jax.value_and_grad(loss, has_aux=True)
        args = (jnp.ones(loads.shape, jnp.float64), p, jax.device_put(loads))
    axes = (0,) * len(args) + (None,) * len(starts) + (0,)
    args = (*args, *starts)
    jax.block_until_ready((args, state))
    start = perf_counter_ns()
    exe = jax.jit(jax.vmap(fn, in_axes=axes)).lower(*args, state).compile()
    report["jit_s"] = (perf_counter_ns() - start) * 1e-9
    report["xla_temp_bytes"] = exe.memory_analysis().temp_size_in_bytes
    result = jax.block_until_ready(exe(*args, state))

    def flow():
        return result if phase == "forward" else result[0][1]

    def call():
        nonlocal result
        inputs = (*args, flow().solver_state)
        before = perf_counter_ns()
        result = jax.block_until_ready(exe(*inputs))
        end = perf_counter_ns()
        return before, end, flow().status.converged

    def output():
        arrays = dict(
            voltage=np.asarray(flow().measurements.bus_voltage_pu),
            iterations=np.asarray(flow().status.iterations),
        )
        if phase == "joint":
            arrays.update(
                gradient=np.asarray(result[1]), objective=np.asarray(result[0][0])
            )
        return arrays

    return call, output


def time_phase(folder, phase, problems, case, batch, trace):
    calls, outputs, reports = {}, {}, {}
    for method, problem in problems.items():
        reports[method] = {}
        calls[method], outputs[method] = jax_call(problem, phase, reports[method])
    if phase == "forward" and trace["kind"] == "transmission":
        from benchmarks.case_study_2.gpusim2grid_forward import grid_from_network, sweep
        import gpusim2grid

        net, powers = problems["native_gpu"][:2]
        gpusim2grid.warmup(0)
        grid = grid_from_network(net)
        for backend in ("cudss", "own_lu"):
            method = "sim-" + backend
            reports[method] = {}
            calls[method], outputs[method] = sweep(
                grid, net.base_mva, powers, backend, reports[method]
            )

    orders = round_orders(calls, f"{case}-b{batch}/{phase}")
    intervals = {m: [] for m in calls}
    masks = {m: [] for m in calls}
    check_exclusive(trace["gpu_uuid"])
    for i, order in enumerate(orders):
        for method in order:
            start, end, converged = calls[method]()
            if i >= WARMUPS:
                intervals[method].append((start, end))
                masks[method].append(np.asarray(converged).copy())
    check_exclusive(trace["gpu_uuid"])
    for method, report in reports.items():
        flags = np.all(masks[method], axis=0)
        elapsed = np.array([b - a for a, b in intervals[method]]) * 1e-9
        arrays = outputs[method]()
        report.update(
            ms_per_instance=1000 * np.median(elapsed) / batch,
            intervals_ns=intervals[method],
            converged=int(flags.sum()),
            varied_instances=int(np.sum(np.any(masks[method], axis=0) != flags)),
            finite=all(bool(np.isfinite(x[flags]).all()) for x in arrays.values()),
        )
        np.savez(folder / f"{phase}-{method}.npz", converged=flags, **arrays)
    trace[phase] = dict(
        warmup=orders[:WARMUPS], timed=orders[WARMUPS:], methods=reports
    )
    print(
        case,
        batch,
        phase,
        {m: round(r["ms_per_instance"], 6) for m, r in reports.items()},
        flush=True,
    )


def measure(case, batch, inputs, output, omit_cudss_joint=False):
    import jax

    assert (
        jax.config.x64_enabled
        and len(jax.devices()) == 1
        and jax.default_backend() == "gpu"
    )
    folder = output / "interleaved" / f"{case}-b{batch}"
    folder.mkdir(parents=True, exist_ok=True)
    problems = {
        m: build_network(case, inputs, m, batch) for m in ("native_gpu", "cudss_gpu")
    }
    net, powers = problems["native_gpu"][:2]
    for problem in problems.values():
        np.testing.assert_array_equal(problem[1], powers)
    trace = dict(
        network=case,
        B=batch,
        pid=os.getpid(),
        gpu_uuid=device_uuid(),
        gpu=jax.devices()[0].device_kind,
        jax=jax.__version__,
        power_sha256=hashlib.sha256(powers).hexdigest(),
        kind=json.loads((inputs / case / "case.json").read_text())["kind"],
    )
    if trace["kind"] == "transmission":
        trace["initial_sha256"] = hashlib.sha256(
            np.asarray(net.solver.x_free_init).tobytes()
        ).hexdigest()
    time_phase(folder, "forward", problems, case, batch, trace)
    if omit_cudss_joint:
        trace["omitted"] = "cuDSS joint exceeds device memory"
        del problems["cudss_gpu"]
    time_phase(folder, "joint", problems, case, batch, trace)
    if trace["kind"] == "transmission":
        trace["fixed_start_accessed"] = any(
            "_fixed_start" in vars(p[0].solver) for p in problems.values()
        )
        assert not trace["fixed_start_accessed"]
    save(folder / "trace.json", trace)


def run_gpu(output, cases, gpu, batches, omit_cudss_joint, inputs=None):
    """Use a fresh process per case and width so compiled executables do not accumulate."""
    environment = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(gpu),
        JAX_PLATFORMS="cuda,cpu",
        JAX_ENABLE_X64="1",
        JAX_ENABLE_COMPILATION_CACHE="false",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="1",
    )
    environment.pop("XLA_FLAGS", None)
    for case in cases:
        for batch in batches:
            args = [
                sys.executable,
                "-u",
                "-m",
                "benchmarks.case_study_2.interleaved",
                case,
                str(batch),
                str(inputs or output / "inputs"),
                str(output),
            ]
            if f"{case}:{batch}" in omit_cudss_joint:
                args.append("--omit-cudss-joint")
            subprocess.run(args, env=environment, check=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("batch", type=int)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--omit-cudss-joint", action="store_true")
    args = parser.parse_args()
    # A separately installed lightsim2grid must not shadow the JAX environment.
    if os.environ.get("GPUSIM_PACKAGES"):
        sys.path.append(os.environ["GPUSIM_PACKAGES"])
    measure(args.case, args.batch, args.inputs, args.output, args.omit_cudss_joint)
