"""FP64 gpusim2grid 0.4.0 sweeps on SAGEflex's transmission inputs."""

import ctypes
from time import perf_counter_ns

import numpy as np
from scipy.sparse import csr_matrix


def grid_from_network(network):
    """Use the same Y, bus ordering and voltage start as the Newton solve."""
    indexed = network.solver.ybus
    y = csr_matrix(
        (np.asarray(indexed.data), np.asarray(indexed.indices).T), shape=indexed.shape
    )
    ref, pv, pq = map(np.asarray, (network.slack_idx, network.pv_idx, network.pq_idx))
    v = np.asarray(network.solver.V_mag_base) * np.exp(
        1j * np.asarray(network.solver.Theta_base)
    )
    weights = np.zeros(v.size)
    weights[ref] = 1 / len(ref)
    # This base injection makes the sweep start at v for every target injection.
    return y, v, v * np.conj(y @ v), ref, weights, pv, pq


def sweep(grid, base_mva, power, backend, report):
    import gpusim2grid as sim
    from gpusim2grid import _gpusim2grid as binary

    assert sim.__version__ == "0.4.0" and not binary.is_fp32
    sync = ctypes.CDLL("libcudart.so.13").cudaDeviceSynchronize
    batch = len(power)

    def create(schedule, iterations):
        solver = sim.InjectionSweepGPU(
            grid,
            device=0,
            init_from_n_powerflow=True,
            nb_iter=iterations,
            tol=1e-8,
            scheduling=schedule,
            nb_iter_per_round=1,
            linear_solver=backend,
        )
        solver.set_injections(power.real * base_mva, power.imag * base_mva, base_mva)
        return solver

    # Calibrate this backend on this batch only. Preserve the full budget on failure.
    probe = create("continuous", 100)
    probe.compute(batch_size=batch)
    steps = np.array(probe.get_row_iterations(), copy=True)
    reached = probe.get_row_status() == sim.RowStatus.CONVERGED
    budget = max(1, int(steps.max())) if reached.all() else 100
    report.update(
        version=sim.__version__,
        calibration=steps.tolist(),
        calibration_converged=reached.tolist(),
        batch_iterations=budget,
    )
    del probe
    solver = create("chunked", budget)
    solver.compute(batch_size=batch)
    check_cuda(sync())

    def call():
        start = perf_counter_ns()
        solver.compute(batch_size=batch)
        check_cuda(sync())
        end = perf_counter_ns()
        return start, end, solver.get_row_status() == sim.RowStatus.CONVERGED

    def output():
        voltage = solver.V_results.to_numpy().reshape(power.shape)
        return dict(
            voltage=np.abs(voltage), iterations=np.array(solver.get_row_iterations())
        )

    return call, output


def check_cuda(status):
    if status != 0:
        raise RuntimeError(f"CUDA synchronisation failed with status {status}")
