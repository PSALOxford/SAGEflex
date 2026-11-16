"""Validate independent PF scenarios in bounded chunks outside CPU timings."""

import hashlib
from pathlib import Path
import time

import numpy as np


def validate_scenario_chunks(network, solve_one, powers, *, batch_sizes, chunk_size, output):
    import jax
    from benchmarks.numerics.power_flow.measure import diagnostic_number

    solve_batch = jax.jit(jax.vmap(solve_one))
    count = max(batch_sizes)
    converged = np.empty(count, dtype=bool)
    residuals = np.empty(count, dtype=float)
    iterations = np.empty(count, dtype=np.int32)
    chunks = []
    voltage = None
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    started = time.perf_counter()
    for begin in range(0,count,chunk_size):
        end = min(begin+chunk_size,count)
        chunk_started = time.perf_counter()
        batch = jax.device_put(powers[begin:end])
        states = jax.tree.map(lambda leaf: jax.numpy.broadcast_to(leaf,
            (end-begin,*leaf.shape)), network.initial_solver_state())
        solved = jax.block_until_ready(solve_batch(batch,states))
        chunk_voltage = np.asarray(solved.measurements.bus_voltage_pu)
        if voltage is None:
            voltage = np.empty((count,*chunk_voltage.shape[1:]),dtype=chunk_voltage.dtype)
        voltage[begin:end] = chunk_voltage
        converged[begin:end] = np.asarray(solved.status.converged)
        residuals[begin:end] = np.asarray(solved.status.residual)
        iterations[begin:end] = np.asarray(solved.status.iterations)
        chunks.append(dict(begin=begin,end=end,input_shape=list(batch.shape),
            source_sha256=source_sha,converged_count=int(converged[begin:end].sum()),
            voltage_finite=bool(np.isfinite(chunk_voltage).all()),
            max_residual=diagnostic_number(np.max(residuals[begin:end])),
            validation_seconds=time.perf_counter()-chunk_started))
    oracle_path = Path(output)/'oracle-voltage.npy'
    np.save(oracle_path,voltage)
    with oracle_path.open('rb') as stream:
        voltage_sha = hashlib.file_digest(stream,'sha256').hexdigest()
    validation = dict(mode='validation_only_chunked',chunk_size=chunk_size,chunks=chunks,
        complete_network_per_scenario=True,voltage_initialization='Original network initial solver state per scenario.',
        timing_scope='Validation only, including compilation/transfers; not full-batch execution timing.',
        validation_seconds=time.perf_counter()-started,oracle_voltage_path=oracle_path.name,
        oracle_voltage_sha256=voltage_sha,oracle_voltage_shape=list(voltage.shape),
        oracle_voltage_dtype=str(voltage.dtype),source_sha256=source_sha)
    batches = [dict(batch_size=size,seconds=None,median_seconds=None,solves_per_second=None,
        compile_first_seconds=None,input_transfer_seconds=None,voltage_transfer_seconds=None,
        converged_count=int(converged[:size].sum()),
        max_residual=diagnostic_number(np.max(residuals[:size])),
        iterations_min=int(np.min(iterations[:size])),iterations_max=int(np.max(iterations[:size])),
        validation_only_chunked=True) for size in batch_sizes]
    return batches,[voltage[None,:size] for size in batch_sizes],validation
