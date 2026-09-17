"""Measure one production power-flow solver in an isolated process.

Run native and cuDSS methods as separate commands so their allocator and
factor caches cannot contaminate one another's memory measurements.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import threading
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from sageflex.envs.networks.distribution import DistributionNetwork
from sageflex.experiments.artifacts import capture_numerical_environment
from sageflex.numerics.linear_solvers import load_spineax_cudss
from sageflex.networks.transmission_nr_sparse import (
    TransmissionCase,
    TransmissionNRSparse,
    _build_ybus,
    make_pv_connection_case,
)


SOURCE_PATHS = (
    "benchmarks/numerics/spineax/benchmark.py",
    "src/sageflex/envs/networks/distribution.py",
    "src/sageflex/envs/networks/distribution_core.py",
    "src/sageflex/experiments/artifacts.py",
    "src/sageflex/networks/Network_3ph_pf.py",
    "src/sageflex/numerics/implicit.py",
    "src/sageflex/numerics/linear_solvers.py",
    "src/sageflex/networks/Network_3ph_pf_jax.py",
    "src/sageflex/networks/precision.py",
    "src/sageflex/networks/transmission_nr_sparse.py",
    "src/sageflex/data/networks/eulv_reduced/eulv_bus_df.csv",
    "src/sageflex/data/networks/eulv_reduced/Lines2.txt",
    "src/sageflex/data/networks/feeder123/spot loads data.xls",
    "src/sageflex/data/networks/feeder123/line data.xls",
    "src/sageflex/data/networks/feeder123/switch data.xls",
    "src/sageflex/data/networks/feeder123/cap data.xls",
)


@dataclass(frozen=True)
class BenchmarkWorkload:
    forward: Any
    gradient: Any
    forward_arguments: tuple[Any, ...]
    gradient_arguments: tuple[Any, ...]
    scientific_configuration: dict[str, Any]
    forward_carry_argument: int | None = None
    forward_carry_output: int | None = None
    gradient_carry_argument: int | None = None
    gradient_carry_output: int | None = None
    gradient_array_output: int | None = None
    forward_iteration_output: int | None = None


def _synchronize(tree: Any) -> None:
    for leaf in jax.tree.leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _time_compiled(
    function,
    arguments,
    *,
    warmups: int,
    repeats: int,
    carry_argument: int | None = None,
    carry_output: int | None = None,
):
    def advance_carry(current_arguments, function_output):
        if carry_argument is None or carry_output is None:
            return current_arguments
        updated_arguments = list(current_arguments)
        updated_arguments[carry_argument] = function_output[carry_output]
        return tuple(updated_arguments)

    started = time.perf_counter()
    output = function(*arguments)
    _synchronize(output)
    compile_and_first_seconds = time.perf_counter() - started
    arguments = advance_carry(arguments, output)
    for _ in range(warmups):
        output = function(*arguments)
        _synchronize(output)
        arguments = advance_carry(arguments, output)
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        output = function(*arguments)
        _synchronize(output)
        samples.append(time.perf_counter() - started)
        arguments = advance_carry(arguments, output)
    return {
        "compile_and_first_seconds": compile_and_first_seconds,
        "median_seconds": statistics.median(samples),
        "minimum_seconds": min(samples),
        "maximum_seconds": max(samples),
    }, output, arguments


def _process_gpu_memory_mib() -> float | None:
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if query.returncode != 0:
        return None
    current_pid = os.getpid()
    total = 0.0
    for row in query.stdout.splitlines():
        fields = [field.strip() for field in row.split(",")]
        if len(fields) == 2 and fields[0].isdigit():
            if int(fields[0]) == current_pid:
                total += float(fields[1])
    return total


class _MemorySampler:
    def __init__(self):
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            current = _process_gpu_memory_mib()
            if current is not None:
                self.peak_mib = (
                    current
                    if self.peak_mib is None
                    else max(self.peak_mib, current)
                )

    def __enter__(self):
        self.peak_mib = _process_gpu_memory_mib()
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        current = _process_gpu_memory_mib()
        if current is not None:
            self.peak_mib = (
                current
                if self.peak_mib is None
                else max(self.peak_mib, current)
            )


def _source_hashes(repository: Path) -> dict[str, str]:
    return {
        path: hashlib.sha256((repository / path).read_bytes()).hexdigest()
        for path in SOURCE_PATHS
    }


def _runtime_document() -> dict[str, Any]:
    device = jax.devices()[0]
    packages = {}
    for package in (
        "jax",
        "jaxlib",
        "numpy",
        "scipy",
        "pypower",
        "spineax",
        "jax-cuda13-plugin",
    ):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "jax_x64": bool(jax.config.jax_enable_x64),
        "jax_backend": jax.default_backend(),
        "device": str(device.device_kind),
        "platform_version": str(device.client.platform_version),
        "numerical_environment": capture_numerical_environment(os.environ),
    }


def _finite_range(array: jax.Array) -> dict[str, float | None]:
    host_array = np.asarray(array)
    finite = host_array[np.isfinite(host_array)]
    if finite.size == 0:
        return {"minimum": None, "maximum": None}
    return {
        "minimum": float(np.min(finite)),
        "maximum": float(np.max(finite)),
    }


def _distribution_functions(
    network_name: str,
    batch_size: int,
    power_flow: str,
    solver: str,
):
    network = DistributionNetwork.create(
        network_name=network_name,
        num_meters=10,
        seed=42,
        v_min=0.90,
        v_max=1.10,
        i_limit=300.0,
        episode_length=1,
        feeder_base_load_scale=0.2,
        meter_to_bus=[None] * 10,
        distribution_derivative="implicit",
        distribution_power_flow=power_flow,
        distribution_linear_solver=solver,
    )
    network_state = network.initial_state()
    offsets = jnp.linspace(-2.0, 2.0, batch_size, dtype=jnp.float32)
    active_power = jnp.full((batch_size, 10), 25.0, dtype=jnp.float32)
    active_power = active_power + offsets[:, None]

    def one_forward(meter_active_power):
        network_step = network.step(
            network_state,
            meter_active_power,
            jnp.float32(0.2) * meter_active_power,
        )
        objective = network_step.substation_p_kW + jnp.float32(100.0) * jnp.mean(
            network_step.measurements.bus_voltage_pu
        )
        return objective, network_step.status.residual, network_step.status.converged

    forward = jax.jit(jax.vmap(one_forward))
    gradient = jax.jit(jax.vmap(jax.grad(lambda power: one_forward(power)[0])))
    model = network.feeder.pf_model
    static_bytes = sum(
        int(array.size * array.dtype.itemsize)
        for array in jax.tree.leaves(
            model.Z_jax if model.Z_jax is not None else model.Y_sparse_jax
        )
        if hasattr(array, "dtype")
    )
    return BenchmarkWorkload(
        forward=forward,
        gradient=gradient,
        forward_arguments=(active_power,),
        gradient_arguments=(active_power,),
        scientific_configuration={
            "network": network_name,
            "meter_count": 10,
            "meter_active_power_kW": {
                "centre": 25.0,
                "offset_minimum": -2.0,
                "offset_maximum": 2.0,
            },
            "reactive_to_active_power_ratio": 0.2,
            "feeder_base_load_scale": 0.2,
            "power_flow": power_flow,
            "linear_solver": solver,
            "derivative": "implicit",
            "maximum_iterations": int(model.N_iter),
            "voltage_change_tolerance_V": float(model.tol_v),
            "current_residual_tolerance_A": float(model.tol_i),
            "static_matrix_bytes": static_bytes,
            "host_dense_impedance_bytes": sum(
                getattr(model, name).nbytes
                for name in ("Z", "Znet")
                if hasattr(model, name)
            ),
            "retains_dense_z": bool(
                model.Z_jax is not None
                or hasattr(model, "Z")
                or hasattr(model, "Znet")
            ),
        },
    )


def _load_transmission_case(case_name: str) -> TransmissionCase:
    if case_name == "case14":
        return make_pv_connection_case("case14", 10)
    if case_name == "case30":
        from pypower.case30 import case30

        case_document = case30()
    elif case_name == "case118":
        from pypower.case118 import case118

        case_document = case118()
    elif case_name == "case300":
        from pypower.case300 import case300

        case_document = case300()
    else:
        raise ValueError(f"Unknown transmission case {case_name!r}.")

    base_mva = float(case_document["baseMVA"])
    bus = np.asarray(case_document["bus"], dtype=np.float64).copy()
    generator = np.asarray(case_document["gen"], dtype=np.float64).copy()
    branch = np.asarray(case_document["branch"], dtype=np.float64).copy()
    external_ids = bus[:, 0].astype(np.int64)
    internal_id = {
        int(external): index + 1 for index, external in enumerate(external_ids)
    }
    bus[:, 0] = np.arange(1, bus.shape[0] + 1)
    generator[:, 0] = [internal_id[int(bus_id)] for bus_id in generator[:, 0]]
    branch[:, 0] = [internal_id[int(bus_id)] for bus_id in branch[:, 0]]
    branch[:, 1] = [internal_id[int(bus_id)] for bus_id in branch[:, 1]]
    ybus, branch_from, branch_to, yff, yft, ytf, ytt = _build_ybus(
        base_mva, bus, branch
    )
    active_generation = np.zeros(bus.shape[0])
    reactive_generation = np.zeros(bus.shape[0])
    online = generator[:, 7] > 0
    np.add.at(
        active_generation,
        generator[online, 0].astype(np.int32) - 1,
        generator[online, 1],
    )
    np.add.at(
        reactive_generation,
        generator[online, 0].astype(np.int32) - 1,
        generator[online, 2],
    )
    bus_types = bus[:, 1].astype(np.int32)
    slack = np.flatnonzero(bus_types == 3).astype(np.int32)
    pv = np.flatnonzero(bus_types == 2).astype(np.int32)
    pq = np.flatnonzero(bus_types == 1).astype(np.int32)
    voltage = np.ones(bus.shape[0])
    angle = np.zeros(bus.shape[0])
    fixed_voltage = np.concatenate((slack, pv))
    voltage[fixed_voltage] = bus[fixed_voltage, 7]
    angle[slack] = np.deg2rad(bus[slack, 8])
    return TransmissionCase(
        base_mva=base_mva,
        bus=bus,
        gen=generator,
        branch=branch,
        ybus=ybus,
        p_inj=(active_generation - bus[:, 2]) / base_mva,
        q_inj=(reactive_generation - bus[:, 3]) / base_mva,
        slack_idx=slack,
        pv_idx=pv,
        pq_idx=pq,
        v_mag_init=voltage,
        theta_init=angle,
        branch_from=branch_from,
        branch_to=branch_to,
        branch_yff=yff,
        branch_yft=yft,
        branch_ytf=ytf,
        branch_ytt=ytt,
    )


def _transmission_functions(case_name: str, batch_size: int, solver_name: str):
    case = _load_transmission_case(case_name)
    solver = TransmissionNRSparse(
        case.ybus,
        case.p_inj,
        case.q_inj,
        case.slack_idx,
        case.pv_idx,
        case.pq_idx,
        case.v_mag_init,
        case.theta_init,
        linear_solver=solver_name,
    )
    active_power = jnp.asarray(case.p_inj, dtype=jnp.float64)
    reactive_power = jnp.asarray(case.q_inj, dtype=jnp.float64)
    connection_index = int(case.pq_idx[np.argmax(case.bus[case.pq_idx, 2])])
    scales = jnp.linspace(0.5, 1.5, batch_size, dtype=jnp.float64)
    initial_state = solver.initial_state()
    forward_states = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (batch_size,) + leaf.shape),
        initial_state,
    )
    gradient_states = jax.tree.map(
        lambda leaf: jnp.broadcast_to(leaf, (batch_size,) + leaf.shape),
        initial_state,
    )
    solver_configuration = {
        "case": case_name,
        "bus_count": int(case.bus.shape[0]),
        "state_dimension": int(solver.x_free_init.shape[0]),
        "linear_solver": solver_name,
        "connection_bus_index": connection_index,
        "connection_selection": "PQ bus with the largest active demand",
        "injection_scale_minimum": 0.5,
        "injection_scale_maximum": 1.5,
        "active_power_perturbation_pu": "-0.01 * injection_scale",
        "objective": "sum(voltage_magnitude_pu) + 0.1 * sum(voltage_angle_rad)",
        "newton_maximum_iterations": 20,
        "newton_damping": solver.newton_damping,
        "convergence_tolerance": 1.0e-5,
        "native_linear_relative_tolerance": (
            solver.gmres_tol if solver_name != "spineax_cudss" else None
        ),
        "native_linear_absolute_tolerance": (
            solver.gmres_atol if solver_name != "spineax_cudss" else None
        ),
        "native_linear_maximum_iterations": (
            solver.gmres_maxiter if solver_name != "spineax_cudss" else None
        ),
        "native_gmres_restart": (
            solver.gmres_restart if solver_name == "native_gmres" else None
        ),
        "native_preconditioner_regularization": (
            solver.block_reg if solver_name != "spineax_cudss" else None
        ),
        "direct_jacobian_nonzeros": (
            int(solver.jacobian_columns.shape[0])
            if solver_name == "spineax_cudss"
            else None
        ),
    }

    def one_forward(scale, solver_state):
        p_injection = active_power.at[connection_index].add(-0.01 * scale)
        voltage, angle, residual, iterations, next_state = solver.solve_with_state(
            p_injection,
            reactive_power,
            solver_state,
            max_iterations=20,
            convergence_tolerance=1.0e-5,
        )
        return (
            jnp.sum(voltage) + 0.1 * jnp.sum(angle),
            residual,
            iterations,
            next_state,
        )

    if solver_name == "spineax_cudss":
        forward = jax.jit(jax.vmap(one_forward, in_axes=(0, 0)))

        def one_gradient(scale, solver_state):
            def objective_with_next_state(scale_value):
                objective, _, _, next_state = one_forward(
                    scale_value,
                    solver_state,
                )
                return objective, next_state

            return jax.grad(objective_with_next_state, has_aux=True)(scale)

        gradient = jax.jit(
            jax.vmap(one_gradient, in_axes=(0, 0))
        )
        return BenchmarkWorkload(
            forward=forward,
            gradient=gradient,
            forward_arguments=(scales, forward_states),
            gradient_arguments=(scales, gradient_states),
            scientific_configuration=solver_configuration,
            forward_carry_argument=1,
            forward_carry_output=3,
            gradient_carry_argument=1,
            gradient_carry_output=1,
            gradient_array_output=0,
            forward_iteration_output=2,
        )
    else:
        def one_native(scale):
            return one_forward(scale, ())[0:3]

        def native_objective(scale):
            return one_native(scale)[0]

        forward = jax.jit(jax.vmap(one_native))
        gradient = jax.jit(jax.vmap(jax.grad(native_objective)))
        return BenchmarkWorkload(
            forward=forward,
            gradient=gradient,
            forward_arguments=(scales,),
            gradient_arguments=(scales,),
            scientific_configuration=solver_configuration,
            forward_iteration_output=2,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--family",
        choices=("distribution", "transmission"),
        required=True,
    )
    parser.add_argument("--case", required=True)
    parser.add_argument(
        "--solver",
        choices=("native_gmres", "native_bicgstab", "spineax_cudss"),
        required=True,
    )
    parser.add_argument(
        "--distribution-power-flow",
        choices=("explicit_zbus", "implicit_zbus"),
        default="explicit_zbus",
    )
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.batch_size <= 0 or arguments.warmups < 0 or arguments.repeats <= 0:
        raise ValueError("batch-size and repeats must be positive; warmups must be non-negative.")

    repository = Path(__file__).resolve().parents[3]
    baseline_memory = _process_gpu_memory_mib()
    if arguments.family == "distribution":
        workload = _distribution_functions(
            arguments.case,
            arguments.batch_size,
            arguments.distribution_power_flow,
            arguments.solver,
        )
    else:
        workload = _transmission_functions(
            arguments.case, arguments.batch_size, arguments.solver
        )
    forward_timing, forward_output, final_forward_arguments = _time_compiled(
        workload.forward,
        workload.forward_arguments,
        warmups=arguments.warmups,
        repeats=arguments.repeats,
        carry_argument=workload.forward_carry_argument,
        carry_output=workload.forward_carry_output,
    )
    gradient_timing, gradient_output, final_gradient_arguments = _time_compiled(
        workload.gradient,
        workload.gradient_arguments,
        warmups=arguments.warmups,
        repeats=arguments.repeats,
        carry_argument=workload.gradient_carry_argument,
        carry_output=workload.gradient_carry_output,
    )
    gradient_array = (
        gradient_output
        if workload.gradient_array_output is None
        else gradient_output[workload.gradient_array_output]
    )
    # Sample a separate post-compilation execution so nvidia-smi polling does
    # not perturb the steady-state timing samples above.
    with _MemorySampler() as memory:
        _synchronize(workload.forward(*final_forward_arguments))
        _synchronize(workload.gradient(*final_gradient_arguments))

    residuals = forward_output[1]
    report = {
        "schema_version": "1.0",
        "family": arguments.family,
        "batch_size": arguments.batch_size,
        "warmups": arguments.warmups,
        "repeats": arguments.repeats,
        "scientific_configuration": workload.scientific_configuration,
        "forward": forward_timing,
        "gradient": gradient_timing,
        "maximum_residual": float(jnp.max(jnp.abs(residuals))),
        "objective_range": _finite_range(forward_output[0]),
        "gradient_range": _finite_range(gradient_array),
        "forward_is_finite": bool(jnp.all(jnp.isfinite(forward_output[0]))),
        "gradient_is_finite": bool(jnp.all(jnp.isfinite(gradient_array))),
        "baseline_process_gpu_mib": baseline_memory,
        "peak_process_gpu_mib": memory.peak_mib,
        "runtime": _runtime_document(),
        "source_sha256": _source_hashes(repository),
    }
    if workload.forward_iteration_output is not None:
        iteration_counts = forward_output[workload.forward_iteration_output]
        report["newton_iterations"] = {
            "minimum": int(jnp.min(iteration_counts)),
            "maximum": int(jnp.max(iteration_counts)),
        }
    if arguments.solver == "spineax_cudss":
        cudss = load_spineax_cudss()
        report["spineax_factor_cache"] = {
            "capacity": int(cudss.cache_capacity()),
            "registry_size": int(cudss.registry_size()),
            "rebuild_count": int(cudss.rebuild_count()),
        }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
