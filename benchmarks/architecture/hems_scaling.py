#!/usr/bin/env python3
"""Measure HEMS profile and copper-plate scaling along A, D, and B."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from .benchmark_runtime import (
    _captured_reference_environment,
    _cpu_model,
    _jax_device_metrics,
    _reproducibility_environment,
    _source_metadata,
    _validate_reference_environment,
)
from .phase3_components import block, compile_and_time, primitives, tree_metrics
from sageflex.data.profile_schema import (
    ResolvedProfilePlan,
    resolve_profile_plan,
)
from sageflex.experiments.artifacts import capture_runtime_provenance
from sageflex.experiments.provenance import lockfile_record
from sageflex.envs.device_catalog import DEVICE_SPECS, build_profile_requirements
from sageflex.envs.env_base import gather_profile_values
from sageflex.envs.networks import CopperPlateNetwork


SCHEMA_VERSION = "sageflex-hems-scaling-0.1"
MEASUREMENT_INCLUSIONS = {
    "data_loading_in_timing": False,
    "compilation_in_steady_timing": False,
    "compilation_reported_separately": True,
    "training_in_timing": False,
    "evaluation_in_timing": False,
    "steady_timing": "compiled profile gather, aggregation, and network scan",
}
ROOT = Path(__file__).parents[2]
AXIS_DIMENSION = {
    "agents": "num_agents",
    "devices": "num_devices",
    "batch": "batch_size",
}
DIMENSION_NAMES = (
    "num_agents",
    "num_devices",
    "batch_size",
    "episode_length",
)


@dataclass(frozen=True, slots=True)
class ScalingCase:
    """One endpoint in a paired single-axis scaling experiment."""

    name: str
    axis: str
    endpoint: str
    num_agents: int
    num_devices: int
    batch_size: int
    episode_length: int = 32

    def __post_init__(self) -> None:
        for name in DIMENSION_NAMES:
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"ScalingCase.{name} must be a positive integer.")

    @property
    def dimensions(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in DIMENSION_NAMES}


DEFAULT_CASES = (
    ScalingCase("agents_1", "agents", "low", 1, 32, 16),
    ScalingCase("agents_8", "agents", "high", 8, 32, 16),
    ScalingCase("devices_4", "devices", "low", 1, 4, 16),
    ScalingCase("devices_32", "devices", "high", 1, 32, 16),
    ScalingCase("batch_1", "batch", "low", 1, 32, 1),
    ScalingCase("batch_64", "batch", "high", 1, 32, 64),
)


def validate_case_definitions(
    cases: tuple[ScalingCase, ...],
) -> dict[str, dict[str, Any]]:
    """Require two endpoints per axis and exactly one changed dimension."""
    if not isinstance(cases, tuple) or any(
        not isinstance(case, ScalingCase) for case in cases
    ):
        raise TypeError("cases must be a tuple of ScalingCase values.")
    if len(cases) != 2 * len(AXIS_DIMENSION):
        raise ValueError("cases must contain exactly two endpoints per axis.")
    if len({case.name for case in cases}) != len(cases):
        raise ValueError("Scaling case names must be unique.")
    for case in cases:
        if case.axis not in AXIS_DIMENSION:
            raise ValueError(f"Unknown scaling axis {case.axis!r}.")
        if case.endpoint not in {"low", "high"}:
            raise ValueError("Scaling endpoints must be 'low' or 'high'.")
        if case.num_devices % case.num_agents:
            raise ValueError("Demand devices must divide evenly among agents.")

    pairs: dict[str, dict[str, Any]] = {}
    for axis, changed_dimension in AXIS_DIMENSION.items():
        endpoints = {case.endpoint: case for case in cases if case.axis == axis}
        if set(endpoints) != {"low", "high"}:
            raise ValueError(f"Axis {axis!r} must have low and high endpoints.")
        low, high = endpoints["low"], endpoints["high"]
        changed = [
            name
            for name in DIMENSION_NAMES
            if low.dimensions[name] != high.dimensions[name]
        ]
        if changed != [changed_dimension]:
            raise ValueError(
                f"Axis {axis!r} must change only {changed_dimension!r}; "
                f"changed={changed}."
            )
        values = [low.dimensions[changed_dimension], high.dimensions[changed_dimension]]
        if values[0] >= values[1]:
            raise ValueError(f"Axis {axis!r} high endpoint must exceed low.")
        pairs[axis] = {
            "case_names": [low.name, high.name],
            "changed_dimension": changed_dimension,
            "values": values,
            "fixed_dimensions": {
                name: low.dimensions[name]
                for name in DIMENSION_NAMES
                if name != changed_dimension
            },
        }
    if len({case.episode_length for case in cases}) != 1:
        raise ValueError("All scaling cases must use one fixed episode length.")
    return pairs


def _agent_configs(num_agents: int, num_devices: int) -> list[dict[str, Any]]:
    """Assign D passive demand devices evenly to A logical agents."""
    devices_per_agent = num_devices // num_agents
    configs = []
    device_index = 0
    for agent_index in range(num_agents):
        devices = []
        for _ in range(devices_per_agent):
            devices.append(
                {
                    "type": "demand",
                    "device_name": f"demand_{device_index}",
                    "peak_power_kW": 1.0,
                }
            )
            device_index += 1
        configs.append(
            {"agent_name": f"agent_{agent_index}", "devices": devices}
        )
    return configs


def _compact_profiles(case: ScalingCase) -> dict[str, dict[str, np.ndarray]]:
    """Create shared compact float32 ``(B, 1, T)`` profile leaves."""
    steps = np.arange(case.episode_length, dtype=np.float32)
    phase = steps * np.float32(2.0 * np.pi / case.episode_length)

    def batch(signal: np.ndarray) -> np.ndarray:
        # Each compact profile leaf is float32 (B, P_group=1, T).
        return np.broadcast_to(
            signal.reshape(1, 1, case.episode_length),
            (case.batch_size, 1, case.episode_length),
        ).copy()

    return {
        "agent": {
            "import_price": batch(
                (np.float32(0.25) + np.float32(0.05) * np.sin(phase)).astype(
                    np.float32
                )
            ),
            "export_price": batch(
                (np.float32(0.08) + np.float32(0.01) * np.cos(phase)).astype(
                    np.float32
                )
            ),
        },
        "demand": {
            "demand": batch(
                (np.float32(0.5) + np.float32(0.25) * np.sin(phase)).astype(
                    np.float32
                )
            )
        },
    }


def _scan_function(
    case: ScalingCase,
    plan: ResolvedProfilePlan,
) -> Callable[[Any], Any]:
    network = CopperPlateNetwork.create(
        num_meters=case.num_agents,
        substation_cap_kW=float(case.num_devices),
        substation_reverse_cap_kW=float(case.num_devices),
    )
    network_state = network.initial_state()
    demand_group = plan.group("demand")
    # Static owner rows are int32 (D,); one row exists per demand device.
    owner_rows = jnp.asarray(demand_group.owner_indices, dtype=jnp.int32)
    demand_spec = next(spec for spec in DEVICE_SPECS if spec.type_name == "demand")
    q_over_p = jnp.asarray(demand_spec.q_over_p, dtype=jnp.float32)

    def scan(compact_profiles: Any) -> Any:
        # Scan input leaves become float32 (T, B, P_group=1).
        time_major = jax.tree.map(
            lambda values: jnp.moveaxis(values, 2, 0), compact_profiles
        )

        def scan_step(_: None, profile_batch: Any) -> tuple[None, Any]:
            # Equivalent Python: for each t, vmap the B independent profile
            # rows, gather exact A/D signals, aggregate D loads to A agents,
            # then solve the network once per row.
            def solve(profile_step: Any) -> dict[str, Any]:
                values = gather_profile_values(profile_step, plan)
                demand = values["demand"]["demand"]  # float32 (D,)
                meter_p = jnp.zeros(
                    (case.num_agents,), dtype=jnp.float32
                ).at[owner_rows].add(demand)  # float32 (A,)
                meter_q = meter_p * q_over_p  # float32 (A,)
                network_step = network.step(network_state, meter_p, meter_q)
                import_price = values["agent"]["import_price"]  # float32 (A,)
                export_price = values["agent"]["export_price"]  # float32 (A,)
                cost = jnp.sum(
                    jnp.maximum(meter_p, 0.0) * import_price
                    - jnp.maximum(-meter_p, 0.0) * export_price,
                    dtype=jnp.float32,
                )
                return {
                    "cost_GBP": cost,
                    "substation_p_kW": network_step.substation_p_kW,
                    "substation_q_kVAr": network_step.substation_q_kVAr,
                    "converged": network_step.status.converged,
                    "residual": network_step.status.residual,
                    "solver_iterations": network_step.status.iterations,
                }

            return None, jax.vmap(solve)(profile_batch)

        return jax.lax.scan(scan_step, None, time_major)[1]

    return scan


def _measure_case(case: ScalingCase, iterations: int) -> dict[str, Any]:
    agent_configs = _agent_configs(case.num_agents, case.num_devices)
    requirements = build_profile_requirements(agent_configs)
    source_ids = {requirement.schema.group: ("shared",) for requirement in requirements}
    shared = {requirement.schema.group: True for requirement in requirements}
    plan = resolve_profile_plan(
        requirements,
        source_ids_by_group=source_ids,
        shared_by_group=shared,
    )

    compact = _compact_profiles(case)
    first_step = jax.tree.map(lambda values: jnp.asarray(values[0, :, 0]), compact)
    gathered = block(gather_profile_values(first_step, plan))
    device_compact = block(jax.device_put(compact))
    scan = _scan_function(case, plan)
    histogram = primitives(scan, device_compact)
    result, timing = compile_and_time(
        scan,
        (device_compact,),
        iterations=iterations,
        work_items=case.batch_size * case.episode_length,
    )
    if not all(
        np.isfinite(np.asarray(leaf)).all()
        for leaf in jax.tree.leaves(result)
        if np.issubdtype(np.asarray(leaf).dtype, np.floating)
    ):
        raise ValueError(f"Case {case.name!r} produced a non-finite result.")
    if not np.asarray(result["converged"]).all():
        raise ValueError(f"Case {case.name!r} did not converge.")

    plan_groups = {
        group.group: {
            "signals": list(group.signal_names),
            "source_count": len(group.source_ids),
            "target_count": len(group.requirement.targets),
            "source_rows": {
                "dtype": group.source_rows.dtype.name,
                "shape": list(group.source_rows.shape),
            },
        }
        for group in plan.groups
    }
    return {
        "name": case.name,
        "axis": case.axis,
        "endpoint": case.endpoint,
        "dimensions": case.dimensions,
        "profile": {
            "shared_by_group": shared,
            "groups": plan_groups,
            "compact_input": tree_metrics(compact),
            "gathered_step": tree_metrics(gathered),
        },
        "scan_output": tree_metrics(result),
        "primitives": histogram,
        "callbacks": [name for name in sorted(histogram) if "callback" in name],
        "work_item_unit": "environment_step",
        "timing": timing,
    }


def _validate_case_measurement(record: dict[str, Any]) -> None:
    timing = record["timing"]
    positive_metrics = (
        "lowering_seconds",
        "compile_seconds",
        "jit_seconds",
        "steady_seconds",
        "work_items_per_second",
    )
    if any(
        not math.isfinite(float(timing[name])) or float(timing[name]) <= 0.0
        for name in positive_metrics
    ):
        raise ValueError(f"Case {record['name']!r} has invalid timing metrics.")
    if record["callbacks"]:
        raise ValueError(f"Case {record['name']!r} contains a host callback.")
    dimensions = record["dimensions"]
    expected_work_items = dimensions["batch_size"] * dimensions["episode_length"]
    if record["work_item_unit"] != "environment_step":
        raise ValueError(f"Case {record['name']!r} has an unknown work-item unit.")
    if timing["work_items"] != expected_work_items:
        raise ValueError(f"Case {record['name']!r} work items must equal B * T.")
    if not math.isclose(
        timing["jit_seconds"],
        timing["lowering_seconds"] + timing["compile_seconds"],
        rel_tol=1e-9,
    ):
        raise ValueError(f"Case {record['name']!r} has inconsistent JIT time.")
    if not math.isclose(
        timing["work_items_per_second"],
        timing["work_items"] / timing["steady_seconds"],
        rel_tol=1e-9,
    ):
        raise ValueError(f"Case {record['name']!r} has inconsistent throughput.")
    if record["primitives"].get("scan") != 1:
        raise ValueError(f"Case {record['name']!r} must use one compiled scan.")
    if record["primitives"].get("gather", 0) < 1:
        raise ValueError(f"Case {record['name']!r} bypassed profile gathering.")
    if record["primitives"].get("scatter-add", 0) < 1:
        raise ValueError(f"Case {record['name']!r} bypassed device aggregation.")
    memory = timing["compiled_memory"]
    if any(type(value) is not int or value < 0 for value in memory.values()):
        raise ValueError(f"Case {record['name']!r} has invalid compiled memory.")


def _validate_allocator(allocator: dict[str, Any]) -> None:
    if allocator["status"] != "measured":
        return
    if (
        allocator["peak_bytes_in_use"] <= 0
        or allocator["peak_bytes_reserved"] < 0
        or allocator["bytes_limit"] <= 0
    ):
        raise ValueError("Measured JAX allocator metrics are invalid.")


def run(
    *,
    iterations: int,
    accelerator: str,
) -> dict[str, Any]:
    """Run all paired scaling endpoints and return one versioned JSON record."""
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be a positive integer.")
    expected_backend = {"cpu": "cpu", "cuda12": "gpu"}.get(accelerator)
    if expected_backend is None:
        raise ValueError("accelerator must be exactly 'cpu' or 'cuda12'.")
    environment = dict(os.environ)
    _validate_reference_environment(accelerator, environment)
    captured_environment = _captured_reference_environment(environment)
    devices = jax.devices()
    if len(devices) != 1 or devices[0].platform != expected_backend:
        raise ValueError(
            f"Scaling accelerator requires one {expected_backend!r} device."
        )
    source = _source_metadata()
    if expected_backend == "gpu" and source["dirty_worktree"]:
        raise ValueError("GPU scaling evidence requires a clean checkout.")
    lockfile = lockfile_record(ROOT)
    if lockfile["installed_deviations"]:
        raise ValueError("Scaling evidence requires the locked numerical runtime.")
    axis_pairs = validate_case_definitions(DEFAULT_CASES)
    measurements = [_measure_case(case, iterations) for case in DEFAULT_CASES]
    for measurement in measurements:
        _validate_case_measurement(measurement)
    accelerator_record, allocator = _jax_device_metrics(0)
    if accelerator_record["backend"] != expected_backend:
        raise ValueError(
            f"Scaling accelerator requires {expected_backend!r}, found "
            f"{accelerator_record['backend']!r}."
        )
    if expected_backend == "gpu" and allocator["status"] != "measured":
        raise ValueError("GPU scaling requires measured JAX allocator memory.")
    _validate_allocator(allocator)
    runtime = capture_runtime_provenance()
    if runtime["compile_environment"] != captured_environment:
        raise ValueError("Runtime provenance disagrees with the preflight environment.")
    devices = runtime["jax"]["devices"]
    if (
        len(devices) != 1
        or devices[0]["id"] != 0
        or devices[0]["process_index"] != 0
    ):
        raise ValueError("Scaling evidence requires exactly one local JAX device.")
    if runtime["jax"]["backend"] != accelerator_record["backend"]:
        raise ValueError("Runtime and allocator backends disagree.")
    accelerator_extra = ["--extra", "cuda12"] if expected_backend == "gpu" else []
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "measurement_inclusions": MEASUREMENT_INCLUSIONS,
        "source": source,
        "hardware": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "cpu": _cpu_model(),
            "jax": jax.__version__,
            "accelerator": accelerator_record,
        },
        "runtime": runtime,
        "lockfile": lockfile,
        "command": [
            "env",
            *_reproducibility_environment(),
            "uv",
            "run",
            "--locked",
            *accelerator_extra,
            "python",
            "-m",
            "benchmarks.architecture.hems_scaling",
            "--accelerator",
            "cuda12" if expected_backend == "gpu" else "cpu",
            "--iterations",
            str(iterations),
        ],
        "axis_pairs": axis_pairs,
        "cases": measurements,
        "allocator_memory": allocator,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accelerator", choices=("cpu", "cuda12"), required=True)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    rendered = json.dumps(
        run(iterations=args.iterations, accelerator=args.accelerator),
        indent=2,
    ) + "\n"
    if args.output is not None:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
