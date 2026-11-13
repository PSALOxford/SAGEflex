#!/usr/bin/env python3
"""Benchmark the state, profile, and HEMS-backend parts of Phase 3.

These component measurements explain architectural costs.  They do not replace
the clean-clone end-to-end HEMS benchmark in ``benchmark_runtime.py``.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np

from . import state_layout_spike as state_spike
from .benchmark_runtime import (
    _jax_device_metrics,
    _peak_rss_kib,
    _reproducibility_environment,
    _source_metadata,
)
from sageflex import build_experiment, load_config
from sageflex.algorithms.tools.rollout import slice_episode_step
from sageflex.data.profile_manifest import (
    parse_profile_config,
    resolve_config_data_path,
)
from sageflex.data.profile_schema import resolve_profile_plan
from sageflex.envs.device_catalog import build_profile_requirements
from sageflex.envs.networks import CopperPlateNetwork
from sageflex.envs.tools.construction import (
    require_environment_class,
    resolve_environment_profile_specs,
)
from sageflex.envs.tools.env_runtime import gather_profile_values


ROOT = Path(__file__).parents[2]
PHASE2_CONTRACT = ROOT / "benchmarks/architecture/contracts/phase2_shape_signatures.json"
PHASE0_BASELINE = ROOT / "benchmarks/architecture/baselines/2026-07-31-current.json"
HEMS_CONFIG = ROOT / "conf/hems/ippo.py"

FULL_SIZES = {
    "state_batch": 256,
    "state_steps": 32,
    "profile_batch": 500,
    "profile_steps": 96,
}
QUICK_SIZES = {
    "state_batch": 2,
    "state_steps": 2,
    "profile_batch": 2,
    "profile_steps": 3,
    "network_batch": 2,
    "network_steps": 3,
}
MEASUREMENT_INCLUSIONS = {
    "data_loading_in_timing": False,
    "compilation_in_steady_timing": False,
    "compilation_reported_separately": True,
    "training_in_timing": False,
    "evaluation_in_timing": False,
    "steady_timing": "compiled component execution only",
}


def tree_metrics(tree: Any) -> dict[str, Any]:
    """Return exact logical bytes plus dtype/shape for every PyTree leaf."""
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    leaves = []
    elements = 0
    payload_bytes = 0
    for path, value in path_leaves:
        array = np.asarray(value)
        elements += int(array.size)
        payload_bytes += int(array.nbytes)
        leaves.append(
            {
                "path": jax.tree_util.keystr(path),
                "shape": list(array.shape),
                "dtype": array.dtype.name,
            }
        )
    return {
        "leaf_count": len(leaves),
        "elements": elements,
        "payload_bytes": payload_bytes,
        "leaves": leaves,
    }


def block(tree: Any) -> Any:
    return jax.tree.map(
        lambda value: value.block_until_ready()
        if hasattr(value, "block_until_ready")
        else value,
        tree,
    )


def put(tree: Any) -> tuple[Any, dict[str, Any]]:
    """Perform one explicit host-to-device transfer and account for its leaves."""
    host_tree = jax.tree.map(np.asarray, tree)
    host = tree_metrics(host_tree)
    start = time.perf_counter()
    device_tree = block(jax.device_put(host_tree))
    return device_tree, {
        "count": host["leaf_count"],
        "bytes": host["payload_bytes"],
        "seconds": time.perf_counter() - start,
    }


def compile_and_time(
    function: Callable[..., Any],
    arguments: tuple[Any, ...],
    *,
    iterations: int,
    work_items: int,
) -> tuple[Any, dict[str, Any]]:
    """Compile once, warm up once, then time device-resident executions."""
    start = time.perf_counter()
    lowered = jax.jit(function).lower(*arguments)
    lowering_seconds = time.perf_counter() - start
    start = time.perf_counter()
    executable = lowered.compile()
    compile_seconds = time.perf_counter() - start

    result = block(executable(*arguments))
    start = time.perf_counter()
    for _ in range(iterations):
        result = executable(*arguments)
    result = block(result)
    steady_seconds = (time.perf_counter() - start) / iterations

    memory = executable.memory_analysis()
    memory_fields = {
        "argument_bytes": memory.argument_size_in_bytes,
        "output_bytes": memory.output_size_in_bytes,
        "temporary_bytes": memory.temp_size_in_bytes,
        "alias_bytes": memory.alias_size_in_bytes,
    }
    return result, {
        "lowering_seconds": lowering_seconds,
        "compile_seconds": compile_seconds,
        "jit_seconds": lowering_seconds + compile_seconds,
        "steady_seconds": steady_seconds,
        "iterations": iterations,
        "work_items": work_items,
        "work_items_per_second": work_items / steady_seconds,
        "compiled_memory": {
            name: None if value is None else int(value)
            for name, value in memory_fields.items()
        },
    }


def primitives(function: Callable[..., Any], *arguments: Any) -> dict[str, int]:
    histogram = state_spike._primitive_histogram(
        jax.make_jaxpr(function)(*arguments)
    )
    return dict(sorted(histogram.items()))


def phase2_state_bytes(num_agents: int, num_devices: int) -> dict[str, Any]:
    """Project the frozen Phase 2 layout onto the current A and D dimensions."""
    state = json.loads(PHASE2_CONTRACT.read_text())["cases"]["two_node_hems"][
        "state"
    ]
    device_fields = state["device_float32_fields"]
    agent_fields = state["agent_float32_fields"]
    scalar_fields = state["scalar_int_fields"] + state["scalar_float32_fields"]
    return {
        "contract": str(PHASE2_CONTRACT.relative_to(ROOT)),
        "projected_num_agents": num_agents,
        "projected_num_devices": num_devices,
        "leaf_count": len(device_fields) + len(agent_fields) + len(scalar_fields),
        "payload_bytes": 4
        * (
            len(device_fields) * num_devices
            + len(agent_fields) * num_agents
            + len(scalar_fields)
        ),
        # demand, solar, outdoor_temp used D rows; two tariffs used A rows.
        "profile_payload_bytes": 4 * (3 * num_devices + 2 * num_agents),
    }


def hems_fixture() -> dict[str, Any]:
    """Build one real HEMS reset plus its compact batch and resolved plan."""
    config = load_config(str(HEMS_CONFIG))
    environment_class = require_environment_class(config)
    agent_spec, device_specs = resolve_environment_profile_specs(
        config,
        environment_class,
    )
    start = time.perf_counter()
    requirements = build_profile_requirements(
        config.agent_configs,
        device_specs,
        agent_spec,
    )
    requirement_seconds = time.perf_counter() - start
    profile_assignments = deepcopy(config.profile_assignments)
    profile_assignments["path"] = str(
        resolve_config_data_path(
            config.data_path,
            config_path=config.config_source_path,
        )
    )
    _, assignment_by_group, assignment_seed = parse_profile_config(
        profile_assignments,
        requirements,
    )
    with build_experiment(
        config,
        purpose="training",
    ) as runtime:
        provider = runtime.episode_provider
        env = runtime.environment
        episode_batch = jax.tree.map(np.asarray, next(iter(provider)))
        initial_steps = slice_episode_step(episode_batch, 0)
        first_step = jax.tree.map(lambda values: values[0], initial_steps)
        state, _ = env.reset(jax.random.PRNGKey(0), first_step)
        state = block(state)
        source_ids = {
            group.group: group.source_ids for group in provider.profile_plan.groups
        }
        shared_by_group = {
            group_name: mode == "shared"
            for group_name, mode in assignment_by_group.items()
        }
        start = time.perf_counter()
        plan = resolve_profile_plan(
            requirements,
            source_ids_by_group=source_ids,
            assignment_by_group=assignment_by_group,
            assignment_seed=assignment_seed,
        )
        resolve_seconds = time.perf_counter() - start
        return {
            "state": state,
            "episode_batch": episode_batch,
            "profile_plan": plan,
            "shared_by_group": shared_by_group,
            "requirement_seconds": requirement_seconds,
            "resolve_seconds": resolve_seconds,
            "num_agents": int(env.num_agents),
            "num_devices": int(env.num_devices),
        }


def measure_state(
    sizes: dict[str, Any], iterations: int, fixture: dict[str, Any]
) -> dict[str, Any]:
    """Measure the accepted full frozen exact-size state-tree spike."""
    candidate = "frozen_tree"
    state = state_spike.build_candidate_state(candidate)
    actions = state_spike.initial_actions()
    batched_state = state_spike._batched_tree(state, sizes["state_batch"])
    batched_actions = state_spike._batched_tree(actions, sizes["state_batch"])
    (device_state, device_actions), transfer = put(
        (batched_state, batched_actions)
    )
    rollout = state_spike.build_batched_rollout(
        candidate, sizes["state_steps"]
    )
    _, timing = compile_and_time(
        rollout,
        (device_state, device_actions),
        iterations=iterations,
        work_items=sizes["state_batch"] * sizes["state_steps"],
    )
    histogram = primitives(rollout, device_state, device_actions)
    production = fixture["state"]
    group_shapes = {}
    exact = True
    for group in fixture["profile_plan"].groups:
        expected = [len(group.requirement.targets)]
        actual = {
            signal: list(
                np.asarray(production.profile_values[group.group][signal]).shape
            )
            for signal in group.signal_names
        }
        group_shapes[group.group] = {"expected": expected, "actual": actual}
        exact &= all(shape == expected for shape in actual.values())
    current = tree_metrics(production)
    profile = tree_metrics(production.profile_values)
    _, production_transfer = put(production)
    phase2 = phase2_state_bytes(fixture["num_agents"], fixture["num_devices"])
    return {
        "candidate": candidate,
        "batch_size": sizes["state_batch"],
        "rollout_steps": sizes["state_steps"],
        "unbatched_state": tree_metrics(state),
        "batched_state": tree_metrics(batched_state),
        "batched_actions": tree_metrics(batched_actions),
        "host_to_device": transfer,
        "transfer_scope": "batched_state_and_actions",
        "timing": timing,
        "jaxpr": {
            "equations": sum(histogram.values()),
            "gather": histogram.get("gather", 0),
            "scatter": histogram.get("scatter", 0),
            "callbacks": [name for name in histogram if "callback" in name],
        },
        "production_state": {
            "config": str(HEMS_CONFIG.relative_to(ROOT)),
            "state_type": type(production).__name__,
            "field_names": [field.name for field in fields(type(production))],
            "num_agents": fixture["num_agents"],
            "num_devices": fixture["num_devices"],
            "phase2_reference": phase2,
            "current": current,
            "host_to_device": production_transfer,
            "profile_values": profile,
            "profile_group_shapes": group_shapes,
            "no_global_device_axis_padding": bool(exact),
            "profile_bytes_saved_from_phase2": (
                phase2["profile_payload_bytes"] - profile["payload_bytes"]
            ),
        },
    }


def measure_profile(
    sizes: dict[str, Any], iterations: int, fixture: dict[str, Any]
) -> dict[str, Any]:
    """Measure plan resolution and the production exact-size gather function."""
    plan = fixture["profile_plan"]
    B, T = sizes["profile_batch"], sizes["profile_steps"]
    # Provider-shaped leaves are float32 (B, P_group, T), never (B, D, T).
    compact = jax.tree.map(
        lambda values: np.broadcast_to(values[:1, :, :T], (B, *values.shape[1:2], T)).copy(),
        fixture["episode_batch"],
    )
    device_compact, transfer = put(compact)

    def gather_batch(batch: Any) -> Any:
        step_major = jax.tree.map(lambda values: values.swapaxes(1, 2), batch)

        def gather_one(step: Any) -> Any:
            return gather_profile_values(step, plan)

        return jax.vmap(jax.vmap(gather_one))(step_major)

    histogram = primitives(gather_batch, device_compact)
    expanded, timing = compile_and_time(
        gather_batch,
        (device_compact,),
        iterations=iterations,
        work_items=B * T,
    )
    exact_shapes = {}
    exact = True
    for group in plan.groups:
        expected = [
            B,
            T,
            len(group.requirement.targets),
        ]
        actual = {
            signal: list(np.asarray(expanded[group.group][signal]).shape)
            for signal in group.signal_names
        }
        exact_shapes[group.group] = {"expected": expected, "actual": actual}
        exact &= all(shape == expected for shape in actual.values())

    plan_arrays = tuple(
        (group.target_indices, group.owner_indices, group.source_rows, group.scales)
        for group in plan.groups
    )
    compact_metrics = tree_metrics(compact)
    target_metrics = tree_metrics(expanded)
    A, D = fixture["num_agents"], fixture["num_devices"]
    num_agent_signals = len(plan.group("agent").signal_names)
    num_device_signals = sum(
        len(group.signal_names) for group in plan.groups if group.group != "agent"
    )
    d_padded_bytes = B * T * 4 * (
        num_agent_signals * A + num_device_signals * D
    )
    return {
        "dimensions": {
            "batch_size": B,
            "episode_length": T,
            "num_agents": A,
            "num_devices": D,
            "source_counts_by_group": {
                group.group: len(group.source_ids) for group in plan.groups
            },
            "signals_by_group": {
                group.group: list(group.signal_names) for group in plan.groups
            },
            "shared_by_group": fixture["shared_by_group"],
            "targets_by_group": {
                group.group: len(group.requirement.targets) for group in plan.groups
            },
        },
        "requirement_build_seconds": fixture["requirement_seconds"],
        "resolve_seconds": fixture["resolve_seconds"],
        "resolved_plan": tree_metrics(plan_arrays),
        "plan_delivery": "compile_time_constants_not_dynamic_transfers",
        "compact": compact_metrics,
        "expanded_targets": target_metrics,
        "expansion_scope": "standalone_materialized_targets",
        "host_to_device": transfer,
        "timing": timing,
        "callbacks": [name for name in histogram if "callback" in name],
        "expanded_values_per_second": (
            target_metrics["elements"] / timing["steady_seconds"]
        ),
        "exact_target_shapes": exact_shapes,
        "no_global_device_axis_padding": bool(exact),
        "actual_d_padding_bytes": 0,
        "hypothetical_d_padded_bytes": d_padded_bytes,
        "d_padding_bytes_avoided": d_padded_bytes
        - target_metrics["payload_bytes"],
    }


def phase0_reference() -> dict[str, Any]:
    baseline = json.loads(PHASE0_BASELINE.read_text())
    record = next(
        item
        for item in baseline["records"]
        if item.get("label") == "GPU HEMS IPPO, 500 updates"
    )
    metrics = record["metrics"]
    return {
        "path": str(PHASE0_BASELINE.relative_to(ROOT)),
        "source_commit": record["source"]["commit"],
        "batch_size": metrics["episodes_per_batch"],
        "episode_length": metrics["episode_steps_per_update"],
        "num_meters": metrics["logical_agents"],
        "environment_steps_per_update": metrics["environment_steps_per_update"],
        "jit_seconds": metrics["jit_seconds"],
        "steady_seconds": metrics["steady_state_seconds"],
        "environment_steps_per_second": metrics[
            "environment_steps_per_second"
        ],
        "peak_device_bytes": metrics["gpu_memory"]["peak_bytes_in_use"],
    }


def measure_network(sizes: dict[str, Any], iterations: int) -> dict[str, Any]:
    """Measure CopperPlateNetwork once and over one vmapped HEMS episode."""
    reference = phase0_reference()
    B, T, A = (
        sizes.get("network_batch", reference["batch_size"]),
        sizes.get("network_steps", reference["episode_length"]),
        reference["num_meters"],
    )
    network = CopperPlateNetwork.create(
        num_meters=A,
        substation_import_limit_kW=15.0,
        substation_export_limit_kW=15.0,
    )
    state = network.initial_solver_state()
    p = np.linspace(-1.0, 2.0, A, dtype=np.float32)
    q = np.linspace(-0.2, 0.4, A, dtype=np.float32)
    (device_state, device_p, device_q), step_transfer = put((state, p, q))

    def step(network_state: Any, p_kW: Any, q_kVAr: Any) -> Any:
        return network.solve_pf(p_kW, q_kVAr, solver_state=network_state)

    step_output, step_timing = compile_and_time(
        step,
        (device_state, device_p, device_q),
        iterations=iterations,
        work_items=1,
    )
    step_primitives = primitives(step, device_state, device_p, device_q)

    shape = (T, B, A)  # float32 (time, environment batch, logical meter)
    p_scan = np.linspace(-2.0, 3.0, int(np.prod(shape)), dtype=np.float32).reshape(
        shape
    )
    q_scan = (0.1 * p_scan).astype(np.float32)
    (device_p_scan, device_q_scan), scan_transfer = put((p_scan, q_scan))

    def scan(p_kW: Any, q_kVAr: Any) -> Any:
        def scan_step(_: tuple, injections: tuple[Any, Any]) -> tuple[Any, Any]:
            p_t, q_t = injections  # each float32 (B, A)

            def solve(p_row: Any, q_row: Any) -> tuple[Any, ...]:
                result = network.solve_pf(p_row, q_row, solver_state=state)
                return (
                    result.substation_p_kW,
                    result.substation_q_kVAr,
                    result.status.converged,
                    result.status.residual,
                    result.status.iterations,
                )

            return (), jax.vmap(solve)(p_t, q_t)

        return jax.lax.scan(scan_step, (), (p_kW, q_kVAr))[1]

    scan_output, scan_timing = compile_and_time(
        scan,
        (device_p_scan, device_q_scan),
        iterations=iterations,
        work_items=B * T,
    )
    scan_primitives = primitives(scan, device_p_scan, device_q_scan)
    return {
        "dimensions": {"batch_size": B, "episode_length": T, "num_meters": A},
        "step": {
            "input": tree_metrics((p, q)),
            "output": tree_metrics(step_output),
            "state": tree_metrics(state),
            "host_to_device": step_transfer,
            "timing": step_timing,
            "callbacks": [name for name in step_primitives if "callback" in name],
        },
        "scan": {
            "input": tree_metrics((p_scan, q_scan)),
            "output": tree_metrics(scan_output),
            "host_to_device": scan_transfer,
            "timing": scan_timing,
            "meter_injections_per_second": B
            * T
            * A
            / scan_timing["steady_seconds"],
            "callbacks": [name for name in scan_primitives if "callback" in name],
        },
        "phase0_full_workload_reference": reference,
        "matches_phase0_update_shape": (
            (B, T, A)
            == (
                reference["batch_size"],
                reference["episode_length"],
                reference["num_meters"],
            )
        ),
    }


def run(*, quick: bool, iterations: int) -> dict[str, Any]:
    """Run all three cases; ``quick`` changes sizes, never metric definitions."""
    if iterations <= 0:
        raise ValueError("iterations must be positive.")
    sizes = QUICK_SIZES if quick else FULL_SIZES
    fixture = hems_fixture()
    state = measure_state(sizes, iterations, fixture)
    profile = measure_profile(sizes, iterations, fixture)
    network = measure_network(sizes, iterations)
    accelerator, allocator = _jax_device_metrics(0)
    return {
        "schema_version": "sageflex-phase3-components-0.1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "measurement_scope": "component_benchmark_not_full_training",
        "measurement_inclusions": MEASUREMENT_INCLUSIONS,
        "source": _source_metadata(),
        "machine": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "jax": jax.__version__,
            "backend": accelerator["backend"],
            "accelerator": accelerator["name"],
        },
        "command": [
            "env",
            *_reproducibility_environment(),
            "uv",
            "run",
            "python",
            "-m",
            "benchmarks.architecture.phase3_components",
            *sys.argv[1:],
        ],
        "quick": quick,
        "state": state,
        "profile": profile,
        # Retained as the immutable phase-3 artifact schema field.
        "backend": network,
        "process_peak_rss_kib": _peak_rss_kib(),
        "allocator_memory": allocator,
        "full_runtime_acceptance": {
            "measured_here": False,
            "required_command": (
                "benchmark_runtime.py runtime conf/hems/ippo.py"
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rendered = json.dumps(run(quick=args.quick, iterations=args.iterations), indent=2)
    if args.output is not None:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
