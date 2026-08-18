#!/usr/bin/env python3
"""Validate paired component measurements and write a compact CI summary."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import jsonschema


ROOT = Path(__file__).parents[2]
SCHEMA_PATH = ROOT / "benchmarks/architecture/phase3_components.schema.json"
TIMING_PATHS = {
    "device state": ("state", "timing"),
    "profile gather": ("profile", "timing"),
    "network scan": ("backend", "scan", "timing"),
}
MEMORY_FIELDS = (
    "argument_bytes",
    "output_bytes",
    "temporary_bytes",
    "alias_bytes",
)


def _load_record(path: Path) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(
        schema,
        format_checker=validator_class.FORMAT_CHECKER,
    ).validate(record)
    return record


def _nested(record: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    value: Any = record
    for name in path:
        value = value[name]
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object at {'.'.join(path)}.")
    return value


def _timing_summary(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {}
    for label, path in TIMING_PATHS.items():
        timing = _nested(record, path)
        expected_jit = timing["lowering_seconds"] + timing["compile_seconds"]
        if not math.isclose(timing["jit_seconds"], expected_jit, rel_tol=1e-9):
            raise ValueError(f"{label} JIT time is internally inconsistent.")
        expected_throughput = timing["work_items"] / timing["steady_seconds"]
        if not math.isclose(
            timing["work_items_per_second"],
            expected_throughput,
            rel_tol=1e-9,
        ):
            raise ValueError(f"{label} throughput is internally inconsistent.")

        memory = timing["compiled_memory"]
        if any(memory[name] is None for name in MEMORY_FIELDS):
            raise ValueError(f"{label} compiled-memory analysis is unavailable.")
        result[label] = {
            "jit_seconds": timing["jit_seconds"],
            "steady_seconds": timing["steady_seconds"],
            "work_items": timing["work_items"],
            "work_items_per_second": timing["work_items_per_second"],
            "compiled_memory_bytes": {
                name: memory[name] for name in MEMORY_FIELDS
            },
        }
    return result


def _validate_float32_tree(
    tree: dict[str, Any],
    expected_shapes: dict[str, list[int]],
    *,
    label: str,
) -> None:
    leaves_by_path = {leaf["path"]: leaf for leaf in tree["leaves"]}
    if (
        len(leaves_by_path) != len(tree["leaves"])
        or set(leaves_by_path) != set(expected_shapes)
    ):
        raise ValueError(f"{label} leaves do not match the resolved groups.")
    for path, expected_shape in expected_shapes.items():
        leaf = leaves_by_path[path]
        if leaf["dtype"] != "float32" or leaf["shape"] != expected_shape:
            raise ValueError(f"{label} leaves have an invalid dtype or shape.")
    elements = sum(math.prod(shape) for shape in expected_shapes.values())
    if tree["leaf_count"] != len(tree["leaves"]):
        raise ValueError(f"{label} leaf count is inconsistent.")
    if tree["elements"] != elements or tree["payload_bytes"] != 4 * elements:
        raise ValueError(f"{label} element or byte count is inconsistent.")


def _validate_profile(record: dict[str, Any]) -> None:
    profile = record["profile"]
    if profile.get("callbacks") != []:
        raise ValueError("Profile-gather timing must be callback-free.")
    compact = profile["compact"]
    dimensions = profile["dimensions"]
    batch_size = dimensions["batch_size"]
    episode_length = dimensions["episode_length"]
    source_counts = dimensions["source_counts_by_group"]
    signals_by_group = dimensions["signals_by_group"]
    shared_by_group = dimensions["shared_by_group"]
    targets_by_group = dimensions["targets_by_group"]
    if not (
        set(source_counts)
        == set(signals_by_group)
        == set(shared_by_group)
        == set(targets_by_group)
    ):
        raise ValueError("Profile source, target, shared, and signal groups disagree.")
    expected_shapes = {}
    for group, signals in signals_by_group.items():
        source_count = source_counts[group]
        target_count = targets_by_group[group]
        shared = shared_by_group[group]
        if (
            type(source_count) is not int
            or source_count <= 0
            or type(target_count) is not int
            or target_count <= 0
            or type(shared) is not bool
            or not isinstance(signals, list)
            or not signals
            or any(not isinstance(signal, str) or not signal for signal in signals)
            or len(set(signals)) != len(signals)
        ):
            raise ValueError("Profile group metadata is invalid.")
        expected_source_count = 1 if shared else target_count
        if source_count != expected_source_count:
            raise ValueError("Compact source rows disagree with the shared contract.")
        for signal in signals:
            expected_shapes[f"['{group}']['{signal}']"] = [
                batch_size,
                source_count,
                episode_length,
            ]

    _validate_float32_tree(compact, expected_shapes, label="Compact profile")
    expanded_shapes = {
        f"['{group}']['{signal}']": [
            batch_size,
            episode_length,
            targets_by_group[group],
        ]
        for group, signals in signals_by_group.items()
        for signal in signals
    }
    _validate_float32_tree(
        profile["expanded_targets"],
        expanded_shapes,
        label="Expanded profile",
    )
    if profile["host_to_device"]["bytes"] != compact["payload_bytes"]:
        raise ValueError("Profile transfer bytes disagree with compact payload bytes.")
    if profile["host_to_device"]["count"] != compact["leaf_count"]:
        raise ValueError("Profile transfer count disagrees with compact leaf count.")


def summarize(
    quick: dict[str, Any],
    acceptance: dict[str, Any],
) -> dict[str, Any]:
    """Validate two real component sizes and return their measured costs."""
    if quick["quick"] is not True or acceptance["quick"] is not False:
        raise ValueError("Expected quick and acceptance-sized records in that order.")
    if quick["source"] != acceptance["source"]:
        raise ValueError("Performance records must describe the same source checkout.")
    if quick["source"]["dirty_worktree"]:
        raise ValueError("Continuous performance evidence requires a clean checkout.")
    if quick["machine"] != acceptance["machine"]:
        raise ValueError("Performance records must use the same runtime and hardware.")
    if quick["measurement_inclusions"] != acceptance["measurement_inclusions"]:
        raise ValueError("Performance records must use the same measurement scope.")

    quick_state = quick["state"]
    full_state = acceptance["state"]
    if full_state["batch_size"] <= quick_state["batch_size"]:
        raise ValueError("Acceptance state batch must be larger than the quick batch.")
    if full_state["rollout_steps"] <= quick_state["rollout_steps"]:
        raise ValueError("Acceptance rollout must be longer than the quick rollout.")
    quick_dimensions = quick["profile"]["dimensions"]
    full_dimensions = acceptance["profile"]["dimensions"]
    if full_dimensions["batch_size"] <= quick_dimensions["batch_size"]:
        raise ValueError("Acceptance profile batch must exceed the quick batch.")
    if full_dimensions["episode_length"] <= quick_dimensions["episode_length"]:
        raise ValueError("Acceptance profile horizon must exceed the quick horizon.")
    for field in (
        "source_counts_by_group",
        "signals_by_group",
        "shared_by_group",
        "targets_by_group",
    ):
        if quick_dimensions[field] != full_dimensions[field]:
            raise ValueError("Profile group structure must match across sizes.")
    for record in (quick, acceptance):
        state = record["state"]
        if state["timing"]["work_items"] != (
            state["batch_size"] * state["rollout_steps"]
        ):
            raise ValueError("State work items disagree with B * T.")
        expected_state_bytes = (
            state["unbatched_state"]["payload_bytes"] * state["batch_size"]
        )
        if state["batched_state"]["payload_bytes"] != expected_state_bytes:
            raise ValueError("Batched state bytes do not scale exactly with batch size.")
        if state["jaxpr"]["callbacks"]:
            raise ValueError("Device-state timing contains a host callback.")
        _validate_profile(record)
        dimensions = record["profile"]["dimensions"]
        if record["profile"]["timing"]["work_items"] != (
            dimensions["batch_size"] * dimensions["episode_length"]
        ):
            raise ValueError("Profile work items disagree with B * T.")
        if not record["profile"]["no_global_device_axis_padding"]:
            raise ValueError("Profile timing reintroduced global device-axis padding.")
        if record["backend"]["scan"]["callbacks"]:
            raise ValueError("Network-scan timing contains a host callback.")
    quick_profile = quick["profile"]["compact"]
    full_profile = acceptance["profile"]["compact"]
    quick_area = quick_dimensions["batch_size"] * quick_dimensions["episode_length"]
    full_area = full_dimensions["batch_size"] * full_dimensions["episode_length"]
    if full_profile["payload_bytes"] * quick_area != (
        quick_profile["payload_bytes"] * full_area
    ):
        raise ValueError("Compact profile bytes must scale exactly with B * T.")
    if not acceptance["backend"]["matches_phase0_update_shape"]:
        raise ValueError("Acceptance record does not use the full HEMS update shape.")
    if quick["backend"]["matches_phase0_update_shape"]:
        raise ValueError("Quick backend record must use the reduced workload shape.")
    quick_backend = quick["backend"]["dimensions"]
    full_backend = acceptance["backend"]["dimensions"]
    if full_backend["num_meters"] != quick_backend["num_meters"]:
        raise ValueError("Backend sizes must use the same meter count.")
    for dimension in ("batch_size", "episode_length"):
        if full_backend[dimension] <= quick_backend[dimension]:
            raise ValueError(f"Acceptance backend {dimension} must be larger.")
    for record in (quick, acceptance):
        dimensions = record["backend"]["dimensions"]
        if record["backend"]["scan"]["timing"]["work_items"] != (
            dimensions["batch_size"] * dimensions["episode_length"]
        ):
            raise ValueError("Backend work items disagree with B * T.")

    return {
        "schema_version": "sageflex-continuous-performance-0.1",
        "source": quick["source"],
        "machine": quick["machine"],
        "measurement_inclusions": quick["measurement_inclusions"],
        "measurements": {
            "quick": _timing_summary(quick),
            "acceptance": _timing_summary(acceptance),
        },
        "scaling": {
            "state_batch": [
                quick_state["batch_size"],
                full_state["batch_size"],
            ],
            "state_payload_bytes": [
                quick_state["batched_state"]["payload_bytes"],
                full_state["batched_state"]["payload_bytes"],
            ],
            "profile_batch": [
                quick["profile"]["dimensions"]["batch_size"],
                acceptance["profile"]["dimensions"]["batch_size"],
            ],
            "profile_horizon": [
                quick["profile"]["dimensions"]["episode_length"],
                acceptance["profile"]["dimensions"]["episode_length"],
            ],
            "profile_payload_bytes": [
                quick["profile"]["compact"]["payload_bytes"],
                acceptance["profile"]["compact"]["payload_bytes"],
            ],
            "backend_batch": [
                quick_backend["batch_size"],
                full_backend["batch_size"],
            ],
            "backend_horizon": [
                quick_backend["episode_length"],
                full_backend["episode_length"],
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quick", type=Path)
    parser.add_argument("acceptance", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    summary = summarize(_load_record(args.quick), _load_record(args.acceptance))
    rendered = json.dumps(summary, indent=2) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
