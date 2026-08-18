#!/usr/bin/env python3
"""Compare two repeated base/head Phase 3 component benchmark runs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import jsonschema


ROOT = Path(__file__).parents[2]
SCHEMA_PATH = ROOT / "benchmarks/architecture/phase3_components.schema.json"
THROUGHPUT_REGRESSION_RATIO = 0.75
MEMORY_REGRESSION_RATIO = 1.20
MEMORY_FIELDS = (
    "argument_bytes",
    "output_bytes",
    "temporary_bytes",
    "alias_bytes",
)
TIMING_PATHS = {
    "state": ("state", "timing"),
    "profile": ("profile", "timing"),
    "backend_scan": ("backend", "scan", "timing"),
}
HARDWARE_FIELDS = ("platform", "architecture", "backend", "accelerator")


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


def _shape(record: dict[str, Any]) -> dict[str, Any]:
    profile = record["profile"]["dimensions"]
    return {
        "state": {
            "batch_size": record["state"]["batch_size"],
            "rollout_steps": record["state"]["rollout_steps"],
            "work_items": record["state"]["timing"]["work_items"],
        },
        "profile": {
            "dimensions": {
                name: profile[name]
                for name in (
                    "batch_size",
                    "episode_length",
                    "num_agents",
                    "num_devices",
                    "targets_by_group",
                )
            },
            "work_items": record["profile"]["timing"]["work_items"],
        },
        "backend_scan": {
            "dimensions": record["backend"]["dimensions"],
            "work_items": record["backend"]["scan"]["timing"]["work_items"],
        },
    }


def _validate_records(
    base1: dict[str, Any],
    base2: dict[str, Any],
    head1: dict[str, Any],
    head2: dict[str, Any],
) -> None:
    records = (base1, base2, head1, head2)
    if any(record["quick"] is not False for record in records):
        raise ValueError("PR comparison requires acceptance-sized records.")
    if any(not record["backend"]["matches_phase0_update_shape"] for record in records):
        raise ValueError("PR comparison requires the full acceptance update shape.")
    if any(record["source"]["dirty_worktree"] for record in records):
        raise ValueError("PR performance evidence requires clean checkouts.")
    if base1["source"] != base2["source"]:
        raise ValueError("Base repeats must describe the same source checkout.")
    if head1["source"] != head2["source"]:
        raise ValueError("Head repeats must describe the same source checkout.")
    if base1["machine"] != base2["machine"]:
        raise ValueError("Base repeats must use the same runtime and hardware.")
    if head1["machine"] != head2["machine"]:
        raise ValueError("Head repeats must use the same runtime and hardware.")
    head_scope = head1.get("measurement_inclusions")
    if head_scope is None or head2.get("measurement_inclusions") != head_scope:
        raise ValueError("Head repeats must declare one measurement scope.")
    for record in (base1, base2):
        scope = record.get("measurement_inclusions")
        if scope is not None and scope != head_scope:
            raise ValueError("Base and head measurement scopes disagree.")
    hardware = {name: base1["machine"][name] for name in HARDWARE_FIELDS}
    if any(head1["machine"][name] != value for name, value in hardware.items()):
        raise ValueError("Base and head must run on the same hardware.")

    expected_shape = _shape(base1)
    if any(_shape(record) != expected_shape for record in records[1:]):
        raise ValueError("All repeats must use the same component workload shapes.")


def _effective_memory(timing: dict[str, Any]) -> int:
    memory = timing["compiled_memory"]
    if any(memory[field] is None for field in MEMORY_FIELDS):
        raise ValueError("Compiled-memory analysis is unavailable.")
    effective = (
        memory["argument_bytes"]
        + memory["output_bytes"]
        + memory["temporary_bytes"]
        - memory["alias_bytes"]
    )
    if effective < 0:
        raise ValueError("Effective compiled memory cannot be negative.")
    return effective


def _validate_timing(timing: dict[str, Any]) -> None:
    """Reject non-finite measurements before deriving comparison ratios."""
    nonnegative = ("lowering_seconds", "compile_seconds", "jit_seconds")
    positive = ("steady_seconds", "work_items", "work_items_per_second")
    if any(
        not math.isfinite(float(timing[name])) or float(timing[name]) < 0.0
        for name in nonnegative
    ):
        raise ValueError("Compilation timings must be finite and non-negative.")
    if any(
        not math.isfinite(float(timing[name])) or float(timing[name]) <= 0.0
        for name in positive
    ):
        raise ValueError("Steady timing and throughput must be finite and positive.")
    if not math.isclose(
        timing["jit_seconds"],
        timing["lowering_seconds"] + timing["compile_seconds"],
        rel_tol=1e-9,
    ):
        raise ValueError("JIT time must equal lowering plus compilation time.")
    if not math.isclose(
        timing["work_items_per_second"],
        timing["work_items"] / timing["steady_seconds"],
        rel_tol=1e-9,
    ):
        raise ValueError("Throughput must equal work items divided by steady time.")
    _effective_memory(timing)


def _status(ratios: list[float], regresses: Callable[[float], bool]) -> str:
    failures = [regresses(ratio) for ratio in ratios]
    if all(failures):
        return "regression"
    if any(failures):
        return "inconclusive"
    return "pass"


def _combined_status(statuses: list[str]) -> str:
    if "regression" in statuses:
        return "regression"
    if "inconclusive" in statuses:
        return "inconclusive"
    return "pass"


def _jit_ratio(head: float, base: float) -> float | None:
    return None if base == 0 else head / base


def _component_comparison(
    base_timings: list[dict[str, Any]],
    head_timings: list[dict[str, Any]],
) -> dict[str, Any]:
    for timing in (*base_timings, *head_timings):
        _validate_timing(timing)
    base_throughput = [timing["work_items_per_second"] for timing in base_timings]
    head_throughput = [timing["work_items_per_second"] for timing in head_timings]
    throughput_ratios = [
        head / base for base, head in zip(base_throughput, head_throughput, strict=True)
    ]
    throughput_status = _status(
        throughput_ratios,
        lambda ratio: ratio < THROUGHPUT_REGRESSION_RATIO,
    )

    base_memory = [_effective_memory(timing) for timing in base_timings]
    head_memory = [_effective_memory(timing) for timing in head_timings]
    if any(value == 0 for value in base_memory):
        raise ValueError("Base effective compiled memory must be positive.")
    memory_ratios = [
        head / base for base, head in zip(base_memory, head_memory, strict=True)
    ]
    memory_status = _status(
        memory_ratios,
        lambda ratio: ratio > MEMORY_REGRESSION_RATIO,
    )

    base_jit = [timing["jit_seconds"] for timing in base_timings]
    head_jit = [timing["jit_seconds"] for timing in head_timings]
    return {
        "status": _combined_status([throughput_status, memory_status]),
        "throughput": {
            "base_work_items_per_second": base_throughput,
            "head_work_items_per_second": head_throughput,
            "head_over_base": throughput_ratios,
            "status": throughput_status,
        },
        "effective_compiled_memory": {
            "base_bytes": base_memory,
            "head_bytes": head_memory,
            "head_over_base": memory_ratios,
            "status": memory_status,
        },
        "jit": {
            "base_seconds": base_jit,
            "head_seconds": head_jit,
            "head_over_base": [
                _jit_ratio(head, base)
                for base, head in zip(base_jit, head_jit, strict=True)
            ],
        },
    }


def compare(
    base1: dict[str, Any],
    base2: dict[str, Any],
    head1: dict[str, Any],
    head2: dict[str, Any],
) -> dict[str, Any]:
    """Compare paired repeats and return a machine-readable PR gate report."""
    _validate_records(base1, base2, head1, head2)
    bases = (base1, base2)
    heads = (head1, head2)
    components = {}
    for name, path in TIMING_PATHS.items():
        components[name] = _component_comparison(
            [_nested(record, path) for record in bases],
            [_nested(record, path) for record in heads],
        )

    status = _combined_status(
        [component["status"] for component in components.values()]
    )
    return {
        "schema_version": "sageflex-pr-performance-comparison-0.1",
        "status": status,
        "base_source": base1["source"],
        "head_source": head1["source"],
        "base_machine": base1["machine"],
        "head_machine": head1["machine"],
        "measurement_inclusions": head1["measurement_inclusions"],
        "workload_shape": _shape(base1),
        "thresholds": {
            "throughput_head_over_base_below": THROUGHPUT_REGRESSION_RATIO,
            "effective_memory_head_over_base_above": MEMORY_REGRESSION_RATIO,
            "required_regressing_repeats": 2,
        },
        "components": components,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base1", type=Path)
    parser.add_argument("base2", type=Path)
    parser.add_argument("head1", type=Path)
    parser.add_argument("head2", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = compare(
        _load_record(args.base1),
        _load_record(args.base2),
        _load_record(args.head1),
        _load_record(args.head2),
    )
    rendered = json.dumps(report, indent=2) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    if report["status"] == "regression":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
