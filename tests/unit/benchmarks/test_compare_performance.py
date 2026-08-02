import copy
import json
import math
from pathlib import Path
import runpy
import sys

import pytest


ROOT = Path(__file__).parents[3]
BENCHMARKS = ROOT / "benchmarks" / "architecture"
COMPONENT_RECORD = BENCHMARKS / "components" / "2026-08-01-phase3-gpu.json"
SCRIPT = BENCHMARKS / "compare_performance.py"


def _records():
    record = json.loads(COMPONENT_RECORD.read_text(encoding="utf-8"))
    base1, base2, head1, head2 = (copy.deepcopy(record) for _ in range(4))
    scope = {
        "data_loading_in_timing": False,
        "compilation_in_steady_timing": False,
        "compilation_reported_separately": True,
        "training_in_timing": False,
        "evaluation_in_timing": False,
        "steady_timing": "compiled component execution only",
    }
    for result in (base1, base2, head1, head2):
        result["measurement_inclusions"] = scope
    head1["source"]["commit"] = "1" * 40
    head2["source"]["commit"] = "1" * 40
    return base1, base2, head1, head2


def _set_throughput(record, ratio):
    for path in (
        ("state", "timing"),
        ("profile", "timing"),
        ("backend", "scan", "timing"),
    ):
        value = record
        for name in path:
            value = value[name]
        value["work_items_per_second"] *= ratio
        value["steady_seconds"] = (
            value["work_items"] / value["work_items_per_second"]
        )


def _set_memory(record, *, alias_bytes):
    for path in (
        ("state", "timing"),
        ("profile", "timing"),
        ("backend", "scan", "timing"),
    ):
        value = record
        for name in path:
            value = value[name]
        memory = value["compiled_memory"]
        memory["argument_bytes"] = 100
        memory["output_bytes"] = 100
        memory["temporary_bytes"] = 100
        memory["alias_bytes"] = alias_bytes


def test_two_30_percent_throughput_drops_are_a_regression():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    _set_throughput(head1, 0.70)
    _set_throughput(head2, 0.70)

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "regression"
    assert all(
        component["throughput"]["status"] == "regression"
        for component in report["components"].values()
    )


def test_two_24_percent_throughput_drops_pass():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    _set_throughput(head1, 0.76)
    _set_throughput(head2, 0.76)

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "pass"


def test_one_throughput_failure_is_inconclusive():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    _set_throughput(head1, 0.70)
    _set_throughput(head2, 0.76)

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "inconclusive"
    assert report["components"]["backend_scan"]["status"] == "inconclusive"


def test_two_21_percent_effective_memory_increases_are_a_regression():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    _set_memory(base1, alias_bytes=100)
    _set_memory(base2, alias_bytes=100)
    _set_memory(head1, alias_bytes=58)
    _set_memory(head2, alias_bytes=58)

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "regression"
    assert all(
        component["effective_compiled_memory"]["status"] == "regression"
        for component in report["components"].values()
    )
    assert report["components"]["state"]["effective_compiled_memory"][
        "head_over_base"
    ] == [1.21, 1.21]


def test_jit_changes_are_reported_but_do_not_gate():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    for record in (head1, head2):
        for path in (
            ("state", "timing"),
            ("profile", "timing"),
            ("backend", "scan", "timing"),
        ):
            value = record
            for name in path:
                value = value[name]
            value["jit_seconds"] *= 10
            value["compile_seconds"] = (
                value["jit_seconds"] - value["lowering_seconds"]
            )

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "pass"
    assert report["components"]["state"]["jit"]["head_over_base"] == [10, 10]
    assert "status" not in report["components"]["state"]["jit"]


def test_dependency_update_is_compared_on_the_same_hardware():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    head1["machine"]["jax"] = "next-version"
    head2["machine"]["jax"] = "next-version"

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "pass"
    assert report["base_machine"]["jax"] != report["head_machine"]["jax"]
    assert report["measurement_inclusions"]["evaluation_in_timing"] is False


def test_new_profile_metadata_does_not_change_the_workload_shape():
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    for record in (head1, head2):
        dimensions = record["profile"]["dimensions"]
        dimensions["source_counts_by_group"] = {"agent": 1}
        dimensions["signals_by_group"] = {"agent": ["import_price"]}
        dimensions["shared_by_group"] = {"agent": True}

    report = module["compare"](base1, base2, head1, head2)

    assert report["status"] == "pass"


@pytest.mark.parametrize("invalid", (math.nan, math.inf, -1.0, 0.0))
def test_comparison_rejects_invalid_throughput(invalid):
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    head1["state"]["timing"]["work_items_per_second"] = invalid

    with pytest.raises(ValueError):
        module["compare"](base1, base2, head1, head2)


@pytest.mark.parametrize("invalid", ["dirty", "shape", "hardware"])
def test_comparison_rejects_incomparable_evidence(invalid):
    module = runpy.run_path(str(SCRIPT))
    base1, base2, head1, head2 = _records()
    if invalid == "dirty":
        head2["source"]["dirty_worktree"] = True
    elif invalid == "shape":
        head2["state"]["batch_size"] += 1
    else:
        head2["machine"]["accelerator"] = "different accelerator"

    with pytest.raises(ValueError):
        module["compare"](base1, base2, head1, head2)


def test_cli_writes_regression_report_before_failing(tmp_path, monkeypatch):
    paths = []
    base1, base2, head1, head2 = _records()
    _set_throughput(head1, 0.70)
    _set_throughput(head2, 0.70)
    for index, record in enumerate((base1, base2, head1, head2)):
        path = tmp_path / f"record-{index}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), *(str(path) for path in paths), "--output", str(output)],
    )

    with pytest.raises(SystemExit, match="1"):
        runpy.run_path(str(SCRIPT), run_name="__main__")

    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "regression"


def test_cli_writes_inconclusive_report_without_failing(tmp_path, monkeypatch):
    paths = []
    base1, base2, head1, head2 = _records()
    _set_throughput(head1, 0.70)
    _set_throughput(head2, 0.76)
    for index, record in enumerate((base1, base2, head1, head2)):
        path = tmp_path / f"record-{index}.json"
        path.write_text(json.dumps(record), encoding="utf-8")
        paths.append(path)
    output = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(SCRIPT), *(str(path) for path in paths), "--output", str(output)],
    )

    runpy.run_path(str(SCRIPT), run_name="__main__")

    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "inconclusive"
