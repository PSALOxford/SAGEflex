import copy
import json
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).parents[3]
BENCHMARKS = ROOT / "benchmarks" / "architecture"
COMPONENT_RECORD = BENCHMARKS / "components" / "2026-08-01-phase3-gpu.json"
SCRIPT = BENCHMARKS / "continuous_performance.py"
WORKFLOW = ROOT / ".github" / "workflows" / "performance.yml"


def _record_pair():
    acceptance = json.loads(COMPONENT_RECORD.read_text(encoding="utf-8"))
    quick = copy.deepcopy(acceptance)
    scope = {
        "data_loading_in_timing": False,
        "compilation_in_steady_timing": False,
        "compilation_reported_separately": True,
        "training_in_timing": False,
        "evaluation_in_timing": False,
        "steady_timing": "compiled component execution only",
    }
    quick["measurement_inclusions"] = scope
    acceptance["measurement_inclusions"] = scope
    groups = {
        "agent": ["export_price", "import_price"],
        "demand": ["demand"],
        "heat_pump": ["outdoor_temp"],
        "solar": ["solar"],
    }
    for record in (quick, acceptance):
        dimensions = record["profile"]["dimensions"]
        dimensions["source_counts_by_group"] = {group: 1 for group in groups}
        dimensions["signals_by_group"] = groups
        dimensions["shared_by_group"] = {group: True for group in groups}
    quick["quick"] = True
    quick["state"]["batch_size"] = 2
    quick["state"]["rollout_steps"] = 2
    quick["state"]["batched_state"]["payload_bytes"] = (
        quick["state"]["unbatched_state"]["payload_bytes"] * 2
    )
    state_timing = quick["state"]["timing"]
    state_timing["work_items"] = 4
    state_timing["work_items_per_second"] = 4 / state_timing["steady_seconds"]
    quick["profile"]["dimensions"]["batch_size"] = 2
    quick["profile"]["dimensions"]["episode_length"] = 3
    quick["profile"]["compact"]["elements"] = 30
    quick["profile"]["compact"]["payload_bytes"] = 120
    for leaf in quick["profile"]["compact"]["leaves"]:
        leaf["shape"] = [2, 1, 3]
    quick["profile"]["host_to_device"]["bytes"] = 120
    quick["profile"]["expanded_targets"]["elements"] = 90
    quick["profile"]["expanded_targets"]["payload_bytes"] = 360
    for leaf in quick["profile"]["expanded_targets"]["leaves"]:
        leaf["shape"] = [2, 3, 3]
    profile_timing = quick["profile"]["timing"]
    profile_timing["work_items"] = 6
    profile_timing["work_items_per_second"] = (
        6 / profile_timing["steady_seconds"]
    )
    quick["profile"]["callbacks"] = []
    acceptance["profile"]["callbacks"] = []
    quick["backend"]["dimensions"]["batch_size"] = 2
    quick["backend"]["dimensions"]["episode_length"] = 3
    scan_timing = quick["backend"]["scan"]["timing"]
    scan_timing["work_items"] = 6
    scan_timing["work_items_per_second"] = 6 / scan_timing["steady_seconds"]
    quick["backend"]["matches_phase0_update_shape"] = False
    return quick, acceptance


def test_continuous_performance_summary_covers_time_throughput_and_memory():
    module = runpy.run_path(str(SCRIPT))
    summary = module["summarize"](*_record_pair())

    assert summary["schema_version"] == "sageflex-continuous-performance-0.1"
    assert summary["measurement_inclusions"]["training_in_timing"] is False
    assert summary["scaling"]["state_batch"] == [2, 256]
    assert summary["scaling"]["backend_batch"] == [2, 500]
    assert summary["scaling"]["backend_horizon"] == [3, 96]
    for size in ("quick", "acceptance"):
        for measurement in summary["measurements"][size].values():
            assert measurement["jit_seconds"] > 0
            assert measurement["work_items_per_second"] > 0
            assert all(
                value is not None
                for value in measurement["compiled_memory_bytes"].values()
            )


def test_continuous_performance_rejects_dirty_or_incomplete_evidence():
    module = runpy.run_path(str(SCRIPT))
    quick, acceptance = _record_pair()
    quick["source"]["dirty_worktree"] = True
    acceptance["source"]["dirty_worktree"] = True
    with pytest.raises(ValueError, match="clean checkout"):
        module["summarize"](quick, acceptance)

    quick, acceptance = _record_pair()
    quick["state"]["timing"]["compiled_memory"]["argument_bytes"] = None
    with pytest.raises(ValueError, match="compiled-memory analysis"):
        module["summarize"](quick, acceptance)


@pytest.mark.parametrize(
    "corruption",
    (
        "callback",
        "dtype",
        "shape",
        "all_shapes",
        "expanded_shape",
        "bytes",
        "transfer_count",
    ),
)
def test_continuous_performance_rejects_invalid_compact_profiles(corruption):
    module = runpy.run_path(str(SCRIPT))
    quick, acceptance = _record_pair()
    if corruption == "callback":
        quick["profile"]["callbacks"] = ["host_callback"]
    elif corruption == "dtype":
        quick["profile"]["compact"]["leaves"][0]["dtype"] = "float64"
    elif corruption == "shape":
        quick["profile"]["compact"]["leaves"][0]["shape"] = [2, 12, 3]
    elif corruption == "all_shapes":
        for leaf in quick["profile"]["compact"]["leaves"]:
            leaf["shape"] = [2, 12, 3]
        quick["profile"]["dimensions"]["source_counts_by_group"] = {
            group: 12 for group in quick["profile"]["dimensions"]["signals_by_group"]
        }
        quick["profile"]["compact"]["elements"] = 360
        quick["profile"]["compact"]["payload_bytes"] = 1440
        quick["profile"]["host_to_device"]["bytes"] = 1440
    elif corruption == "expanded_shape":
        quick["profile"]["expanded_targets"]["leaves"][0]["shape"] = [2, 3, 12]
    elif corruption == "transfer_count":
        quick["profile"]["host_to_device"]["count"] += 1
    else:
        quick["profile"]["compact"]["payload_bytes"] += 4

    with pytest.raises(ValueError, match="profile|Profile|Compact"):
        module["summarize"](quick, acceptance)


@pytest.mark.parametrize("dimension", ("batch_size", "episode_length"))
def test_continuous_performance_requires_larger_profile_workload(dimension):
    module = runpy.run_path(str(SCRIPT))
    quick, acceptance = _record_pair()
    acceptance["profile"]["dimensions"][dimension] = quick["profile"][
        "dimensions"
    ][dimension]

    with pytest.raises(ValueError, match="profile|Profile"):
        module["summarize"](quick, acceptance)


@pytest.mark.parametrize("dimension", ("batch_size", "episode_length"))
def test_continuous_performance_requires_larger_backend_workload(dimension):
    module = runpy.run_path(str(SCRIPT))
    quick, acceptance = _record_pair()
    quick["backend"]["dimensions"][dimension] = acceptance["backend"][
        "dimensions"
    ][dimension]

    with pytest.raises(ValueError, match="backend|Backend"):
        module["summarize"](quick, acceptance)


def test_performance_workflow_runs_on_changes_and_a_weekly_schedule():
    workflow = WORKFLOW.read_text(encoding="utf-8")

    assert "pull_request:" in workflow
    assert "schedule:" in workflow
    assert workflow.count("benchmarks.architecture.phase3_components") >= 6
    assert "--quick --iterations 10" in workflow
    assert "components-acceptance.json" in workflow
    assert "continuous_performance.py" in workflow
    assert "compare_performance.py" in workflow
    assert "hems_scaling" in workflow
    assert "--accelerator cpu --iterations 1" in workflow
    assert "path: base" in workflow
    assert "path: head" in workflow
    assert "benchmark_runtime.py runtime" in workflow
    assert "upload-artifact@" in workflow
    assert workflow.count("if: always()") == 3
