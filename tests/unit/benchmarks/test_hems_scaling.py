import copy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(ROOT))
sys.modules.pop("benchmarks", None)

from benchmarks.architecture.hems_scaling import (
    DEFAULT_CASES,
    ScalingCase,
    _validate_allocator,
    _validate_case_measurement,
    validate_case_definitions,
)

SMALL_CASES = (
    ScalingCase("agents_1", "agents", "low", 1, 4, 2, 2),
    ScalingCase("agents_2", "agents", "high", 2, 4, 2, 2),
    ScalingCase("devices_2", "devices", "low", 1, 2, 2, 2),
    ScalingCase("devices_4", "devices", "high", 1, 4, 2, 2),
    ScalingCase("batch_1", "batch", "low", 1, 4, 1, 2),
    ScalingCase("batch_2", "batch", "high", 1, 4, 2, 2),
)


@pytest.fixture(scope="module")
def scaling_record():
    script = (
        "import json; "
        "from benchmarks.architecture.hems_scaling import run; "
        "print(json.dumps(run(iterations=1, accelerator='cpu')))"
    )
    environment = {
        **os.environ,
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "JAX_PLATFORMS": "cpu",
    }
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_default_cases_match_the_requested_endpoints():
    pairs = validate_case_definitions(DEFAULT_CASES)

    assert pairs["agents"] == {
        "case_names": ["agents_1", "agents_8"],
        "changed_dimension": "num_agents",
        "values": [1, 8],
        "fixed_dimensions": {
            "num_devices": 32,
            "batch_size": 16,
            "episode_length": 32,
        },
    }
    assert pairs["devices"]["values"] == [4, 32]
    assert pairs["devices"]["fixed_dimensions"]["num_agents"] == 1
    assert pairs["devices"]["fixed_dimensions"]["batch_size"] == 16
    assert pairs["batch"]["values"] == [1, 64]
    assert pairs["batch"]["fixed_dimensions"]["num_agents"] == 1
    assert pairs["batch"]["fixed_dimensions"]["num_devices"] == 32


def test_case_validation_rejects_changes_to_a_second_axis():
    invalid = list(SMALL_CASES)
    invalid[1] = ScalingCase("agents_2", "agents", "high", 2, 4, 3, 2)

    with pytest.raises(ValueError, match="change only"):
        validate_case_definitions(tuple(invalid))


@pytest.mark.parametrize("value", (32.0, True))
def test_case_dimensions_require_exact_integers(value):
    with pytest.raises(ValueError, match="positive integer"):
        ScalingCase("invalid", "batch", "low", 1, 4, 2, value)


def test_small_cpu_record_has_versioned_metadata_and_axis_pairs(scaling_record):
    assert scaling_record["schema_version"] == "sageflex-hems-scaling-0.1"
    assert set(scaling_record) == {
        "schema_version",
        "generated_at",
        "measurement_inclusions",
        "source",
        "hardware",
        "runtime",
        "lockfile",
        "command",
        "axis_pairs",
        "cases",
        "allocator_memory",
    }
    assert scaling_record["hardware"]["accelerator"]["backend"] == "cpu"
    assert scaling_record["hardware"]["cpu"]
    assert scaling_record["lockfile"]["path"] == "uv.lock"
    assert scaling_record["lockfile"]["installed_deviations"] == {}
    assert scaling_record["runtime"]["jax"]["backend"] == "cpu"
    assert len(scaling_record["cases"]) == 6
    assert scaling_record["axis_pairs"] == validate_case_definitions(DEFAULT_CASES)


def test_small_cpu_cases_keep_compact_and_gathered_dtype_shapes(scaling_record):
    for case in scaling_record["cases"]:
        dimensions = case["dimensions"]
        batch_size = dimensions["batch_size"]
        episode_length = dimensions["episode_length"]
        num_agents = dimensions["num_agents"]
        num_devices = dimensions["num_devices"]
        profile = case["profile"]

        assert profile["shared_by_group"] == {"agent": True, "demand": True}
        assert profile["groups"]["agent"]["source_count"] == 1
        assert profile["groups"]["agent"]["target_count"] == num_agents
        assert profile["groups"]["demand"]["source_count"] == 1
        assert profile["groups"]["demand"]["target_count"] == num_devices
        assert all(
            leaf["dtype"] == "float32"
            and leaf["shape"] == [batch_size, 1, episode_length]
            for leaf in profile["compact_input"]["leaves"]
        )
        gathered_shapes = sorted(
            tuple(leaf["shape"]) for leaf in profile["gathered_step"]["leaves"]
        )
        assert gathered_shapes == sorted([(num_agents,), (num_agents,), (num_devices,)])
        assert all(
            leaf["dtype"] == "float32"
            for leaf in profile["gathered_step"]["leaves"]
        )
        assert all(
            leaf["shape"] == [episode_length, batch_size]
            for leaf in case["scan_output"]["leaves"]
        )


def test_small_cpu_cases_have_no_callbacks_and_positive_metrics(scaling_record):
    scope = scaling_record["measurement_inclusions"]
    assert scope["data_loading_in_timing"] is False
    assert scope["compilation_reported_separately"] is True
    assert scope["training_in_timing"] is False
    assert scope["evaluation_in_timing"] is False
    for case in scaling_record["cases"]:
        timing = case["timing"]
        assert case["callbacks"] == []
        assert case["primitives"]["scan"] == 1
        assert case["primitives"]["gather"] >= 1
        assert case["primitives"]["scatter-add"] >= 1
        assert case["work_item_unit"] == "environment_step"
        assert timing["work_items"] == (
            case["dimensions"]["batch_size"]
            * case["dimensions"]["episode_length"]
        )
        assert timing["jit_seconds"] == pytest.approx(
            timing["lowering_seconds"] + timing["compile_seconds"]
        )
        assert timing["steady_seconds"] > 0
        assert timing["work_items_per_second"] > 0
        assert timing["work_items_per_second"] == pytest.approx(
            timing["work_items"] / timing["steady_seconds"]
        )
        assert all(value >= 0 for value in timing["compiled_memory"].values())


@pytest.mark.parametrize("corruption", ("work_items", "jit", "throughput"))
def test_case_measurement_rejects_timing_inconsistency(scaling_record, corruption):
    case = copy.deepcopy(scaling_record["cases"][0])
    timing = case["timing"]
    if corruption == "work_items":
        timing["work_items"] += 1
    elif corruption == "jit":
        timing["jit_seconds"] += 1.0
    else:
        timing["work_items_per_second"] *= 2.0

    with pytest.raises(ValueError):
        _validate_case_measurement(case)


def test_gpu_allocator_accepts_zero_reserved_bytes():
    _validate_allocator(
        {
            "status": "measured",
            "peak_bytes_in_use": 1024,
            "peak_bytes_reserved": 0,
            "bytes_limit": 4096,
            "reason": None,
        }
    )


def test_cli_exposes_iterations_and_output():
    result = subprocess.run(
        [sys.executable, "-m", "benchmarks.architecture.hems_scaling", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--iterations" in result.stdout
    assert "--output" in result.stdout
    assert "--accelerator" in result.stdout
