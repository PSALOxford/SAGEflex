import copy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).parents[3]
GPU_EVIDENCE = (
    ROOT
    / "benchmarks"
    / "architecture"
    / "scaling"
    / "2026-08-02-phase7-gpu-hems.json"
)
GPU_EVIDENCE_SHA256 = (
    "7e73e1694fd0875b58450d0505503752b08a83a3c13b6f3dfd395a9f89c032e4"
)
README = ROOT / "benchmarks" / "architecture" / "README.md"
sys.path.insert(0, str(ROOT))
sys.modules.pop("benchmarks", None)

from benchmarks.architecture.hems_scaling import (
    DEFAULT_CASES,
    MEASUREMENT_INCLUSIONS,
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


def _assert_case_dtype_shapes(case):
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
    expected_profile_leaves = {
        "['agent']['export_price']": "float32",
        "['agent']['import_price']": "float32",
        "['demand']['demand']": "float32",
    }
    for name in ("compact_input", "gathered_step"):
        assert {
            leaf["path"]: leaf["dtype"] for leaf in profile[name]["leaves"]
        } == expected_profile_leaves
    assert all(
        leaf["shape"] == [episode_length, batch_size]
        for leaf in case["scan_output"]["leaves"]
    )
    assert {
        leaf["path"]: leaf["dtype"] for leaf in case["scan_output"]["leaves"]
    } == {
        "['converged']": "bool",
        "['cost_GBP']": "float32",
        "['residual']": "float32",
        "['solver_iterations']": "int32",
        "['substation_p_kW']": "float32",
        "['substation_q_kVAr']": "float32",
    }
    for tree in (
        profile["compact_input"],
        profile["gathered_step"],
        case["scan_output"],
    ):
        elements = sum(math.prod(leaf["shape"]) for leaf in tree["leaves"])
        payload_bytes = sum(
            math.prod(leaf["shape"]) * np.dtype(leaf["dtype"]).itemsize
            for leaf in tree["leaves"]
        )
        assert tree["leaf_count"] == len(tree["leaves"])
        assert tree["elements"] == elements
        assert tree["payload_bytes"] == payload_bytes


def _json_entries(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from _json_entries(child)
    elif isinstance(value, list):
        for child in value:
            yield None, child
            yield from _json_entries(child)


def test_small_cpu_cases_keep_compact_and_gathered_dtype_shapes(scaling_record):
    for case in scaling_record["cases"]:
        _assert_case_dtype_shapes(case)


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


def test_checked_in_gpu_evidence_is_clean_locked_and_structurally_valid():
    raw = GPU_EVIDENCE.read_text(encoding="utf-8")
    record = json.loads(raw)

    assert hashlib.sha256(raw.encode()).hexdigest() == GPU_EVIDENCE_SHA256
    private_keys = {
        "hostname",
        "local_path",
        "local_cache_key",
        "run_directory",
        "evaluation_report",
    }
    for key, value in _json_entries(record):
        assert key not in private_keys
        if isinstance(value, str):
            assert not PurePosixPath(value).is_absolute()
            assert not PureWindowsPath(value).is_absolute()
    assert record["schema_version"] == "sageflex-hems-scaling-0.1"
    assert record["measurement_inclusions"] == MEASUREMENT_INCLUSIONS
    assert record["source"] == {
        "commit": "1e6f278a5c43e3906dc3ec928fa26a7d99417622",
        "dirty_worktree": False,
    }
    assert record["hardware"]["accelerator"] == {
        "backend": "gpu",
        "name": "NVIDIA RTX A6000",
        "index": 0,
    }
    assert record["runtime"]["jax"]["backend"] == "gpu"
    assert record["runtime"]["jax"]["devices"] == [
        {
            "id": 0,
            "platform": "gpu",
            "kind": "NVIDIA RTX A6000",
            "process_index": 0,
        }
    ]
    assert record["runtime"]["accelerator_driver"] == {
        "version": "610.43.02",
        "source": "nvidia-smi",
        "reason": None,
    }
    assert record["runtime"]["compile_environment"] == {
        "CUDA_VISIBLE_DEVICES": "1",
        "CUDA_CACHE_DISABLE": "1",
        "JAX_ENABLE_COMPILATION_CACHE": "false",
        "JAX_PLATFORMS": "cuda",
    }
    assert record["runtime"]["packages"] == {
        "flax": "0.10.7",
        "grain": "0.2.18",
        "jax": "0.9.2",
        "jaxlib": "0.9.2",
        "numpy": "2.4.4",
        "optax": "0.2.8",
        "sageflex": "0.1.0",
    }
    assert record["runtime"]["accelerator_packages"] == {
        "jax-cuda12-pjrt": "0.9.2",
        "jax-cuda12-plugin": "0.9.2",
    }
    assert record["lockfile"]["installed_deviations"] == {}
    assert record["lockfile"]["locked_numerical_versions"] == {
        "flax": ["0.10.7"],
        "grain": ["0.2.18"],
        "jax": ["0.9.2"],
        "jax-cuda12-pjrt": ["0.9.2"],
        "jax-cuda12-plugin": ["0.9.2"],
        "jaxlib": ["0.9.2"],
        "libtpu": ["0.0.37"],
        "numpy": ["2.4.4"],
        "optax": ["0.2.8"],
        "sageflex": ["0.1.0"],
    }
    assert record["lockfile"]["sha256"] == hashlib.sha256(
        (ROOT / "uv.lock").read_bytes()
    ).hexdigest()
    assert record["axis_pairs"] == validate_case_definitions(DEFAULT_CASES)
    assert record["command"] == [
        "env",
        "CUDA_VISIBLE_DEVICES=1",
        "CUDA_CACHE_DISABLE=1",
        "JAX_ENABLE_COMPILATION_CACHE=false",
        "JAX_PLATFORMS=cuda",
        "uv",
        "run",
        "--locked",
        "--extra",
        "cuda12",
        "python",
        "-m",
        "benchmarks.architecture.hems_scaling",
        "--accelerator",
        "cuda12",
        "--iterations",
        "20",
    ]
    assert record["allocator_memory"] == {
        "status": "measured",
        "peak_bytes_in_use": 16_829_184,
        "peak_bytes_reserved": 0,
        "bytes_limit": 38_172_426_240,
        "reason": None,
    }
    assert [case["name"] for case in record["cases"]] == [
        case.name for case in DEFAULT_CASES
    ]
    for case in record["cases"]:
        assert case["timing"]["iterations"] == 20
        _assert_case_dtype_shapes(case)
        _validate_case_measurement(case)


def test_gpu_evidence_and_readme_table_cannot_drift():
    record = json.loads(GPU_EVIDENCE.read_text(encoding="utf-8"))
    cases = {case["name"]: case for case in record["cases"]}
    readme = README.read_text(encoding="utf-8")
    rows = (
        ("Agents", "`A=1→8`, `D=32, B=16`", "agents_1", "agents_8"),
        ("Devices", "`D=4→32`, `A=1, B=16`", "devices_4", "devices_32"),
        ("Episode batch", "`B=1→64`, `A=1, D=32`", "batch_1", "batch_64"),
    )
    for label, endpoint, low_name, high_name in rows:
        low = cases[low_name]["timing"]
        high = cases[high_name]["timing"]
        memory_fields = ("argument_bytes", "output_bytes", "temporary_bytes")
        low_memory = sum(
            low["compiled_memory"][name] for name in memory_fields
        ) - low["compiled_memory"]["alias_bytes"]
        high_memory = sum(
            high["compiled_memory"][name] for name in memory_fields
        ) - high["compiled_memory"]["alias_bytes"]
        expected = (
            f"| {label} | {endpoint} | "
            f"{low['jit_seconds']:.3f} → {high['jit_seconds']:.3f} | "
            f"{low['work_items_per_second']:,.0f} → "
            f"{high['work_items_per_second']:,.0f} | "
            f"{low_memory:,} → {high_memory:,} |"
        )
        assert expected in readme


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
