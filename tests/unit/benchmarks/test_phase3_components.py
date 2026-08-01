import json
import os
from pathlib import Path
import subprocess
import sys

import jsonschema
import pytest

REPOSITORY_ROOT = Path(__file__).parents[3]
BENCHMARK_DIR = REPOSITORY_ROOT / "benchmarks" / "architecture"


@pytest.fixture(scope="module")
def component_record():
    """Compile each component once with small, structurally identical sizes."""
    environment = {
        **os.environ,
        "JAX_PLATFORMS": "cpu",
        "MPLCONFIGDIR": "/tmp/matplotlib",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.architecture.phase3_components",
            "--quick",
            "--iterations",
            "1",
        ],
        cwd=REPOSITORY_ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def test_phase_three_record_matches_its_schema(component_record):
    schema = json.loads(
        (BENCHMARK_DIR / "phase3_components.schema.json").read_text()
    )
    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(
        schema,
        format_checker=validator_class.FORMAT_CHECKER,
    ).validate(component_record)


def test_state_record_keeps_the_spike_exact_and_removes_padded_profiles(
    component_record,
):
    state = component_record["state"]
    production = state["production_state"]

    assert state["jaxpr"]["gather"] == 0
    assert state["jaxpr"]["scatter"] == 0
    assert state["jaxpr"]["callbacks"] == []
    assert state["transfer_scope"] == "batched_state_and_actions"
    assert state["host_to_device"]["bytes"] == (
        state["batched_state"]["payload_bytes"]
        + state["batched_actions"]["payload_bytes"]
    )
    assert production["no_global_device_axis_padding"] is True
    assert production["profile_bytes_saved_from_phase2"] > 0
    assert production["current"]["payload_bytes"] < production[
        "phase2_reference"
    ]["payload_bytes"]
    assert production["host_to_device"]["bytes"] == production["current"][
        "payload_bytes"
    ]
    assert production["host_to_device"]["count"] == production["current"][
        "leaf_count"
    ]
    assert not {
        "outdoor_temp",
        "demand",
        "solar",
        "p_imp",
        "p_exp",
    }.intersection(production["field_names"])


def test_profile_record_transfers_compact_rows_and_expands_only_targets(
    component_record,
):
    profile = component_record["profile"]

    assert profile["no_global_device_axis_padding"] is True
    assert profile["plan_delivery"] == (
        "compile_time_constants_not_dynamic_transfers"
    )
    assert profile["expansion_scope"] == "standalone_materialized_targets"
    assert profile["actual_d_padding_bytes"] == 0
    assert profile["d_padding_bytes_avoided"] > 0
    assert profile["host_to_device"]["bytes"] == profile["compact"][
        "payload_bytes"
    ]
    assert profile["host_to_device"]["count"] == profile["compact"][
        "leaf_count"
    ]
    assert all(
        leaf["dtype"] == "float32"
        for leaf in profile["expanded_targets"]["leaves"]
    )
    for shapes in profile["exact_target_shapes"].values():
        assert all(shape == shapes["expected"] for shape in shapes["actual"].values())


def test_copper_plate_record_has_no_state_or_python_callbacks(component_record):
    backend = component_record["backend"]

    assert backend["step"]["state"]["payload_bytes"] == 0
    assert backend["step"]["callbacks"] == []
    assert backend["scan"]["callbacks"] == []
    for case in (backend["step"], backend["scan"]):
        assert case["host_to_device"]["bytes"] == case["input"][
            "payload_bytes"
        ]
        assert case["host_to_device"]["count"] == case["input"]["leaf_count"]

    reference = backend["phase0_full_workload_reference"]
    assert (500, 96, 3) == (
        reference["batch_size"],
        reference["episode_length"],
        reference["num_meters"],
    )


def test_component_benchmark_help_is_available_without_running_measurements():
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.architecture.phase3_components",
            "--help",
        ],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--quick" in result.stdout
    assert "--iterations" in result.stdout
