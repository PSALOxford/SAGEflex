import json
from pathlib import Path
import runpy
import subprocess
import sys

import jsonschema
import pytest


REPOSITORY_ROOT = Path(__file__).parents[3]
BENCHMARK_DIR = REPOSITORY_ROOT / "benchmarks" / "architecture"
BASELINE_DIR = BENCHMARK_DIR / "baselines"
BASELINE_PATHS = tuple(sorted(BASELINE_DIR.glob("*.json")))


@pytest.mark.parametrize(
    "baseline_path", BASELINE_PATHS, ids=lambda path: path.stem
)
def test_architecture_baseline_matches_schema(baseline_path: Path):
    schema = json.loads((BENCHMARK_DIR / "baseline.schema.json").read_text())
    baseline = json.loads(baseline_path.read_text())

    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(schema, format_checker=validator_class.FORMAT_CHECKER).validate(
        baseline
    )


@pytest.mark.parametrize(
    "baseline_path", BASELINE_PATHS, ids=lambda path: path.stem
)
def test_architecture_baseline_has_clean_portable_provenance(baseline_path: Path):
    records = json.loads(baseline_path.read_text())["records"]

    assert len({record["source"]["commit"] for record in records}) == 1
    for record in records:
        assert record["source"]["dirty_worktree"] is False
        assert "uv" in record["command"]
        assert all("/.venv/" not in argument for argument in record["command"])


def test_phase_one_public_import_meets_the_reference_budget():
    baseline = json.loads(
        (BASELINE_DIR / "2026-07-31-phase1-import.json").read_text()
    )
    metrics = baseline["records"][0]["metrics"]

    assert metrics["import_seconds"] < 0.5
    assert metrics["peak_rss_kib"] < 80 * 1024


def test_phase_three_gpu_runtime_meets_the_five_percent_gate():
    phase_zero = json.loads(
        (BASELINE_DIR / "2026-07-31-current.json").read_text()
    )["records"][1]["metrics"]
    phase_two = json.loads(
        (BASELINE_DIR / "2026-07-31-phase2-runtime.json").read_text()
    )["records"][1]["metrics"]
    phase_three_records = json.loads(
        (BASELINE_DIR / "2026-08-01-phase3-runtime.json").read_text()
    )["records"]
    phase_three = next(
        record["metrics"]
        for record in phase_three_records
        if record["machine"]["accelerator"]["backend"] == "gpu"
    )

    assert phase_three["logical_agents"] == 3
    assert phase_three["episodes_per_batch"] == 500
    assert phase_three["episode_steps_per_update"] == 96
    assert phase_three["jit_seconds"] <= phase_zero["jit_seconds"] * 1.05
    assert (
        phase_three["steady_state_seconds"]
        <= phase_zero["steady_state_seconds"] * 1.05
    )
    assert (
        phase_three["environment_steps_per_second"]
        >= phase_zero["environment_steps_per_second"] * 0.95
    )
    assert phase_three["peak_rss_kib"] <= phase_zero["peak_rss_kib"] * 1.05
    assert (
        phase_three["gpu_memory"]["peak_bytes_in_use"]
        <= phase_zero["gpu_memory"]["peak_bytes_in_use"] * 1.05
    )
    assert phase_three["host_compact_bytes"] == 15_360
    assert phase_three["accelerator_batch_bytes"] == 960_000
    assert phase_three["jit_seconds"] <= phase_two["jit_seconds"] * 1.05
    assert (
        phase_three["steady_state_seconds"]
        <= phase_two["steady_state_seconds"] * 1.05
    )
    assert (
        phase_three["environment_steps_per_second"]
        >= phase_two["environment_steps_per_second"] * 0.95
    )
    assert phase_three["peak_rss_kib"] <= phase_two["peak_rss_kib"] * 1.05
    assert (
        phase_three["gpu_memory"]["peak_bytes_in_use"]
        <= phase_two["gpu_memory"]["peak_bytes_in_use"] * 1.05
    )


def test_phase_zero_shape_signatures_cover_hems_and_network_cases():
    signatures = json.loads(
        (BENCHMARK_DIR / "contracts" / "phase0_shape_signatures.json").read_text()
    )

    assert signatures["schema_version"] == "sageflex-phase0-shapes-0.1"
    assert set(signatures["cases"]) == {"two_node_hems", "two_node_distnet"}
    for case in signatures["cases"].values():
        assert (case["A"], case["D"], case["C"]) == (2, 2, 2)
        assert case["step"]["info_sections"] == [
            "margins",
            "normalised",
            "original",
        ]
        for observation in case["reset_observations"].values():
            assert observation == {"dtype": "float32", "shape": [8]}


def test_phase_two_shape_signatures_preserve_the_typed_transition_contract():
    signatures = json.loads(
        (BENCHMARK_DIR / "contracts" / "phase2_shape_signatures.json").read_text()
    )

    assert signatures["schema_version"] == "sageflex-phase2-shapes-0.2"
    for case in signatures["cases"].values():
        assert case["state"]["scalar_int_fields"] == ["t"]
        assert case["state"]["scalar_int_dtype"] == "int32"
        assert case["step"] == {
            "reward": {"dtype": "float32", "shape_by_agent": []},
            "global_observation": {"dtype": "float32", "shape": [16]},
            "flags": {"dtype": "bool", "shape": []},
            "discount": {"dtype": "float32", "shape": []},
            "agent_cost": {"dtype": "float32", "shape": [2]},
        }


@pytest.mark.parametrize(
    "arguments",
    [["--help"], ["import", "--help"], ["runtime", "--help"]],
)
def test_benchmark_cli_help(arguments):
    result = subprocess.run(
        [sys.executable, str(BENCHMARK_DIR / "benchmark_runtime.py"), *arguments],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "usage:" in result.stdout


def test_runtime_workload_counts_are_parsed_from_trainer_output():
    module = runpy.run_path(str(BENCHMARK_DIR / "benchmark_runtime.py"))
    output = """
      Episodes Per Batch: 500
      Env Steps Per Update: 96
      Num Primal Steps: 500
      Agents: 3
    """

    required_match = module["_required_match"]
    assert int(required_match(module["BATCH_PATTERN"], "batch", output).group(1)) == 500
    assert int(required_match(module["STEPS_PATTERN"], "steps", output).group(1)) == 96
    assert int(required_match(module["UPDATES_PATTERN"], "updates", output).group(1)) == 500
    assert int(required_match(module["AGENTS_PATTERN"], "agents", output).group(1)) == 3
    with pytest.raises(RuntimeError, match="missing metric"):
        required_match(module["BATCH_PATTERN"], "missing metric", "")
