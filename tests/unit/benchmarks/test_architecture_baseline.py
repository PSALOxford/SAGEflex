import json
from pathlib import Path
import runpy
import subprocess
import sys

import jsonschema
import pytest


REPOSITORY_ROOT = Path(__file__).parents[3]
BENCHMARK_DIR = REPOSITORY_ROOT / "benchmarks" / "architecture"


def test_current_baseline_matches_schema():
    schema = json.loads((BENCHMARK_DIR / "baseline.schema.json").read_text())
    baseline = json.loads(
        (BENCHMARK_DIR / "baselines" / "2026-07-31-current.json").read_text()
    )

    validator_class = jsonschema.validators.validator_for(schema)
    validator_class.check_schema(schema)
    validator_class(schema, format_checker=validator_class.FORMAT_CHECKER).validate(
        baseline
    )


def test_current_baseline_comes_from_a_clean_tree_with_portable_commands():
    baseline = json.loads(
        (BENCHMARK_DIR / "baselines" / "2026-07-31-current.json").read_text()
    )

    commits = {record["source"]["commit"] for record in baseline["records"]}
    assert len(commits) == 1
    for record in baseline["records"]:
        assert record["source"]["dirty_worktree"] is False
        assert "uv" in record["command"]
        assert all("/.venv/" not in argument for argument in record["command"])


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
    """

    required_match = module["_required_match"]
    assert int(required_match(module["BATCH_PATTERN"], "batch", output).group(1)) == 500
    assert int(required_match(module["STEPS_PATTERN"], "steps", output).group(1)) == 96
    assert int(required_match(module["UPDATES_PATTERN"], "updates", output).group(1)) == 500
    with pytest.raises(RuntimeError, match="missing metric"):
        required_match(module["BATCH_PATTERN"], "missing metric", "")
