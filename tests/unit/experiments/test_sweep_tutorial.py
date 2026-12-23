"""Contract tests for the local validation-selected sweep tutorial."""

import json
from pathlib import Path

import pytest

from sageflex import load_config
from sageflex.algorithm_tools.sweeps import Grid, SweepSpec, load_sweep_spec


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "docs/tutorials/examples/ippo_validation_tutorial.py"
SWEEP_CONFIG = ROOT / "docs/tutorials/examples/ippo_validation_sweep.py"
NOTEBOOK = ROOT / "docs" / "how-to" / "ippo-validation-sweep.ipynb"


def test_full_tutorial_config_uses_real_episodes_and_local_tracking(monkeypatch):
    monkeypatch.delenv("SAGEFLEX_TUTORIAL_MODE", raising=False)
    monkeypatch.delenv("SAGEFLEX_TUTORIAL_TRACKING", raising=False)

    config = load_config(str(BASE_CONFIG))

    assert config.episode_length == 96
    assert config.steps_per_environment_per_update == 96
    assert config.hours == 24.0
    assert config.dt == 0.25
    assert config.environment_options == {}
    assert config.training_updates == 1000
    assert config.updates_per_chunk == 10
    assert config.num_parallel_envs == 500
    assert config.validation_fraction == 0.25
    assert config.test_fraction == 0.25
    assert config.tracking_mode == "disabled"
    assert config.tracking_entity is None


def test_ci_tutorial_config_reduces_only_the_training_workload(monkeypatch):
    monkeypatch.setenv("SAGEFLEX_TUTORIAL_MODE", "ci")
    monkeypatch.delenv("SAGEFLEX_TUTORIAL_TRACKING", raising=False)

    config = load_config(str(BASE_CONFIG))

    assert config.episode_length == 8
    assert config.steps_per_environment_per_update == 8
    assert config.hours == 2.0
    assert config.dt == 0.25
    assert config.environment_options == {}
    assert config.training_updates == 1
    assert config.ppo_epochs == 1
    assert config.validation_fraction == 0.25
    assert config.test_fraction == 0.25
    assert config.data_path == "hems"
    assert set(config.profile_assignments) == {"assignment", "assignment_seed"}


@pytest.mark.parametrize("mode", ("", "fast", "CI", " full"))
def test_tutorial_config_rejects_unknown_execution_mode(monkeypatch, mode):
    monkeypatch.setenv("SAGEFLEX_TUTORIAL_MODE", mode)

    with pytest.raises(ValueError, match="must be exactly 'full' or 'ci'"):
        load_config(str(BASE_CONFIG))


def test_tutorial_config_allows_offline_but_rejects_online_tracking(monkeypatch):
    monkeypatch.setenv("SAGEFLEX_TUTORIAL_MODE", "ci")
    monkeypatch.setenv("SAGEFLEX_TUTORIAL_TRACKING", "offline")

    offline = load_config(str(BASE_CONFIG))

    assert offline.tracking_mode == "offline"
    assert offline.tracking_entity == "local-tutorial"

    monkeypatch.setenv("SAGEFLEX_TUTORIAL_TRACKING", "online")
    with pytest.raises(ValueError, match="must be 'disabled' or 'offline'"):
        load_config(str(BASE_CONFIG))


def test_tutorial_sweep_changes_only_learning_rate(monkeypatch):
    monkeypatch.delenv("SAGEFLEX_TUTORIAL_MODE", raising=False)
    spec = load_sweep_spec(SWEEP_CONFIG)

    assert Path(spec.base_config_path) == BASE_CONFIG
    assert tuple(spec.parameters) == ("algorithm.learning_rate",)
    assert spec.parameters["algorithm.learning_rate"] == Grid((3e-5, 3e-4, 3e-3))
    assert spec.validation_objective == "validation/episode_return_mean"
    assert spec.selection_criterion == "reward"
    assert spec.candidate_count == 3
    assert spec.train_seeds == (3, 7, 11)
    assert spec.final_fit_data == "train_only"
    assert spec.execution == "sequential"


def test_notebook_sweep_derives_selection_from_edited_mappo_config(tmp_path, monkeypatch):
    from sageflex.algorithms.mappo import MAPPO
    from sageflex.envs import DistNetEnv
    from sageflex.examples import three_site_dispatch

    monkeypatch.chdir(tmp_path)
    base = three_site_dispatch(DistNetEnv, MAPPO)
    base.num_parallel_envs = 32
    grid = SweepSpec(
        base_config=base,
        parameters={"learning_rate": Grid((0.0005, 0.002))},
        train_seeds=(48,), seed_aggregation="mean",
        candidate_count=2, sampler_seed=42, execution="sequential",
    )
    spec = load_sweep_spec(grid)

    base.num_parallel_envs = 64
    assert spec.base_config.num_parallel_envs == 32
    assert spec.base_config_path is None
    assert spec.validation_objective == "validation/episode_return_mean"
    assert spec.direction == "maximize"

    base.selection_criterion = "constraint"
    base.feasibility_tolerance = 1e-3
    constrained = load_sweep_spec(grid)
    assert constrained.validation_objective == "validation/economic_cost_mean"
    assert constrained.direction == "minimize"
    assert constrained.feasibility_tolerance == 1e-3
    assert spec.selection_criterion == "reward"


def test_nested_sweep_configs_are_not_ignored():
    ignore_lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert "/sweeps/" in ignore_lines
    assert "sweeps/" not in ignore_lines


def test_sweep_notebook_exercises_selection_final_fit_and_local_tracking():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    prose = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "markdown"
    )

    compile(code, str(NOTEBOOK), "exec")
    assert "sageflex.sweep(" in code
    assert "subprocess" not in code
    assert "candidates.jsonl" in code
    assert "selection.json" in code
    assert "final_evaluations.json" in code
    assert "tracking.json" in code
    assert "SAGEFLEX_TUTORIAL_MODE" in code
    assert "SAGEFLEX_TUTORIAL_TRACKING" in code
    assert "SAGEFLEX_TUTORIAL_OUTPUT_ROOT" in code
    assert "sageflex sync" not in code
    assert "do not contact external services" in prose
    assert "explicit operator action" in prose
    assert "internal-development" not in prose
