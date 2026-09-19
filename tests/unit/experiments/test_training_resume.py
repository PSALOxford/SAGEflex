"""End-to-end deterministic evidence for transactional chunk resume."""

from __future__ import annotations

import json
from pathlib import Path

import jax
import pytest

from sageflex.algorithms.ippo import IPPOLearnerState
from sageflex.experiments import training
from sageflex.experiments.artifacts import RunBundle, read_metrics
from sageflex.experiments.evaluation import run_evaluation
from sageflex.utils.config_loader import load_config


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "conf" / "hems" / "ippo_smoke_2node.py"


def _config_file(tmp_path: Path, create_verified_data_package) -> Path:
    (tmp_path / "src" / "sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'sageflex-resume-test'\n",
        encoding="utf-8",
    )
    path = tmp_path / "resume_config.py"
    path.write_text(
        BASE_CONFIG.read_text(encoding="utf-8")
        + "\nconfig['training_updates'] = 4\n"
        + "config['updates_per_chunk'] = 2\n"
        + "config['checkpoint_interval_chunks'] = 1\n"
        + "config['validation_fraction'] = 0.0\n"
        + "config['data_path'] = 'profiles'\n"
        + f"config['runs_directory'] = {str(tmp_path / 'runs')!r}\n",
        encoding="utf-8",
    )
    create_verified_data_package(
        tmp_path / "data" / "profiles",
        config=load_config(str(path)),
        episode_hours=1,
    )
    return path


def _validation_config_file(tmp_path: Path, create_verified_data_package) -> Path:
    path = _config_file(tmp_path, create_verified_data_package)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            "config['selection_strategy'] = 'validation'\n"
            "config['validation_fraction'] = 0.25\n"
            "config['validation_seeds'] = (3, 7)\n"
            "config['validation_interval_chunks'] = 1\n"
        )
    return path


def _scientific_metrics(run_directory: Path) -> list[dict]:
    return [
        {
            "kind": record.kind,
            "split": record.split,
            "step": record.step,
            "sample_count": record.sample_count,
            "seed": record.seed,
            "episode_ids": record.episode_ids,
            "metrics": dict(record.metrics),
        }
        for record in read_metrics(run_directory / "metrics.jsonl")
    ]


def _bundle_bytes(run_directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(run_directory).as_posix(): path.read_bytes()
        for path in run_directory.rglob("*")
        if path.is_file()
    }


def test_validation_transfers_full_learner_only_for_checkpoints(
    tmp_path, monkeypatch, create_verified_data_package,
):
    config_path = _validation_config_file(tmp_path, create_verified_data_package)
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write(
            "config['updates_per_chunk'] = 1\n"
            "config['checkpoint_interval_chunks'] = 2\n"
        )
    transferred_updates = []
    original_device_get = jax.device_get

    def record_state_transfer(tree):
        for leaf in jax.tree.leaves(
            tree, is_leaf=lambda leaf: isinstance(leaf, IPPOLearnerState),
        ):
            if isinstance(leaf, IPPOLearnerState):
                transferred_updates.append(int(leaf.update_count))
        return original_device_get(tree)

    monkeypatch.setattr(jax, "device_get", record_state_transfer)
    trained = training.run_training(load_config(str(config_path)))

    # Validation runs at every update, but only updates 0, 2, and 4 save the
    # complete resumable state. Warmup and policy exports need no such copy.
    assert transferred_updates == [0, 2, 4]
    assert {
        record.step for record in read_metrics(trained.run_directory / "metrics.jsonl")
        if record.kind == "evaluation"
    } == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("max_resume_checkpoints", (None, 1))
def test_interrupted_resume_matches_uninterrupted_run(
    tmp_path,
    monkeypatch,
    create_verified_data_package,
    max_resume_checkpoints,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    with config_path.open("a", encoding="utf-8") as stream:
        stream.write(f"config['max_resume_checkpoints'] = {max_resume_checkpoints!r}\n")
    config = load_config(str(config_path))
    uninterrupted = training.run_training(config)

    completed_bytes = _bundle_bytes(uninterrupted.run_directory)
    with pytest.raises(ValueError, match="already completed; nothing to resume"):
        training.run_training(config, resume_from=uninterrupted.run_directory)
    assert _bundle_bytes(uninterrupted.run_directory) == completed_bytes
    with pytest.raises(ValueError, match="run directory, not a checkpoint"):
        training.run_training(
            config, resume_from=uninterrupted.run_directory / "policies" / "final.msgpack",
        )

    original = training._run_training_updates
    chunk_calls = 0

    def interrupt_second_chunk(*args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        if chunk_calls == 2:
            learner_state = args[1]
            iterator = args[2]
            return learner_state, iterator, [], (), True
        return original(*args, **kwargs)

    monkeypatch.setattr(
        training, "_run_training_updates", interrupt_second_chunk
    )
    interrupted = training.run_training(config)
    assert interrupted.interrupted
    assert interrupted.completed_updates == 2
    researcher_note = interrupted.run_directory / "checkpoints" / "notes.txt"
    researcher_note.write_text("Do not prune researcher files.\n")
    # A copied checkpoint with another algorithm identity is not owned by this run.
    foreign_checkpoint = interrupted.run_directory / "checkpoints" / "resume_00000001.msgpack"
    foreign_bytes = (uninterrupted.run_directory / "checkpoints" / "resume_00000004.msgpack").read_bytes().replace(
        b'"algorithm":"ippo"', b'"algorithm":"qmix"', 1,
    )
    foreign_checkpoint.write_bytes(foreign_bytes)
    if max_resume_checkpoints == 1:
        (interrupted.run_directory / "checkpoints" / "resume_00000000.msgpack").mkdir()

    monkeypatch.setattr(training, "_run_training_updates", original)
    resumed = training.run_training(
        config,
        resume_from=interrupted.run_directory,
    )

    assert not resumed.interrupted
    assert resumed.completed_updates == uninterrupted.completed_updates == 4
    assert (
        RunBundle.open(resumed.run_directory).identity
        == RunBundle.open(uninterrupted.run_directory).identity
    )
    assert _scientific_metrics(resumed.run_directory) == _scientific_metrics(
        uninterrupted.run_directory
    )
    assert (resumed.run_directory / "policies" / "final.msgpack").read_bytes() == (
        uninterrupted.run_directory / "policies" / "final.msgpack"
    ).read_bytes()
    assert (
        resumed.run_directory / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes() == (
        uninterrupted.run_directory / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes()
    assert json.loads((resumed.run_directory / "selection.json").read_text()) == (
        json.loads((uninterrupted.run_directory / "selection.json").read_text())
    )
    assert researcher_note.read_text() == "Do not prune researcher files.\n"
    assert foreign_checkpoint.read_bytes() == foreign_bytes
    checkpoint_names = sorted(
        path.name for path in (resumed.run_directory / "checkpoints").glob("resume_*.msgpack")
        if path.is_file() and path != foreign_checkpoint
    )
    if max_resume_checkpoints == 1:
        assert checkpoint_names == ["resume_00000004.msgpack"]
    else:
        assert checkpoint_names == ["resume_00000000.msgpack", "resume_00000002.msgpack", "resume_00000004.msgpack"]

    config_path.unlink()
    evaluation = run_evaluation(
        uninterrupted.run_directory,
        evaluation_seeds=(5,),
        max_episodes=1,
    )
    assert evaluation.aggregate.episode_count == 1


def test_checkpoint_failure_becomes_history_after_successful_resume(
    tmp_path,
    monkeypatch,
    create_verified_data_package,
) -> None:
    config_path = _config_file(tmp_path, create_verified_data_package)
    config = load_config(str(config_path))
    failed_run = tmp_path / "checkpoint_failure"
    original_save = training._save_resume_checkpoint
    save_calls = 0

    def fail_first_training_checkpoint(*args, **kwargs):
        nonlocal save_calls
        save_calls += 1
        if save_calls == 2:
            raise RuntimeError("checkpoint publication failed")
        return original_save(*args, **kwargs)

    monkeypatch.setattr(
        training,
        "_save_resume_checkpoint",
        fail_first_training_checkpoint,
    )
    with pytest.raises(RuntimeError, match="checkpoint publication failed"):
        training.run_training(config, output_directory=failed_run)

    failed_details = json.loads(
        (failed_run / "metadata.json").read_text(encoding="utf-8")
    )["details"]
    assert failed_details["status"] == "failed"
    assert failed_details["last_failure"] == {
        "stage": "checkpoint_publication",
        "error_type": "RuntimeError",
    }
    assert failed_details["learner_seconds"] > 0.0
    assert failed_details["end_to_end_training_seconds"] > 0.0
    assert "failure_stage" not in failed_details
    assert "error_type" not in failed_details

    monkeypatch.setattr(training, "_save_resume_checkpoint", original_save)
    resumed = training.run_training(config, resume_from=failed_run)
    completed_details = json.loads(
        (resumed.run_directory / "metadata.json").read_text(encoding="utf-8")
    )["details"]

    assert completed_details["status"] == "completed"
    assert completed_details["last_failure"] == failed_details["last_failure"]
    assert "failure_stage" not in completed_details
    assert "error_type" not in completed_details
    assert completed_details["learner_seconds"] == pytest.approx(
        failed_details["learner_seconds"]
        + completed_details["last_resume_learner_seconds"]
    )
    assert completed_details["validation_seconds_including_compile"] == pytest.approx(
        failed_details["validation_seconds_including_compile"]
        + completed_details["last_resume_validation_seconds_including_compile"]
    )
    assert completed_details["end_to_end_training_seconds"] == pytest.approx(
        failed_details["end_to_end_training_seconds"]
        + completed_details["last_resume_end_to_end_seconds"]
    )
    assert completed_details["runner_seconds"] == pytest.approx(
        completed_details["end_to_end_training_seconds"]
        - completed_details["learner_seconds"]
        - completed_details["validation_seconds_including_compile"]
    )


def test_validation_publication_failure_resumes_without_repeating_update_zero(
    tmp_path,
    monkeypatch,
    create_verified_data_package,
) -> None:
    config = load_config(
        str(_validation_config_file(tmp_path, create_verified_data_package))
    )
    uninterrupted = training.run_training(config)
    failed_run = tmp_path / "validation_tracking_failure"
    original_log = training._log_validation_tracking
    publication_calls = 0

    def fail_first_tracking_publication(*args, **kwargs):
        nonlocal publication_calls
        publication_calls += 1
        if publication_calls == 1:
            raise RuntimeError("validation tracking interrupted")
        return original_log(*args, **kwargs)

    monkeypatch.setattr(
        training,
        "_log_validation_tracking",
        fail_first_tracking_publication,
    )
    with pytest.raises(RuntimeError, match="validation tracking interrupted"):
        training.run_training(config, output_directory=failed_run)

    failed_validation = [
        record
        for record in read_metrics(failed_run / "metrics.jsonl")
        if record.split == "validation"
    ]
    assert [(record.step, record.seed) for record in failed_validation] == [
        (0, 3),
        (0, 7),
    ]

    monkeypatch.setattr(training, "_log_validation_tracking", original_log)
    original_evaluate = training._evaluate_validation
    resumed_evaluations = 0

    def count_resumed_evaluations(*args, **kwargs):
        nonlocal resumed_evaluations
        resumed_evaluations += 1
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(
        training,
        "_evaluate_validation",
        count_resumed_evaluations,
    )
    resumed = training.run_training(config, resume_from=failed_run)

    assert resumed_evaluations == 2
    resumed_update_zero = tuple(
        record
        for record in read_metrics(resumed.run_directory / "metrics.jsonl")
        if record.split == "validation" and record.step == 0
    )
    assert resumed_update_zero == tuple(failed_validation)

    resumed_metrics = _scientific_metrics(resumed.run_directory)
    uninterrupted_metrics = _scientific_metrics(uninterrupted.run_directory)
    assert len(resumed_metrics) == len(uninterrupted_metrics)
    for resumed_record, uninterrupted_record in zip(
        resumed_metrics,
        uninterrupted_metrics,
        strict=True,
    ):
        resumed_values = resumed_record.pop("metrics")
        uninterrupted_values = uninterrupted_record.pop("metrics")
        assert resumed_record == uninterrupted_record
        assert resumed_values == pytest.approx(
            uninterrupted_values,
            rel=1e-6,
            abs=1e-8,
        )

    resumed_selection = json.loads(
        (resumed.run_directory / "selection.json").read_text()
    )
    uninterrupted_selection = json.loads(
        (uninterrupted.run_directory / "selection.json").read_text()
    )
    resumed_score = resumed_selection.pop("score")
    uninterrupted_score = uninterrupted_selection.pop("score")
    resumed_cost = resumed_selection.pop("economic_cost_mean")
    uninterrupted_cost = uninterrupted_selection.pop("economic_cost_mean")
    resumed_violation = resumed_selection.pop("normalized_constraint_violation")
    uninterrupted_violation = uninterrupted_selection.pop(
        "normalized_constraint_violation"
    )
    assert resumed_selection == uninterrupted_selection
    assert resumed_score == pytest.approx(
        uninterrupted_score,
        rel=1e-7,
        abs=1e-8,
    )
    assert resumed_cost == pytest.approx(uninterrupted_cost, rel=1e-7, abs=1e-8)
    assert resumed_violation == pytest.approx(
        uninterrupted_violation,
        rel=1e-7,
        abs=1e-8,
    )


def test_latest_checkpoint_uses_numeric_update_order(tmp_path: Path) -> None:
    checkpoint_directory = tmp_path / "checkpoints"
    checkpoint_directory.mkdir()
    older = checkpoint_directory / "resume_99999999.msgpack"
    newer = checkpoint_directory / "resume_100000000.msgpack"
    older.touch()
    newer.touch()

    assert training._latest_checkpoint(tmp_path) == newer


@pytest.mark.parametrize("name", ["resume_1.msgpack", "resume_000000001.msgpack"])
def test_latest_checkpoint_rejects_noncanonical_update_names(
    tmp_path: Path,
    name: str,
) -> None:
    checkpoint_directory = tmp_path / "checkpoints"
    checkpoint_directory.mkdir()
    (checkpoint_directory / "resume_00000001.msgpack").touch()
    (checkpoint_directory / name).touch()

    with pytest.raises(ValueError, match="invalid checkpoint filename"):
        training._latest_checkpoint(tmp_path)
