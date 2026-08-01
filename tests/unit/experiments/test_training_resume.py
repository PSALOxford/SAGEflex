"""End-to-end deterministic evidence for transactional chunk resume."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sageflex.experiments import training
from sageflex.experiments.artifacts import RunBundle, read_metrics
from sageflex.experiments.evaluation import run_evaluation
from sageflex.utils.config_loader import load_config


ROOT = Path(__file__).resolve().parents[3]
BASE_CONFIG = ROOT / "conf" / "ippo_hems_smoke_2node.py"
PROFILE_DATA = (ROOT / "src/sageflex/data/envs/example_device_data").resolve()


def _config_file(tmp_path: Path) -> Path:
    path = tmp_path / "resume_config.py"
    path.write_text(
        BASE_CONFIG.read_text(encoding="utf-8")
        + "\nconfig['num_primal_steps'] = 4\n"
        + "config['chunk_updates'] = 2\n"
        + "config['checkpoint_every_chunks'] = 1\n"
        + "config['validation_prop'] = 0.0\n"
        + f"config['profile_data']['path'] = {str(PROFILE_DATA)!r}\n"
        + f"config['run_root'] = {str(tmp_path / 'runs')!r}\n",
        encoding="utf-8",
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


def test_interrupted_resume_matches_uninterrupted_run(tmp_path, monkeypatch):
    config_path = _config_file(tmp_path)
    config = load_config(str(config_path))
    uninterrupted = training.run_training(config)

    completed_bytes = _bundle_bytes(uninterrupted.run_dir)
    with pytest.raises(ValueError, match="already completed; nothing to resume"):
        training.run_training(config, resume_from=uninterrupted.run_dir)
    assert _bundle_bytes(uninterrupted.run_dir) == completed_bytes

    original = training._learn_updates
    chunk_calls = 0

    def interrupt_second_chunk(*args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        if chunk_calls == 2:
            learner_state = args[1]
            iterator = args[2]
            return learner_state, iterator, [], (), True
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "_learn_updates", interrupt_second_chunk)
    interrupted = training.run_training(config)
    assert interrupted.interrupted
    assert interrupted.completed_updates == 2

    monkeypatch.setattr(training, "_learn_updates", original)
    resumed = training.run_training(
        config,
        resume_from=interrupted.run_dir,
    )

    assert not resumed.interrupted
    assert resumed.completed_updates == uninterrupted.completed_updates == 4
    assert (
        RunBundle.open(resumed.run_dir).identity
        == RunBundle.open(uninterrupted.run_dir).identity
    )
    assert _scientific_metrics(resumed.run_dir) == _scientific_metrics(
        uninterrupted.run_dir
    )
    assert (resumed.run_dir / "policies" / "final.msgpack").read_bytes() == (
        uninterrupted.run_dir / "policies" / "final.msgpack"
    ).read_bytes()
    assert (
        resumed.run_dir / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes() == (
        uninterrupted.run_dir / "checkpoints" / "resume_00000004.msgpack"
    ).read_bytes()
    assert json.loads((resumed.run_dir / "selection.json").read_text()) == (
        json.loads((uninterrupted.run_dir / "selection.json").read_text())
    )

    config_path.unlink()
    evaluation = run_evaluation(
        uninterrupted.run_dir,
        evaluation_seeds=(5,),
        max_episodes=1,
    )
    assert evaluation.aggregate.episode_count == 1


def test_checkpoint_failure_becomes_history_after_successful_resume(
    tmp_path, monkeypatch
) -> None:
    config_path = _config_file(tmp_path)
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
        (resumed.run_dir / "metadata.json").read_text(encoding="utf-8")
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
