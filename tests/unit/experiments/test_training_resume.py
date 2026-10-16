"""End-to-end deterministic evidence for transactional chunk resume."""

from __future__ import annotations

from dataclasses import replace
import gc
import json
from pathlib import Path
import weakref

import jax
import numpy as np
import pytest

from sageflex.algorithms.ippo import IPPOLearnerState
from sageflex.experiments import training, validation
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


def test_seed_batch_retains_independent_metrics_and_policy_selection(
    tmp_path, create_verified_data_package, monkeypatch,
):
    """Batching must not mix seed state, episode schedules, or validation scores."""
    learner_references = []
    build_experiment = training.build_experiment

    def record_learner_lifetime(*args, **kwargs):
        runtime = build_experiment(*args, **kwargs)
        learner_references.append(weakref.ref(runtime.learner.update.__self__))
        return runtime

    monkeypatch.setattr(training, "build_experiment", record_learner_lifetime)
    base = _validation_config_file(tmp_path, create_verified_data_package)
    paths = []
    for seed in (3, 7):
        path = tmp_path / f"seed_{seed}.py"
        path.write_text(base.read_text() + f"\nconfig['seed'] = {seed}\n")
        paths.append(path)
    configs = tuple(load_config(path) for path in paths)
    serial = tuple(
        training.run_training(config, output_directory=tmp_path / f"serial_{config.seed}")
        for config in configs
    )
    batched = training.run_seed_training(
        configs, output_directories=tuple(tmp_path / f"batch_{config.seed}" for config in configs),
    )
    for reference, observed in zip(serial, batched, strict=True):
        assert observed.completed_updates == reference.completed_updates == 4
        expected_metrics = _scientific_metrics(reference.run_directory)
        actual_metrics = _scientific_metrics(observed.run_directory)
        assert len(actual_metrics) == len(expected_metrics)
        for expected, actual in zip(expected_metrics, actual_metrics, strict=True):
            assert {k: v for k, v in actual.items() if k != "metrics"} == {
                k: v for k, v in expected.items() if k != "metrics"
            }
            assert actual["metrics"].keys() == expected["metrics"].keys()
            np.testing.assert_allclose(
                list(actual["metrics"].values()), list(expected["metrics"].values()),
                rtol=2e-5, atol=2e-6,
            )
        expected_selection = json.loads((reference.run_directory / "selection.json").read_text())
        actual_selection = json.loads((observed.run_directory / "selection.json").read_text())
        assert actual_selection["step"] == expected_selection["step"]
        assert RunBundle.open(observed.run_directory).identity == RunBundle.open(reference.run_directory).identity

    # A completed sweep must not retain learners through a global JIT cache.
    gc.collect()
    assert all(reference() is None for reference in learner_references)


def test_seed_batch_resumes_uneven_checkpoints_and_stops_all_groups(
    tmp_path, create_verified_data_package, monkeypatch,
):
    """A failed seed write and later Ctrl-C must not reset or advance peer seeds."""
    base = _config_file(tmp_path, create_verified_data_package)
    paths = []
    for seed in (3, 7):
        path = tmp_path / f"seed_{seed}.py"
        path.write_text(
            base.read_text() + f"\nconfig['seed'] = {seed}\nconfig['updates_per_chunk'] = 3\n"
        )
        paths.append(path)
    configs = tuple(load_config(path) for path in paths)
    directories = tuple(tmp_path / f"batch_{config.seed}" for config in configs)
    save_checkpoint = training._save_resume_checkpoint

    def fail_second_seed(
        bundle, learner, host_state, iterator, normalization,
        completed_updates, sample_count, chunk_count, config,
    ):
        if config.seed == 7 and completed_updates == 3:
            raise OSError("checkpoint disk failure")
        return save_checkpoint(
            bundle, learner, host_state, iterator, normalization,
            completed_updates, sample_count, chunk_count, config,
        )

    with monkeypatch.context() as failure:
        failure.setattr(training, "_save_resume_checkpoint", fail_second_seed)
        with pytest.raises(OSError, match="checkpoint disk failure"):
            training.run_seed_training(configs, output_directories=directories)
    stages = [
        json.loads((directory / "metadata.json").read_text())["details"]["last_failure"]["stage"]
        for directory in directories
    ]
    assert stages == ["peer_run_failure", "checkpoint_publication"]

    read_batch = training.EpisodeBatchIterator.__next__
    reads = 0

    def interrupt_first_compute(*args, **kwargs):
        nonlocal reads
        reads += 1
        if reads == 3:  # Both restored seeds have completed diagnostic warm-up.
            raise KeyboardInterrupt
        return read_batch(*args, **kwargs)

    with monkeypatch.context() as interruption:
        interruption.setattr(training.EpisodeBatchIterator, "__next__", interrupt_first_compute)
        stopped = training.run_seed_training(
            configs, output_directories=directories, resume_from=directories,
        )
    assert reads == 3  # The second, longer group must not run after Ctrl-C.
    assert [run.completed_updates for run in stopped] == [3, 0]
    assert all(run.interrupted for run in stopped)
    resumed = training.run_seed_training(
        configs, output_directories=directories, resume_from=directories,
    )
    assert all(run.completed_updates == 4 and not run.interrupted for run in resumed)
    for directory in directories:
        assert [record.step for record in read_metrics(directory / "metrics.jsonl") if record.kind == "train"] == [0, 3, 4]


def test_finalization_resume_preserves_recorded_training_metrics(
    tmp_path, create_verified_data_package, monkeypatch,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    config = load_config(config_path)

    def fail_policy_publication(*args, **kwargs):
        raise OSError("Final policy publication interrupted")

    with monkeypatch.context() as failures:
        failures.setattr(training, "save_policy_artifact", fail_policy_publication)
        with pytest.raises(OSError, match="Final policy publication interrupted"):
            training.run_training(config)

    run_directory = next((tmp_path / "runs").iterdir())
    recorded_metrics = read_metrics(run_directory / "metrics.jsonl")
    last_training = next(
        record for record in reversed(recorded_metrics) if record.kind == "train"
    )
    assert last_training.step == 4
    checkpoint_path = run_directory / "checkpoints" / "resume_00000004.msgpack"
    checkpoint = checkpoint_path.read_bytes()

    resumed = training.run_training(config, resume_from=run_directory)
    assert resumed.completed_updates == 4
    assert not resumed.interrupted
    assert checkpoint_path.read_bytes() == checkpoint
    assert read_metrics(run_directory / "metrics.jsonl") == recorded_metrics
    assert resumed.metric_summary == dict(last_training.metrics)
    details = json.loads((run_directory / "metadata.json").read_text())["details"]
    assert details["status"] == "completed"
    assert details["last_resume_compile_seconds"] == 0.0
    evaluated = run_evaluation(run_directory, evaluation_seeds=(5,), max_episodes=1)
    assert evaluated.aggregate.episode_count == 1


def test_training_and_saved_run_evaluation_accept_network_array_parameters(
    tmp_path, create_verified_data_package,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    config_path.write_text(
        config_path.read_text()
        + """
from flax import struct
import jax
import jax.numpy as jnp
from sageflex.envs.networks import CopperPlateNetwork

@struct.dataclass
class MeterEfficiencyNetwork(CopperPlateNetwork):
    efficiency: jax.Array = struct.field(
        default_factory=lambda: jnp.asarray([0.8], dtype=jnp.float32)
    )

    def step(self, state, p_kW, q_kVAr, profile_values=None):
        return super().step(
            state, p_kW * self.efficiency, q_kVAr, profile_values
        )

config['environment_options'] = dict(network=MeterEfficiencyNetwork(
    num_meters=1,
    substation_import_limit_kW=20.0,
    substation_export_limit_kW=20.0,
))
""",
        encoding="utf-8",
    )
    trained = training.run_training(load_config(config_path))
    assert trained.completed_updates == 4
    assert not trained.interrupted
    saved = json.loads((trained.run_directory / "resolved_config.json").read_text())
    efficiency = saved["config"]["environment_options"]["network"]["efficiency"]["array"]
    assert efficiency["dtype"] == "float32"
    assert efficiency["shape"] == [1]
    assert efficiency["values"] == pytest.approx([0.8])

    # Evaluation must reconstruct the network from the saved source alone.
    config_path.unlink()
    evaluated = run_evaluation(
        trained.run_directory, evaluation_seeds=(5,), max_episodes=1,
    )
    assert evaluated.aggregate.episode_count == 1


@pytest.mark.parametrize("definition_file", ("config", "local_module", "deferred_module"))
def test_training_rejects_source_edits_after_config_loading(
    tmp_path, create_verified_data_package, definition_file,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    environment_source = """
from sageflex.envs import HEMS

REWARD_SCALE = 1.0

class ResearchHEMS(HEMS):
    def rewards(self, *args, **kwargs):
        rewards = super().rewards(*args, **kwargs)
        return {agent: reward * REWARD_SCALE for agent, reward in rewards.items()}
"""
    if definition_file == "deferred_module":
        edited_path = tmp_path / "reward_terms.py"
        edited_path.write_text("REWARD_SCALE = 1.0\n", encoding="utf-8")
        import_environment = environment_source.replace("REWARD_SCALE = 1.0", "").replace(
            "    def rewards(self, *args, **kwargs):",
            "    @staticmethod\n"
            "    def reward_scale():\n"
            "        from reward_terms import REWARD_SCALE\n"
            "        return REWARD_SCALE\n\n"
            "    def rewards(self, *args, **kwargs):\n"
            "        REWARD_SCALE = self.reward_scale()",
        )
    elif definition_file == "config":
        edited_path = config_path
        import_environment = environment_source
    else:
        edited_path = tmp_path / "research_env.py"
        edited_path.write_text(environment_source, encoding="utf-8")
        import_environment = "\nfrom research_env import ResearchHEMS\n"
    config_path.write_text(
        config_path.read_text() + import_environment
        + "\nconfig['environment'] = ResearchHEMS\n",
        encoding="utf-8",
    )
    config = load_config(config_path)
    if definition_file == "deferred_module":
        assert config.environment.reward_scale() == 1.0
    # Ordinary dataclass copies must retain their loader provenance too.
    config = replace(config)
    edited_path.write_text(
        edited_path.read_text().replace("REWARD_SCALE = 1.0", "REWARD_SCALE = 2.0"),
        encoding="utf-8",
    )

    # A notebook may retain the old class while its source on disk has changed.
    # Saving the new file beside a policy trained with the old class is invalid.
    with pytest.raises(ValueError, match="changed since.*load_config"):
        training.run_training(config)
    assert not (tmp_path / "runs").exists()

    refreshed = training.run_training(load_config(config_path))
    evaluated = run_evaluation(
        refreshed.run_directory, evaluation_seeds=(5,), max_episodes=1,
    )
    assert refreshed.completed_updates == 4
    assert evaluated.aggregate.episode_count == 1


def test_evaluation_caps_episode_limit_without_repeating_test_data(
    tmp_path, create_verified_data_package,
):
    config_path = _config_file(tmp_path, create_verified_data_package)
    trained = training.run_training(load_config(str(config_path)))
    test_ids = json.loads(
        (trained.run_directory / "dataset.json").read_text()
    )["dataset"]["split_episode_ids"]["test"]
    assert len(test_ids) == 2

    for mode in ("independent", "chronological_carry"):
        for limit in (1, 100):
            evaluated = run_evaluation(
                trained.run_directory,
                evaluation_seeds=(5,),
                mode=mode,
                max_episodes=limit,
            )
            assert evaluated.aggregate.episode_count == min(limit, len(test_ids))
            assert [
                episode.source_block_id for episode in evaluated.per_seed[0].episodes
            ] == test_ids[:limit]
            report = json.loads((trained.run_directory / "evaluation.json").read_text())
            assert report["protocol"]["requested_max_episodes"] == limit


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

    original = training._compute_training_group
    chunk_calls = 0

    def interrupt_second_chunk(*args, **kwargs):
        nonlocal chunk_calls
        chunk_calls += 1
        if chunk_calls == 2:
            for run in args[0]:
                run.interrupted = True
            return tuple(([], ()) for _ in args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(
        training, "_compute_training_group", interrupt_second_chunk
    )
    interrupted = training.run_training(config)
    assert interrupted.interrupted
    assert interrupted.completed_updates == 2
    # Stopping a resumed run before its first new chunk must not substitute
    # warm-up metrics for the last committed training result.
    chunk_calls = 1
    interrupted_again = training.run_training(
        config, resume_from=interrupted.run_directory,
    )
    assert interrupted_again.interrupted
    assert interrupted_again.completed_updates == 2
    assert interrupted_again.metric_summary == interrupted.metric_summary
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

    monkeypatch.setattr(training, "_compute_training_group", original)
    original_config = config_path.read_text()
    if max_resume_checkpoints is None:
        interrupted_bytes = _bundle_bytes(interrupted.run_directory)
        # A config file also owns executable scientific code. Do not ignore
        # arbitrary edits just because its resolved dataclass is unchanged.
        for source_edit in (
            "REWARD_SCALE = 2.0\n",
            "config['learning_rate'] = 0.02\n",
            "config['log_each_update'] = True\n",
        ):
            config_path.write_text(original_config + source_edit)
            with pytest.raises(ValueError, match="source_fingerprint"):
                training.run_training(
                    load_config(config_path), resume_from=interrupted.run_directory,
                    resume_options={"log_each_update": True},
                )
            assert _bundle_bytes(interrupted.run_directory) == interrupted_bytes
        config_path.write_text(original_config)
        for options, error in (
            ({"learning_rate": 0.02}, "Unsupported resume options"),
            ({"evaluation_batch_size": 0}, "evaluation_batch_size"),
        ):
            with pytest.raises(ValueError, match=error):
                training.run_training(
                    load_config(config_path), resume_from=interrupted.run_directory,
                    resume_options=options,
                )
        assert _bundle_bytes(interrupted.run_directory) == interrupted_bytes

    resumed = training.run_training(
        load_config(config_path),
        resume_from=interrupted.run_directory,
        resume_options={"log_each_update": True, "evaluation_batch_size": 2},
    )

    assert not resumed.interrupted
    assert resumed.completed_updates == uninterrupted.completed_updates == 4
    assert (resumed.run_directory / "config.py").read_text() == original_config
    resume_settings = json.loads(
        (resumed.run_directory / "metadata.json").read_text()
    )["details"]["last_resume_operational_config"]
    assert resume_settings["log_each_update"] is True
    assert resume_settings["evaluation_batch_size"] == 2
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


def test_evaluating_a_failed_run_does_not_break_resume(
    tmp_path, monkeypatch, create_verified_data_package,
):
    config = load_config(
        _validation_config_file(tmp_path, create_verified_data_package)
    )
    failed_run = tmp_path / "failed_validation"
    original_evaluate = validation.evaluate_validation
    validation_calls = 0

    def fail_second_validation(*args, **kwargs):
        nonlocal validation_calls
        validation_calls += 1
        if validation_calls == 2:
            raise RuntimeError("validation interrupted after checkpoint")
        return original_evaluate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(validation, "evaluate_validation", fail_second_validation)
        with pytest.raises(RuntimeError, match="validation interrupted"):
            training.run_training(config, output_directory=failed_run)

    # The update-2 checkpoint is durable, but final run metadata was not written.
    # Inspecting the already-selected policy must not make metric steps go back.
    evaluation = run_evaluation(
        failed_run, evaluation_seeds=(11,), max_episodes=1,
    )
    evaluation_steps = {
        record.step for record in read_metrics(failed_run / "metrics.jsonl")
        if record.split == "test"
    }
    resumed = training.run_training(config, resume_from=failed_run)
    assert evaluation.aggregate.episode_count == 1
    assert evaluation_steps == {2}
    assert resumed.completed_updates == 4
    assert not resumed.interrupted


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
    original_log = validation.log_validation_tracking
    publication_calls = 0

    def fail_first_tracking_publication(*args, **kwargs):
        nonlocal publication_calls
        publication_calls += 1
        if publication_calls == 1:
            raise RuntimeError("validation tracking interrupted")
        return original_log(*args, **kwargs)

    monkeypatch.setattr(
        validation,
        "log_validation_tracking",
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

    monkeypatch.setattr(validation, "log_validation_tracking", original_log)
    original_evaluate = validation.evaluate_validation
    resumed_evaluations = 0

    def count_resumed_evaluations(*args, **kwargs):
        nonlocal resumed_evaluations
        resumed_evaluations += 1
        return original_evaluate(*args, **kwargs)

    monkeypatch.setattr(
        validation,
        "evaluate_validation",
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
