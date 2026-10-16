"""Focused tests for common training dispatch and publication boundaries."""

from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import Learner, MetricsToTrack, TrainingMetrics
from sageflex.algorithms.ippo import IPPO
from sageflex.algorithms.mappo import PRDL_MAPPO
from sageflex.data.scenario import (
    EpisodeMetadata,
    EpisodeBatchWithMetadata,
    EpisodeScheduleSnapshot,
)
from sageflex.experiments import tracking as tracking_module
from sageflex.experiments import training, validation
from sageflex.experiments.artifacts import MetricRecord, read_metrics
from sageflex.experiments.training import (
    _create_bundle,
    _compute_training_group,
    _verified_config_path,
    _compile_first_update,
    run_training,
)
from sageflex.utils.config_loader import load_config


@struct.dataclass
class _ToyLearnerState:
    value: jax.Array  # float32 scalar
    update_count: jax.Array  # int32 scalar


class _ToyIterator:
    def __init__(self, cursor: int = 0) -> None:
        self.cursor = cursor
        self.closed = False

    def __next__(self) -> EpisodeBatchWithMetadata:
        if self.closed:
            raise RuntimeError("closed")
        source_id = self.cursor % 3
        self.cursor = (self.cursor + 1) % 3
        values = jnp.asarray([[[source_id + 1.0]]], dtype=jnp.float32)
        return EpisodeBatchWithMetadata(
            profiles={"toy": {"value": values}},
            metadata=(
                EpisodeMetadata(
                    source_block_id=source_id,
                    timeline_start=source_id,
                    timeline_end=source_id,
                    manifest_step=1,
                ),
            ),
        )

    def snapshot(self) -> EpisodeScheduleSnapshot:
        return EpisodeScheduleSnapshot(
            split="train",
            order=(0, 1, 2),
            cursor=self.cursor,
            repeat_count=0,
            batch_size=1,
            seed=0,
            shuffle=False,
            repeat=True,
        )

    def close(self) -> None:
        self.closed = True


class _ToyScenarios:
    assignment_summary = "Toy scenarios"
    data_assignments = [
        {
            "target_kind": "agent",
            "path": "toy.csv",
            "assignment_mode": "shared",
            "agent_name": "toy",
            "source_id": "profile_0",
        },
    ]
    profile_cache_hit = True
    data_storage = "memory"
    compact_bytes = 4
    episode_batch_bytes = 4

    def batches(self, **kwargs) -> _ToyIterator:
        del kwargs
        return _ToyIterator()

    def restore_batches(
        self, snapshot: EpisodeScheduleSnapshot
    ) -> _ToyIterator:
        return _ToyIterator(snapshot.cursor)


class _InterruptingIterator(_ToyIterator):
    def __next__(self) -> EpisodeBatchWithMetadata:
        if self.cursor == 2:
            raise KeyboardInterrupt
        return super().__next__()


def _learner(total_updates: int = 3) -> Learner:
    def initialize(key):
        del key
        return _ToyLearnerState(
            value=jnp.asarray(0.0, dtype=jnp.float32),
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    @jax.jit
    def update(state, profiles):
        increment = profiles["toy"]["value"].sum()
        next_state = state.replace(
            value=state.value + increment,
            update_count=state.update_count + jnp.int32(1),
        )
        return next_state, TrainingMetrics(metric_values=next_state.value[None])

    return Learner(
        total_updates=total_updates,
        steps_per_environment_per_update=1,
        metric_names=("value",),
        initialize=initialize,
        update=update,
        build_policy=lambda state: state,
        export_policy=lambda state, metadata: None,
        serialize_state=serialization.to_bytes,
        restore_state=serialization.from_bytes,
    )


class _RecordingBundle:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.mkdir()
        (self.path / "policies").mkdir()
        self.identity = SimpleNamespace(fingerprint="local-run")
        self.details: dict[str, object] = {}

    def update_details(self, details) -> None:
        self.details.update(details)


class _RecordingTracker:
    def __init__(self, *, fail_initial_log: bool = False) -> None:
        self.fail_initial_log = fail_initial_log
        self.finished = False
        self.evaluations = []

    def log_chunk(self, step, scalars) -> None:
        del scalars
        if self.fail_initial_log and step == 0:
            raise RuntimeError("initial tracking failed")

    def log_evaluation(
        self,
        step,
        split,
        scalars,
        *,
        seed,
        evaluation_id=None,
        scope="seed",
    ) -> None:
        self.evaluations.append(
            {
                "step": step,
                "split": split,
                "scalars": dict(scalars),
                "seed": seed,
                "evaluation_id": evaluation_id,
                "scope": scope,
            }
        )

    def log_artifact_metadata(self, name, metadata) -> None:
        del name, metadata

    def finish(self) -> None:
        self.finished = True


def _run_with_recording_shell(
    tmp_path: Path,
    monkeypatch,
    tracker: _RecordingTracker,
    *,
    final_policy_error: bool,
    learner: Learner | None = None,
) -> tuple[_RecordingBundle, SimpleNamespace]:
    config = SimpleNamespace(
        algorithm="toy",
        seed=0,
        training_episode_order_seed=1,
        num_parallel_envs=1,
        updates_per_chunk=1,
        checkpoint_interval_chunks=1,
        validation_fraction=0.0,
        validation_interval_chunks=1,
        selection_strategy="final",
        validation_seeds=(),
        constraint_mode="soft",
        feasibility_tolerance=None,
        constraint_penalties={},
        log_each_update=False,
        evaluation_seed=0,
        tracking_mode="disabled",
        tracking_entity=None,
        tracking_project="sageflex-tests",
    )
    runtime = SimpleNamespace(
        learner=learner if learner is not None else _learner(total_updates=1),
        episode_provider=_ToyScenarios(),
        environment=SimpleNamespace(network=SimpleNamespace()),
        environment_metadata=object(),
        resolved=SimpleNamespace(
            config=config,
            algorithm_definition=SimpleNamespace(
                metrics_to_track=MetricsToTrack()
            ),
        ),
    )
    documents = SimpleNamespace(config={}, normalization=object())
    bundle = _RecordingBundle(tmp_path / "run")

    @contextmanager
    def experiment(*args, **kwargs):
        del args, kwargs
        yield runtime

    monkeypatch.setattr(
        "sageflex.experiments.training._verified_config_path",
        lambda config, config_path: Path("config.py"),
    )
    monkeypatch.setattr("sageflex.experiments.training.build_experiment", experiment)
    monkeypatch.setattr(
        "sageflex.experiments.training._build_run_documents",
        lambda runtime: documents,
    )
    monkeypatch.setattr(
        "sageflex.experiments.training._create_bundle",
        lambda *args, **kwargs: bundle,
    )
    monkeypatch.setattr(
        "sageflex.experiments.training._save_resume_checkpoint",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "sageflex.experiments.training.create_experiment_tracker",
        lambda *args, **kwargs: tracker,
    )
    monkeypatch.setattr(
        "sageflex.experiments.training.environment_metadata_document",
        lambda metadata: {},
    )
    if final_policy_error:

        def fail_policy_publication(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("policy publication failed")

        monkeypatch.setattr(
            "sageflex.experiments.training.save_policy_artifact",
            fail_policy_publication,
        )
    else:
        monkeypatch.setattr(
            "sageflex.experiments.training.save_policy_artifact",
            lambda *args, **kwargs: None,
        )

    return bundle, config


def test_warmup_compiles_without_consuming_a_scenario() -> None:
    learner = _learner()
    state = learner.initialize(jax.random.PRNGKey(0))
    iterator = _ToyIterator()
    runtime = SimpleNamespace(episode_provider=_ToyScenarios())

    _, metrics, episode_ids, restored = _compile_first_update(
        learner, state, iterator, runtime
    )

    assert iterator.closed
    assert restored.snapshot().cursor == 0
    assert float(state.value) == 0.0
    np.testing.assert_array_equal(metrics, [1.0])
    assert episode_ids == (0,)


def _toy_training_run(learner, state, iterator):
    return SimpleNamespace(
        learner=learner, learner_state=state, iterator=iterator,
        runtime=SimpleNamespace(
            episode_provider=_ToyScenarios(),
            resolved=SimpleNamespace(config=SimpleNamespace(log_each_update=False, seed=0)),
        ),
        completed_updates=0, interrupted=False,
    )


def test_common_chunk_dispatch_retains_only_metric_vectors() -> None:
    learner = _learner()
    state = learner.initialize(jax.random.PRNGKey(0))
    calls = []

    class RecordingIterator(_ToyIterator):
        def __next__(self):
            calls.append("read")
            return super().__next__()

    def update(state, profiles):
        calls.append("update")
        return learner.update(state, profiles)

    run = _toy_training_run(
        replace(learner, update=update), state, RecordingIterator(),
    )
    ((rows, episode_ids),) = _compute_training_group((run,), 3, {})

    assert not run.interrupted
    assert calls == ["read", "update"] * 3
    assert float(run.learner_state.value) == 6.0
    assert int(run.learner_state.update_count) == 3
    assert episode_ids == (0, 1, 2)
    assert len(rows) == 3
    assert all(row.shape == (1,) and row.dtype == jnp.float32 for row in rows)
    assert run.iterator.snapshot().cursor == 0


def test_interrupted_chunk_rolls_back_state_and_scenario_schedule() -> None:
    learner = _learner()
    initial_state = learner.initialize(jax.random.PRNGKey(0))
    run = _toy_training_run(learner, initial_state, _InterruptingIterator())
    ((rows, episode_ids),) = _compute_training_group((run,), 3, {})

    assert run.interrupted
    assert rows == []
    assert episode_ids == ()
    assert float(run.learner_state.value) == float(initial_state.value) == 0.0
    assert int(run.learner_state.update_count) == 0
    assert run.iterator.snapshot().cursor == 0


def test_training_rejects_a_config_source_with_different_resolved_values() -> None:
    path = Path("conf/hems/ippo_smoke_2node.py").resolve()
    config = load_config(str(path))

    with pytest.raises(ValueError, match="does not reconstruct"):
        _verified_config_path(
            replace(config, learning_rate=config.learning_rate * 2.0),
            path,
        )


def test_training_requires_reconstructable_config_source() -> None:
    config = load_config("conf/hems/ippo_smoke_2node.py")

    with pytest.raises(ValueError, match="requires a config loaded"):
        _verified_config_path(replace(config, config_source_path=None), None)


def test_soft_validation_selection_maximizes_episode_return() -> None:
    records = tuple(
        MetricRecord(
            kind="evaluation",
            split="validation",
            step=step,
            sample_count=1,
            seed=0,
            episode_ids=(step,),
            metrics={
                "episode_return_mean": value,
                "economic_cost_mean": 10.0,
                "normalized_constraint_violation_mean": 0.1,
            },
            wall_time_seconds=0.0,
        )
        for step, value in ((1, 2.0), (2, 4.0), (3, 4.0))
    )

    selected = validation.select_best_validation(records, "soft", None, (0,))
    assert selected is not None
    assert selected.episode_return_mean == 4.0
    assert selected.step == 2


def test_training_tracking_keeps_headlines_and_ppo_diagnostics() -> None:
    metrics = {
        "episode_return_mean": 3.0,
        "cost": 2.0,
        "normalized_constraint_violation_mean": 0.1,
        "actor_loss": 9.0,
        "critic_loss": 8.0,
        "entropy": 0.7,
        "ratio": 1.01,
        "approx_kl": 0.02,
        "clip_fraction": 0.15,
        "policy_std_mean": 0.8,
        "vio_soc_step": 4.0,
        "lam_soc_step": 5.0,
    }

    assert IPPO.metrics_to_track.select(metrics) == {
        "episode_return_mean": 3.0,
        "cost": 2.0,
        "normalized_constraint_violation_mean": 0.1,
        "actor_loss": 9.0,
        "critic_loss": 8.0,
        "entropy": 0.7,
        "approx_kl": 0.02,
        "clip_fraction": 0.15,
        "policy_std_mean": 0.8,
    }
    assert PRDL_MAPPO.metrics_to_track.select(metrics) == {
        "episode_return_mean": 3.0,
        "cost": 2.0,
        "normalized_constraint_violation_mean": 0.1,
        "actor_loss": 9.0,
        "critic_loss": 8.0,
        "entropy": 0.7,
        "approx_kl": 0.02,
        "clip_fraction": 0.15,
        "policy_std_mean": 0.8,
    }
def test_hard_validation_selection_is_feasibility_first() -> None:
    records = tuple(
        MetricRecord(
            kind="evaluation",
            split="validation",
            step=step,
            sample_count=1,
            seed=seed,
            episode_ids=(step,),
            metrics={
                "economic_cost_mean": cost,
                "normalized_constraint_violation_mean": violation,
            },
            wall_time_seconds=0.0,
        )
        for step, seed, cost, violation in (
            (0, 3, 1.0, 0.01),
            (0, 7, 1.0, 0.02),
            (10, 3, 9.0, 0.0005),
            (10, 7, 9.0, 0.0008),
        )
    )

    selected = validation.select_best_validation(records, "hard", 1e-3, (3, 7))

    assert selected is not None
    assert selected.feasible is True
    assert selected.step == 10


def test_publish_validation_records_each_seed_and_reports_selection(
    tmp_path, monkeypatch, capsys
) -> None:
    bundle = _RecordingBundle(tmp_path / "run")
    config = SimpleNamespace(
        constraint_mode="soft",
        feasibility_tolerance=None,
    )
    runtime = SimpleNamespace(
        environment_metadata=object(),
        resolved=SimpleNamespace(config=config),
    )
    learner = SimpleNamespace(export_policy=lambda state, metadata: object())
    episodes = (SimpleNamespace(source_block_id=5),)
    result = SimpleNamespace(
        per_seed=(
            SimpleNamespace(
                seed=3,
                aggregate=SimpleNamespace(
                    metrics={
                        "episode_return_mean": 8.0,
                        "economic_cost_mean": 4.0,
                        "normalized_constraint_violation_mean": 0.2,
                        "economic_cost_std": 1.0,
                    },
                    step_count=1,
                ),
                episodes=episodes,
                wall_time_seconds=1.0,
            ),
            SimpleNamespace(
                seed=7,
                aggregate=SimpleNamespace(
                    metrics={
                        "episode_return_mean": 6.0,
                        "economic_cost_mean": 2.0,
                        "normalized_constraint_violation_mean": 0.4,
                        "economic_cost_std": 5.0,
                    },
                    step_count=1,
                ),
                episodes=episodes,
                wall_time_seconds=1.5,
            ),
        ),
        aggregate=SimpleNamespace(
            metrics={"economic_cost_mean": 3.0, "economic_cost_std": 99.0}
        ),
    )
    monkeypatch.setattr(
        validation,
        "aggregate_metrics",
        lambda aggregate: aggregate.metrics,
    )
    monkeypatch.setattr(
        validation,
        "environment_metadata_document",
        lambda metadata: {},
    )

    def save(path, *args, **kwargs):
        del args, kwargs
        path.write_bytes(b"policy")

    monkeypatch.setattr(validation, "save_policy_artifact", save)

    tracker = _RecordingTracker()
    selected = validation.publish_validation(
        runtime,
        learner,
        object(),
        bundle,
        tracker,
        result,
        0,
        None,
    )

    assert selected.episode_return_mean == 7.0
    assert selected.step == 0
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [
        (record.seed, record.metrics["economic_cost_mean"])
        for record in records
    ] == [(3, 4.0), (7, 2.0)]
    selection = json.loads(
        (bundle.path / "selection.json").read_text(encoding="utf-8")
    )
    assert selection["validation_seeds"] == [3, 7]
    assert selection["seed_aggregation"] == "mean"
    aggregate_event = next(
        event for event in tracker.evaluations if event["scope"] == "aggregate"
    )
    assert tracker.evaluations == [aggregate_event]
    assert aggregate_event["scalars"] == pytest.approx({
        "episode_return_mean": 7.0,
        "economic_cost_mean": 3.0,
        "normalized_constraint_violation_mean": 0.3,
    })
    assert "Validation | step=0 | seeds=2" in capsys.readouterr().out


def test_validation_tracking_recovers_only_missing_persisted_events(tmp_path):
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    records = tuple(
        MetricRecord(
            kind="evaluation",
            split="validation",
            step=4,
            sample_count=1,
            seed=seed,
            episode_ids=(5,),
            metrics={
                "episode_return_mean": value,
                "economic_cost_mean": value,
                "normalized_constraint_violation_mean": 0.0,
            },
            wall_time_seconds=0.1,
        )
        for seed, value in ((3, 4.0), (7, 2.0))
    )

    class PersistingSink:
        def __init__(self, fail_on_call=None):
            self.fail_on_call = fail_on_call
            self.calls = []

        def log_evaluation(
            self,
            step,
            split,
            scalars,
            *,
            seed,
            evaluation_id=None,
            scope="seed",
        ):
            self.calls.append((scope, seed))
            if len(self.calls) == self.fail_on_call:
                raise RuntimeError("tracking interrupted")
            tracking_module._append_local_event(
                run_directory,
                {
                    "schema_version": tracking_module.TRACKING_VERSION,
                    "kind": "evaluation",
                    "step": step,
                    "split": split,
                    "seed": seed,
                    "evaluation_id": evaluation_id,
                    "scope": scope,
                    "scalars": dict(scalars),
                },
            )

    interrupted = PersistingSink(fail_on_call=1)
    with pytest.raises(RuntimeError, match="tracking interrupted"):
        validation.log_validation_tracking(
            interrupted,
            run_directory,
            records,
            validation.selection_from_records(records, "soft", None),
        )

    resumed = PersistingSink()
    validation.log_validation_tracking(
        resumed,
        run_directory,
        records,
        validation.selection_from_records(records, "soft", None),
    )
    assert resumed.calls == [("aggregate", None)]

    already_complete = PersistingSink()
    validation.log_validation_tracking(
        already_complete,
        run_directory,
        records,
        validation.selection_from_records(records, "soft", None),
    )
    assert already_complete.calls == []


def test_finalization_failure_marks_run_and_finishes_sink(
    tmp_path, monkeypatch
) -> None:
    tracker = _RecordingTracker()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        tracker,
        final_policy_error=True,
    )

    with pytest.raises(RuntimeError, match="policy publication failed"):
        run_training(config)

    assert bundle.details["status"] == "failed"
    assert bundle.details["last_failure"] == {
        "stage": "final_policy_publication",
        "error_type": "RuntimeError",
    }
    assert tracker.finished


def test_training_metric_records_one_chunk_operation_duration(
    tmp_path, monkeypatch
) -> None:
    tracker = _RecordingTracker()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        tracker,
        final_policy_error=False,
    )
    clock = iter((10.0, 12.0, 20.0, 30.0, 33.0, 40.0))
    monkeypatch.setattr(
        training, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )

    run_training(config)

    records = read_metrics(bundle.path / "metrics.jsonl")
    assert len(records) == 1
    assert records[0].wall_time_seconds == 3.0


def test_training_output_supports_redirected_windows_console(
    tmp_path, monkeypatch, capsys,
) -> None:
    _, config = _run_with_recording_shell(
        tmp_path, monkeypatch, _RecordingTracker(), final_policy_error=False,
    )

    run_training(config)

    output = capsys.readouterr().out
    assert "Full data assignments:" in output
    # Redirected Windows stdout can use cp1252 instead of pytest's Unicode capture.
    output.encode("cp1252")


def test_invalid_gradient_warning_is_once_and_keeps_all_metrics(
    tmp_path, monkeypatch, capsys,
) -> None:
    learner = _learner(total_updates=3)

    def update(state, profiles):
        next_state, metrics = learner.update(state, profiles)
        return next_state, TrainingMetrics(metric_values=metrics.metric_values / 10)

    warning_learner = replace(
        learner,
        metric_names=("invalid_environment_gradient_fraction",),
        update=update,
    )
    bundle, config = _run_with_recording_shell(
        tmp_path, monkeypatch, _RecordingTracker(),
        final_policy_error=False, learner=warning_learner,
    )

    run_training(config)

    output = capsys.readouterr().out
    assert output.count("WARNING: Skipped environment-gradient rollout rows") == 1
    assert "SpineAX/cuDSS" in output
    assert "does not guarantee" in output
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [record.step for record in records] == [1, 2, 3]
    assert [
        record.metrics["invalid_environment_gradient_fraction"] for record in records
    ] == pytest.approx([0.1, 0.3, 0.6])


@pytest.mark.parametrize("starts_with_partial", [False, True])
def test_all_rejected_gradients_escalate_without_stopping_training(
    tmp_path, monkeypatch, capsys, starts_with_partial,
) -> None:
    learner = _learner(total_updates=3)

    def update(state, profiles):
        next_state, _ = learner.update(state, profiles)
        all_rejected_fraction = jnp.mean(jnp.ones((41,), dtype=jnp.bool_))
        fraction = jnp.where(
            starts_with_partial & (state.update_count == 0), 0.1, all_rejected_fraction,
        )
        return next_state, TrainingMetrics(metric_values=jnp.asarray([fraction]))

    warning_learner = replace(
        learner, metric_names=("invalid_environment_gradient_fraction",), update=update,
    )
    bundle, config = _run_with_recording_shell(
        tmp_path, monkeypatch, _RecordingTracker(),
        final_policy_error=False, learner=warning_learner,
    )
    run_training(config)

    output = capsys.readouterr()
    first_rejected_update = 2 if starts_with_partial else 1
    assert output.err.count("CRITICAL WARNING: ALL ENVIRONMENT GRADIENTS REJECTED") == 1
    assert f"Updates {first_rejected_update}-{first_rejected_update}" in output.err
    assert "Do not interpret run completion as successful training" in output.err
    assert "No solver is switched automatically" in output.err
    assert "This run segment includes updates with no usable environment gradients" in output.err
    assert output.out.count("WARNING: Skipped environment-gradient rollout rows") == int(
        starts_with_partial
    )
    assert "Training completed: 3/3 updates" in output.out
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [record.step for record in records] == [1, 2, 3]
    assert [record.metrics["invalid_environment_gradient_fraction"] for record in records] == pytest.approx(
        [0.1 if starts_with_partial else 1.0, 1.0, 1.0]
    )


def _initial_bundle_shell(
    tmp_path: Path,
) -> tuple[Path, SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    output_path = tmp_path / "run"
    config = SimpleNamespace(
        run_name="atomic",
        algorithm="toy",
        runs_directory=tmp_path,
        seed=0,
        training_episode_order_seed=1,
        evaluation_seed=2,
        validation_seeds=(),
        learning_rate=1e-3,
        updates_per_chunk=1,
        checkpoint_interval_chunks=1,
    )
    runtime = SimpleNamespace(
        resolved=SimpleNamespace(
            config=config,
            algorithm_definition=SimpleNamespace(name="toy"),
            config_path=None,
        ),
        episode_provider=_ToyScenarios(),
    )
    documents = SimpleNamespace(
        environment={},
        shapes={},
        config={},
        dataset=object(),
        normalization=object(),
        source=object(),
        source_patch=None,
        local_sources={},
        runtime={},
    )
    return output_path, config, runtime, documents


def test_bundle_is_not_published_without_update_zero_checkpoint(
    tmp_path, monkeypatch
) -> None:
    output_path, config, runtime, documents = _initial_bundle_shell(tmp_path)

    def create_staged_bundle(path, **kwargs):
        del kwargs
        staged_path = Path(path)
        staged_path.mkdir(parents=True)
        return SimpleNamespace(path=staged_path, identity=object())

    def fail_checkpoint(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("checkpoint failed")

    monkeypatch.setattr(
        training.RunBundle, "create", staticmethod(create_staged_bundle)
    )
    monkeypatch.setattr(training, "append_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "_save_resume_checkpoint", fail_checkpoint)

    with pytest.raises(RuntimeError, match="checkpoint failed"):
        _create_bundle(
            runtime,
            documents,
            compile_seconds=1.0,
            output_directory=output_path,
            learner=_learner(total_updates=1),
            initial_learner_state=object(),
            iterator=_ToyIterator(),
            initial_metrics=np.asarray([1.0], dtype=np.float32),
            initial_episode_ids=(0,),
        )

    assert not output_path.exists()
    assert not tuple(tmp_path.glob(".*.initializing"))
