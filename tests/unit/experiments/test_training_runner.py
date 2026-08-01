"""Focused tests for common training dispatch and publication boundaries."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sageflex.algorithms.api import Learner, TrainMetrics
from sageflex.data.scenario import (
    EpisodeMetadata,
    ScenarioBatch,
    ScenarioSnapshot,
)
from sageflex.experiments import training
from sageflex.experiments.artifacts import (
    CallableProvenance,
    MetricRecord,
    SourceProvenance,
    read_metrics,
)
from sageflex.experiments.training import (
    _best_validation,
    _build_run_documents,
    _cumulative_timing_details,
    _create_bundle,
    _learn_updates,
    _verified_config_path,
    _warmup,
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

    def __next__(self) -> ScenarioBatch:
        if self.closed:
            raise RuntimeError("closed")
        source_id = self.cursor % 3
        self.cursor = (self.cursor + 1) % 3
        values = jnp.asarray([[[source_id + 1.0]]], dtype=jnp.float32)
        return ScenarioBatch(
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

    def snapshot(self) -> ScenarioSnapshot:
        return ScenarioSnapshot(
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
    profile_cache_hit = True
    data_storage = "memory"
    compact_bytes = 4
    episode_batch_bytes = 4

    def batches(self, **kwargs) -> _ToyIterator:
        del kwargs
        return _ToyIterator()

    def restore_batches(self, snapshot: ScenarioSnapshot) -> _ToyIterator:
        return _ToyIterator(snapshot.cursor)


class _InterruptingIterator(_ToyIterator):
    def __next__(self) -> ScenarioBatch:
        if self.cursor == 2:
            raise KeyboardInterrupt
        return super().__next__()


def _learner(num_updates: int = 3) -> Learner:
    def init(key):
        del key
        return _ToyLearnerState(
            value=jnp.asarray(0.0, dtype=jnp.float32),
            update_count=jnp.asarray(0, dtype=jnp.int32),
        )

    @jax.jit
    def learn_chunk(state, profiles):
        increment = profiles["toy"]["value"].sum()
        next_state = state.replace(
            value=state.value + increment,
            update_count=state.update_count + jnp.int32(1),
        )
        return next_state, TrainMetrics(values=next_state.value[None])

    return Learner(
        num_updates=num_updates,
        episode_steps_per_update=1,
        metric_names=("value",),
        init=init,
        learn_chunk=learn_chunk,
        make_policy=lambda state: state,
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


class _RecordingSink:
    def __init__(self, *, fail_initial_log: bool = False) -> None:
        self.fail_initial_log = fail_initial_log
        self.finished = False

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
        del step, split, scalars, seed, evaluation_id, scope

    def log_artifact_metadata(self, name, metadata) -> None:
        del name, metadata

    def finish(self) -> None:
        self.finished = True


def _run_with_recording_shell(
    tmp_path: Path,
    monkeypatch,
    sink: _RecordingSink,
    *,
    final_policy_error: bool,
) -> tuple[_RecordingBundle, SimpleNamespace]:
    config = SimpleNamespace(
        seed=0,
        episodes_per_batch=1,
        chunk_updates=1,
        checkpoint_every_chunks=1,
        validation_prop=0.0,
        validation_every_chunks=1,
        debug_per_update=False,
        evaluation_seed=0,
        selection_metric="economic_cost_mean",
        selection_direction="minimize",
        tracking_mode="disabled",
        tracking_entity=None,
        tracking_project="sageflex-tests",
    )
    runtime = SimpleNamespace(
        learner=_learner(num_updates=1),
        scenarios=_ToyScenarios(),
        metadata=object(),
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
        "sageflex.experiments.training.create_tracking_sink",
        lambda *args, **kwargs: sink,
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
    state = learner.init(jax.random.PRNGKey(0))
    iterator = _ToyIterator()
    runtime = SimpleNamespace(scenarios=_ToyScenarios())

    _, metrics, episode_ids, restored = _warmup(learner, state, iterator, runtime)

    assert iterator.closed
    assert restored.snapshot().cursor == 0
    assert float(state.value) == 0.0
    np.testing.assert_array_equal(metrics, [1.0])
    assert episode_ids == (0,)


def test_common_chunk_dispatch_retains_only_metric_vectors() -> None:
    learner = _learner()
    state = learner.init(jax.random.PRNGKey(0))
    runtime = SimpleNamespace(scenarios=_ToyScenarios())

    state, iterator, rows, episode_ids, interrupted = _learn_updates(
        learner,
        state,
        _ToyIterator(),
        runtime,
        3,
        0,
        debug_per_update=False,
    )

    assert not interrupted
    assert float(state.value) == 6.0
    assert int(state.update_count) == 3
    assert episode_ids == (0, 1, 2)
    assert len(rows) == 3
    assert all(row.shape == (1,) and row.dtype == jnp.float32 for row in rows)
    assert iterator.snapshot().cursor == 0


def test_interrupted_chunk_rolls_back_state_and_scenario_schedule() -> None:
    learner = _learner()
    initial_state = learner.init(jax.random.PRNGKey(0))
    runtime = SimpleNamespace(scenarios=_ToyScenarios())

    state, iterator, rows, episode_ids, interrupted = _learn_updates(
        learner,
        initial_state,
        _InterruptingIterator(),
        runtime,
        3,
        0,
        debug_per_update=False,
    )

    assert interrupted
    assert rows == []
    assert episode_ids == ()
    assert float(state.value) == float(initial_state.value) == 0.0
    assert int(state.update_count) == 0
    assert iterator.snapshot().cursor == 0


def test_training_rejects_a_config_source_with_different_resolved_values() -> None:
    path = Path("conf/ippo_hems_smoke_2node.py").resolve()
    config = load_config(str(path))

    with pytest.raises(ValueError, match="does not reconstruct"):
        _verified_config_path(
            replace(config, learning_rate=config.learning_rate * 2.0),
            path,
        )


def test_training_requires_reconstructable_config_source() -> None:
    config = load_config("conf/ippo_hems_smoke_2node.py")

    with pytest.raises(ValueError, match="requires a config loaded"):
        _verified_config_path(replace(config, source_path=None), None)


def test_validation_selection_supports_explicit_maximize_direction() -> None:
    records = tuple(
        MetricRecord(
            kind="evaluation",
            split="validation",
            step=step,
            sample_count=1,
            seed=0,
            episode_ids=(step,),
            metrics={"reward_mean": value},
            wall_time_seconds=0.0,
        )
        for step, value in ((1, 2.0), (2, 4.0), (3, 4.0))
    )

    assert _best_validation(records, "reward_mean", "maximize") == (4.0, 2)


def test_initial_tracking_failure_marks_run_and_finishes_sink(
    tmp_path, monkeypatch
) -> None:
    sink = _RecordingSink(fail_initial_log=True)
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        sink,
        final_policy_error=False,
    )

    with pytest.raises(RuntimeError, match="initial tracking failed"):
        run_training(config)

    assert bundle.details == {
        "status": "failed",
        "last_failure": {
            "stage": "initial_tracking_log",
            "error_type": "RuntimeError",
        },
    }
    assert sink.finished


def test_finalization_failure_marks_run_and_finishes_sink(
    tmp_path, monkeypatch
) -> None:
    sink = _RecordingSink()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        sink,
        final_policy_error=True,
    )

    with pytest.raises(RuntimeError, match="policy publication failed"):
        run_training(config)

    assert bundle.details["status"] == "failed"
    assert bundle.details["last_failure"] == {
        "stage": "final_policy_publication",
        "error_type": "RuntimeError",
    }
    assert sink.finished


def test_training_metric_records_one_chunk_operation_duration(
    tmp_path, monkeypatch
) -> None:
    sink = _RecordingSink()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        sink,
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


def test_cumulative_timing_includes_previous_failed_segments() -> None:
    assert _cumulative_timing_details(
        previous_learner_seconds=2.0,
        previous_validation_seconds=3.0,
        previous_end_to_end_seconds=10.0,
        learner_seconds_segment=5.0,
        validation_seconds_segment=7.0,
        end_to_end_seconds_segment=20.0,
    ) == {
        "steady_seconds": 7.0,
        "learner_seconds": 7.0,
        "validation_seconds_including_compile": 10.0,
        "runner_seconds": 13.0,
        "end_to_end_training_seconds": 30.0,
    }


def test_failed_validation_time_is_not_misclassified_as_runner_time(
    tmp_path, monkeypatch
) -> None:
    sink = _RecordingSink()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        sink,
        final_policy_error=False,
    )
    config.validation_prop = 0.25
    clock = iter((10.0, 12.0, 20.0, 30.0, 33.0, 40.0, 45.0, 50.0))
    monkeypatch.setattr(
        training, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )

    def fail_validation(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("validation failed")

    monkeypatch.setattr(training, "_evaluate_validation", fail_validation)

    with pytest.raises(RuntimeError, match="validation failed"):
        run_training(config)

    assert bundle.details["last_failure"]["stage"] == "validation"
    assert bundle.details["learner_seconds"] == 3.0
    assert bundle.details["validation_seconds_including_compile"] == 5.0
    assert bundle.details["end_to_end_training_seconds"] == 30.0
    assert bundle.details["runner_seconds"] == 22.0


def test_failed_learner_time_is_not_misclassified_as_runner_time(
    tmp_path, monkeypatch
) -> None:
    sink = _RecordingSink()
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        sink,
        final_policy_error=False,
    )
    clock = iter((10.0, 12.0, 20.0, 30.0, 35.0, 50.0))
    monkeypatch.setattr(
        training, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )

    def fail_learner(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("learner failed")

    monkeypatch.setattr(training, "_learn_updates", fail_learner)

    with pytest.raises(RuntimeError, match="learner failed"):
        run_training(config)

    assert bundle.details["last_failure"]["stage"] == "learner"
    assert bundle.details["learner_seconds"] == 5.0
    assert bundle.details["validation_seconds_including_compile"] == 0.0
    assert bundle.details["end_to_end_training_seconds"] == 30.0
    assert bundle.details["runner_seconds"] == 25.0


def _initial_bundle_shell(
    tmp_path: Path,
) -> tuple[Path, SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    output_path = tmp_path / "run"
    config = SimpleNamespace(
        run_name="atomic",
        algorithm="toy",
        run_root=tmp_path,
        seed=0,
        split_seed=1,
        evaluation_seed=2,
        learning_rate=1e-3,
        chunk_updates=1,
        checkpoint_every_chunks=1,
    )
    runtime = SimpleNamespace(
        resolved=SimpleNamespace(
            config=config,
            algorithm=SimpleNamespace(name="toy"),
            config_path=None,
        ),
        scenarios=_ToyScenarios(),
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


def test_bundle_publication_syncs_the_destination_parent(tmp_path, monkeypatch) -> None:
    output_path, config, runtime, documents = _initial_bundle_shell(tmp_path)
    synced_directories = []

    def create_staged_bundle(path, **kwargs):
        del kwargs
        staged_path = Path(path)
        staged_path.mkdir(parents=True)
        return SimpleNamespace(path=staged_path, identity=object())

    monkeypatch.setattr(
        training.RunBundle, "create", staticmethod(create_staged_bundle)
    )
    monkeypatch.setattr(training, "append_metric", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        training, "_save_resume_checkpoint", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(training, "_fsync_directory", synced_directories.append)

    bundle = _create_bundle(
        runtime,
        documents,
        compile_seconds=1.0,
        output_directory=output_path,
        learner=_learner(num_updates=1),
        initial_learner_state=object(),
        iterator=_ToyIterator(),
        initial_metrics=np.asarray([1.0], dtype=np.float32),
        initial_episode_ids=(0,),
    )

    assert bundle.path == output_path
    assert synced_directories == [tmp_path]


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
            learner=_learner(num_updates=1),
            initial_learner_state=object(),
            iterator=_ToyIterator(),
            initial_metrics=np.asarray([1.0], dtype=np.float32),
            initial_episode_ids=(0,),
        )

    assert not output_path.exists()
    assert not tuple(tmp_path.glob(".*.initializing"))


def test_non_reconstructable_callable_is_recorded_without_blocking_training(
    monkeypatch,
) -> None:
    reason = "callable has no stable import path"
    callable_record = CallableProvenance(
        name="custom_reward",
        module=None,
        qualified_name=None,
        source_path=None,
        source_sha256=None,
        reconstructable=False,
        reason=reason,
    )
    source = SourceProvenance(
        kind="git_checkout",
        commit="a" * 40,
        package_version=None,
        package_digest=None,
        dirty=False,
        tracked_patch_sha256=None,
        callables=(callable_record,),
        reconstructable=False,
        non_reconstructable_reasons=(reason,),
    )
    runtime = SimpleNamespace(
        metadata=object(),
        env=object(),
        scenarios=object(),
        resolved=SimpleNamespace(
            algorithm=SimpleNamespace(capabilities=object()),
            config=SimpleNamespace(episodes_per_batch=8),
            config_path=None,
        ),
    )
    monkeypatch.setattr(training, "runtime_callables", lambda runtime: {})
    monkeypatch.setattr(
        training,
        "capture_source_provenance",
        lambda *args, **kwargs: (source, None, {}),
    )
    monkeypatch.setattr(training, "capture_runtime_provenance", lambda: {})
    monkeypatch.setattr(training, "lockfile_record", lambda repository: {})
    monkeypatch.setattr(training, "environment_document", lambda *args: {})
    monkeypatch.setattr(training, "shape_document", lambda *args: {})
    monkeypatch.setattr(training, "resolved_config_document", lambda config: {})
    monkeypatch.setattr(training, "dataset_provenance", lambda scenarios: object())
    monkeypatch.setattr(
        training, "normalization_provenance", lambda scenarios: object()
    )

    documents = _build_run_documents(runtime)

    assert documents.source is source
    assert not documents.source.reconstructable
    assert documents.source.non_reconstructable_reasons == (reason,)
