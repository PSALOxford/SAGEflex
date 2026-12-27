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
from sageflex.algorithms import ippo
from sageflex.algorithms.ippo import IPPO, _update_chunk
from sageflex.algorithms.mappo import PRDL_MAPPO
from sageflex.data.scenario import (
    EpisodeMetadata,
    EpisodeBatchWithMetadata,
    EpisodeScheduleSnapshot,
)
from sageflex.algorithm_tools import training
from sageflex.evaluation import validation
from sageflex.algorithm_tools.artifacts import MetricRecord, read_metrics
from sageflex.algorithm_tools.training import (
    _compile_first_update,
    run_training,
)
from sageflex.algorithm_tools.configuration import load_config


@struct.dataclass
class _ToyLearnerState:
    value: jax.Array  # float32 scalar
    update_count: jax.Array  # int32 scalar


class _ToyIterator:
    def __init__(self, cursor: int = 0) -> None:
        self.cursor = cursor
        self.closed = False
        self.pending_batch = None

    def __next__(self) -> EpisodeBatchWithMetadata:
        batch = self.peek()
        self.pending_batch = None
        self.cursor = (self.cursor + 1) % 3
        return batch

    def peek(self) -> EpisodeBatchWithMetadata:
        if self.closed:
            raise RuntimeError("closed")
        if self.pending_batch is not None:
            return self.pending_batch
        source_id = self.cursor % 3
        values = jnp.asarray([[[source_id + 1.0]]], dtype=jnp.float32)
        self.pending_batch = EpisodeBatchWithMetadata(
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
        return self.pending_batch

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

    def restore_batches(self, snapshot: EpisodeScheduleSnapshot) -> _ToyIterator:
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
        training_device_ids=None,
        updates_per_chunk=1,
        checkpoint_interval_chunks=1,
        validation_fraction=0.0,
        validation_interval_chunks=1,
        selection_strategy="final",
        validation_seeds=(),
        selection_criterion="reward",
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
        environment=SimpleNamespace(network=SimpleNamespace(), episode_length=1),
        environment_metadata=object(),
        config=config,
        algorithm_definition=SimpleNamespace(
            learn=IPPO.learn,
            metrics_to_track=MetricsToTrack(),
        ),
    )
    documents = SimpleNamespace(config={}, normalization=object())
    bundle = _RecordingBundle(tmp_path / "run")

    @contextmanager
    def experiment(*args, **kwargs):
        del args, kwargs
        yield runtime

    monkeypatch.setattr(
        "sageflex.algorithm_tools.training._verified_config_path",
        lambda config, config_path: Path("config.py"),
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training.build_experiment", experiment
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training._build_run_documents",
        lambda runtime: documents,
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training._create_bundle",
        lambda *args, **kwargs: bundle,
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training._save_resume_checkpoint",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training.create_experiment_tracker",
        lambda *args, **kwargs: tracker,
    )
    monkeypatch.setattr(
        "sageflex.algorithm_tools.training.environment_metadata_document",
        lambda metadata: {},
    )
    if final_policy_error:

        def fail_policy_publication(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("policy publication failed")

        monkeypatch.setattr(
            "sageflex.algorithm_tools.training.save_policy_artifact",
            fail_policy_publication,
        )
    else:
        monkeypatch.setattr(
            "sageflex.algorithm_tools.training.save_policy_artifact",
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


@pytest.mark.parametrize("algorithm_module,algorithm_name", (("gradma", "GRADMA"), ("gradmap", "GRADMAP")))
def test_accumulated_episode_batch_trains_evaluates_and_resumes(
    tmp_path, monkeypatch, create_verified_data_package, algorithm_module, algorithm_name,
):
    """Persist the effective batch size, data cursor and optimizer state."""
    import importlib
    import sageflex

    (tmp_path / "src" / "sageflex").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'sageflex-accumulation-test'\n")
    config_path = tmp_path / "experiment.py"
    config_path.write_text(
        f"from sageflex.algorithms.{algorithm_module} import {algorithm_name}\n"
        "from sageflex.envs import HEMS\n"
        f"config = dict(algorithm={algorithm_name}, environment=HEMS, data_path='profiles',\n"
        "    hours=1, dt=0.25, num_parallel_envs=1, episode_batch_size=2,\n"
        "    steps_per_environment_per_update=4, hidden_dims=(4,), training_updates=3,\n"
        "    updates_per_chunk=1, checkpoint_interval_chunks=1, tracking_mode='disabled',\n"
        "    record_episode_batches=True,\n"
        "    profile_assignments={'assignment': {'agents': 'shared', 'devices': {}, 'network': {}}, 'assignment_seed': 0},\n"
        "    selection_strategy='final', validation_fraction=0.,\n"
        f"    runs_directory={str(tmp_path / 'runs')!r},\n"
        "    agent_configs=[dict(agent_name='battery', devices=[dict(type='battery', device_name='battery')])])\n"
        + ("config['proximal_updates'] = 2\n" if algorithm_name == "GRADMAP" else ""),
        encoding="utf-8",
    )
    config = load_config(config_path)
    create_verified_data_package(tmp_path / "data" / "profiles", config=config, episode_hours=1)
    full = run_training(config)
    module = importlib.import_module(f"sageflex.algorithms.{algorithm_module}")
    original_chunk = module._update_chunk
    calls = 0

    def stop_before_second_chunk(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return original_chunk(*args, **kwargs)

    monkeypatch.setattr(module, "_update_chunk", stop_before_second_chunk)
    checkpoint_run = tmp_path / "checkpoint_run"
    with pytest.raises(KeyboardInterrupt):
        run_training(config, output_directory=checkpoint_run)
    monkeypatch.setattr(module, "_update_chunk", original_chunk)
    resumed = run_training(config, resume_from=checkpoint_run)
    assert resumed.completed_updates == 3
    from sageflex.algorithm_tools.rollout import episode_gradient_keys

    batch_files = sorted((checkpoint_run / "episode_batches").glob("*.json"))
    assert [path.stem for path in batch_files] == ["00000001", "00000002", "00000003"]
    previous_next_key = None
    for path in batch_files:
        assert path.read_bytes() == (full.run_directory / "episode_batches" / path.name).read_bytes()
        recorded = json.loads(path.read_text())
        parent = jax.random.wrap_key_data(
            jnp.asarray(recorded["key_data"], dtype=jnp.uint32), impl=recorded["key_impl"]
        )
        if previous_next_key is not None:
            np.testing.assert_array_equal(jax.random.key_data(parent), previous_next_key)
        next_key, reset_keys, step_keys, _ = episode_gradient_keys(parent, 2, 4)
        original_next, reset, step, _ = jax.random.split(parent, 4)
        np.testing.assert_array_equal(jax.random.key_data(next_key), jax.random.key_data(original_next))
        np.testing.assert_array_equal(jax.random.key_data(reset_keys), jax.random.key_data(jax.random.split(reset, 2)))
        np.testing.assert_array_equal(jax.random.key_data(step_keys), jax.random.key_data(jax.random.split(step, (4, 2))))
        previous_next_key = jax.random.key_data(next_key)
        assert len(recorded["source_block_ids"]) == 2
    assert (checkpoint_run / "policies/final.msgpack").read_bytes() == (full.run_directory / "policies/final.msgpack").read_bytes()
    assert (checkpoint_run / "checkpoints/resume_00000003.msgpack").read_bytes() == (full.run_directory / "checkpoints/resume_00000003.msgpack").read_bytes()
    records = [record for record in read_metrics(checkpoint_run / "metrics.jsonl") if record.kind == "train" and record.step > 0]
    assert [(record.step, record.sample_count) for record in records] == [(1, 8), (2, 16), (3, 24)]
    assert all(len(record.episode_ids) == 2 for record in records)
    metadata = json.loads((checkpoint_run / "metadata.json").read_text())
    assert metadata["shapes"]["episode_batch"]["agent"]["import_price"]["shape"][0] == 2
    evaluation = sageflex.evaluate(checkpoint_run, data_path=tmp_path / "data/profiles", evaluation_seeds=(1001,), max_episodes=1)
    assert evaluation.aggregate.episode_count == 1


@pytest.mark.parametrize(
    ("training_device_ids", "custom_initial_device"),
    ((None, False), ((0,), False), (None, True)),
)
def test_training_reuses_warmup_with_unchanged_state(
    tmp_path, monkeypatch, training_device_ids, custom_initial_device,
) -> None:
    """Committed outputs must not cause a second trace of the same update."""
    devices = jax.local_devices()
    if custom_initial_device and len(devices) < 2:
        pytest.skip("Requires two local devices to distinguish custom placement.")
    initial_device = devices[0] if custom_initial_device else devices[-1]
    if training_device_ids is None:
        sharding = jax.sharding.SingleDeviceSharding(initial_device)
    else:
        mesh = jax.sharding.Mesh(
            np.asarray([devices[index] for index in training_device_ids]),
            ("environments",), axis_types=(jax.sharding.AxisType.Auto,),
        )
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    original = _learner(total_updates=3)
    traces = []
    observed_inputs = []

    def initialize(key):
        with jax.default_device(initial_device):
            return original.initialize(key)

    def numerical_update(state, profiles):
        traces.append(None)
        return original.update(state, profiles)

    compiled_update = jax.jit(numerical_update, out_shardings=sharding)

    def update(state, profiles):
        observed_inputs.append(state)
        return compiled_update(state, profiles)

    learner = replace(original, initialize=initialize, update=update)
    bundle, config = _run_with_recording_shell(
        tmp_path, monkeypatch, _RecordingTracker(),
        final_policy_error=False, learner=learner,
    )
    config.training_device_ids = training_device_ids
    with jax.default_device(devices[-1]):
        completed = run_training(config)

    assert completed.completed_updates == 3
    assert len(traces) == 1
    assert len(observed_inputs) == 4  # Discarded warmup and three updates.
    np.testing.assert_array_equal(
        [float(state.value) for state in observed_inputs], [0., 0., 1., 3.],
    )
    np.testing.assert_array_equal(
        [int(state.update_count) for state in observed_inputs], [0, 0, 1, 2],
    )
    for state in observed_inputs:
        for array in jax.tree.leaves(state):
            assert array.committed
            assert array.sharding.is_equivalent_to(sharding, array.ndim)
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [record.episode_ids for record in records] == [(0,), (1,), (2,)]
    np.testing.assert_array_equal(
        [record.metrics["value"] for record in records], [1., 3., 6.],
    )


def _toy_training_run(learner, state, iterator):
    return SimpleNamespace(
        learner=learner,
        learner_state=state,
        iterator=iterator,
        runtime=SimpleNamespace(
            episode_provider=_ToyScenarios(),
            environment=SimpleNamespace(episode_length=1),
            config=SimpleNamespace(log_each_update=False, seed=0),
        ),
        completed_updates=0,
        interrupted=False,
    )


def test_common_chunk_dispatch_retains_only_metric_vectors() -> None:
    learner = _learner()
    state = learner.initialize(jax.random.PRNGKey(0))
    calls = []

    class RecordingIterator(_ToyIterator):
        def peek(self):
            if self.pending_batch is None:
                calls.append("read")
            return super().peek()

    def update(state, profiles):
        calls.append("update")
        return learner.update(state, profiles)

    run = _toy_training_run(
        replace(learner, update=update),
        state,
        RecordingIterator(),
    )
    ((rows, episode_ids),) = _update_chunk((run,), 3, {})

    assert not run.interrupted
    assert calls == ["read", "update"] * 3
    assert float(run.learner_state.value) == 6.0
    assert int(run.learner_state.update_count) == 3
    assert episode_ids == (0, 1, 2)
    assert len(rows) == 3
    assert all(row.shape == (1,) and row.dtype == jnp.float32 for row in rows)
    assert run.iterator.snapshot().cursor == 0


def test_training_interruption_propagates() -> None:
    learner = _learner()
    initial_state = learner.initialize(jax.random.PRNGKey(0))
    run = _toy_training_run(learner, initial_state, _InterruptingIterator())
    with pytest.raises(KeyboardInterrupt):
        _update_chunk((run,), 3, {})


def test_reward_validation_selection_maximizes_episode_return() -> None:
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
                "economic_cost_mean": 10.0 + step,
                "normalized_constraint_violation_mean": 0.1,
            },
            wall_time_seconds=0.0,
        )
        for step, value in ((1, 2.0), (2, 4.0), (3, 4.0))
    )

    selected = validation.select_best_validation(records, "reward", None, (0,))
    assert selected is not None
    assert selected.episode_return_mean == 4.0
    assert selected.step == 2

    by_cost = validation.select_best_validation(records, "constraint", 0.1, (0,))
    assert by_cost is not None and by_cost.feasible
    assert by_cost.step == 1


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


def test_constraint_validation_selection_is_feasibility_first() -> None:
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
            (5, 3, 2.0, 0.0001),
            (5, 7, 2.0, 0.0015),  # Only the worst seed exceeds the tolerance.
            (10, 3, 9.0, 0.0005),
            (10, 7, 9.0, 0.0008),
        )
    )

    selected = validation.select_best_validation(records, "constraint", 1e-3, (3, 7))
    assert selected is not None
    assert selected.feasible is True
    assert selected.step == 10
    assert selected.episode_return_mean is None
    assert selected.normalized_constraint_violation_mean == pytest.approx(0.00065)
    assert selected.normalized_constraint_violation_worst_seed == 0.0008


def test_publish_validation_records_each_seed_and_reports_selection(
    tmp_path, monkeypatch, capsys
) -> None:
    bundle = _RecordingBundle(tmp_path / "run")
    config = SimpleNamespace(
        selection_strategy="validation",
        selection_criterion="reward",
        feasibility_tolerance=None,
    )
    runtime = SimpleNamespace(
        environment_metadata=object(),
        config=config,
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
        return validation.file_sha256(path)

    monkeypatch.setattr(validation, "save_policy_artifact", save)

    class ValidationTracker(_RecordingTracker):
        def log_evaluation(self, step, *args, **kwargs):
            selection = json.loads((bundle.path / "selection.json").read_text(encoding="utf-8"))
            assert selection["step"] == step
            policy = bundle.path / selection["policy"]
            assert selection["policy_sha256"] == validation.file_sha256(policy)
            super().log_evaluation(step, *args, **kwargs)

    tracker = ValidationTracker()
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
        (record.seed, record.metrics["economic_cost_mean"]) for record in records
    ] == [(3, 4.0), (7, 2.0)]
    selection = json.loads((bundle.path / "selection.json").read_text(encoding="utf-8"))
    assert selection["selection_criterion"] == "reward"
    assert selection["validation_seeds"] == [3, 7]
    assert selection["seed_aggregation"] == "mean"
    aggregate_event = next(
        event for event in tracker.evaluations if event["scope"] == "aggregate"
    )
    assert tracker.evaluations == [aggregate_event]
    assert aggregate_event["scalars"] == pytest.approx(
        {
            "episode_return_mean": 7.0,
            "economic_cost_mean": 3.0,
            "normalized_constraint_violation_mean": 0.3,
        }
    )
    assert "Validation | step=0 | seeds=2" in capsys.readouterr().out


def test_finalization_failure_propagates_and_closes_tracking(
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
    timer = SimpleNamespace(perf_counter=lambda: next(clock))
    monkeypatch.setattr(training, "time", timer)
    monkeypatch.setattr(ippo, "time", timer)

    run_training(config)

    records = read_metrics(bundle.path / "metrics.jsonl")
    assert len(records) == 1
    assert records[0].wall_time_seconds == 3.0


def test_training_output_supports_redirected_windows_console(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    _, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        _RecordingTracker(),
        final_policy_error=False,
    )

    trained = run_training(config)

    output = capsys.readouterr().out
    assert "Full data assignments:" in output
    assert trained.selected_step == trained.completed_updates == 1
    assert trained.aggregate is None
    assert trained.validation_score is None
    assert trained.constraint_violation is None
    assert "Selected policy: update 1 (final)" in output
    assert "Validation |" not in output
    # Redirected Windows stdout can use cp1252 instead of pytest's Unicode capture.
    output.encode("cp1252")


def test_invalid_gradient_warning_is_once_and_keeps_all_metrics(
    tmp_path,
    monkeypatch,
    capsys,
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
        tmp_path,
        monkeypatch,
        _RecordingTracker(),
        final_policy_error=False,
        learner=warning_learner,
    )

    run_training(config)

    output = capsys.readouterr()
    assert output.err.count("Non-finite network adjoint components were replaced with zero") == 1
    assert "environment gradients may be inaccurate" in output.err
    assert "GRADIENTS REJECTED" not in output.err
    assert "Skipped environment-gradient" not in output.out
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [record.step for record in records] == [1, 2, 3]
    assert [
        record.metrics["invalid_environment_gradient_fraction"] for record in records
    ] == pytest.approx([0.1, 0.3, 0.6])


@pytest.mark.parametrize("starts_with_partial", [False, True])
def test_all_rejected_gradients_escalate_without_stopping_training(
    tmp_path,
    monkeypatch,
    capsys,
    starts_with_partial,
) -> None:
    learner = _learner(total_updates=3)

    def update(state, profiles):
        next_state, _ = learner.update(state, profiles)
        all_rejected_fraction = jnp.mean(jnp.ones((41,), dtype=jnp.bool_))
        fraction = jnp.where(
            starts_with_partial & (state.update_count == 0),
            0.1,
            all_rejected_fraction,
        )
        return next_state, TrainingMetrics(metric_values=jnp.asarray([fraction]))

    warning_learner = replace(
        learner,
        metric_names=("rejected_environment_gradient_fraction",),
        update=update,
    )
    bundle, config = _run_with_recording_shell(
        tmp_path,
        monkeypatch,
        _RecordingTracker(),
        final_policy_error=False,
        learner=warning_learner,
    )
    run_training(config)

    output = capsys.readouterr()
    first_rejected_update = 2 if starts_with_partial else 1
    assert output.err.count("CRITICAL WARNING: ALL ENVIRONMENT GRADIENTS REJECTED") == 1
    assert f"Updates {first_rejected_update}-{first_rejected_update}" in output.err
    assert "Do not interpret run completion as successful training" in output.err
    assert "No solver is switched automatically" in output.err
    assert (
        "This run segment includes updates with no usable environment gradients"
        in output.err
    )
    assert output.out.count(
        "WARNING: Skipped environment-gradient rollout rows"
    ) == int(starts_with_partial)
    assert "Training completed: 3/3 updates" in output.out
    records = read_metrics(bundle.path / "metrics.jsonl")
    assert [record.step for record in records] == [1, 2, 3]
    assert [
        record.metrics["rejected_environment_gradient_fraction"] for record in records
    ] == pytest.approx([0.1 if starts_with_partial else 1.0, 1.0, 1.0])
