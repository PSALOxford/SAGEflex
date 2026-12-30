"""Focused tests for evaluation artifact publication lifecycle."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.algorithm_tools import provenance
from sageflex.evaluation import runs as evaluation, runs as saved_run
from sageflex.algorithm_tools.artifacts import read_metrics


class _RecordingBundle:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.project_files = {}
        self.identity = SimpleNamespace(
            fingerprint="local-run",
            to_document=lambda: {"fingerprint": "local-run"},
        )
        self.details: dict[str, object] = {}

    def update_details(self, details) -> None:
        self.details.update(details)


class _RecordingTracker:
    def __init__(self) -> None:
        self.finished = False
        self.evaluations = []
        self.artifacts = []

    def log_chunk(self, step, scalars) -> None:
        del step, scalars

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
        self.evaluations.append((step, split, scalars, seed, evaluation_id, scope))

    def log_artifact_metadata(self, name, metadata) -> None:
        self.artifacts.append((name, metadata))

    def finish(self) -> None:
        self.finished = True


def _episode(source_block_id: int, episode_index: int) -> SimpleNamespace:
    timeline_start = source_block_id * 4
    return SimpleNamespace(
        episode_index=episode_index,
        source_block_id=source_block_id,
        timeline_start=timeline_start,
        timeline_end=timeline_start + 3,
        manifest_step=1,
    )


def _result(
    *,
    mode: str = "independent",
    deterministic: bool = True,
    episode_ids: tuple[int, ...] = (1,),
) -> SimpleNamespace:
    episodes = tuple(
        _episode(source_block_id, index)
        for index, source_block_id in enumerate(episode_ids)
    )
    step_count = 4 * len(episodes)
    seed_result = SimpleNamespace(
        seed=3,
        aggregate=SimpleNamespace(step_count=step_count),
        episodes=episodes,
        wall_time_seconds=0.2,
    )
    return SimpleNamespace(
        mode=mode,
        primal_dual=False,
        deterministic=deterministic,
        information_set="current_observation",
        evaluation_seeds=(3,),
        per_seed=(seed_result,),
        aggregate=SimpleNamespace(
            episode_count=len(episodes),
            episode_return_mean=-1.5,
            economic_cost_mean=1.0,
            normalized_constraint_violation_mean=0.05,
        ),
        wall_time_seconds=0.5,
    )


def _prepare_evaluation_shell(
    tmp_path: Path,
    monkeypatch,
) -> tuple[Path, _RecordingBundle, _RecordingTracker, list[SimpleNamespace]]:
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / "policy").write_bytes(b"fixture-policy-v1")
    (run_directory / "metadata.json").write_text('{"normalization":{"parameters":{}}}')
    dataset = dict(release_id="test", content_digest="profiles", portable=True,
                   split_episode_ids={"test": [1, 2]}, local_path="/local/data")
    monkeypatch.setattr(evaluation, "dataset_provenance", lambda p: SimpleNamespace(to_document=lambda: dataset))
    (run_directory / "tracking.json").write_text(
        json.dumps(
            {
                "mode": "disabled",
                "local_sweep_id": None,
                "entity": None,
                "project": "sageflex-tests",
            }
        ),
        encoding="utf-8",
    )
    bundle = _RecordingBundle(run_directory)
    tracker = _RecordingTracker()
    current_result = [_result()]
    config = SimpleNamespace(
        _loaded_source_hashes={},
        evaluation_seed=0,
        evaluation_batch_size=16,
        training_episode_order_seed=1,
        primal_dual=False,
        constraint_penalties={},
    )
    algorithm = SimpleNamespace(
        name="toy",
        decode_policy_config=lambda *args: None,
        load_policy=lambda policy, metadata: object(),
    )
    runtime = SimpleNamespace(
        config=config,
        algorithm_definition=algorithm,
        environment_metadata=object(),
        environment=object(),
        episode_provider=SimpleNamespace(get_normalization_stats=lambda split: {}),
    )

    @contextmanager
    def experiment(*args, **kwargs):
        del args, kwargs
        yield runtime

    monkeypatch.setattr(evaluation.RunBundle, "open", staticmethod(lambda path: bundle))
    monkeypatch.setattr(evaluation, "load_config", lambda path, **kwargs: config)
    monkeypatch.setattr(evaluation, "build_experiment", experiment)
    monkeypatch.setattr(evaluation, "verify_run_compatibility", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        evaluation,
        "capture_runtime_provenance",
        lambda: {"jax": {"backend": "cpu"}},
    )

    def load_policy_artifact(path, **kwargs):
        del kwargs
        artifact_bytes = Path(path).read_bytes()
        return SimpleNamespace(
            policy=object(),
            artifact_sha256=hashlib.sha256(artifact_bytes).hexdigest(),
        )

    monkeypatch.setattr(saved_run, "load_policy_artifact", load_policy_artifact)
    monkeypatch.setattr(saved_run, "environment_metadata_document", lambda metadata: {})
    (run_directory / "selection.json").write_text(json.dumps({
        "run_identity": "local-run",
        "policy": "policy", "policy_sha256": hashlib.sha256(b"fixture-policy-v1").hexdigest(),
    }))
    monkeypatch.setattr(
        evaluation,
        "evaluate_policy",
        lambda *args, **kwargs: current_result[0],
    )
    monkeypatch.setattr(evaluation, "_completed_updates", lambda path: 4)
    monkeypatch.setattr(
        evaluation, "create_experiment_tracker", lambda *args, **kwargs: tracker
    )
    monkeypatch.setattr(evaluation, "resolved_config_document", lambda config: {})
    monkeypatch.setattr(
        evaluation, "aggregate_metrics", lambda aggregate: {"cost": 1.0}
    )
    monkeypatch.setattr(
        evaluation,
        "to_json_value",
        lambda value, path: {
            "mode": value.mode,
            "deterministic": value.deterministic,
            "economic_cost_mean": value.aggregate.economic_cost_mean,
            "wall_time_seconds": value.wall_time_seconds,
        },
    )
    return run_directory, bundle, tracker, current_result


def test_metric_publication_failure_propagates_and_closes_tracking(
    tmp_path, monkeypatch
) -> None:
    run_directory, bundle, tracker, _ = _prepare_evaluation_shell(tmp_path, monkeypatch)

    def fail_metric_publication(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("metric publication failed")

    monkeypatch.setattr(
        evaluation, "replace_evaluation_metrics", fail_metric_publication
    )

    with pytest.raises(RuntimeError, match="metric publication failed"):
        evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))

    assert tracker.finished


def test_rollout_failure_propagates_before_tracking_exists(
    tmp_path, monkeypatch
) -> None:
    run_directory, bundle, tracker, _ = _prepare_evaluation_shell(tmp_path, monkeypatch)

    def fail_rollout(*args, **kwargs):
        del args, kwargs
        raise RuntimeError("rollout failed")

    monkeypatch.setattr(evaluation, "evaluate_policy", fail_rollout)

    with pytest.raises(RuntimeError, match="rollout failed"):
        evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))

    assert not tracker.finished


def test_compatibility_rejects_observation_shape_drift(monkeypatch) -> None:
    identity = SimpleNamespace(
        algorithm="toy", environment_fingerprint="stored-observation-shape",
        source_fingerprint="source", config_fingerprint=saved_run.fingerprint_json({}),
    )
    runtime = SimpleNamespace(
        environment_metadata=object(), environment=object(),
        algorithm_definition=SimpleNamespace(name="toy"),
        config=SimpleNamespace(_loaded_source_hashes={}), config_path=None,
    )
    monkeypatch.setattr(provenance, "collect_runtime_callables", lambda runtime: {})
    monkeypatch.setattr(provenance, "capture_source_provenance",
                        lambda *args, **kwargs: (SimpleNamespace(to_document=lambda: {}), None))
    monkeypatch.setattr(provenance, "environment_document", lambda *args: {"observation_specs": [8]})
    monkeypatch.setattr(saved_run, "resolved_config_document", lambda config: {})
    monkeypatch.setattr(saved_run, "execution_source_fingerprint", lambda source: "source")
    with pytest.raises(ValueError, match="environment_fingerprint"):
        saved_run.verify_run_compatibility(SimpleNamespace(identity=identity), runtime)


def test_metric_records_preserve_each_seed_operation_duration(
    tmp_path, monkeypatch, capsys
) -> None:
    run_directory, _, _, current_result = _prepare_evaluation_shell(
        tmp_path, monkeypatch
    )
    episodes = (_episode(1, 0),)
    seed_results = (
        SimpleNamespace(
            seed=3,
            aggregate=SimpleNamespace(step_count=4),
            episodes=episodes,
            wall_time_seconds=0.2,
        ),
        SimpleNamespace(
            seed=7,
            aggregate=SimpleNamespace(step_count=4),
            episodes=episodes,
            wall_time_seconds=0.7,
        ),
    )
    current_result[0] = SimpleNamespace(
        mode="independent",
        primal_dual=True,
        deterministic=True,
        information_set="current_observation",
        evaluation_seeds=(3, 7),
        per_seed=seed_results,
        aggregate=SimpleNamespace(
            episode_count=2,
            episode_return_mean=None,
            economic_cost_mean=1.0,
            normalized_constraint_violation_mean=0.05,
        ),
        wall_time_seconds=1.5,
    )

    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3, 7))

    output = capsys.readouterr().out
    output.encode("cp1252")
    assert "Mean episode return" not in output
    assert "Mean economic cost: 1" in output
    assert "Mean normalized constraint violation: 0.05" in output
    records = read_metrics(run_directory / "metrics.jsonl")
    assert {record.seed: record.wall_time_seconds for record in records} == {
        3: 0.2,
        7: 0.7,
    }


def test_repeating_evaluation_rejects_a_modified_report(tmp_path, monkeypatch):
    run, *_ = _prepare_evaluation_shell(tmp_path, monkeypatch)
    evaluation.run_evaluation(run, data_path="profiles", evaluation_seeds=(3,))
    report = json.loads((run / "evaluation.json").read_text())
    path = run / "evaluations" / f"{report['evaluation_id']}.json"
    report["economic_cost_mean"] = 999.0
    path.write_text(json.dumps(report))

    with pytest.raises(ValueError, match="immutable evaluation report"):
        evaluation.run_evaluation(run, data_path="profiles", evaluation_seeds=(3,))


def test_distinct_protocols_coexist_and_same_protocol_is_idempotent(
    tmp_path, monkeypatch
) -> None:
    run_directory, bundle, tracker, current_result = _prepare_evaluation_shell(
        tmp_path, monkeypatch
    )
    requests = (
        (_result(episode_ids=(1, 2)), {}),
        (_result(episode_ids=(1,)), {"max_episodes": 1}),
        (
            _result(mode="chronological_carry", episode_ids=(1, 2)),
            {"mode": "chronological_carry"},
        ),
        (
            _result(deterministic=False, episode_ids=(1, 2)),
            {"deterministic": False},
        ),
    )
    evaluation_ids = []
    for result, options in requests:
        current_result[0] = result
        evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,), **options)
        evaluation_ids.append(bundle.details["last_evaluation"]["evaluation_id"])

    assert len(set(evaluation_ids)) == 4
    reports = tuple((run_directory / "evaluations").glob("*.json"))
    assert len(reports) == 4
    assert {path.stem for path in reports} == set(evaluation_ids)
    records = read_metrics(run_directory / "metrics.jsonl")
    assert {record.evaluation_id for record in records} == set(evaluation_ids)
    assert len(records) == 4

    immutable_report = run_directory / "evaluations" / f"{evaluation_ids[0]}.json"
    immutable_bytes = immutable_report.read_bytes()
    current_result[0] = requests[0][0]
    current_result[0].wall_time_seconds = 9.0
    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    assert len(tuple((run_directory / "evaluations").glob("*.json"))) == 4
    assert len(read_metrics(run_directory / "metrics.jsonl")) == 4
    assert immutable_report.read_bytes() == immutable_bytes

    scopes_by_id = {
        evaluation_id: {
            scope
            for _, _, _, _, tracked_id, scope in tracker.evaluations
            if tracked_id == evaluation_id
        }
        for evaluation_id in evaluation_ids
    }
    assert all(scopes == {"seed", "aggregate"} for scopes in scopes_by_id.values())
    assert bundle.details["last_evaluation"]["status"] == "completed"
    assert tracker.finished


def test_policy_bytes_are_part_of_evaluation_identity(tmp_path, monkeypatch) -> None:
    run_directory, bundle, _, _ = _prepare_evaluation_shell(tmp_path, monkeypatch)
    policy = run_directory / "policy"

    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    first_id = bundle.details["last_evaluation"]["evaluation_id"]
    first_report = json.loads((run_directory / "evaluation.json").read_text())
    assert (
        first_report["protocol"]["selected_policy_sha256"]
        == hashlib.sha256(b"fixture-policy-v1").hexdigest()
    )

    policy.write_bytes(b"fixture-policy-v2")
    with pytest.raises(ValueError, match="recorded training artifact"):
        evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    (run_directory / "selection.json").write_text(json.dumps({
        "run_identity": "local-run",
        "policy": "policy", "policy_sha256": hashlib.sha256(b"fixture-policy-v2").hexdigest(),
    }))
    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    second_id = bundle.details["last_evaluation"]["evaluation_id"]

    assert second_id != first_id
    assert len(tuple((run_directory / "evaluations").glob("*.json"))) == 2


def test_policy_change_during_rollout_prevents_publication(
    tmp_path,
    monkeypatch,
) -> None:
    run_directory, bundle, tracker, current_result = _prepare_evaluation_shell(
        tmp_path, monkeypatch
    )

    def mutate_policy_during_rollout(*args, **kwargs):
        del args, kwargs
        (run_directory / "policy").write_bytes(b"mutated-during-rollout")
        return current_result[0]

    monkeypatch.setattr(evaluation, "evaluate_policy", mutate_policy_during_rollout)

    with pytest.raises(ValueError, match="changed while evaluation was running"):
        evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))

    assert not (run_directory / "evaluation.json").exists()
    assert not (run_directory / "metrics.jsonl").exists()
    assert not tracker.finished


@pytest.mark.parametrize("change", ["numerical_result", "runtime"])
def test_evaluation_preserves_distinct_executions_of_the_same_protocol(
    tmp_path,
    monkeypatch,
    change,
) -> None:
    run_directory, _, _, current_result = _prepare_evaluation_shell(
        tmp_path, monkeypatch
    )
    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    original_report = json.loads((run_directory / "evaluation.json").read_text())
    original_path = (
        run_directory / "evaluations" / f"{original_report['evaluation_id']}.json"
    )
    original_bytes = original_path.read_bytes()
    if change == "numerical_result":
        current_result[0].aggregate.economic_cost_mean += 1e-6
    else:
        monkeypatch.setattr(
            evaluation,
            "capture_runtime_provenance",
            lambda: {"jax": {"backend": "gpu"}},
        )

    evaluation.run_evaluation(run_directory, data_path="profiles", evaluation_seeds=(3,))
    new_report = json.loads((run_directory / "evaluation.json").read_text())
    assert new_report["protocol_id"] == original_report["protocol_id"]
    assert new_report["evaluation_id"] != original_report["evaluation_id"]
    assert original_path.read_bytes() == original_bytes
    assert len(list((run_directory / "evaluations").glob("*.json"))) == 2
    assert len(read_metrics(run_directory / "metrics.jsonl")) == 2
