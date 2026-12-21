"""Tests for explicit local-first optional tracking modes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.algorithm_tools import tracking
from sageflex.algorithm_tools.tracking import (
    DisabledExperimentTracker,
    WandbExperimentTracker,
    create_experiment_tracker,
)


class _FakeRun:
    def __init__(
        self,
        directory: Path,
        *,
        run_id: str = "sageflex-run-1",
        sweep_id: str | None = None,
        fail_log: bool = False,
        fail_finish: bool = False,
        segment: str = "offline-run-local",
    ) -> None:
        offline_directory = directory / "wandb" / segment
        files_directory = offline_directory / "files"
        files_directory.mkdir(parents=True, exist_ok=True)
        self.dir = str(files_directory)
        self.id = run_id
        self.sweep_id = sweep_id
        self.fail_log = fail_log
        self.fail_finish = fail_finish
        self.logs: list[tuple[dict, int | None]] = []
        self.step = 0
        self.metric_definitions: dict[str, dict] = {}
        self.finished = False

    def define_metric(self, name, **options):
        self.metric_definitions[name] = options

    def log(self, payload, step=None):
        if self.fail_log:
            raise RuntimeError("simulated remote log failure")
        # W&B silently ignores an explicit history step that has been committed.
        if step is not None and step < self.step:
            return
        self.logs.append((payload, step))
        self.step = self.step + 1 if step is None else step

    def finish(self):
        if self.fail_finish:
            raise RuntimeError("simulated remote finish failure")
        self.finished = True


class _FakeWandb:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        fail_log: bool = False,
        fail_finish: bool = False,
        remote_run_id: str | None = None,
    ) -> None:
        self.api = SimpleNamespace(api_key=api_key)
        self.fail_log = fail_log
        self.fail_finish = fail_finish
        self.remote_run_id = remote_run_id
        self.init_calls: list[dict] = []
        self.run: _FakeRun | None = None

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        self.run = _FakeRun(
            Path(kwargs["dir"]),
            run_id=self.remote_run_id or kwargs["id"],
            sweep_id="remote-sweep" if kwargs["group"] else None,
            fail_log=self.fail_log,
            fail_finish=self.fail_finish,
            segment=(
                "offline-run-local"
                if len(self.init_calls) == 1
                else f"offline-run-local-{len(self.init_calls)}"
            ),
        )
        return self.run


def _run_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "run"
    directory.mkdir()
    return directory


def _create(
    directory: Path,
    *,
    mode: str,
    wandb_module=None,
    environ=None,
):
    return create_experiment_tracker(
        directory,
        mode=mode,
        local_run_id="sageflex-run-1",
        local_sweep_id="sageflex-sweep-2",
        entity="sageflex-test-entity",
        project="sageflex-tests",
        resolved_config={"algorithm": "ippo", "seed": 7},
        wandb_module=wandb_module,
        environ=environ,
    )


def _state(directory: Path) -> dict:
    return json.loads((directory / "tracking.json").read_text())


def _events(directory: Path) -> list[dict]:
    path = directory / "tracking-events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_disabled_mode_never_imports_wandb(tmp_path, monkeypatch):
    directory = _run_directory(tmp_path)

    def forbidden_import(_name):
        raise AssertionError("disabled tracking imported wandb")

    monkeypatch.setattr(tracking.importlib, "import_module", forbidden_import)
    tracker = _create(directory, mode="disabled")
    tracker.log_chunk(0, {"cost": 1.0})
    tracker.log_evaluation(
        0,
        "test",
        {"cost": 1.0},
        seed=1,
        evaluation_id="a" * 64,
    )
    tracker.log_artifact_metadata("policy", {"bytes": 16})
    tracker.finish()

    assert isinstance(tracker, DisabledExperimentTracker)
    assert _state(directory)["mode"] == "disabled"
    assert not (directory / "tracking-events.jsonl").exists()


def test_reopening_tracking_preserves_and_checks_local_identity(tmp_path):
    directory = _run_directory(tmp_path)
    _create(directory, mode="disabled")

    reopened = _create(directory, mode="disabled")
    assert isinstance(reopened, DisabledExperimentTracker)
    with pytest.raises(ValueError, match="identity"):
        create_experiment_tracker(
            directory,
            mode="disabled",
            local_run_id="different-run",
            local_sweep_id="sageflex-sweep-2",
            entity="sageflex-test-entity",
            project="sageflex-tests",
            resolved_config={},
        )


def test_offline_mode_needs_dependency_but_no_credentials(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key=None)

    tracker = create_experiment_tracker(
        directory, mode="offline", local_run_id="sageflex-run-1",
        local_sweep_id="sageflex-sweep-2", entity=None, project="sageflex-tests",
        resolved_config={"seed": 7}, wandb_module=wandb, environ={},
    )
    tracker.log_chunk(3, {"economic_cost": 4.5})
    tracker.log_evaluation(
        3,
        "validation",
        {"economic_cost": 4.0},
        seed=7,
    )
    tracker.log_artifact_metadata("final_policy", {"format": "msgpack", "bytes": 32})
    tracker.finish()

    assert isinstance(tracker, WandbExperimentTracker)
    assert wandb.init_calls[0]["mode"] == "offline"
    assert wandb.init_calls[0]["config"]["resolved_config"]["seed"] == 7
    assert wandb.init_calls[0]["id"] == "sageflex-run-1"
    assert wandb.init_calls[0]["name"] == directory.name
    assert wandb.init_calls[0]["group"] == "sageflex-sweep-2"
    assert wandb.run is not None and wandb.run.finished
    assert len(_events(directory)) == 3
    state = _state(directory)
    assert state["remote_run_id"] is None
    assert state["offline_segments"] == ["wandb/offline-run-local"]
    assert "datasets" in state["upload_policy"]["excluded"]
    assert "checkpoints" in state["upload_policy"]["excluded"]
    assert "source_tree" in state["upload_policy"]["excluded"]
    assert "figures" in state["upload_policy"]["excluded"]


def test_online_tracking_requires_an_explicit_entity(tmp_path):
    directory = _run_directory(tmp_path)
    with pytest.raises(ValueError, match="requires an entity"):
        create_experiment_tracker(
            directory,
            mode="online",
            local_run_id="sageflex-run-1",
            local_sweep_id=None,
            entity=None,
            project="sageflex-tests",
            resolved_config={},
        )


def test_offline_mode_reports_missing_optional_dependency(tmp_path, monkeypatch):
    directory = _run_directory(tmp_path)

    def missing_dependency(_name):
        raise ModuleNotFoundError("wandb")

    monkeypatch.setattr(tracking.importlib, "import_module", missing_dependency)

    with pytest.raises(RuntimeError, match="optional 'wandb' dependency"):
        _create(directory, mode="offline")
    assert _state(directory)["mode"] == "offline"


def test_online_mode_requires_api_key_or_existing_login(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key=None)

    with pytest.raises(RuntimeError, match="WANDB_API_KEY.*wandb login"):
        _create(directory, mode="online", wandb_module=wandb, environ={})
    assert not wandb.init_calls


@pytest.mark.parametrize(
    ("environ", "api_key"),
    [({"WANDB_API_KEY": "secret"}, None), ({}, "saved-login-key")],
)
def test_online_mode_accepts_environment_or_existing_login(tmp_path, environ, api_key):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key=api_key)

    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ=environ,
    )

    assert isinstance(tracker, WandbExperimentTracker)
    state = _state(directory)
    assert state["remote_run_id"] == "sageflex-run-1"
    assert state["remote_sweep_id"] == "remote-sweep"
    assert wandb.init_calls[0]["entity"] == "sageflex-test-entity"


def test_fresh_runs_get_distinct_ids_and_reopen_their_recorded_run(tmp_path):
    wandb = _FakeWandb(api_key="saved")
    directories = (tmp_path / "run-a", tmp_path / "run-b")
    for directory in directories:
        directory.mkdir()
        create_experiment_tracker(
            directory,
            mode="online",
            local_run_id=None,
            local_sweep_id=None,
            entity="sageflex-test-entity",
            project="sageflex-tests",
            resolved_config={"seed": 7},
            wandb_module=wandb,
            environ={},
        )

    first_id = _state(directories[0])["local_run_id"]
    second_id = _state(directories[1])["local_run_id"]
    assert first_id != second_id
    assert [call["id"] for call in wandb.init_calls] == [first_id, second_id]

    create_experiment_tracker(
        directories[0],
        mode="online",
        local_run_id=None,
        local_sweep_id=None,
        entity="sageflex-test-entity",
        project="sageflex-tests",
        resolved_config={"seed": 7},
        wandb_module=wandb,
        environ={},
    )
    assert wandb.init_calls[-1]["id"] == first_id
    assert wandb.init_calls[-1]["resume"] == "must"


def test_wandb_init_must_return_the_requested_stable_run_id(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved", remote_run_id="different-run")

    with pytest.raises(RuntimeError, match="stable run ID"):
        _create(directory, mode="online", wandb_module=wandb, environ={})
    # The SDK can return another caller's active run. It is not ours to close.
    assert wandb.run is not None and not wandb.run.finished


@pytest.mark.parametrize(
    "failure", [RuntimeError("metric setup failed"), KeyboardInterrupt()]
)
def test_failed_tracker_setup_closes_its_sdk_session(tmp_path, monkeypatch, failure):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb()

    def fail_metric_setup(*_args, **_kwargs):
        raise failure

    monkeypatch.setattr(_FakeRun, "define_metric", fail_metric_setup)
    with pytest.raises(type(failure)) as caught:
        _create(directory, mode="offline", wandb_module=wandb, environ={})

    assert caught.value is failure
    assert wandb.run is not None and wandb.run.finished


def test_evaluation_tracking_keeps_each_seed_and_aggregate_distinct(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    evaluation_id = "b" * 64

    tracker.log_evaluation(
        12,
        "test",
        {"economic_cost": 2.0},
        seed=3,
        evaluation_id=evaluation_id,
    )
    tracker.log_evaluation(
        12,
        "test",
        {"economic_cost": 4.0},
        seed=7,
        evaluation_id=evaluation_id,
    )
    tracker.log_evaluation(
        12,
        "test",
        {"economic_cost_mean": 3.0},
        seed=None,
        evaluation_id=evaluation_id,
        scope="aggregate",
    )

    events = _events(directory)
    assert [(event["scope"], event["seed"]) for event in events] == [
        ("seed", 3),
        ("seed", 7),
        ("aggregate", None),
    ]
    assert wandb.run is not None
    assert [next(iter(payload)) for payload, _ in wandb.run.logs] == [
        f"test/{evaluation_id}/seed_3/economic_cost",
        f"test/{evaluation_id}/seed_7/economic_cost",
        f"test/{evaluation_id}/aggregate/economic_cost_mean",
    ]
    scopes = ("seed_3", "seed_7", "aggregate")
    for (payload, mirror_step), scope in zip(wandb.run.logs, scopes, strict=True):
        assert mirror_step is None
        assert payload[f"test/{evaluation_id}/{scope}/training_step"] == 12.0


def test_training_axis_survives_metadata_and_a_resumed_history(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    tracker = _create(directory, mode="online", wandb_module=wandb, environ={})
    tracker.log_chunk(2, {"loss": 1.0})
    tracker.log_artifact_metadata("checkpoint", {"completed_updates": 2})
    tracker.log_evaluation(
        2,
        "validation",
        {"cost": 3.0},
        seed=None,
        scope="aggregate",
    )
    assert wandb.run is not None
    assert len(wandb.run.logs) == 3
    assert wandb.run.logs[-1][0]["training_step"] == 2
    assert (
        wandb.run.metric_definitions["validation/*"]["step_metric"] == "training_step"
    )

    # Evaluation and finish may advance remote history beyond the update saved
    # in the resumed learner. New training must retain its own scientific axis.
    wandb.run.step = 20
    tracker.log_chunk(3, {"loss": 0.5})
    assert len(wandb.run.logs) == 4
    assert wandb.run.logs[-1] == ({"train/loss": 0.5, "training_step": 3}, None)
    assert _events(directory)[-1]["step"] == 3
