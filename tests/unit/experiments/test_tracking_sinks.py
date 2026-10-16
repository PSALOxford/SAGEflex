"""Tests for explicit local-first optional tracking modes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.experiments import tracking
from sageflex.experiments.tracking import (
    DisabledExperimentTracker,
    WandbExperimentTracker,
    create_experiment_tracker,
    sync_wandb,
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


def test_invalid_evaluation_event_does_not_change_tracking_state(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb()
    tracker = _create(directory, mode="offline", wandb_module=wandb)
    tracker.log_chunk(1, {"cost": 2.0})
    state_before = (directory / "tracking.json").read_bytes()
    events_before = (directory / "tracking-events.jsonl").read_bytes()
    logs_before = list(wandb.run.logs)

    with pytest.raises(ValueError, match="cannot name a seed"):
        tracker.log_evaluation(
            1, "validation", {"cost": 2.0}, seed=7, scope="aggregate",
        )

    assert (directory / "tracking.json").read_bytes() == state_before
    assert (directory / "tracking-events.jsonl").read_bytes() == events_before
    assert wandb.run.logs == logs_before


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

    tracker = _create(directory, mode="offline", wandb_module=wandb, environ={})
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
    assert state["pending_sync"]
    assert state["remote_run_id"] is None
    assert state["offline_segments"] == ["wandb/offline-run-local"]
    assert state["synced_segments"] == []
    assert "datasets" in state["upload_policy"]["excluded"]
    assert "checkpoints" in state["upload_policy"]["excluded"]
    assert "source_tree" in state["upload_policy"]["excluded"]
    assert "figures" in state["upload_policy"]["excluded"]


def test_enabled_tracking_requires_an_explicit_entity(tmp_path):
    directory = _run_directory(tmp_path)
    with pytest.raises(ValueError, match="requires an entity"):
        create_experiment_tracker(
            directory,
            mode="offline",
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
def test_online_mode_accepts_environment_or_existing_login(
    tmp_path, environ, api_key
):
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
    assert not state["pending_sync"]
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


@pytest.mark.parametrize("failure", [RuntimeError("metric setup failed"), KeyboardInterrupt()])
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


def test_failed_remote_log_preserves_training_semantics_and_local_event(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved", fail_log=True)
    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        tracker.log_chunk(8, {"loss": 2.0})

    assert _events(directory) == [
        {
            "schema_version": "1.0.0",
            "kind": "chunk",
            "step": 8,
            "scalars": {"loss": 2.0},
        },
        {
            "schema_version": "1.0.0",
            "kind": "mirror_error",
            "operation": "log_chunk",
            "error_type": "RuntimeError",
        },
    ]
    state = _state(directory)
    assert state["pending_sync"]
    assert state["pending_mirrors"] == [
        {
            "kind": "log",
            "payload": {"train/loss": 2.0},
            "step": 8,
        }
    ]


def test_retry_after_pending_state_write_does_not_duplicate_remote_call(
    tmp_path,
    monkeypatch,
):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    original_append = tracking._append_local_event

    def interrupt_before_event(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(tracking, "_append_local_event", interrupt_before_event)
    with pytest.raises(KeyboardInterrupt):
        tracker.log_chunk(8, {"loss": 2.0})

    pending_call = {
        "kind": "log",
        "payload": {"train/loss": 2.0},
        "step": 8,
    }
    assert _state(directory)["pending_mirrors"] == [pending_call]
    assert not (directory / "tracking-events.jsonl").exists()

    monkeypatch.setattr(tracking, "_append_local_event", original_append)
    tracker.log_chunk(8, {"loss": 2.0})

    assert _state(directory)["pending_mirrors"] == [pending_call]
    assert [event["kind"] for event in _events(directory)] == ["chunk"]
    assert sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
    ) == "sageflex-run-1"
    assert wandb.run is not None
    assert wandb.run.logs == [({"train/loss": 2.0, "training_step": 8}, None)]


def test_online_failure_queues_later_calls_and_replays_the_same_run(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(
        api_key="saved",
        fail_log=True,
        remote_run_id="sageflex-run-1",
    )
    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        tracker.log_chunk(8, {"loss": 2.0})
    assert wandb.run is not None
    original_run = wandb.run
    original_run.fail_log = False
    tracker.log_evaluation(9, "validation", {"cost": 3.0}, seed=7)
    tracker.log_artifact_metadata("policy", {"bytes": 16})
    tracker.finish()

    assert original_run.logs == []
    # Closing the SDK session must not wait for remote replay: the next
    # experiment in this process needs to open its own W&B run.
    assert original_run.finished
    state = _state(directory)
    assert state["pending_sync"]
    assert [call["kind"] for call in state["pending_mirrors"]] == [
        "log",
        "log",
        "log",
        "finish",
    ]
    assert [
        call.get("step") for call in state["pending_mirrors"]
    ] == [8, 9, None, None]

    # A new session may reopen this run before pending logs are synchronized.
    reopened = _create(directory, mode="online", wandb_module=wandb, environ={})
    reopened.finish()
    assert wandb.run is not None and wandb.run.finished
    assert _state(directory)["pending_mirrors"] == state["pending_mirrors"]

    wandb.fail_log = False
    remote_run_id = sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
        sync_command=lambda *_args: pytest.fail("online replay used offline sync"),
    )

    assert remote_run_id == "sageflex-run-1"
    assert len(wandb.init_calls) == 3
    assert wandb.init_calls[-1]["id"] == "sageflex-run-1"
    assert wandb.init_calls[-1]["mode"] == "online"
    assert wandb.init_calls[-1]["resume"] == "must"
    assert wandb.run is not None
    assert [step for _, step in wandb.run.logs] == [None, None, None]
    assert [payload.get("training_step") for payload, _ in wandb.run.logs] == [8, 9, None]
    assert wandb.run.finished
    assert not _state(directory)["pending_sync"]
    assert _state(directory)["pending_mirrors"] == []

    assert sync_wandb(directory) == "sageflex-run-1"
    assert len(wandb.init_calls) == 3


def test_failed_finish_is_persisted_and_replayed(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(
        api_key="saved",
        fail_finish=True,
        remote_run_id="sageflex-run-1",
    )
    tracker = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        tracker.finish()

    state = _state(directory)
    assert state["pending_sync"]
    assert state["pending_mirrors"] == [{"kind": "finish"}]

    wandb.fail_finish = False
    assert (
        sync_wandb(directory, wandb_module=wandb, environ={})
        == "sageflex-run-1"
    )
    assert wandb.run is not None and wandb.run.finished
    assert _state(directory)["pending_mirrors"] == []
    assert not _state(directory)["pending_sync"]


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
        2, "validation", {"cost": 3.0}, seed=None, scope="aggregate",
    )
    assert wandb.run is not None
    assert len(wandb.run.logs) == 3
    assert wandb.run.logs[-1][0]["training_step"] == 2
    assert wandb.run.metric_definitions["validation/*"]["step_metric"] == "training_step"

    # Evaluation and finish may advance remote history beyond the update saved
    # in the resumed learner. New training must retain its own scientific axis.
    wandb.run.step = 20
    tracker.log_chunk(3, {"loss": 0.5})
    assert len(wandb.run.logs) == 4
    assert wandb.run.logs[-1] == ({"train/loss": 0.5, "training_step": 3}, None)
    assert _events(directory)[-1]["step"] == 3


def test_sync_requires_credentials_and_preserves_pending_state(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key=None)
    _create(directory, mode="offline", wandb_module=wandb, environ={})

    with pytest.raises(RuntimeError, match="WANDB_API_KEY"):
        sync_wandb(directory, wandb_module=wandb, environ={})

    assert _state(directory)["pending_sync"]


def test_sync_rejects_offline_segment_path_escape(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    state = _state(directory)
    state["offline_segments"] = ["../outside"]
    state["pending_sync"] = True
    (directory / "tracking.json").write_text(
        json.dumps(state),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="wandb/offline-run"):
        sync_wandb(directory, wandb_module=wandb, environ={})


def test_tracking_state_requires_synced_segments_to_be_a_prefix(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    state = _state(directory)
    state["synced_segments"] = [state["offline_segments"][1]]
    (directory / "tracking.json").write_text(
        json.dumps(state),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="ordered offline-segment prefix"):
        sync_wandb(directory, wandb_module=wandb, environ={})


def test_successful_sync_is_atomic_and_idempotent(tmp_path, monkeypatch):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key=None)
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    calls: list[tuple[Path, str, str, str, bool]] = []

    def sync_command(path, entity, project, run_id, append):
        calls.append((path, entity, project, run_id, append))

    first = sync_wandb(
        directory,
        wandb_module=wandb,
        environ={"WANDB_API_KEY": "secret"},
        sync_command=sync_command,
    )

    def forbidden_import(_name):
        raise AssertionError("idempotent sync imported wandb")

    monkeypatch.setattr(tracking.importlib, "import_module", forbidden_import)
    second = sync_wandb(directory)

    assert first == second == "sageflex-run-1"
    assert len(calls) == 1
    assert calls[0][0].name == "offline-run-local"
    assert calls[0][1] == "sageflex-test-entity"
    assert calls[0][4] is False
    state = _state(directory)
    assert state["remote_run_id"] == "sageflex-run-1"
    assert not state["pending_sync"]


def test_offline_reopen_rejects_a_reused_synced_segment(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
        sync_command=lambda *_args: None,
    )

    def reuse_first_segment(**kwargs):
        run = _FakeRun(
            Path(kwargs["dir"]),
            run_id=kwargs["id"],
            segment="offline-run-local",
        )
        wandb.run = run
        return run

    wandb.init = reuse_first_segment
    with pytest.raises(RuntimeError, match="already-synchronized offline segment"):
        _create(directory, mode="offline", wandb_module=wandb, environ={})


def test_resume_and_evaluation_sync_every_offline_segment_once(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    calls: list[tuple[Path, bool]] = []

    sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
        sync_command=lambda path, _entity, _project, _run_id, append: calls.append(
            (path, append)
        ),
    )
    sync_wandb(directory, wandb_module=wandb, environ={})

    assert [path.name for path, _ in calls] == [
        "offline-run-local",
        "offline-run-local-2",
    ]
    assert [append for _, append in calls] == [False, True]
    state = _state(directory)
    assert state["synced_segments"] == state["offline_segments"]


def test_reopening_tracking_validates_complete_event_history(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    tracker = _create(directory, mode="offline", wandb_module=wandb, environ={})
    tracker.log_chunk(1, {"loss": 1.0})
    events = directory / "tracking-events.jsonl"
    events.write_bytes(b"not-json\n" + events.read_bytes())

    with pytest.raises(ValueError, match="line 1"):
        _create(directory, mode="offline", wandb_module=wandb, environ={})


def test_sync_failure_does_not_publish_a_remote_id(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})

    def fail_sync(_path, _entity, _project, _run_id, _append):
        raise RuntimeError("simulated sync failure")

    with pytest.raises(RuntimeError, match="sync failure"):
        sync_wandb(
            directory,
            wandb_module=wandb,
            environ={},
            sync_command=fail_sync,
        )

    state = _state(directory)
    assert state["remote_run_id"] is None
    assert state["pending_sync"]


def test_offline_replay_failure_does_not_resync_completed_segments(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved", fail_log=True)
    tracker = _create(directory, mode="offline", wandb_module=wandb, environ={})
    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        tracker.log_chunk(4, {"loss": 1.5})
    tracker.finish()

    synced_segments: list[Path] = []
    wandb.remote_run_id = "sageflex-run-1"
    with pytest.raises(RuntimeError, match="remote log failure"):
        sync_wandb(
            directory,
            wandb_module=wandb,
            environ={},
            sync_command=lambda path, *_args: synced_segments.append(path),
        )

    assert wandb.run is not None and wandb.run.finished
    state = _state(directory)
    assert state["synced_segments"] == state["offline_segments"]
    assert state["remote_run_id"] == "sageflex-run-1"
    assert state["pending_sync"]
    assert state["pending_mirrors"] == [
        {
            "kind": "log",
            "payload": {"train/loss": 1.5},
            "step": 4,
        },
        {"kind": "finish"},
    ]

    wandb.fail_log = False
    assert sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
        sync_command=lambda *_args: pytest.fail("completed segment was resynced"),
    ) == "sageflex-run-1"

    assert len(synced_segments) == 1
    assert wandb.run is not None
    assert wandb.run.logs == [({"train/loss": 1.5, "training_step": 4}, None)]
    assert wandb.run.finished
    assert not _state(directory)["pending_sync"]
    assert _state(directory)["pending_mirrors"] == []


def test_sweep_sync_visits_each_completed_child_and_final_fit_once(tmp_path):
    sweep = tmp_path / "sweep"
    sweep.mkdir()
    (sweep / "sweep.json").write_text(
        json.dumps({"sweep_id": "sweep-1"}), encoding="utf-8"
    )
    children = []
    wandb = _FakeWandb(api_key="saved")
    for index in range(2):
        child = tmp_path / f"child-{index}"
        child.mkdir()
        create_experiment_tracker(
            child,
            mode="offline",
            local_run_id=f"run-{index}",
            local_sweep_id="sweep-1",
            entity="sageflex-test-entity",
            project="sageflex-tests",
            resolved_config={},
            wandb_module=wandb,
            environ={},
        )
        children.append(
            json.dumps(
                {
                    "status": "completed",
                    "run_directory": str(child),
                }
            )
        )
    final_run = tmp_path / "final-run"
    final_run.mkdir()
    create_experiment_tracker(
        final_run,
        mode="offline",
        local_run_id="final-run",
        local_sweep_id="sweep-1",
        entity="sageflex-test-entity",
        project="sageflex-tests",
        resolved_config={},
        wandb_module=wandb,
        environ={},
    )
    children.append(children[0])
    (sweep / "child_runs.jsonl").write_text(
        "\n".join(children) + "\n", encoding="utf-8"
    )
    with (sweep / "child_runs.jsonl").open("ab") as stream:
        stream.write(b'{"status":')
    (sweep / "final_evaluations.json").write_text(
        json.dumps(
            {
                "runs": [
                    {"run_directory": str(final_run)},
                    {"run_directory": str(final_run)},
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def sync_command(path, entity, project, run_id, append):
        calls.append((path, entity, project, run_id, append))

    result = sync_wandb(
        sweep,
        wandb_module=wandb,
        environ={},
        sync_command=sync_command,
    )

    assert result == {
        str(tmp_path / "child-0"): "run-0",
        str(tmp_path / "child-1"): "run-1",
        str(final_run): "final-run",
    }
    assert len(calls) == 3
    assert json.loads((sweep / "wandb-sync.json").read_text())[
        "remote_run_ids"
    ] == result
