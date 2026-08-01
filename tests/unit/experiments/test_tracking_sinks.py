"""Tests for explicit local-first optional tracking modes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sageflex.experiments import tracking
from sageflex.experiments.tracking import (
    DisabledTrackingSink,
    WandbTrackingSink,
    create_tracking_sink,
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
        self.finished = False

    def log(self, payload, step=None):
        if self.fail_log:
            raise RuntimeError("simulated remote log failure")
        self.logs.append((payload, step))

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
    return create_tracking_sink(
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
    sink = _create(directory, mode="disabled")
    sink.log_chunk(0, {"cost": 1.0})
    sink.log_evaluation(
        0,
        "test",
        {"cost": 1.0},
        seed=1,
        evaluation_id="a" * 64,
    )
    sink.log_artifact_metadata("policy", {"bytes": 16})
    sink.finish()

    assert isinstance(sink, DisabledTrackingSink)
    assert _state(directory)["mode"] == "disabled"
    assert not (directory / "tracking-events.jsonl").exists()


def test_reopening_tracking_preserves_and_checks_local_identity(tmp_path):
    directory = _run_directory(tmp_path)
    _create(directory, mode="disabled")

    reopened = _create(directory, mode="disabled")
    assert isinstance(reopened, DisabledTrackingSink)
    with pytest.raises(ValueError, match="identity"):
        create_tracking_sink(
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

    sink = _create(directory, mode="offline", wandb_module=wandb, environ={})
    sink.log_chunk(3, {"economic_cost": 4.5})
    sink.log_evaluation(
        3,
        "validation",
        {"economic_cost": 4.0},
        seed=7,
    )
    sink.log_artifact_metadata("final_policy", {"format": "msgpack", "bytes": 32})
    sink.finish()

    assert isinstance(sink, WandbTrackingSink)
    assert wandb.init_calls[0]["mode"] == "offline"
    assert wandb.init_calls[0]["config"]["resolved_config"]["seed"] == 7
    assert wandb.init_calls[0]["id"] == "sageflex-run-1"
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
        create_tracking_sink(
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

    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ=environ,
    )

    assert isinstance(sink, WandbTrackingSink)
    state = _state(directory)
    assert state["remote_run_id"] == "sageflex-run-1"
    assert state["remote_sweep_id"] == "remote-sweep"
    assert not state["pending_sync"]
    assert wandb.init_calls[0]["entity"] == "sageflex-test-entity"


def test_wandb_init_must_return_the_requested_stable_run_id(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved", remote_run_id="different-run")

    with pytest.raises(RuntimeError, match="stable run ID"):
        _create(directory, mode="online", wandb_module=wandb, environ={})


def test_failed_remote_log_preserves_training_semantics_and_local_event(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved", fail_log=True)
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        sink.log_chunk(8, {"loss": 2.0})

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


def test_process_interrupt_inside_remote_call_leaves_write_ahead_replay(
    tmp_path,
):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    assert wandb.run is not None

    def interrupt(_payload, step=None):
        del step
        raise KeyboardInterrupt

    wandb.run.log = interrupt
    with pytest.raises(KeyboardInterrupt):
        sink.log_chunk(8, {"loss": 2.0})

    assert _state(directory)["pending_mirrors"] == [
        {
            "kind": "log",
            "payload": {"train/loss": 2.0},
            "step": 8,
        }
    ]
    assert _state(directory)["pending_sync"]
    assert [event["kind"] for event in _events(directory)] == ["chunk"]

    assert sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
    ) == "sageflex-run-1"
    assert wandb.run is not None
    assert wandb.run.logs == [({"train/loss": 2.0}, 8)]
    assert not _state(directory)["pending_sync"]


def test_online_failure_queues_later_calls_and_replays_the_same_run(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(
        api_key="saved",
        fail_log=True,
        remote_run_id="sageflex-run-1",
    )
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        sink.log_chunk(8, {"loss": 2.0})
    assert wandb.run is not None
    original_run = wandb.run
    original_run.fail_log = False
    sink.log_evaluation(9, "validation", {"cost": 3.0}, seed=7)
    sink.log_artifact_metadata("policy", {"bytes": 16})
    sink.finish()

    assert original_run.logs == []
    assert not original_run.finished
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

    wandb.fail_log = False
    remote_run_id = sync_wandb(
        directory,
        wandb_module=wandb,
        environ={},
        sync_command=lambda *_args: pytest.fail("online replay used offline sync"),
    )

    assert remote_run_id == "sageflex-run-1"
    assert len(wandb.init_calls) == 2
    assert wandb.init_calls[1]["id"] == "sageflex-run-1"
    assert wandb.init_calls[1]["mode"] == "online"
    assert wandb.init_calls[1]["resume"] == "must"
    assert wandb.run is not None
    assert [step for _, step in wandb.run.logs] == [8, 9, None]
    assert wandb.run.finished
    assert not _state(directory)["pending_sync"]
    assert _state(directory)["pending_mirrors"] == []

    assert sync_wandb(directory) == "sageflex-run-1"
    assert len(wandb.init_calls) == 2


def test_failed_finish_is_persisted_and_replayed(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(
        api_key="saved",
        fail_finish=True,
        remote_run_id="sageflex-run-1",
    )
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )

    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        sink.finish()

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


def test_reopened_run_queues_new_logs_before_a_failed_finish(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(
        api_key="saved",
        fail_finish=True,
        remote_run_id="sageflex-run-1",
    )
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        sink.finish()

    reopened = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    reopened.log_chunk(9, {"loss": 1.5})

    assert wandb.init_calls[1]["resume"] == "must"
    assert wandb.init_calls[1]["id"] == "sageflex-run-1"
    assert _state(directory)["pending_mirrors"] == [
        {
            "kind": "log",
            "payload": {"train/loss": 1.5},
            "step": 9,
        },
        {"kind": "finish"},
    ]


def test_evaluation_tracking_keeps_each_seed_and_aggregate_distinct(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    sink = _create(
        directory,
        mode="online",
        wandb_module=wandb,
        environ={},
    )
    evaluation_id = "b" * 64

    sink.log_evaluation(
        12,
        "test",
        {"economic_cost": 2.0},
        seed=3,
        evaluation_id=evaluation_id,
    )
    sink.log_evaluation(
        12,
        "test",
        {"economic_cost": 4.0},
        seed=7,
        evaluation_id=evaluation_id,
    )
    sink.log_evaluation(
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


def test_default_sync_appends_only_after_the_first_segment(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def run(arguments, **_kwargs):
        calls.append(arguments)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(tracking.subprocess, "run", run)
    offline = tmp_path / "offline-run"
    tracking._default_sync_command(
        offline, "entity", "project", "run-id", False
    )
    tracking._default_sync_command(
        offline, "entity", "project", "run-id", True
    )

    assert "--entity" in calls[0]
    assert "--append" not in calls[0]
    assert "--append" in calls[1]


def test_reopening_tracking_validates_complete_event_history(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    sink = _create(directory, mode="offline", wandb_module=wandb, environ={})
    sink.log_chunk(1, {"loss": 1.0})
    events = directory / "tracking-events.jsonl"
    events.write_bytes(b"not-json\n" + events.read_bytes())

    with pytest.raises(ValueError, match="line 1"):
        _create(directory, mode="offline", wandb_module=wandb, environ={})


def test_reopening_tracking_rejects_unknown_complete_event_fields(tmp_path):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    sink = _create(directory, mode="offline", wandb_module=wandb, environ={})
    sink.log_chunk(1, {"loss": 1.0})
    events = directory / "tracking-events.jsonl"
    event = json.loads(events.read_text(encoding="utf-8"))
    event["unexpected"] = True
    events.write_text(json.dumps(event) + "\n", encoding="utf-8")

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
    sink = _create(directory, mode="offline", wandb_module=wandb, environ={})
    with pytest.warns(RuntimeWarning, match="local artifacts remain authoritative"):
        sink.log_chunk(4, {"loss": 1.5})
    sink.finish()

    synced_segments: list[Path] = []
    wandb.remote_run_id = "sageflex-run-1"
    with pytest.raises(RuntimeError, match="remote log failure"):
        sync_wandb(
            directory,
            wandb_module=wandb,
            environ={},
            sync_command=lambda path, *_args: synced_segments.append(path),
        )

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
    assert wandb.run.logs == [({"train/loss": 1.5}, 4)]
    assert wandb.run.finished
    assert not _state(directory)["pending_sync"]
    assert _state(directory)["pending_mirrors"] == []


def test_sync_recovers_an_all_synced_state_without_a_remote_id(
    tmp_path,
    monkeypatch,
):
    directory = _run_directory(tmp_path)
    wandb = _FakeWandb(api_key="saved")
    _create(directory, mode="offline", wandb_module=wandb, environ={})
    state = _state(directory)
    state["synced_segments"] = list(state["offline_segments"])
    state["pending_sync"] = False
    (directory / "tracking.json").write_text(
        json.dumps(state),
        encoding="utf-8",
    )

    def forbidden_import(_name):
        raise AssertionError("crash recovery imported wandb")

    monkeypatch.setattr(tracking.importlib, "import_module", forbidden_import)

    assert sync_wandb(directory) == "sageflex-run-1"
    assert _state(directory)["remote_run_id"] == "sageflex-run-1"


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
        create_tracking_sink(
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
    create_tracking_sink(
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
