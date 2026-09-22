"""Optional W&B mirrors for authoritative local experiment artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
import importlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import subprocess
from typing import Any, Literal, Protocol
import warnings

from .artifacts import (
    _jsonl_append_position,
    canonical_json,
    write_json_document,
)


TrackingMode = Literal["disabled", "offline", "online"]
SyncCommand = Callable[[Path, str, str, str, bool], None]

TRACKING_VERSION = "1.0.0"
TRACKING_STATE_FILE = "tracking.json"
TRACKING_EVENTS_FILE = "tracking-events.jsonl"

# Tracking mirrors summaries only. Large or reconstructive artifacts stay in
# the authoritative local run bundle unless a future API opts in explicitly.
DEFAULT_UPLOAD_POLICY = {
    "included": [
        "run_and_sweep_ids",
        "resolved_config",
        "chunk_scalars",
        "evaluation_scalars",
        "small_artifact_metadata",
    ],
    "excluded": [
        "datasets",
        "checkpoints",
        "source_tree",
        "source_patch",
        "figures",
    ],
}


class ExperimentTracker(Protocol):
    """Small experiment-shell boundary shared by all tracking modes."""

    @property
    def mode(self) -> TrackingMode: ...

    def log_chunk(self, step: int, scalars: Mapping[str, float]) -> None: ...

    def log_evaluation(
        self,
        step: int,
        split: str,
        scalars: Mapping[str, float],
        *,
        seed: int | None,
        evaluation_id: str | None = None,
        scope: Literal["seed", "aggregate"] = "seed",
    ) -> None: ...

    def log_artifact_metadata(
        self,
        name: str,
        metadata: Mapping[str, Any],
    ) -> None: ...

    def finish(self) -> None: ...


@dataclass(frozen=True, slots=True)
class DisabledExperimentTracker:
    """A real no-op: constructing or using it never imports W&B."""

    mode: TrackingMode = "disabled"

    def log_chunk(self, step: int, scalars: Mapping[str, float]) -> None:
        del step, scalars

    def log_evaluation(
        self,
        step: int,
        split: str,
        scalars: Mapping[str, float],
        *,
        seed: int | None,
        evaluation_id: str | None = None,
        scope: Literal["seed", "aggregate"] = "seed",
    ) -> None:
        del step, split, scalars, seed, evaluation_id, scope

    def log_artifact_metadata(
        self,
        name: str,
        metadata: Mapping[str, Any],
    ) -> None:
        del name, metadata

    def finish(self) -> None:
        return None


@dataclass(slots=True)
class WandbExperimentTracker:
    """Mirror small records after they have been persisted locally."""

    mode: TrackingMode
    run_directory: Path
    run: Any

    def log_chunk(self, step: int, scalars: Mapping[str, float]) -> None:
        values = _scalar_document(scalars)
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "chunk",
            "step": _non_negative_integer(step, "step"),
            "scalars": values,
        }
        payload = {f"train/{name}": value for name, value in values.items()}
        self._mirror(
            "log_chunk",
            {"kind": "log", "payload": payload, "step": step},
            event,
        )

    def log_evaluation(
        self,
        step: int,
        split: str,
        scalars: Mapping[str, float],
        *,
        seed: int | None,
        evaluation_id: str | None = None,
        scope: Literal["seed", "aggregate"] = "seed",
    ) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation, or test.")
        if evaluation_id is not None and re.fullmatch(
            r"[0-9a-f]{64}", evaluation_id
        ) is None:
            raise ValueError("evaluation_id must be a lowercase SHA-256 digest.")
        if split == "test" and evaluation_id is None:
            raise ValueError("test tracking requires an evaluation_id.")
        if scope == "seed":
            if seed is None:
                raise ValueError("seed-scoped evaluation tracking requires a seed.")
            _non_negative_integer(seed, "evaluation seed")
            scope_name = f"seed_{seed}"
        elif scope == "aggregate":
            if seed is not None:
                raise ValueError("aggregate evaluation tracking cannot have a seed.")
            scope_name = "aggregate"
        else:
            raise ValueError("scope must be 'seed' or 'aggregate'.")
        values = _scalar_document(scalars)
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "evaluation",
            "step": _non_negative_integer(step, "step"),
            "split": split,
            "seed": seed,
            "evaluation_id": evaluation_id,
            "scope": scope,
            "scalars": values,
        }
        protocol = evaluation_id or "training"
        payload = {
            f"{split}/{protocol}/{scope_name}/{name}": value
            for name, value in values.items()
        }
        mirror_step = step
        if evaluation_id is not None:
            # A held-out evaluation has a separate protocol identity. Retain
            # its checkpoint update without joining the training-curve axis.
            payload[f"{split}/{protocol}/{scope_name}/training_step"] = float(step)
            mirror_step = None
        self._mirror(
            "log_evaluation",
            {"kind": "log", "payload": payload, "step": mirror_step},
            event,
        )

    def log_artifact_metadata(
        self,
        name: str,
        metadata: Mapping[str, Any],
    ) -> None:
        _non_empty_text(name, "artifact name")
        document = dict(metadata)
        encoded = canonical_json(document)
        if len(encoded) > 65_536:
            raise ValueError("Artifact metadata must not exceed 64 KiB.")
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "artifact_metadata",
            "name": name,
            "metadata": document,
        }
        self._mirror(
            "log_artifact_metadata",
            {
                "kind": "log",
                "payload": {f"artifact/{name}": document},
                "step": None,
            },
            event,
        )

    def finish(self) -> None:
        self._mirror("finish", {"kind": "finish"})

    def _mirror(
        self,
        operation: str,
        call: Mapping[str, Any],
        event: Mapping[str, Any] | None = None,
    ) -> None:
        """Keep a remote outage from changing the authoritative local run."""
        state = _read_state(self.run_directory)
        pending_call = dict(call)
        pending_mirrors = state["pending_mirrors"]
        work_was_pending = bool(pending_mirrors)
        call_was_pending = pending_call in pending_mirrors
        if work_was_pending:
            if not call_was_pending:
                if (
                    pending_call["kind"] == "log"
                    and pending_mirrors[-1]["kind"] == "finish"
                ):
                    pending_mirrors.insert(len(pending_mirrors) - 1, pending_call)
                else:
                    pending_mirrors.append(pending_call)
        else:
            pending_mirrors.append(pending_call)
        _refresh_pending_sync(state)
        _write_state(self.run_directory, state)
        if event is not None:
            _append_local_event(self.run_directory, event)
        if work_was_pending and pending_call["kind"] != "finish":
            return
        # Release this SDK session even when logs await replay. Otherwise a
        # later experiment can inherit the still-active run. Keep the queued
        # finish after those logs so sync can close its own resumed session.
        try:
            _execute_mirror_call(self.run, pending_call)
        except Exception as error:
            _append_local_event(
                self.run_directory,
                {
                    "schema_version": TRACKING_VERSION,
                    "kind": "mirror_error",
                    "operation": operation,
                    "error_type": type(error).__name__,
                },
            )
            warnings.warn(
                f"W&B mirror operation {operation!r} failed with "
                f"{type(error).__name__}; local artifacts remain authoritative.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            if not work_was_pending:
                del pending_mirrors[0]
                _refresh_pending_sync(state)
                _write_state(self.run_directory, state)


def create_experiment_tracker(
    run_directory: str | Path,
    *,
    mode: TrackingMode,
    local_run_id: str | None,
    local_sweep_id: str | None,
    entity: str | None,
    project: str,
    resolved_config: Mapping[str, Any],
    wandb_module: Any | None = None,
    environ: Mapping[str, str] | None = None,
) -> ExperimentTracker:
    """Create one explicit tracking mode without changing local authority.

    ``local_run_id=None`` allocates an execution ID for a fresh run directory
    and reuses the recorded ID when that same directory is reopened.
    """
    directory = Path(run_directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {directory}")
    if mode not in {"disabled", "offline", "online"}:
        raise ValueError("mode must be disabled, offline, or online.")
    if local_run_id is not None:
        _non_empty_text(local_run_id, "local_run_id")
    _non_empty_text(project, "project")
    if entity is not None:
        _non_empty_text(entity, "entity")
    if mode != "disabled" and entity is None:
        raise ValueError("W&B offline/online tracking requires an entity.")
    if local_sweep_id is not None:
        _non_empty_text(local_sweep_id, "local_sweep_id")
    config = dict(resolved_config)
    canonical_json(config)

    state_path = directory / TRACKING_STATE_FILE
    if state_path.exists():
        state = _read_state(directory)
        _validate_local_events(directory)
        effective_run_id = (
            state["local_run_id"] if local_run_id is None else local_run_id
        )
        expected = (mode, effective_run_id, local_sweep_id, entity, project)
        actual = (
            state["mode"],
            state["local_run_id"],
            state["local_sweep_id"],
            state["entity"],
            state["project"],
        )
        if actual != expected:
            raise ValueError(
                "Existing tracking identity does not match the requested run."
            )
    else:
        effective_run_id = local_run_id or secrets.token_hex(32)
        state = _initial_state(
            mode=mode,
            local_run_id=effective_run_id,
            local_sweep_id=local_sweep_id,
            entity=entity,
            project=project,
        )
        _write_state(directory, state)
    if mode == "disabled":
        return DisabledExperimentTracker()

    wandb = _require_wandb(wandb_module)
    environment_variables = os.environ if environ is None else environ
    if mode == "online":
        _require_online_credentials(wandb, environment_variables)

    mirror_config = {
        "sageflex": {
            "local_run_id": effective_run_id,
            "local_sweep_id": local_sweep_id,
        },
        "resolved_config": config,
    }
    recorded_remote_run_id = state["remote_run_id"]
    requested_run_id = recorded_remote_run_id or effective_run_id
    run = wandb.init(
        entity=entity,
        project=project,
        id=requested_run_id,
        name=directory.name,
        group=local_sweep_id,
        config=mirror_config,
        mode=mode,
        dir=str(directory),
        resume=(
            "must"
            if mode == "online" and recorded_remote_run_id is not None
            else "allow"
        ),
    )
    if run is None:
        raise RuntimeError("wandb.init returned no run; local artifacts are unchanged.")
    if str(run.id) != requested_run_id:
        raise RuntimeError("wandb.init did not open the requested stable run ID.")
    try:
        _define_training_axis(run)

        state["remote_run_id"] = requested_run_id
        remote_sweep_id = getattr(run, "sweep_id", None)
        state["remote_sweep_id"] = (
            str(remote_sweep_id) if remote_sweep_id else None
        )
        if mode == "offline":
            segment = _offline_directory(directory, run)
            if segment in state["synced_segments"]:
                raise RuntimeError(
                    "W&B reused an already-synchronized offline segment; a new "
                    "tracking segment is required."
                )
            if segment not in state["offline_segments"]:
                state["offline_segments"].append(segment)
            state["remote_run_id"] = recorded_remote_run_id
        _refresh_pending_sync(state)
        _write_state(directory, state)
    except BaseException:
        # No tracker was returned to own cleanup; preserve the original error.
        with suppress(Exception):
            run.finish()
        raise
    return WandbExperimentTracker(mode=mode, run_directory=directory, run=run)


def sync_wandb(
    run_or_sweep_directory: str | Path,
    *,
    wandb_module: Any | None = None,
    environ: Mapping[str, str] | None = None,
    sync_command: SyncCommand | None = None,
) -> str | dict[str, str]:
    """Synchronize offline segments and replay failed calls once credentials exist."""
    directory = Path(run_or_sweep_directory)
    if not (directory / TRACKING_STATE_FILE).is_file():
        return _sync_sweep(
            directory,
            wandb_module=wandb_module,
            environ=environ,
            sync_command=sync_command,
        )
    state = _read_state(directory)
    remote_run_id = state["remote_run_id"]
    if remote_run_id is not None and not state["pending_sync"]:
        return str(remote_run_id)
    if not state["pending_sync"]:
        if state["mode"] == "offline" and state["offline_segments"] and (
            state["synced_segments"] == state["offline_segments"]
        ):
            state["remote_run_id"] = state["local_run_id"]
            _write_state(directory, state)
            return str(state["remote_run_id"])
        raise ValueError("Only a pending W&B run can be synchronized.")
    if state["mode"] not in {"offline", "online"}:
        raise ValueError("Only a pending W&B run can be synchronized.")

    wandb = _require_wandb(wandb_module)
    environment_variables = os.environ if environ is None else environ
    _require_online_credentials(wandb, environment_variables)
    if state["mode"] == "offline":
        command = _default_sync_command if sync_command is None else sync_command
        pending_segments = tuple(
            segment
            for segment in state["offline_segments"]
            if segment not in state["synced_segments"]
        )
        for segment in pending_segments:
            relative_segment = _validated_offline_segment(segment)
            offline_path = (directory / Path(*relative_segment.parts)).resolve()
            if offline_path.parent != (directory / "wandb").resolve():
                raise ValueError(
                    "Offline W&B segment resolves outside the run's wandb directory."
                )
            if not offline_path.is_dir():
                raise FileNotFoundError(
                    f"Offline W&B directory does not exist: {offline_path}"
                )
            command(
                offline_path,
                state["entity"],
                state["project"],
                state["local_run_id"],
                bool(state["synced_segments"]),
            )
            state["synced_segments"].append(segment)
            if state["synced_segments"] == state["offline_segments"]:
                state["remote_run_id"] = state["local_run_id"]
            _refresh_pending_sync(state)
            _write_state(directory, state)
        if (
            not pending_segments
            and state["offline_segments"]
            and state["synced_segments"] == state["offline_segments"]
            and state["remote_run_id"] is None
        ):
            state["remote_run_id"] = state["local_run_id"]
            _refresh_pending_sync(state)
            _write_state(directory, state)

    if state["pending_mirrors"]:
        _replay_pending_mirrors(directory, state, wandb)
    return str(state["remote_run_id"])


def _sync_sweep(
    directory: Path,
    *,
    wandb_module: Any | None,
    environ: Mapping[str, str] | None,
    sync_command: SyncCommand | None,
) -> dict[str, str]:
    """Synchronize every unique selection and final-fit run in a sweep."""
    sweep_path = directory / "sweep.json"
    children_path = directory / "child_runs.jsonl"
    if not sweep_path.is_file() or not children_path.is_file():
        raise FileNotFoundError(
            f"Neither tracking.json nor a sweep artifact exists in {directory}."
        )
    run_directories: list[str] = []
    child_bytes = children_path.read_bytes()
    complete_length = child_bytes.rfind(b"\n") + 1
    for line_number, line in enumerate(
        child_bytes[:complete_length].splitlines(),
        start=1,
    ):
        try:
            record = json.loads(line, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(
                f"Invalid complete child-run record at line {line_number}."
            ) from error
        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid complete child-run record at line {line_number}."
            )
        run_directory = record.get("run_directory")
        if record.get("status") == "completed" and isinstance(
            run_directory, str
        ):
            run_directories.append(run_directory)
    final_path = directory / "final_evaluations.json"
    if final_path.is_file():
        final_report = json.loads(final_path.read_text(encoding="utf-8"))
        for record in final_report.get("runs", []):
            run_directory = record.get("run_directory")
            if isinstance(run_directory, str):
                run_directories.append(run_directory)
    unique_directories = tuple(dict.fromkeys(run_directories))
    if not unique_directories:
        raise ValueError("Sweep has no completed child runs to synchronize.")

    remote_ids = {
        run_directory: str(
            sync_wandb(
                run_directory,
                wandb_module=wandb_module,
                environ=environ,
                sync_command=sync_command,
            )
        )
        for run_directory in unique_directories
    }
    write_json_document(
        directory / "wandb-sync.json",
        {
            "schema_version": TRACKING_VERSION,
            "sweep_id": json.loads(sweep_path.read_text(encoding="utf-8"))[
                "sweep_id"
            ],
            "remote_run_ids": remote_ids,
        },
    )
    return remote_ids


def _initial_state(
    *,
    mode: TrackingMode,
    local_run_id: str,
    local_sweep_id: str | None,
    entity: str | None,
    project: str,
) -> dict[str, Any]:
    return {
        "schema_version": TRACKING_VERSION,
        "mode": mode,
        "entity": entity,
        "project": project,
        "local_run_id": local_run_id,
        "local_sweep_id": local_sweep_id,
        "remote_run_id": None,
        "remote_sweep_id": None,
        "pending_sync": False,
        "offline_segments": [],
        "synced_segments": [],
        "pending_mirrors": [],
        "upload_policy": {
            name: list(values) for name, values in DEFAULT_UPLOAD_POLICY.items()
        },
    }


def _write_state(directory: Path, state: Mapping[str, Any]) -> None:
    _validate_state(state)
    write_json_document(directory / TRACKING_STATE_FILE, state)


def _read_state(directory: Path) -> dict[str, Any]:
    path = directory / TRACKING_STATE_FILE
    try:
        state = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Tracking state does not exist: {path}") from error
    _validate_state(state)
    return state


def _validate_state(state: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "mode",
        "entity",
        "project",
        "local_run_id",
        "local_sweep_id",
        "remote_run_id",
        "remote_sweep_id",
        "pending_sync",
        "offline_segments",
        "synced_segments",
        "pending_mirrors",
        "upload_policy",
    }
    if type(state) is not dict or set(state) != required:
        raise ValueError("tracking.json has an invalid field set.")
    if state["schema_version"] != TRACKING_VERSION:
        raise ValueError(
            f"Unsupported tracking schema {state['schema_version']!r}."
        )
    if state["mode"] not in {"disabled", "offline", "online"}:
        raise ValueError("tracking.json has an invalid mode.")
    if state["entity"] is not None:
        _non_empty_text(state["entity"], "tracking entity")
    if state["mode"] != "disabled" and state["entity"] is None:
        raise ValueError("Enabled tracking state requires an entity.")
    _non_empty_text(state["project"], "tracking project")
    _non_empty_text(state["local_run_id"], "tracking local_run_id")
    for name in ("local_sweep_id", "remote_run_id", "remote_sweep_id"):
        value = state[name]
        if value is not None:
            _non_empty_text(value, f"tracking {name}")
    if type(state["pending_sync"]) is not bool:
        raise TypeError("tracking pending_sync must be Boolean.")
    for name in ("offline_segments", "synced_segments"):
        segments = state[name]
        if not isinstance(segments, list) or any(
            not isinstance(segment, str) or not segment for segment in segments
        ):
            raise ValueError(f"tracking {name} must be a list of paths.")
        if len(segments) != len(set(segments)):
            raise ValueError(f"tracking {name} must not contain duplicates.")
        for segment in segments:
            _validated_offline_segment(segment)
    synced_count = len(state["synced_segments"])
    if state["synced_segments"] != state["offline_segments"][:synced_count]:
        raise ValueError(
            "tracking synced_segments must be an ordered offline-segment prefix."
        )
    _validate_pending_mirrors(state["pending_mirrors"])
    if state["mode"] == "disabled" and any(
        (
            state["remote_run_id"],
            state["remote_sweep_id"],
            state["offline_segments"],
            state["synced_segments"],
            state["pending_mirrors"],
        )
    ):
        raise ValueError("Disabled tracking state cannot contain remote work.")
    if state["mode"] == "online" and (
        state["offline_segments"] or state["synced_segments"]
    ):
        raise ValueError("Online tracking state cannot contain offline segments.")
    if state["mode"] == "online" and state["pending_mirrors"] and state[
        "remote_run_id"
    ] is None:
        raise ValueError("Online pending mirrors require a remote run ID.")
    expected_pending = bool(state["pending_mirrors"]) or any(
        segment not in state["synced_segments"]
        for segment in state["offline_segments"]
    )
    if state["pending_sync"] != expected_pending:
        raise ValueError("tracking pending_sync disagrees with pending work.")
    if state["upload_policy"] != DEFAULT_UPLOAD_POLICY:
        raise ValueError("tracking.json has an unsupported upload policy.")


def _validate_pending_mirrors(pending_mirrors: Any) -> None:
    if not isinstance(pending_mirrors, list):
        raise TypeError("tracking pending_mirrors must be a list.")
    finish_indices: list[int] = []
    for index, call in enumerate(pending_mirrors):
        if type(call) is not dict or call.get("kind") not in {"log", "finish"}:
            raise ValueError("tracking pending_mirrors has an invalid call.")
        if call["kind"] == "finish":
            if set(call) != {"kind"}:
                raise ValueError("A pending finish call has an invalid field set.")
            finish_indices.append(index)
            continue
        if set(call) != {"kind", "payload", "step"}:
            raise ValueError("A pending log call has an invalid field set.")
        payload = call["payload"]
        if type(payload) is not dict or not payload:
            raise ValueError("A pending log payload must be a non-empty object.")
        for name in payload:
            _non_empty_text(name, "pending mirror key")
        canonical_json(payload)
        step = call["step"]
        if step is not None:
            _non_negative_integer(step, "pending mirror step")
    if len(finish_indices) > 1 or (
        finish_indices and finish_indices[0] != len(pending_mirrors) - 1
    ):
        raise ValueError("A pending finish call must occur at most once and last.")


def _refresh_pending_sync(state: dict[str, Any]) -> None:
    state["pending_sync"] = bool(state["pending_mirrors"]) or any(
        segment not in state["synced_segments"]
        for segment in state["offline_segments"]
    )


def _execute_mirror_call(run: Any, call: Mapping[str, Any]) -> None:
    if call["kind"] == "finish":
        run.finish()
        return
    payload = dict(call["payload"])
    if call["step"] is not None:
        payload["training_step"] = call["step"]
    # SDK history counts log writes, not learner updates. Metadata, evaluation
    # and recovery can all write after the original update was committed.
    run.log(payload)


def _define_training_axis(run: Any) -> None:
    run.define_metric("training_step", hidden=True)
    run.define_metric("train/*", step_metric="training_step")
    run.define_metric("validation/*", step_metric="training_step")


def _replay_pending_mirrors(
    directory: Path,
    state: dict[str, Any],
    wandb_module: Any,
) -> None:
    """Replay ordered calls and publish each acknowledgement atomically."""
    remote_run_id = state["remote_run_id"]
    if remote_run_id is None:
        raise RuntimeError("Pending W&B mirror calls have no remote run ID.")
    if not any(call["kind"] == "finish" for call in state["pending_mirrors"]):
        state["pending_mirrors"].append({"kind": "finish"})
        _refresh_pending_sync(state)
        _write_state(directory, state)

    run = wandb_module.init(
        entity=state["entity"],
        project=state["project"],
        id=remote_run_id,
        group=state["local_sweep_id"],
        mode="online",
        dir=str(directory),
        resume="must",
    )
    if run is None:
        raise RuntimeError(
            "wandb.init returned no run; pending mirror calls remain local."
        )
    if str(run.id) != remote_run_id:
        raise RuntimeError("W&B replay did not resume the recorded remote run.")
    try:
        _define_training_axis(run)

        while state["pending_mirrors"]:
            call = state["pending_mirrors"][0]
            _execute_mirror_call(run, call)
            del state["pending_mirrors"][0]
            _refresh_pending_sync(state)
            _write_state(directory, state)
    except BaseException:
        # Leave unacknowledged calls queued, but release the failed replay
        # session so another sync can resume this run in the same process.
        with suppress(Exception):
            run.finish()
        raise


def _append_local_event(directory: Path, event: Mapping[str, Any]) -> None:
    document = dict(event)
    _validate_tracking_event(document)
    payload = canonical_json(document) + b"\n"
    path = directory / TRACKING_EVENTS_FILE
    mode = "r+b" if path.exists() else "w+b"
    with path.open(mode) as stream:
        complete_length, last_line = _jsonl_append_position(stream)
        try:
            decoded = (
                json.loads(last_line, parse_constant=_reject_json_constant)
                if last_line
                else {}
            )
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError("Invalid final complete tracking event.") from error
        if not isinstance(decoded, dict):
            raise ValueError("Invalid final complete tracking event.")
        if decoded:
            _validate_tracking_event(decoded)
        stream.truncate(complete_length)
        stream.seek(complete_length)
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _validate_local_events(directory: Path) -> None:
    """Validate historical mirror records once when a tracking segment opens."""
    _read_local_events(directory)


def _read_local_events(directory: Path) -> tuple[dict[str, Any], ...]:
    """Read valid complete tracking events and ignore a truncated final write."""
    path = directory / TRACKING_EVENTS_FILE
    if not path.exists():
        return ()
    event_bytes = path.read_bytes()
    complete_length = event_bytes.rfind(b"\n") + 1
    events = []
    for line_number, line in enumerate(
        event_bytes[:complete_length].splitlines(), start=1
    ):
        try:
            decoded = json.loads(line, parse_constant=_reject_json_constant)
        except (UnicodeDecodeError, ValueError) as error:
            raise ValueError(
                f"Invalid complete tracking event at line {line_number}."
            ) from error
        if not isinstance(decoded, dict):
            raise ValueError(
                f"Invalid complete tracking event at line {line_number}."
            )
        try:
            _validate_tracking_event(decoded)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid complete tracking event at line {line_number}."
            ) from error
        events.append(decoded)
    return tuple(events)


def _recorded_evaluation_events(
    directory: Path,
    *,
    step: int,
    split: str,
) -> tuple[dict[str, Any], ...]:
    """Return local evaluation mirror evidence for one training boundary."""
    _non_negative_integer(step, "tracking event step")
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test.")
    return tuple(
        event
        for event in _read_local_events(directory)
        if event["kind"] == "evaluation"
        and event["step"] == step
        and event["split"] == split
        and event["evaluation_id"] is None
    )


def _validate_tracking_event(event: Mapping[str, Any]) -> None:
    if event.get("schema_version") != TRACKING_VERSION:
        raise ValueError("Tracking event has an unsupported schema version.")
    kind = event.get("kind")
    if kind == "chunk":
        if set(event) != {"schema_version", "kind", "step", "scalars"}:
            raise ValueError("Chunk tracking event has an invalid field set.")
        _non_negative_integer(event["step"], "tracking event step")
        if not isinstance(event["scalars"], Mapping):
            raise TypeError("Chunk tracking scalars must be a mapping.")
        _scalar_document(event["scalars"])
        return
    if kind == "evaluation":
        required = {
            "schema_version",
            "kind",
            "step",
            "split",
            "seed",
            "evaluation_id",
            "scope",
            "scalars",
        }
        if set(event) != required:
            raise ValueError("Evaluation tracking event has an invalid field set.")
        _non_negative_integer(event["step"], "tracking event step")
        if event["split"] not in {"train", "validation", "test"}:
            raise ValueError("Evaluation tracking event has an invalid split.")
        evaluation_id = event["evaluation_id"]
        if evaluation_id is not None and (
            not isinstance(evaluation_id, str)
            or re.fullmatch(r"[0-9a-f]{64}", evaluation_id) is None
        ):
            raise ValueError("Evaluation tracking event has an invalid ID.")
        if event["split"] == "test" and evaluation_id is None:
            raise ValueError("Test tracking event requires an evaluation ID.")
        if event["scope"] == "seed":
            _non_negative_integer(event["seed"], "tracking evaluation seed")
        elif event["scope"] == "aggregate":
            if event["seed"] is not None:
                raise ValueError("Aggregate tracking event cannot name a seed.")
        else:
            raise ValueError("Evaluation tracking event has an invalid scope.")
        if not isinstance(event["scalars"], Mapping):
            raise TypeError("Evaluation tracking scalars must be a mapping.")
        _scalar_document(event["scalars"])
        return
    if kind == "artifact_metadata":
        required = {"schema_version", "kind", "name", "metadata"}
        if set(event) != required:
            raise ValueError("Artifact tracking event has an invalid field set.")
        _non_empty_text(event["name"], "tracking artifact name")
        if not isinstance(event["metadata"], Mapping):
            raise TypeError("Tracking artifact metadata must be a mapping.")
        if len(canonical_json(dict(event["metadata"]))) > 65_536:
            raise ValueError("Tracking artifact metadata exceeds 64 KiB.")
        return
    if kind == "mirror_error":
        required = {"schema_version", "kind", "operation", "error_type"}
        if set(event) != required:
            raise ValueError("Mirror-error tracking event has an invalid field set.")
        _non_empty_text(event["operation"], "tracking mirror operation")
        _non_empty_text(event["error_type"], "tracking mirror error type")
        return
    raise ValueError("Tracking event has an unknown kind.")


def _require_wandb(wandb_module: Any | None) -> Any:
    if wandb_module is not None:
        return wandb_module
    try:
        return importlib.import_module("wandb")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "W&B tracking requires the optional 'wandb' dependency; "
            "install the tracking extra or choose mode='disabled'."
        ) from error


def _require_online_credentials(
    wandb_module: Any,
    environ: Mapping[str, str],
) -> None:
    environment_key = environ.get("WANDB_API_KEY", "").strip()
    api = getattr(wandb_module, "api", None)
    login_key = getattr(api, "api_key", None)
    if not environment_key and not login_key:
        raise RuntimeError(
            "W&B online access requires WANDB_API_KEY or an existing "
            "'wandb login' session."
        )


def _offline_directory(run_directory: Path, run: Any) -> str:
    run_files = Path(run.dir).resolve()
    offline_directory = run_files.parent
    try:
        relative = offline_directory.relative_to(run_directory.resolve()).as_posix()
    except ValueError as error:
        raise RuntimeError(
            "W&B offline files must be created inside the local run directory."
        ) from error
    _validated_offline_segment(relative)
    return relative


def _validated_offline_segment(segment: str) -> PurePosixPath:
    """Accept only the W&B offline directory owned by this run bundle."""
    path = PurePosixPath(segment)
    if (
        path.is_absolute()
        or len(path.parts) != 2
        or path.parts[0] != "wandb"
        or not path.parts[1].startswith("offline-run-")
        or path.as_posix() != segment
    ):
        raise ValueError(
            "Offline W&B segments must match 'wandb/offline-run-*'."
        )
    return path


def _default_sync_command(
    offline_directory: Path,
    entity: str,
    project: str,
    run_id: str,
    append: bool,
) -> None:
    arguments = [
        "wandb",
        "sync",
        "--entity",
        entity,
        "--project",
        project,
        "--id",
        run_id,
    ]
    if append:
        arguments.append("--append")
    arguments.append(str(offline_directory))
    try:
        completed = subprocess.run(
            arguments,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "W&B sync requires the 'wandb' command from the tracking extra."
        ) from error
    if completed.returncode != 0:
        details = completed.stderr.strip() or completed.stdout.strip()
        raise RuntimeError(f"W&B sync failed: {details}")


def _scalar_document(scalars: Mapping[str, float]) -> dict[str, float]:
    if not scalars:
        raise ValueError("scalars must be non-empty.")
    values: dict[str, float] = {}
    for name, value in scalars.items():
        _non_empty_text(name, "scalar name")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"Scalar {name!r} must be a real number.")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"Scalar {name!r} must be finite.")
        values[name] = number
    return values


def _non_negative_integer(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return value


def _non_empty_text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be non-empty text.")


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"Non-finite tracking value {value!r}.")
