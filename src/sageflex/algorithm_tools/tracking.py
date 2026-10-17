"""Optional W&B mirrors for authoritative local experiment artifacts."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import importlib
import json
import os
from pathlib import Path
import secrets
from typing import Any, Literal, Protocol

from .artifacts import (
    canonical_json,
    write_json_document,
)


TrackingMode = Literal["disabled", "offline", "online"]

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
        values = {name: float(value) for name, value in scalars.items()}
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "chunk",
            "step": step,
            "scalars": values,
        }
        metrics = {f"train/{name}": value for name, value in values.items()}
        _append_local_event(self.run_directory, event)
        self.run.log({**metrics, "training_step": step})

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
        values = {name: float(value) for name, value in scalars.items()}
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "evaluation",
            "step": step,
            "split": split,
            "seed": seed,
            "evaluation_id": evaluation_id,
            "scope": scope,
            "scalars": values,
        }
        protocol = evaluation_id or "training"
        scope_name = f"seed_{seed}" if scope == "seed" else "aggregate"
        metrics = {
            f"{split}/{protocol}/{scope_name}/{name}": value
            for name, value in values.items()
        }
        mirror_step = step
        if evaluation_id is not None:
            # A held-out evaluation has a separate protocol identity. Retain
            # its checkpoint update without joining the training-curve axis.
            metrics[f"{split}/{protocol}/{scope_name}/training_step"] = float(step)
            mirror_step = None
        _append_local_event(self.run_directory, event)
        if mirror_step is not None:
            metrics["training_step"] = mirror_step
        self.run.log(metrics)

    def log_artifact_metadata(
        self,
        name: str,
        metadata: Mapping[str, Any],
    ) -> None:
        document = dict(metadata)
        event = {
            "schema_version": TRACKING_VERSION,
            "kind": "artifact_metadata",
            "name": name,
            "metadata": document,
        }
        _append_local_event(self.run_directory, event)
        self.run.log({f"artifact/{name}": document})

    def finish(self) -> None:
        self.run.finish()


def create_experiment_tracker(
    run_directory: str | Path,
    *,
    mode: TrackingMode,
    local_run_id: str | None,
    local_sweep_id: str | None,
    entity: str | None,
    project: str,
    resolved_config: Mapping[str, Any],
    multiple_runs: bool = False,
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
    if mode != "disabled" and entity is None:
        raise ValueError("W&B offline/online tracking requires an entity.")
    config = dict(resolved_config)

    state_path = directory / TRACKING_STATE_FILE
    if state_path.exists():
        state = _read_state(directory)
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
        **({"reinit": "create_new"} if multiple_runs else {}),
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
        state["remote_sweep_id"] = str(remote_sweep_id) if remote_sweep_id else None
        if mode == "offline":
            segment = _offline_directory(directory, run)
            if segment not in state["offline_segments"]:
                state["offline_segments"].append(segment)
            state["remote_run_id"] = recorded_remote_run_id
        _write_state(directory, state)
    except BaseException:
        # No tracker was returned to own cleanup; preserve the original error.
        with suppress(Exception):
            run.finish()
        raise
    return WandbExperimentTracker(mode=mode, run_directory=directory, run=run)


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
        "offline_segments": [],
        "upload_policy": {
            name: list(values) for name, values in DEFAULT_UPLOAD_POLICY.items()
        },
    }


def _write_state(directory: Path, state: Mapping[str, Any]) -> None:
    write_json_document(directory / TRACKING_STATE_FILE, state)


def _read_state(directory: Path) -> dict[str, Any]:
    path = directory / TRACKING_STATE_FILE
    state = json.loads(path.read_text(encoding="utf-8"))
    if state["schema_version"] != TRACKING_VERSION:
        raise ValueError(f"Unsupported tracking schema {state['schema_version']!r}.")
    return state


def _define_training_axis(run: Any) -> None:
    run.define_metric("training_step", hidden=True)
    run.define_metric("train/*", step_metric="training_step")
    run.define_metric("validation/*", step_metric="training_step")


def _append_local_event(directory: Path, event: Mapping[str, Any]) -> None:
    with (directory / TRACKING_EVENTS_FILE).open("ab") as stream:
        stream.write(canonical_json(dict(event)) + b"\n")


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
    return relative
