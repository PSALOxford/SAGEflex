"""Validate the compact profile dataset manifest and profile-data config."""

from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, TypedDict

from .profile_schema import (
    ProfileRequirement,
    require_assignment_mode,
    require_non_empty_string,
)


MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "0.3.0"


def require_matching_profile_interval(
    interval_seconds: int,
    dt_hours: Any,
) -> None:
    """Require one profile row to represent one environment transition."""
    if isinstance(dt_hours, bool) or not isinstance(dt_hours, Real):
        raise TypeError("Environment dt must be a finite positive real scalar.")
    dt = float(dt_hours)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError("Environment dt must be finite and positive.")
    environment_interval_seconds = dt * 3600.0
    tolerance = max(1.0e-9, 8.0 * math.ulp(environment_interval_seconds))
    if not math.isclose(
        float(interval_seconds),
        environment_interval_seconds,
        rel_tol=0.0,
        abs_tol=tolerance,
    ):
        raise ValueError(
            f"Profile data interval_seconds={interval_seconds} "
            f"({interval_seconds / 3600.0:g} h) does not match environment "
            f"dt={dt:g} h."
        )


class ManifestGroup(TypedDict):
    """Validated file and column mapping for one compact profile group."""

    path: Path
    id_column: str
    signals: dict[str, str]


class DatasetManifest(TypedDict):
    """Validated fields used by the runtime profile source."""

    dataset_id: str
    time_column: str
    time_step: int
    interval_seconds: int
    independent_segment_seconds: int | None
    groups: dict[str, ManifestGroup]


def require_episode_within_profile_segment(
    manifest: DatasetManifest,
    episode_length: int,
) -> None:
    """Prevent one runtime episode from joining independent source segments."""
    segment_seconds = manifest["independent_segment_seconds"]
    if segment_seconds is None:
        return
    episode_seconds = episode_length * manifest["interval_seconds"]
    if segment_seconds % episode_seconds != 0:
        raise ValueError(
            "Profile data contains independent "
            f"{segment_seconds / 3600:g}-hour segments; episode_length="
            f"{episode_length} at {manifest['interval_seconds'] / 60:g}-minute "
            f"resolution ({episode_seconds / 3600:g} hours) would cross a "
            "source boundary. Choose an episode duration that divides the "
            "source segment or use continuous custom data."
        )


def _repository_root(config_path: str | Path | None) -> Path:
    """Find the SAGEflex checkout that owns the repository data directory."""
    anchors = []
    if config_path is not None:
        anchors.append(Path(config_path).expanduser().resolve())
    anchors.append(Path.cwd())
    anchors.append(Path(__file__).resolve())
    for anchor in anchors:
        start = anchor if anchor.is_dir() else anchor.parent
        for candidate in (start, *start.parents):
            if (
                (candidate / "pyproject.toml").is_file()
                and (candidate / "src" / "sageflex").is_dir()
            ):
                return candidate
    raise ValueError(
        "Could not find the SAGEflex repository root. Keep the config inside "
        "the checkout, or run the command from that checkout."
    )


def require_data_subpath(data_path: Any) -> Path:
    """Validate the config spelling of one path below repository ``data/``."""
    if not isinstance(data_path, str) or not data_path.strip():
        raise TypeError("config.data_path must be a non-empty string.")
    if data_path != data_path.strip():
        raise ValueError("config.data_path must not contain surrounding whitespace.")
    if "\\" in data_path:
        raise ValueError("config.data_path must use '/' as its path separator.")
    portable_subpath = PurePosixPath(data_path)
    windows_subpath = PureWindowsPath(data_path)
    if portable_subpath.is_absolute() or windows_subpath.drive:
        raise ValueError(
            "config.data_path must be a subpath below repository data/, not an "
            "absolute path."
        )
    if not portable_subpath.parts or any(
        part in {".", ".."} for part in portable_subpath.parts
    ):
        raise ValueError(
            "config.data_path must be a direct subpath below repository data/ "
            "and cannot contain '.' or '..'."
        )
    if portable_subpath.parts[0] == "data":
        suggested = (
            PurePosixPath(*portable_subpath.parts[1:]).as_posix()
            if len(portable_subpath.parts) > 1
            else "hems"
        )
        raise ValueError(
            "config.data_path is already relative to repository data/; write "
            f"{suggested!r} instead of {data_path!r}."
        )
    return Path(*portable_subpath.parts)


def resolve_config_data_path(
    data_path: Any,
    *,
    config_path: str | Path | None,
) -> Path:
    """Resolve a config subpath under the checkout's single ``data/`` root."""
    subpath = require_data_subpath(data_path)
    data_root = (_repository_root(config_path) / "data").resolve()
    dataset_root = (data_root / subpath).resolve()
    if not dataset_root.is_relative_to(data_root):
        raise ValueError("config.data_path must remain inside repository data/.")
    return dataset_root


def require_exact_keys(
    value: Any,
    expected: set[str],
    context: str,
) -> dict[str, Any]:
    """Require an ordinary dictionary with exactly the declared keys."""
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a dict.")
    if set(value) != expected:
        missing = sorted(expected - set(value))
        unknown = sorted(set(value) - expected)
        raise ValueError(
            f"{context} has invalid keys; missing={missing}, unknown={unknown}."
        )
    return value


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting ambiguous duplicate fields."""
    document: dict[str, Any] = {}
    for key, field_value in pairs:
        if key in document:
            raise ValueError(f"Manifest contains duplicate JSON key {key!r}.")
        document[key] = field_value
    return document


def load_profile_manifest(dataset_root: Path) -> DatasetManifest:
    """Load and strictly validate one compact v0.3 profile manifest."""
    manifest_path = dataset_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Profile dataset must contain {MANIFEST_FILENAME}: {manifest_path}"
        )
    try:
        manifest_value = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {manifest_path}: {exc}") from exc

    manifest = require_exact_keys(
        manifest_value,
        {"schema_version", "dataset_id", "time_axis", "groups"},
        str(manifest_path),
    )
    schema_version = require_non_empty_string(
        manifest["schema_version"],
        f"{manifest_path} schema_version",
    )
    if schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path} schema_version must be "
            f"{MANIFEST_SCHEMA_VERSION!r}, got {schema_version!r}."
        )
    dataset_id = require_non_empty_string(
        manifest["dataset_id"],
        f"{manifest_path} dataset_id",
    )

    time_axis_value = manifest["time_axis"]
    if not isinstance(time_axis_value, dict):
        raise TypeError(f"{manifest_path} time_axis must be a dict.")
    required_time_axis_keys = {"column", "step", "interval_seconds"}
    allowed_time_axis_keys = required_time_axis_keys | {
        "independent_segment_seconds"
    }
    missing_time_axis_keys = sorted(required_time_axis_keys - set(time_axis_value))
    unknown_time_axis_keys = sorted(set(time_axis_value) - allowed_time_axis_keys)
    if missing_time_axis_keys or unknown_time_axis_keys:
        raise ValueError(
            f"{manifest_path} time_axis has invalid keys; "
            f"missing={missing_time_axis_keys}, unknown={unknown_time_axis_keys}."
        )
    time_axis = time_axis_value
    time_column = require_non_empty_string(
        time_axis["column"],
        f"{manifest_path} time_axis.column",
    )
    time_step = time_axis["step"]
    if type(time_step) is not int or time_step <= 0:
        raise TypeError(f"{manifest_path} time_axis.step must be a positive integer.")
    interval_seconds = time_axis["interval_seconds"]
    if type(interval_seconds) is not int or interval_seconds <= 0:
        raise TypeError(
            f"{manifest_path} time_axis.interval_seconds must be a positive integer."
        )
    if interval_seconds > 2**63 - 1:
        raise ValueError(
            f"{manifest_path} time_axis.interval_seconds must fit in int64."
        )
    independent_segment_seconds = time_axis.get("independent_segment_seconds")
    if independent_segment_seconds is not None:
        if (
            type(independent_segment_seconds) is not int
            or independent_segment_seconds <= 0
        ):
            raise TypeError(
                f"{manifest_path} time_axis.independent_segment_seconds must "
                "be a positive integer."
            )
        if independent_segment_seconds > 2**63 - 1:
            raise ValueError(
                f"{manifest_path} time_axis.independent_segment_seconds must "
                "fit in int64."
            )
        if independent_segment_seconds % interval_seconds != 0:
            raise ValueError(
                f"{manifest_path} time_axis.independent_segment_seconds must "
                "contain a whole number of source intervals."
            )

    raw_groups = manifest["groups"]
    if not isinstance(raw_groups, dict) or not raw_groups:
        raise TypeError(f"{manifest_path} groups must be a non-empty dict.")

    dataset_root_resolved = dataset_root.resolve()
    groups: dict[str, ManifestGroup] = {}
    for raw_group_name, raw_group in raw_groups.items():
        group_name = require_non_empty_string(
            raw_group_name,
            f"{manifest_path} group name",
        )
        group = require_exact_keys(
            raw_group,
            {"file", "id_column", "signals"},
            f"{manifest_path} groups[{group_name!r}]",
        )
        filename = require_non_empty_string(
            group["file"],
            f"{manifest_path} groups[{group_name!r}].file",
        )
        relative_path = Path(filename)
        if relative_path.is_absolute():
            raise ValueError(
                f"{manifest_path} groups[{group_name!r}].file must be relative."
            )
        csv_path = (dataset_root / relative_path).resolve()
        if dataset_root_resolved not in csv_path.parents:
            raise ValueError(
                f"{manifest_path} groups[{group_name!r}].file leaves the dataset."
            )
        if csv_path.suffix.lower() != ".csv" or not csv_path.is_file():
            raise FileNotFoundError(
                f"{manifest_path} groups[{group_name!r}].file must name an "
                f"existing CSV: {csv_path}"
            )

        id_column = require_non_empty_string(
            group["id_column"],
            f"{manifest_path} groups[{group_name!r}].id_column",
        )
        raw_signals = group["signals"]
        if not isinstance(raw_signals, dict) or not raw_signals:
            raise TypeError(
                f"{manifest_path} groups[{group_name!r}].signals must be "
                "a non-empty dict."
            )
        signals = {
            require_non_empty_string(
                signal_name,
                f"{manifest_path} groups[{group_name!r}] signal name",
            ): require_non_empty_string(
                column,
                f"{manifest_path} groups[{group_name!r}].signals[{signal_name!r}]",
            )
            for signal_name, column in raw_signals.items()
        }
        if len(set(signals.values())) != len(signals):
            raise ValueError(
                f"{manifest_path} groups[{group_name!r}].signals maps more than "
                "one signal to the same CSV column."
            )
        invalid_columns = [
            column
            for column in signals.values()
            if column.count("__") != 1
            or any(not part for part in column.split("__"))
        ]
        if invalid_columns:
            raise ValueError(
                f"{manifest_path} groups[{group_name!r}] signal columns must "
                f"use '<feature>__<unit>': {invalid_columns}"
            )
        reserved_columns = {time_column, id_column} & set(signals.values())
        if time_column == id_column or reserved_columns:
            raise ValueError(
                f"{manifest_path} groups[{group_name!r}] must use distinct "
                "time, ID, and signal columns."
            )
        groups[group_name] = {
            "path": csv_path,
            "id_column": id_column,
            "signals": signals,
        }

    return {
        "dataset_id": dataset_id,
        "time_column": time_column,
        "time_step": time_step,
        "interval_seconds": interval_seconds,
        "independent_segment_seconds": independent_segment_seconds,
        "groups": groups,
    }


def parse_profile_config(
    profile_assignments: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
) -> tuple[Path, dict[str, str], int]:
    """Validate the dataset path and readable ownership-based assignments."""
    config = require_exact_keys(
        profile_assignments,
        {"path", "assignment", "assignment_seed"},
        "config.profile_assignments",
    )
    configured_path = config["path"]
    if not isinstance(configured_path, (str, Path)):
        raise TypeError("config.profile_assignments['path'] must be str or Path.")
    dataset_root = Path(configured_path)
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"config.profile_assignments['path'] must be an existing directory: "
            f"{dataset_root}"
        )

    assignment = require_exact_keys(
        config["assignment"],
        {"agents", "devices", "network"},
        "config.profile_assignments['assignment']",
    )
    required_by_owner = {
        "agents": tuple(
            requirement.schema.group
            for requirement in profile_requirements
            if requirement.target_kind == "agent"
        ),
        "devices": tuple(
            requirement.schema.group
            for requirement in profile_requirements
            if requirement.target_kind == "device"
        ),
        "network": tuple(
            requirement.schema.group
            for requirement in profile_requirements
            if requirement.target_kind == "network"
        ),
    }
    agent_groups = required_by_owner["agents"]
    if len(agent_groups) != 1:
        raise ValueError(
            "Profile requirements must contain exactly one agent group."
        )
    assignment_by_group = {
        agent_groups[0]: require_assignment_mode(
            assignment["agents"],
            "config.profile_assignments['assignment']['agents']",
        )
    }
    for owner_key in ("devices", "network"):
        owner_assignment = assignment[owner_key]
        if not isinstance(owner_assignment, dict):
            raise TypeError(
                f"config.profile_assignments['assignment'][{owner_key!r}] must be a dict."
            )
        required_groups = required_by_owner[owner_key]
        if set(owner_assignment) != set(required_groups):
            missing = sorted(set(required_groups) - set(owner_assignment))
            unused = sorted(set(owner_assignment) - set(required_groups))
            raise ValueError(
                f"config.profile_assignments['assignment'][{owner_key!r}] must match "
                f"the configured groups; missing={missing}, unused={unused}."
            )
        assignment_by_group.update(
            {
                group_name: require_assignment_mode(
                    mode,
                    "config.profile_assignments['assignment']"
                    f"[{owner_key!r}][{group_name!r}]",
                )
                for group_name, mode in owner_assignment.items()
            }
        )

    assignment_seed = config["assignment_seed"]
    if type(assignment_seed) is not int or assignment_seed < 0:
        raise ValueError(
            "config.profile_assignments['assignment_seed'] must be a non-negative int."
        )
    return dataset_root, assignment_by_group, assignment_seed
