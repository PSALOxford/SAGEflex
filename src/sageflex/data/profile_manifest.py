"""Validate the compact profile dataset manifest and profile-data config."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict


MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "0.2.0"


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
    groups: dict[str, ManifestGroup]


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


def require_non_empty_string(value: Any, context: str) -> str:
    """Require a non-empty string without hidden surrounding whitespace."""
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{context} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{context} must not contain surrounding whitespace.")
    return value


def reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object while rejecting ambiguous duplicate fields."""
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Manifest contains duplicate JSON key {key!r}.")
        value[key] = item
    return value


def load_profile_manifest(dataset_root: Path) -> DatasetManifest:
    """Load and strictly validate one compact v0.2 profile manifest."""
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

    time_axis = require_exact_keys(
        manifest["time_axis"],
        {"column", "step"},
        f"{manifest_path} time_axis",
    )
    time_column = require_non_empty_string(
        time_axis["column"],
        f"{manifest_path} time_axis.column",
    )
    time_step = time_axis["step"]
    if type(time_step) is not int or time_step <= 0:
        raise TypeError(f"{manifest_path} time_axis.step must be a positive integer.")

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
        "groups": groups,
    }


def parse_profile_config(
    profile_data: dict[str, Any],
    required_groups: tuple[str, ...],
) -> tuple[Path, dict[str, bool]]:
    """Validate the dataset path and exact per-group sharing choices."""
    config = require_exact_keys(
        profile_data,
        {"path", "shared"},
        "config.profile_data",
    )
    configured_path = config["path"]
    if not isinstance(configured_path, (str, Path)):
        raise TypeError("config.profile_data['path'] must be str or Path.")
    dataset_root = Path(configured_path)
    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"config.profile_data['path'] must be an existing directory: "
            f"{dataset_root}"
        )

    shared = config["shared"]
    if not isinstance(shared, dict):
        raise TypeError("config.profile_data['shared'] must be a dict.")
    if set(shared) != set(required_groups):
        missing = sorted(set(required_groups) - set(shared))
        unused = sorted(set(shared) - set(required_groups))
        raise ValueError(
            "config.profile_data['shared'] must match the configured data "
            f"groups; missing={missing}, unused={unused}."
        )
    for group_name, is_shared in shared.items():
        if type(is_shared) is not bool:
            raise TypeError(
                f"config.profile_data['shared'][{group_name!r}] must be bool."
            )
    return dataset_root, shared
