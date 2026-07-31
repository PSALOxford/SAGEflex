"""Load compact profile groups from a self-describing dataset directory."""

from __future__ import annotations

import csv
import errno
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, TypeAlias, TypedDict

import numpy as np
import pandas as pd


MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "0.2.0"
PROFILE_CACHE_DIRECTORY = ".sageflex-cache"
PROFILE_CACHE_FORMAT_VERSION = "1"
PROFILE_CACHE_MANIFEST = "cache.json"
AGENT_DATA_GROUP = "agent"
CONTROLLABLE_DEVICE_TYPES = ("battery", "heat_pump", "gen")
NON_CONTROLLABLE_DEVICE_TYPES = ("demand", "solar")
SUPPORTED_DEVICE_TYPES = (
    *CONTROLLABLE_DEVICE_TYPES,
    *NON_CONTROLLABLE_DEVICE_TYPES,
)

CompactProfileData: TypeAlias = dict[str, dict[str, np.ndarray]]
DataAssignment: TypeAlias = dict[str, str | int | bool | Path]
LoadedProfileData: TypeAlias = tuple[
    np.ndarray,
    CompactProfileData,
    "AgentLayout",
    dict[str, "DeviceLayout"],
    list[DataAssignment],
    int,
]


class AgentLayout(TypedDict):
    """Map configured agents to compact agent-profile sources."""

    source_indices: np.ndarray  # int32 (A,)
    source_ids: tuple[str, ...]  # length P_agent


class DeviceLayout(TypedDict):
    """Map configured devices to compact device-profile sources."""

    device_indices: np.ndarray  # int32 (N_type,)
    agent_indices: np.ndarray  # int32 (N_type,)
    source_indices: np.ndarray  # int32 (N_type,)
    profile_scales: np.ndarray  # float32 (N_type,)
    source_ids: tuple[str, ...]  # length P_type


class ManifestGroup(TypedDict):
    """Validated file and column mapping for one compact profile group."""

    path: Path
    id_column: str
    signals: dict[str, str]


class DatasetManifest(TypedDict):
    """Validated fields used by the runtime profile loader."""

    time_column: str
    time_step: int
    groups: dict[str, ManifestGroup]


class ProfileCacheResult(TypedDict):
    """Persistent compact arrays and cache provenance for one load request."""

    data: LoadedProfileData
    path: Path
    hit: bool


def require_passive_peak_power_kW(
    device_config: dict[str, Any],
    context: str,
) -> float:
    """Return one required finite positive passive-device peak in kW."""
    if "peak_power_kW" not in device_config:
        raise ValueError(f"{context} must define peak_power_kW.")
    peak_power = device_config["peak_power_kW"]
    if (
        isinstance(peak_power, bool)
        or not isinstance(peak_power, (int, float))
        or not np.isfinite(peak_power)
        or peak_power <= 0.0
    ):
        raise ValueError(f"{context}.peak_power_kW must be finite and positive.")
    with np.errstate(over="ignore", under="ignore"):
        canonical_peak = np.float32(peak_power)
    if not np.isfinite(canonical_peak) or canonical_peak <= 0.0:
        raise ValueError(
            f"{context}.peak_power_kW must remain finite and positive in float32."
        )
    return float(canonical_peak)


def flatten_config_devices(
    agent_configs: list[dict[str, Any]],
) -> list[dict[str, str | int | float]]:
    """Return all concrete devices in agent order, then local device order."""
    flat_devices: list[dict[str, str | int | float]] = []
    used_agent_names: set[str] = set()

    for agent_index, agent_config in enumerate(agent_configs):
        if not isinstance(agent_config, dict):
            raise TypeError(f"agent_configs[{agent_index}] must be a dict.")

        agent_name = str(agent_config.get("agent_name", "")).strip()
        if not agent_name:
            raise ValueError(
                f"agent_configs[{agent_index}] must define a non-empty agent_name."
            )
        if agent_name in used_agent_names:
            raise ValueError(f"Duplicate agent_name {agent_name!r}.")
        used_agent_names.add(agent_name)

        devices = agent_config.get("devices")
        if not isinstance(devices, list) or not devices:
            raise ValueError(
                f"agent_configs[{agent_index}] must define a non-empty devices list."
            )

        used_device_names: set[str] = set()
        for local_index, device_config in enumerate(devices):
            if not isinstance(device_config, dict):
                raise TypeError(
                    f"agent_configs[{agent_index}].devices[{local_index}] "
                    "must be a dict."
                )

            device_type = str(device_config.get("type", "")).strip()
            if device_type not in SUPPORTED_DEVICE_TYPES:
                raise ValueError(
                    f"agent_configs[{agent_index}].devices[{local_index}] has "
                    f"unsupported type {device_type!r}. Expected one of "
                    f"{SUPPORTED_DEVICE_TYPES}."
                )

            device_name = str(device_config.get("device_name", "")).strip()
            if not device_name:
                raise ValueError(
                    f"agent_configs[{agent_index}].devices[{local_index}] must "
                    "define a non-empty device_name."
                )
            if device_name in used_device_names:
                raise ValueError(
                    f"agent_configs[{agent_index}] has duplicate device_name "
                    f"{device_name!r}."
                )
            used_device_names.add(device_name)

            profile_scale = 1.0
            if device_type in NON_CONTROLLABLE_DEVICE_TYPES:
                profile_scale = require_passive_peak_power_kW(
                    device_config,
                    f"agent_configs[{agent_index}].devices[{local_index}]",
                )
            flat_devices.append(
                {
                    "global_index": len(flat_devices),
                    "agent_index": agent_index,
                    "agent_name": agent_name,
                    "device_name": device_name,
                    "device_type": device_type,
                    "profile_scale": profile_scale,
                }
            )

    return flat_devices


def _require_exact_keys(
    value: Any,
    expected: set[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{context} must be a dict.")
    if set(value) != expected:
        missing = sorted(expected - set(value))
        unknown = sorted(set(value) - expected)
        raise ValueError(
            f"{context} has invalid keys; missing={missing}, unknown={unknown}."
        )
    return value


def _require_non_empty_string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{context} must be a non-empty string.")
    if value != value.strip():
        raise ValueError(f"{context} must not contain surrounding whitespace.")
    return value


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Manifest contains duplicate JSON key {key!r}.")
        value[key] = item
    return value


def _load_manifest(dataset_root: Path) -> DatasetManifest:
    manifest_path = dataset_root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Profile dataset must contain {MANIFEST_FILENAME}: {manifest_path}"
        )
    try:
        manifest_value = json.loads(
            manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {manifest_path}: {exc}") from exc

    manifest = _require_exact_keys(
        manifest_value,
        {"schema_version", "dataset_id", "time_axis", "groups"},
        str(manifest_path),
    )
    schema_version = _require_non_empty_string(
        manifest["schema_version"],
        f"{manifest_path} schema_version",
    )
    if schema_version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"{manifest_path} schema_version must be "
            f"{MANIFEST_SCHEMA_VERSION!r}, got {schema_version!r}."
        )
    _require_non_empty_string(
        manifest["dataset_id"],
        f"{manifest_path} dataset_id",
    )

    time_axis = _require_exact_keys(
        manifest["time_axis"],
        {"column", "step"},
        f"{manifest_path} time_axis",
    )
    time_column = _require_non_empty_string(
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
        group_name = _require_non_empty_string(
            raw_group_name,
            f"{manifest_path} group name",
        )
        group = _require_exact_keys(
            raw_group,
            {"file", "id_column", "signals"},
            f"{manifest_path} groups[{group_name!r}]",
        )
        filename = _require_non_empty_string(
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

        id_column = _require_non_empty_string(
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
            _require_non_empty_string(
                signal_name,
                f"{manifest_path} groups[{group_name!r}] signal name",
            ): _require_non_empty_string(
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
        "time_column": time_column,
        "time_step": time_step,
        "groups": groups,
    }


def _parse_profile_config(
    profile_data: dict[str, Any],
    required_groups: tuple[str, ...],
) -> tuple[Path, dict[str, bool]]:
    config = _require_exact_keys(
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


def _load_profile_csv(
    *,
    group_name: str,
    group: ManifestGroup,
    time_column: str,
    time_step: int,
    num_targets: int,
    shared: bool,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    list[str],
    tuple[str, ...],
    np.ndarray,
]:
    """Load unique source profiles for one agent or device data group.

    Returns:
        timeline: int64 array with shape ``(L,)``.
        signals: float32 arrays with shape ``(P, L)``.
        assigned_ids: one source ID for each of the ``N`` configured targets.
        source_ids: the ``P`` unique source IDs stored in ``signals``.
        source_indices: int32 array with shape ``(N,)`` mapping targets to ``P``.
    """
    path = group["path"]
    id_column = group["id_column"]
    schema = group["signals"]
    required_columns = {time_column, id_column, *schema.values()}
    with path.open(encoding="utf-8", newline="") as csv_file:
        header = next(csv.reader(csv_file), None)
    if not header:
        raise ValueError(f"{group_name} dataset {path} has no CSV header.")
    duplicate_headers = sorted(
        {column for column in header if header.count(column) > 1}
    )
    if duplicate_headers:
        raise ValueError(
            f"{group_name} dataset {path} has duplicate CSV columns: "
            f"{duplicate_headers}"
        )
    frame = pd.read_csv(
        path,
        usecols=lambda column: column in required_columns,
    )
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{group_name} dataset {path} is missing columns: {missing_columns}"
        )
    if frame.empty:
        raise ValueError(f"{group_name} dataset {path} contains no rows.")

    if frame[id_column].isna().any():
        raise ValueError(
            f"{group_name} dataset {path} contains empty {id_column} values."
        )
    source_ids = frame[id_column].astype(str)
    if (source_ids == "").any() or (source_ids != source_ids.str.strip()).any():
        raise ValueError(
            f"{group_name} dataset {path} contains empty or whitespace-padded "
            f"{id_column} values."
        )
    frame[id_column] = source_ids

    numeric_time = pd.to_numeric(frame[time_column], errors="coerce")
    if numeric_time.isna().any() or not np.isfinite(numeric_time.to_numpy()).all():
        raise ValueError(
            f"{group_name} dataset {path} has non-numeric {time_column} values."
        )
    if not np.equal(numeric_time, np.floor(numeric_time)).all():
        raise ValueError(
            f"{group_name} dataset {path} requires integer {time_column} values."
        )
    frame[time_column] = numeric_time.astype(np.int64)

    duplicate_rows = frame.duplicated(
        subset=[id_column, time_column],
        keep=False,
    )
    if duplicate_rows.any():
        duplicate = frame.loc[duplicate_rows, [id_column, time_column]].iloc[0]
        raise ValueError(
            f"{group_name} dataset {path} has duplicate rows for "
            f"{id_column}={duplicate[id_column]!r}, "
            f"{time_column}={int(duplicate[time_column])}."
        )

    value_columns = list(schema.values())
    try:
        numeric_signals = frame[value_columns].apply(
            pd.to_numeric,
            errors="raise",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{group_name} dataset {path} contains non-numeric signal values."
        ) from exc
    if not np.isfinite(numeric_signals.to_numpy(copy=False)).all():
        raise ValueError(
            f"{group_name} dataset {path} contains NaN or infinite signal values."
        )
    unitless_columns = [
        column for column in value_columns if column.endswith("__unitless")
    ]
    if unitless_columns:
        unitless_values = numeric_signals[unitless_columns].to_numpy(copy=False)
        if np.any(unitless_values < 0.0) or np.any(unitless_values > 1.0):
            raise ValueError(
                f"{group_name} dataset {path} unitless signals must be in [0, 1]."
            )
    frame[value_columns] = numeric_signals.astype(np.float32)
    if not np.isfinite(frame[value_columns].to_numpy(copy=False)).all():
        raise ValueError(
            f"{group_name} dataset {path} signals must remain finite in float32."
        )

    dataset_ids = sorted(frame[id_column].unique().tolist())
    if shared:
        assigned_ids = [dataset_ids[0]] * num_targets
    else:
        if len(dataset_ids) < num_targets:
            raise ValueError(
                f"{group_name} config requires {num_targets} IDs, but dataset "
                f"{path} contains {len(dataset_ids)}."
            )
        assigned_ids = dataset_ids[:num_targets]

    source_ids = tuple(dict.fromkeys(assigned_ids))
    source_id_to_index = {
        source_id: source_index
        for source_index, source_id in enumerate(source_ids)
    }
    # Configured target to compact source mapping, int32 (N,).
    source_indices = np.asarray(
        [source_id_to_index[source_id] for source_id in assigned_ids],
        dtype=np.int32,
    )
    selected_rows = frame[frame[id_column].isin(source_ids)]
    grouped_rows = {
        str(source_id): rows.sort_values(time_column)
        for source_id, rows in selected_rows.groupby(id_column, sort=False)
    }

    timeline: np.ndarray | None = None
    source_values: list[np.ndarray] = []
    for source_id in source_ids:
        rows = grouped_rows[source_id]
        source_timeline = rows[time_column].to_numpy(dtype=np.int64)
        if (
            source_timeline.size == 0
            or np.any(np.diff(source_timeline) != time_step)
        ):
            raise ValueError(
                f"{group_name} dataset {path} {id_column}={source_id!r} must "
                f"have a contiguous {time_column} with step {time_step}."
            )
        if timeline is None:
            timeline = source_timeline
        elif not np.array_equal(timeline, source_timeline):
            raise ValueError(
                f"{group_name} dataset {path} has different {time_column} "
                f"values for {id_column}={source_id!r}."
            )
        # One source matrix is float32 (L, F).
        source_values.append(rows[value_columns].to_numpy(dtype=np.float32))

    assert timeline is not None
    # Stacked signal storage is compact float32 (P, L, F).
    stacked_values = np.stack(source_values, axis=0)
    signals = {
        signal_name: np.ascontiguousarray(
            stacked_values[:, :, signal_index],
            dtype=np.float32,
        )
        for signal_index, signal_name in enumerate(schema)
    }
    return timeline, signals, assigned_ids, source_ids, source_indices


def _prepare_profile_loading(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    group_units: dict[str, dict[str, str]],
) -> tuple[
    list[dict[str, str | int | float]],
    dict[str, list[dict[str, str | int | float]]],
    tuple[str, ...],
    Path,
    dict[str, bool],
    DatasetManifest,
]:
    """Validate the config and manifest without reading profile CSV rows."""
    if AGENT_DATA_GROUP not in group_units:
        raise ValueError(f"group_units must define {AGENT_DATA_GROUP!r}.")

    flat_devices = flatten_config_devices(agent_configs)
    num_agents = len(agent_configs)
    if num_agents == 0 or not flat_devices:
        raise ValueError(
            "agent_configs must contain at least one agent and concrete device."
        )

    type_devices = {
        group_name: [
            device
            for device in flat_devices
            if device["device_type"] == group_name
        ]
        for group_name in group_units
        if group_name != AGENT_DATA_GROUP
    }
    used_device_groups = tuple(
        group_name for group_name, devices in type_devices.items() if devices
    )
    required_groups = (AGENT_DATA_GROUP, *used_device_groups)
    dataset_root, shared = _parse_profile_config(profile_data, required_groups)
    manifest = _load_manifest(dataset_root)

    missing_groups = sorted(set(required_groups) - set(manifest["groups"]))
    if missing_groups:
        raise ValueError(
            f"{dataset_root / MANIFEST_FILENAME} is missing required groups: "
            f"{missing_groups}"
        )
    for group_name in required_groups:
        actual_signals = set(manifest["groups"][group_name]["signals"])
        expected_signals = set(group_units[group_name])
        if actual_signals != expected_signals:
            missing = sorted(expected_signals - actual_signals)
            unknown = sorted(actual_signals - expected_signals)
            raise ValueError(
                f"Manifest group {group_name!r} has invalid runtime signals; "
                f"missing={missing}, unknown={unknown}."
            )
        signal_columns = manifest["groups"][group_name]["signals"]
        invalid_units: dict[str, dict[str, str]] = {}
        for signal_name, expected_unit in group_units[group_name].items():
            actual_unit = signal_columns[signal_name].split("__", maxsplit=1)[1]
            if actual_unit != expected_unit:
                invalid_units[signal_name] = {
                    "expected": expected_unit,
                    "actual": actual_unit,
                }
        if invalid_units:
            raise ValueError(
                f"Manifest group {group_name!r} has invalid runtime units: "
                f"{invalid_units}"
            )

    return (
        flat_devices,
        type_devices,
        used_device_groups,
        dataset_root,
        shared,
        manifest,
    )


def _source_assignment(
    *,
    group_name: str,
    source_ids: tuple[str, ...],
    num_targets: int,
    shared: bool,
) -> tuple[list[str], np.ndarray]:
    """Map configured targets to cached compact source rows."""
    expected_sources = 1 if shared else num_targets
    if len(source_ids) != expected_sources:
        raise ValueError(
            f"Profile cache group {group_name!r} contains {len(source_ids)} "
            f"sources, expected {expected_sources}."
        )
    if shared:
        assigned_ids = [source_ids[0]] * num_targets
        source_indices = np.zeros(num_targets, dtype=np.int32)
    else:
        assigned_ids = list(source_ids)
        source_indices = np.arange(num_targets, dtype=np.int32)
    return assigned_ids, source_indices


def _build_profile_layouts(
    *,
    agent_configs: list[dict[str, Any]],
    flat_devices: list[dict[str, str | int | float]],
    type_devices: dict[str, list[dict[str, str | int | float]]],
    used_device_groups: tuple[str, ...],
    manifest: DatasetManifest,
    shared: dict[str, bool],
    source_ids_by_group: dict[str, tuple[str, ...]],
) -> tuple[
    AgentLayout,
    dict[str, DeviceLayout],
    list[DataAssignment],
]:
    """Build current-config mappings around compact cached source rows."""
    assigned_agent_ids, agent_source_indices = _source_assignment(
        group_name=AGENT_DATA_GROUP,
        source_ids=source_ids_by_group[AGENT_DATA_GROUP],
        num_targets=len(agent_configs),
        shared=shared[AGENT_DATA_GROUP],
    )
    agent_group = manifest["groups"][AGENT_DATA_GROUP]
    agent_layout: AgentLayout = {
        "source_indices": agent_source_indices,
        "source_ids": source_ids_by_group[AGENT_DATA_GROUP],
    }
    assignments: list[DataAssignment] = [
        {
            "target_kind": AGENT_DATA_GROUP,
            "target_index": agent_index,
            "agent_name": str(agent_configs[agent_index]["agent_name"]),
            "source_id": source_id,
            "path": agent_group["path"],
            "shared": shared[AGENT_DATA_GROUP],
        }
        for agent_index, source_id in enumerate(assigned_agent_ids)
    ]

    device_layouts: dict[str, DeviceLayout] = {}
    for group_name in used_device_groups:
        devices = type_devices[group_name]
        group = manifest["groups"][group_name]
        source_ids = source_ids_by_group[group_name]
        assigned_ids, source_indices = _source_assignment(
            group_name=group_name,
            source_ids=source_ids,
            num_targets=len(devices),
            shared=shared[group_name],
        )

        # Global physical-device positions and agent owners, int32 (N_type,).
        device_indices = np.asarray(
            [int(device["global_index"]) for device in devices],
            dtype=np.int32,
        )
        agent_indices = np.asarray(
            [int(device["agent_index"]) for device in devices],
            dtype=np.int32,
        )
        profile_scales = np.asarray(
            [float(device["profile_scale"]) for device in devices],
            dtype=np.float32,
        )
        device_layouts[group_name] = {
            "device_indices": device_indices,
            "agent_indices": agent_indices,
            "source_indices": source_indices,
            "profile_scales": profile_scales,
            "source_ids": source_ids,
        }
        assignments.extend(
            {
                "target_kind": "device",
                "target_index": int(device["global_index"]),
                "agent_name": str(device["agent_name"]),
                "device_name": str(device["device_name"]),
                "device_type": group_name,
                "source_id": source_id,
                "path": group["path"],
                "shared": shared[group_name],
            }
            for device, source_id in zip(devices, assigned_ids, strict=True)
        )

    return agent_layout, device_layouts, assignments


def load_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    group_units: dict[str, dict[str, str]],
) -> LoadedProfileData:
    """Load and validate compact profile groups directly from source CSVs.

    The returned tuple contains the shared ``(L,)`` int64 timeline, compact
    ``(P, L)`` float32 signal arrays, source mappings, readable startup-log
    assignments, and the total physical-device count.
    """
    (
        flat_devices,
        type_devices,
        used_device_groups,
        _,
        shared,
        manifest,
    ) = _prepare_profile_loading(
        agent_configs=agent_configs,
        profile_data=profile_data,
        group_units=group_units,
    )

    required_groups = (AGENT_DATA_GROUP, *used_device_groups)
    compact_signals: CompactProfileData = {}
    source_ids_by_group: dict[str, tuple[str, ...]] = {}
    shared_timeline: np.ndarray | None = None
    for group_name in required_groups:
        group = manifest["groups"][group_name]
        num_targets = (
            len(agent_configs)
            if group_name == AGENT_DATA_GROUP
            else len(type_devices[group_name])
        )
        timeline, signals, _, source_ids, _ = _load_profile_csv(
            group_name=group_name,
            group=group,
            time_column=manifest["time_column"],
            time_step=manifest["time_step"],
            num_targets=num_targets,
            shared=shared[group_name],
        )
        if shared_timeline is None:
            shared_timeline = timeline
        elif not np.array_equal(shared_timeline, timeline):
            raise ValueError(
                f"{group_name} dataset {group['path']} does not share the "
                f"{AGENT_DATA_GROUP} timeline."
            )
        compact_signals[group_name] = signals
        source_ids_by_group[group_name] = source_ids

    assert shared_timeline is not None
    agent_layout, device_layouts, assignments = _build_profile_layouts(
        agent_configs=agent_configs,
        flat_devices=flat_devices,
        type_devices=type_devices,
        used_device_groups=used_device_groups,
        manifest=manifest,
        shared=shared,
        source_ids_by_group=source_ids_by_group,
    )
    return (
        shared_timeline,
        compact_signals,
        agent_layout,
        device_layouts,
        assignments,
        len(flat_devices),
    )


def _profile_cache_fingerprint(
    *,
    dataset_root: Path,
    manifest: DatasetManifest,
    required_groups: tuple[str, ...],
    num_targets: dict[str, int],
    shared: dict[str, bool],
    group_units: dict[str, dict[str, str]],
) -> str:
    """Identify source files and assignment choices that affect compact arrays."""
    manifest_path = dataset_root / MANIFEST_FILENAME
    source_files = {}
    for group_name in required_groups:
        csv_path = manifest["groups"][group_name]["path"]
        stat = csv_path.stat()
        source_files[group_name] = {
            "resolved_path": str(csv_path.resolve()),
            "device": stat.st_dev,
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
        }

    request = {
        "cache_format_version": PROFILE_CACHE_FORMAT_VERSION,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_files": source_files,
        "required_groups": required_groups,
        "num_targets": num_targets,
        "shared": {group_name: shared[group_name] for group_name in required_groups},
        "group_units": {
            group_name: group_units[group_name] for group_name in required_groups
        },
    }
    encoded_request = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded_request).hexdigest()


def _profile_cache_metadata(
    data: LoadedProfileData,
    fingerprint: str,
) -> dict[str, Any]:
    timeline, signals, agent_layout, device_layouts, _, _ = data
    source_ids_by_group = {
        AGENT_DATA_GROUP: agent_layout["source_ids"],
        **{
            group_name: layout["source_ids"]
            for group_name, layout in device_layouts.items()
        },
    }
    groups: dict[str, Any] = {}
    for group_index, (group_name, group_signals) in enumerate(signals.items()):
        signal_specs = {}
        for signal_index, (signal_name, values) in enumerate(
            group_signals.items()
        ):
            signal_specs[signal_name] = {
                "file": f"{group_index}_{signal_index}.npy",
                "dtype": str(values.dtype),
                "shape": list(values.shape),
            }
        groups[group_name] = {
            "source_ids": list(source_ids_by_group[group_name]),
            "signals": signal_specs,
        }
    return {
        "format_version": PROFILE_CACHE_FORMAT_VERSION,
        "fingerprint": fingerprint,
        "timeline": {
            "file": "timeline.npy",
            "dtype": str(timeline.dtype),
            "shape": list(timeline.shape),
        },
        "groups": groups,
    }


def _write_profile_cache(
    *,
    cache_path: Path,
    data: LoadedProfileData,
    fingerprint: str,
) -> None:
    """Atomically persist one validated compact profile-data result."""
    cache_root = cache_path.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata = _profile_cache_metadata(data, fingerprint)
    timeline, signals, *_ = data

    with tempfile.TemporaryDirectory(
        prefix=".building-",
        dir=cache_root,
    ) as temporary_name:
        temporary_path = Path(temporary_name)
        np.save(
            temporary_path / metadata["timeline"]["file"],
            timeline,
            allow_pickle=False,
        )
        for group_name, group_signals in signals.items():
            signal_specs = metadata["groups"][group_name]["signals"]
            for signal_name, values in group_signals.items():
                np.save(
                    temporary_path / signal_specs[signal_name]["file"],
                    values,
                    allow_pickle=False,
                )
        (temporary_path / PROFILE_CACHE_MANIFEST).write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            temporary_path.rename(cache_path)
        except OSError as exc:
            winner_exists = cache_path.is_dir()
            expected_race = exc.errno in {errno.EEXIST, errno.ENOTEMPTY}
            if not expected_race or not winner_exists:
                raise


def _load_cache_array(
    *,
    cache_path: Path,
    spec: Any,
    expected_dtype: np.dtype,
    expected_ndim: int,
    mmap: bool,
) -> np.ndarray:
    spec_dict = _require_exact_keys(
        spec,
        {"file", "dtype", "shape"},
        f"{cache_path / PROFILE_CACHE_MANIFEST} array",
    )
    filename = _require_non_empty_string(
        spec_dict["file"],
        f"{cache_path / PROFILE_CACHE_MANIFEST} array.file",
    )
    array_path = (cache_path / filename).resolve()
    if cache_path.resolve() not in array_path.parents or array_path.suffix != ".npy":
        raise ValueError(f"Invalid profile cache array path: {filename!r}.")
    if not array_path.is_file():
        raise FileNotFoundError(f"Profile cache array is missing: {array_path}")

    array = np.load(
        array_path,
        mmap_mode="r" if mmap else None,
        allow_pickle=False,
    )
    expected_shape = spec_dict["shape"]
    if (
        spec_dict["dtype"] != expected_dtype.name
        or not isinstance(expected_shape, list)
        or any(type(size) is not int or size <= 0 for size in expected_shape)
        or tuple(expected_shape) != array.shape
        or array.dtype != expected_dtype
        or array.ndim != expected_ndim
    ):
        if isinstance(array, np.memmap) and array._mmap is not None:
            array._mmap.close()
        raise ValueError(f"Invalid profile cache array metadata for {array_path}.")
    return array


def _close_compact_memmaps(signal_data: CompactProfileData) -> None:
    for group_signals in signal_data.values():
        for values in group_signals.values():
            if isinstance(values, np.memmap) and values._mmap is not None:
                values._mmap.close()


def _load_profile_cache(
    *,
    cache_path: Path,
    fingerprint: str,
    agent_configs: list[dict[str, Any]],
    flat_devices: list[dict[str, str | int | float]],
    type_devices: dict[str, list[dict[str, str | int | float]]],
    used_device_groups: tuple[str, ...],
    manifest: DatasetManifest,
    shared: dict[str, bool],
    group_units: dict[str, dict[str, str]],
) -> LoadedProfileData:
    """Open an immutable compact cache with signal arrays backed by mmap."""
    cache_manifest_path = cache_path / PROFILE_CACHE_MANIFEST
    try:
        cache_value = json.loads(
            cache_manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {cache_manifest_path}: {exc}") from exc
    cache = _require_exact_keys(
        cache_value,
        {"format_version", "fingerprint", "timeline", "groups"},
        str(cache_manifest_path),
    )
    if (
        cache["format_version"] != PROFILE_CACHE_FORMAT_VERSION
        or cache["fingerprint"] != fingerprint
    ):
        raise ValueError(f"Profile cache identity mismatch: {cache_manifest_path}")

    required_groups = (AGENT_DATA_GROUP, *used_device_groups)
    raw_groups = cache["groups"]
    if not isinstance(raw_groups, dict) or set(raw_groups) != set(required_groups):
        raise ValueError(
            f"{cache_manifest_path} groups must be exactly {required_groups}."
        )

    timeline = _load_cache_array(
        cache_path=cache_path,
        spec=cache["timeline"],
        expected_dtype=np.dtype(np.int64),
        expected_ndim=1,
        mmap=False,
    )
    timeline.setflags(write=False)

    compact_signals: CompactProfileData = {}
    source_ids_by_group: dict[str, tuple[str, ...]] = {}
    try:
        for group_name in required_groups:
            raw_group = _require_exact_keys(
                raw_groups[group_name],
                {"source_ids", "signals"},
                f"{cache_manifest_path} groups[{group_name!r}]",
            )
            raw_source_ids = raw_group["source_ids"]
            if (
                not isinstance(raw_source_ids, list)
                or not raw_source_ids
                or any(
                    not isinstance(source_id, str) or not source_id
                    for source_id in raw_source_ids
                )
                or len(set(raw_source_ids)) != len(raw_source_ids)
            ):
                raise ValueError(
                    f"{cache_manifest_path} group {group_name!r} has invalid "
                    "source_ids."
                )
            source_ids = tuple(raw_source_ids)
            raw_signals = raw_group["signals"]
            expected_signals = group_units[group_name]
            if not isinstance(raw_signals, dict) or set(raw_signals) != set(
                expected_signals
            ):
                raise ValueError(
                    f"{cache_manifest_path} group {group_name!r} has invalid signals."
                )

            compact_signals[group_name] = {}
            source_ids_by_group[group_name] = source_ids
            for signal_name in expected_signals:
                values = _load_cache_array(
                    cache_path=cache_path,
                    spec=raw_signals[signal_name],
                    expected_dtype=np.dtype(np.float32),
                    expected_ndim=2,
                    mmap=True,
                )
                if values.shape != (len(source_ids), timeline.shape[0]):
                    if values._mmap is not None:
                        values._mmap.close()
                    raise ValueError(
                        f"Profile cache {group_name}/{signal_name} has shape "
                        f"{values.shape}, expected "
                        f"{(len(source_ids), timeline.shape[0])}."
                    )
                compact_signals[group_name][signal_name] = values
    except Exception:
        _close_compact_memmaps(compact_signals)
        raise

    try:
        agent_layout, device_layouts, assignments = _build_profile_layouts(
            agent_configs=agent_configs,
            flat_devices=flat_devices,
            type_devices=type_devices,
            used_device_groups=used_device_groups,
            manifest=manifest,
            shared=shared,
            source_ids_by_group=source_ids_by_group,
        )
    except Exception:
        _close_compact_memmaps(compact_signals)
        raise
    return (
        timeline,
        compact_signals,
        agent_layout,
        device_layouts,
        assignments,
        len(flat_devices),
    )


def load_cached_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    group_units: dict[str, dict[str, str]],
) -> ProfileCacheResult:
    """Load a persistent compact NPY cache, building it from CSVs once."""
    (
        flat_devices,
        type_devices,
        used_device_groups,
        dataset_root,
        shared,
        manifest,
    ) = _prepare_profile_loading(
        agent_configs=agent_configs,
        profile_data=profile_data,
        group_units=group_units,
    )
    required_groups = (AGENT_DATA_GROUP, *used_device_groups)
    num_targets = {
        group_name: (
            len(agent_configs)
            if group_name == AGENT_DATA_GROUP
            else len(type_devices[group_name])
        )
        for group_name in required_groups
    }
    fingerprint = _profile_cache_fingerprint(
        dataset_root=dataset_root,
        manifest=manifest,
        required_groups=required_groups,
        num_targets=num_targets,
        shared=shared,
        group_units=group_units,
    )
    cache_path = (
        dataset_root
        / PROFILE_CACHE_DIRECTORY
        / PROFILE_CACHE_FORMAT_VERSION
        / fingerprint
    )
    cache_hit = cache_path.is_dir()
    if not cache_hit:
        source_data = load_profile_data(
            agent_configs=agent_configs,
            profile_data=profile_data,
            group_units=group_units,
        )
        current_fingerprint = _profile_cache_fingerprint(
            dataset_root=dataset_root,
            manifest=manifest,
            required_groups=required_groups,
            num_targets=num_targets,
            shared=shared,
            group_units=group_units,
        )
        if current_fingerprint != fingerprint:
            raise RuntimeError(
                "Profile dataset changed while its persistent cache was being built."
            )
        _write_profile_cache(
            cache_path=cache_path,
            data=source_data,
            fingerprint=fingerprint,
        )
        del source_data

    data = _load_profile_cache(
        cache_path=cache_path,
        fingerprint=fingerprint,
        agent_configs=agent_configs,
        flat_devices=flat_devices,
        type_devices=type_devices,
        used_device_groups=used_device_groups,
        manifest=manifest,
        shared=shared,
        group_units=group_units,
    )
    return {
        "data": data,
        "path": cache_path,
        "hit": cache_hit,
    }


def format_data_assignments(assignments: list[DataAssignment]) -> str:
    """Format agent and device source mappings for startup logs."""
    lines: list[str] = []
    agent_assignments = [
        assignment
        for assignment in assignments
        if assignment["target_kind"] == AGENT_DATA_GROUP
    ]
    first_agent = agent_assignments[0]
    shared_suffix = " [shared]" if first_agent["shared"] else ""
    lines.append(f"agent data: {first_agent['path']}{shared_suffix}")
    for assignment in agent_assignments:
        lines.append(
            f"  {assignment['agent_name']} -> {assignment['source_id']}"
        )

    device_group_order = dict.fromkeys(
        str(assignment["device_type"])
        for assignment in assignments
        if assignment["target_kind"] == "device"
    )
    for group_name in device_group_order:
        group_assignments = [
            assignment
            for assignment in assignments
            if assignment.get("device_type") == group_name
        ]
        first = group_assignments[0]
        shared_suffix = " [shared]" if first["shared"] else ""
        lines.append(f"{group_name} data: {first['path']}{shared_suffix}")
        for assignment in group_assignments:
            lines.append(
                f"  {assignment['agent_name']}/{assignment['device_name']} "
                f"-> {assignment['source_id']}"
            )

    return "\n".join(lines)
