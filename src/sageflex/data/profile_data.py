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

from .profile_schema import (
    ProfileRequirement,
    ProfileSignal,
    ResolvedProfilePlan,
    require_exact_name,
    resolve_profile_plan,
    validate_profile_requirements,
)
from .scenario import DatasetIdentity


MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = "0.2.0"
PROFILE_CACHE_DIRECTORY = ".sageflex-cache"
PROFILE_CACHE_FORMAT_VERSION = "4"
PROFILE_CACHE_MANIFEST = "cache.json"
AGENT_DATA_GROUP = "agent"

CompactProfileData: TypeAlias = dict[str, dict[str, np.ndarray]]
DataAssignment: TypeAlias = dict[str, str | int | bool | Path]
LoadedProfileData: TypeAlias = tuple[
    np.ndarray,
    CompactProfileData,
    ResolvedProfilePlan,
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

    dataset_id: str
    time_column: str
    time_step: int
    groups: dict[str, ManifestGroup]


class ProfileCacheResult(TypedDict):
    """Persistent compact arrays and cache provenance for one load request."""

    data: LoadedProfileData
    path: Path
    hit: bool
    cache_key: str
    dataset_root: Path
    dataset_identity: DatasetIdentity
    manifest_step: int
    passive_net_max_abs_by_agent: np.ndarray  # float32 (A,)
    tariff_max_abs_by_agent: np.ndarray  # float32 (A,)


def flatten_config_devices(
    agent_configs: list[dict[str, Any]],
) -> list[dict[str, str | int]]:
    """Return all concrete devices in agent order, then local device order."""
    flat_devices: list[dict[str, str | int]] = []
    used_agent_names: set[str] = set()

    for agent_index, agent_config in enumerate(agent_configs):
        if not isinstance(agent_config, dict):
            raise TypeError(f"agent_configs[{agent_index}] must be a dict.")

        agent_name = require_exact_name(
            agent_config.get("agent_name"),
            f"agent_configs[{agent_index}].agent_name",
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

            context = f"agent_configs[{agent_index}].devices[{local_index}]"
            device_type = require_exact_name(
                device_config.get("type"), f"{context}.type"
            )
            device_name = require_exact_name(
                device_config.get("device_name"), f"{context}.device_name"
            )
            if device_name in used_device_names:
                raise ValueError(
                    f"agent_configs[{agent_index}] has duplicate device_name "
                    f"{device_name!r}."
                )
            used_device_names.add(device_name)

            flat_devices.append(
                {
                    "global_index": len(flat_devices),
                    "agent_index": agent_index,
                    "agent_name": agent_name,
                    "device_name": device_name,
                    "device_type": device_type,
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
    dataset_id = _require_non_empty_string(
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
        "dataset_id": dataset_id,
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
    signals: tuple[ProfileSignal, ...],
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    tuple[str, ...],
]:
    """Load unique source profiles for one agent or device data group.

    Returns:
        timeline: int64 array with shape ``(L,)``.
        signals: float32 arrays with shape ``(P, L)``.
        source_ids: the ``P`` unique source IDs stored in ``signals``.
    """
    path = group["path"]
    id_column = group["id_column"]
    signal_columns = group["signals"]
    signal_names = tuple(signal.name for signal in signals)
    value_columns = [signal_columns[name] for name in signal_names]
    required_columns = {time_column, id_column, *value_columns}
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
        dtype={id_column: "string"},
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
    int64_info = np.iinfo(np.int64)
    if (
        (numeric_time < int64_info.min).any()
        or (numeric_time > int64_info.max).any()
    ):
        raise ValueError(
            f"{group_name} dataset {path} has {time_column} values outside "
            "the int64 range."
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
    numeric_signals_f32 = numeric_signals.astype(np.float32)
    if not np.isfinite(numeric_signals_f32.to_numpy(copy=False)).all():
        raise ValueError(
            f"{group_name} dataset {path} signals must remain finite in float32."
        )
    for signal in signals:
        column = signal_columns[signal.name]
        # Validate both the parsed source and the canonical stored float32 data.
        for values in (
            numeric_signals[column].to_numpy(copy=False),
            numeric_signals_f32[column].to_numpy(copy=False),
        ):
            if signal.minimum is not None and np.any(values < signal.minimum):
                raise ValueError(
                    f"{group_name}.{signal.name} in {path} must be greater than "
                    f"or equal to {signal.minimum}."
                )
            if signal.maximum is not None and np.any(values > signal.maximum):
                raise ValueError(
                    f"{group_name}.{signal.name} in {path} must be less than or "
                    f"equal to {signal.maximum}."
                )
    frame[value_columns] = numeric_signals_f32

    dataset_ids = sorted(frame[id_column].unique().tolist())
    if shared:
        source_ids = (dataset_ids[0],)
    else:
        if len(dataset_ids) < num_targets:
            raise ValueError(
                f"{group_name} config requires {num_targets} IDs, but dataset "
                f"{path} contains {len(dataset_ids)}."
            )
        source_ids = tuple(dataset_ids[:num_targets])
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
        for signal_index, signal_name in enumerate(signal_names)
    }
    return timeline, signals, source_ids


def _prepare_profile_loading(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
) -> tuple[
    list[dict[str, str | int]],
    tuple[ProfileRequirement, ...],
    Path,
    dict[str, bool],
    DatasetManifest,
]:
    """Validate the config and manifest without reading profile CSV rows."""
    validate_profile_requirements(profile_requirements)
    if (
        profile_requirements[0].target_kind != AGENT_DATA_GROUP
        or profile_requirements[0].schema.group != AGENT_DATA_GROUP
    ):
        raise ValueError(
            "The first profile requirement must be the 'agent' target/group."
        )

    flat_devices = flatten_config_devices(agent_configs)
    num_agents = len(agent_configs)
    if num_agents == 0 or not flat_devices:
        raise ValueError(
            "agent_configs must contain at least one agent and concrete device."
        )

    required_groups = tuple(
        requirement.schema.group for requirement in profile_requirements
    )
    dataset_root, shared = _parse_profile_config(profile_data, required_groups)
    manifest = _load_manifest(dataset_root)

    missing_groups = sorted(set(required_groups) - set(manifest["groups"]))
    if missing_groups:
        raise ValueError(
            f"{dataset_root / MANIFEST_FILENAME} is missing required groups: "
            f"{missing_groups}"
        )
    for requirement in profile_requirements:
        group_name = requirement.schema.group
        actual_signals = set(manifest["groups"][group_name]["signals"])
        expected_signals = set(requirement.schema.signal_names)
        if actual_signals != expected_signals:
            missing = sorted(expected_signals - actual_signals)
            unknown = sorted(actual_signals - expected_signals)
            raise ValueError(
                f"Manifest group {group_name!r} has invalid schema signals; "
                f"missing={missing}, unknown={unknown}."
            )
        signal_columns = manifest["groups"][group_name]["signals"]
        invalid_units: dict[str, dict[str, str]] = {}
        for signal in requirement.schema.signals:
            signal_name = signal.name
            expected_unit = signal.unit
            actual_unit = signal_columns[signal_name].split("__", maxsplit=1)[1]
            if actual_unit != expected_unit:
                invalid_units[signal_name] = {
                    "expected": expected_unit,
                    "actual": actual_unit,
                }
        if invalid_units:
            raise ValueError(
                f"Manifest group {group_name!r} has invalid source units: "
                f"{invalid_units}"
            )

    return (
        flat_devices,
        profile_requirements,
        dataset_root,
        shared,
        manifest,
    )


def _build_profile_layouts(
    *,
    profile_plan: ResolvedProfilePlan,
    manifest: DatasetManifest,
    shared: dict[str, bool],
) -> tuple[
    AgentLayout,
    dict[str, DeviceLayout],
    list[DataAssignment],
]:
    """Project the resolved plan into the current environment-facing layouts."""
    agent_plan = profile_plan.group(AGENT_DATA_GROUP)
    if agent_plan.requirement.target_kind != AGENT_DATA_GROUP:
        raise ValueError("Profile group 'agent' must target agents.")
    agent_group = manifest["groups"][AGENT_DATA_GROUP]
    agent_layout: AgentLayout = {
        "source_indices": agent_plan.source_rows,
        "source_ids": agent_plan.source_ids,
    }
    assignments: list[DataAssignment] = [
        {
            "target_kind": AGENT_DATA_GROUP,
            "target_index": target.target_index,
            "agent_name": target.agent_name,
            "source_id": agent_plan.source_ids[
                int(agent_plan.source_rows[target_position])
            ],
            "path": agent_group["path"],
            "shared": shared[AGENT_DATA_GROUP],
        }
        for target_position, target in enumerate(agent_plan.requirement.targets)
    ]

    device_layouts: dict[str, DeviceLayout] = {}
    for group_plan in profile_plan.groups[1:]:
        if group_plan.requirement.target_kind != "device":
            raise ValueError(
                f"Profile group {group_plan.group!r} after 'agent' must target devices."
            )
        group_name = group_plan.group
        group = manifest["groups"][group_name]
        device_layouts[group_name] = {
            "device_indices": group_plan.target_indices,
            "agent_indices": group_plan.owner_indices,
            "source_indices": group_plan.source_rows,
            "profile_scales": group_plan.scales,
            "source_ids": group_plan.source_ids,
        }
        assignments.extend(
            {
                "target_kind": "device",
                "target_index": target.target_index,
                "agent_name": target.agent_name,
                "device_name": target.device_name,
                "device_type": group_name,
                "source_id": group_plan.source_ids[
                    int(group_plan.source_rows[target_position])
                ],
                "path": group["path"],
                "shared": shared[group_name],
            }
            for target_position, target in enumerate(
                group_plan.requirement.targets
            )
        )

    return agent_layout, device_layouts, assignments


def load_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
) -> LoadedProfileData:
    """Load and validate compact profile groups directly from source CSVs.

    The returned tuple contains the shared ``(L,)`` int64 timeline, compact
    ``(P, L)`` float32 signal arrays, the resolved static plan, readable
    startup-log assignments, and the total physical-device count.
    """
    (
        flat_devices,
        requirements,
        _,
        shared,
        manifest,
    ) = _prepare_profile_loading(
        agent_configs=agent_configs,
        profile_data=profile_data,
        profile_requirements=profile_requirements,
    )

    compact_signals: CompactProfileData = {}
    source_ids_by_group: dict[str, tuple[str, ...]] = {}
    shared_timeline: np.ndarray | None = None
    for requirement in requirements:
        group_name = requirement.schema.group
        group = manifest["groups"][group_name]
        timeline, signals, source_ids = _load_profile_csv(
            group_name=group_name,
            group=group,
            time_column=manifest["time_column"],
            time_step=manifest["time_step"],
            num_targets=len(requirement.targets),
            shared=shared[group_name],
            signals=requirement.schema.signals,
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
    profile_plan = resolve_profile_plan(
        requirements,
        source_ids_by_group=source_ids_by_group,
        shared_by_group=shared,
    )
    _validate_scaled_profile_values(compact_signals, profile_plan)
    agent_layout, device_layouts, assignments = _build_profile_layouts(
        profile_plan=profile_plan,
        manifest=manifest,
        shared=shared,
    )
    return (
        shared_timeline,
        compact_signals,
        profile_plan,
        agent_layout,
        device_layouts,
        assignments,
        len(flat_devices),
    )


def _validate_scaled_profile_values(
    signal_data: CompactProfileData,
    profile_plan: ResolvedProfilePlan,
) -> None:
    """Reject a finite source/scale pair whose runtime float32 product overflows."""
    maxima = {
        group_name: {
            signal_name: np.max(np.abs(values), axis=1)
            for signal_name, values in group_signals.items()
        }
        for group_name, group_signals in signal_data.items()
    }
    _validate_scaled_profile_maxima(maxima, profile_plan)


def _validate_scaled_profile_maxima(
    maxima: dict[str, dict[str, np.ndarray]],
    profile_plan: ResolvedProfilePlan,
) -> None:
    """Validate target scales from compact float32 ``(P_group,)`` maxima."""
    for group in profile_plan.groups:
        if group.requirement.schema.scale_parameter is None:
            continue
        signal_name = group.signal_names[0]
        source_max = maxima[group.group][signal_name]
        with np.errstate(over="ignore", invalid="ignore"):
            scaled_max = source_max[group.source_rows] * group.scales
        if not np.isfinite(scaled_max).all():
            raise ValueError(
                f"Profile group {group.group!r} signal {signal_name!r} has "
                "non-finite float32 values after applying configured scales."
            )


def _portable_dataset_identity(
    *,
    dataset_root: Path,
    manifest: DatasetManifest,
    profile_requirements: tuple[ProfileRequirement, ...],
) -> DatasetIdentity:
    """Hash source bytes without including their local paths or timestamps."""
    digest = hashlib.sha256()
    digest.update(b"sageflex-profile-dataset-v1\0")
    required_files = [("manifest", dataset_root / MANIFEST_FILENAME)]
    required_files.extend(
        (group_name, manifest["groups"][group_name]["path"])
        for group_name in sorted(
            requirement.schema.group
            for requirement in profile_requirements
        )
    )
    for label, path in required_files:
        # Length prefixes make the byte stream unambiguous without hashing a
        # machine-specific path. File timestamps never enter this digest.
        label_bytes = label.encode("utf-8")
        digest.update(len(label_bytes).to_bytes(8, "big"))
        digest.update(label_bytes)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as source_file:
            while chunk := source_file.read(1024 * 1024):
                digest.update(chunk)

    return DatasetIdentity(
        dataset_id=manifest["dataset_id"],
        content_sha256=digest.hexdigest(),
        portable=True,
    )


def _profile_cache_key(
    *,
    dataset_root: Path,
    manifest: DatasetManifest,
    profile_requirements: tuple[ProfileRequirement, ...],
    shared: dict[str, bool],
) -> str:
    """Identify source files and assignment choices that affect compact arrays."""
    manifest_path = dataset_root / MANIFEST_FILENAME
    required_groups = tuple(
        requirement.schema.group for requirement in profile_requirements
    )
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
        "profile_schemas": [
            {
                "group": requirement.schema.group,
                "target_kind": requirement.target_kind,
                "scale_parameter": requirement.schema.scale_parameter,
                "signals": [
                    [
                        signal.name,
                        signal.unit,
                        signal.minimum,
                        signal.maximum,
                    ]
                    for signal in requirement.schema.signals
                ],
                "targets": [
                    [
                        target.target_index,
                        target.owner_index,
                        target.scale,
                    ]
                    for target in requirement.targets
                ],
            }
            for requirement in profile_requirements
        ],
        "shared": {group_name: shared[group_name] for group_name in required_groups},
    }
    encoded_request = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded_request).hexdigest()


def _profile_cache_metadata(
    data: LoadedProfileData,
    cache_key: str,
    dataset_identity: DatasetIdentity,
) -> dict[str, Any]:
    timeline, signals, profile_plan, *_ = data
    source_ids_by_group = {
        group.group: group.source_ids for group in profile_plan.groups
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
            # One float32 maximum per compact source row enables O(P_group)
            # scale validation on mmap cache hits without scanning timelines.
            "max_abs_by_source": {
                signal_name: np.max(np.abs(values), axis=1).tolist()
                for signal_name, values in group_signals.items()
            },
        }
    return {
        "format_version": PROFILE_CACHE_FORMAT_VERSION,
        "cache_key": cache_key,
        "dataset_identity": {
            "dataset_id": dataset_identity.dataset_id,
            "content_sha256": dataset_identity.content_sha256,
            "portable": dataset_identity.portable,
        },
        "timeline": {
            "file": "timeline.npy",
            "dtype": str(timeline.dtype),
            "shape": list(timeline.shape),
        },
        "groups": groups,
        "passive_net_max_abs_by_agent": (
            _passive_net_max_abs_by_agent(data).tolist()
        ),
    }


def _passive_net_max_abs_by_agent(
    data: LoadedProfileData,
) -> np.ndarray:
    """Validate and summarize demand-minus-solar once while building a cache."""
    timeline, signals, profile_plan, _, device_layouts, _, _ = data
    agent_targets = profile_plan.group(AGENT_DATA_GROUP).requirement.targets
    maxima = np.zeros((len(agent_targets),), dtype=np.float32)
    chunk_size = 65_536
    for start in range(0, int(timeline.shape[0]), chunk_size):
        end = min(start + chunk_size, int(timeline.shape[0]))
        aggregate = np.zeros(
            (len(agent_targets), end - start), dtype=np.float32
        )
        for group_name, sign in (("demand", 1.0), ("solar", -1.0)):
            layout = device_layouts.get(group_name)
            if layout is None:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                scaled = signals[group_name][group_name][
                    layout["source_indices"], start:end
                ] * layout["profile_scales"][:, None]
                np.add.at(
                    aggregate,
                    layout["agent_indices"],
                    scaled * sign,
                )
        invalid = np.argwhere(~np.isfinite(aggregate))
        if invalid.size:
            agent_index, local_time = (int(value) for value in invalid[0])
            raise ValueError(
                "Aggregated passive demand/solar profiles must remain finite "
                "in float32; "
                f"agent={agent_targets[agent_index].agent_name!r}, "
                f"time_idx={start + local_time}."
            )
        maxima = np.maximum(
            maxima,
            np.max(np.abs(aggregate), axis=1),
        )
    maxima.setflags(write=False)
    return maxima


def _write_profile_cache(
    *,
    cache_path: Path,
    data: LoadedProfileData,
    cache_key: str,
    dataset_identity: DatasetIdentity,
) -> None:
    """Atomically persist one validated compact profile-data result."""
    cache_root = cache_path.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata = _profile_cache_metadata(data, cache_key, dataset_identity)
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
    cache_key: str,
    flat_devices: list[dict[str, str | int]],
    profile_requirements: tuple[ProfileRequirement, ...],
    manifest: DatasetManifest,
    shared: dict[str, bool],
) -> tuple[LoadedProfileData, np.ndarray, np.ndarray, DatasetIdentity]:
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
        {
            "format_version",
            "cache_key",
            "dataset_identity",
            "timeline",
            "groups",
            "passive_net_max_abs_by_agent",
        },
        str(cache_manifest_path),
    )
    if (
        cache["format_version"] != PROFILE_CACHE_FORMAT_VERSION
        or cache["cache_key"] != cache_key
    ):
        raise ValueError(f"Profile cache identity mismatch: {cache_manifest_path}")

    raw_identity = _require_exact_keys(
        cache["dataset_identity"],
        {"dataset_id", "content_sha256", "portable"},
        f"{cache_manifest_path} dataset_identity",
    )
    dataset_id = _require_non_empty_string(
        raw_identity["dataset_id"],
        f"{cache_manifest_path} dataset_identity.dataset_id",
    )
    content_sha256 = raw_identity["content_sha256"]
    if (
        not isinstance(content_sha256, str)
        or len(content_sha256) != 64
        or any(character not in "0123456789abcdef" for character in content_sha256)
    ):
        raise ValueError(
            f"{cache_manifest_path} dataset_identity.content_sha256 must be "
            "a lowercase SHA-256 digest."
        )
    if dataset_id != manifest["dataset_id"]:
        raise ValueError(
            f"Profile cache dataset_id does not match {MANIFEST_FILENAME}: "
            f"{cache_manifest_path}"
        )
    if raw_identity["portable"] is not True:
        raise ValueError(
            f"{cache_manifest_path} dataset_identity.portable must be true."
        )
    dataset_identity = DatasetIdentity(
        dataset_id=dataset_id,
        content_sha256=content_sha256,
        portable=True,
    )

    required_groups = tuple(
        requirement.schema.group for requirement in profile_requirements
    )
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
    maxima_by_group: dict[str, dict[str, np.ndarray]] = {}
    try:
        for requirement in profile_requirements:
            group_name = requirement.schema.group
            raw_group = _require_exact_keys(
                raw_groups[group_name],
                {"source_ids", "signals", "max_abs_by_source"},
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
            raw_maxima = raw_group["max_abs_by_source"]
            expected_signals = requirement.schema.signal_names
            if not isinstance(raw_signals, dict) or set(raw_signals) != set(
                expected_signals
            ):
                raise ValueError(
                    f"{cache_manifest_path} group {group_name!r} has invalid signals."
                )
            if not isinstance(raw_maxima, dict) or set(raw_maxima) != set(
                expected_signals
            ):
                raise ValueError(
                    f"{cache_manifest_path} group {group_name!r} has invalid "
                    "max_abs_by_source metadata."
                )

            compact_signals[group_name] = {}
            maxima_by_group[group_name] = {}
            source_ids_by_group[group_name] = source_ids
            for signal_name in expected_signals:
                maxima = np.asarray(raw_maxima[signal_name])
                if (
                    maxima.dtype != np.float64
                    or maxima.shape != (len(source_ids),)
                    or not np.isfinite(maxima).all()
                    or np.any(maxima < 0.0)
                ):
                    raise ValueError(
                        f"Profile cache {group_name}/{signal_name} has invalid "
                        "max_abs_by_source metadata."
                    )
                maxima_float32 = maxima.astype(np.float32)
                if not np.isfinite(maxima_float32).all():
                    raise ValueError(
                        f"Profile cache {group_name}/{signal_name} maxima must "
                        "remain finite in float32."
                    )
                maxima_float32.setflags(write=False)
                maxima_by_group[group_name][signal_name] = maxima_float32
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
        profile_plan = resolve_profile_plan(
            profile_requirements,
            source_ids_by_group=source_ids_by_group,
            shared_by_group=shared,
        )
        _validate_scaled_profile_maxima(maxima_by_group, profile_plan)
        agent_layout, device_layouts, assignments = _build_profile_layouts(
            profile_plan=profile_plan,
            manifest=manifest,
            shared=shared,
        )
    except Exception:
        _close_compact_memmaps(compact_signals)
        raise
    raw_passive_maxima = np.asarray(
        cache["passive_net_max_abs_by_agent"]
    )
    expected_agent_shape = (len(profile_requirements[0].targets),)
    if (
        raw_passive_maxima.dtype != np.float64
        or raw_passive_maxima.shape != expected_agent_shape
        or not np.isfinite(raw_passive_maxima).all()
        or np.any(raw_passive_maxima < 0.0)
    ):
        _close_compact_memmaps(compact_signals)
        raise ValueError(
            f"{cache_manifest_path} has invalid passive net-demand maxima."
        )
    passive_maxima = raw_passive_maxima.astype(np.float32)
    if not np.isfinite(passive_maxima).all():
        _close_compact_memmaps(compact_signals)
        raise ValueError(
            f"{cache_manifest_path} passive maxima must remain finite in float32."
        )
    passive_maxima.setflags(write=False)
    agent_group = profile_plan.group(AGENT_DATA_GROUP)
    tariff_source_maxima = np.maximum(
        maxima_by_group[AGENT_DATA_GROUP]["import_price"],
        maxima_by_group[AGENT_DATA_GROUP]["export_price"],
    )
    tariff_maxima = np.asarray(
        tariff_source_maxima[agent_group.source_rows], dtype=np.float32
    )
    tariff_maxima.setflags(write=False)
    data = (
        timeline,
        compact_signals,
        profile_plan,
        agent_layout,
        device_layouts,
        assignments,
        len(flat_devices),
    )
    return data, passive_maxima, tariff_maxima, dataset_identity


def load_cached_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_data: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
) -> ProfileCacheResult:
    """Load compact NPY data and its portable and local source identities.

    Cache hits trust the cheap local ``cache_key`` and reuse the stored source
    digest, so disk-mode startup does not scan every large CSV byte.
    """
    (
        flat_devices,
        requirements,
        dataset_root,
        shared,
        manifest,
    ) = _prepare_profile_loading(
        agent_configs=agent_configs,
        profile_data=profile_data,
        profile_requirements=profile_requirements,
    )
    cache_key = _profile_cache_key(
        dataset_root=dataset_root,
        manifest=manifest,
        profile_requirements=requirements,
        shared=shared,
    )
    cache_path = (
        dataset_root
        / PROFILE_CACHE_DIRECTORY
        / PROFILE_CACHE_FORMAT_VERSION
        / cache_key
    )
    cache_hit = cache_path.is_dir()
    if not cache_hit:
        source_data = load_profile_data(
            agent_configs=agent_configs,
            profile_data=profile_data,
            profile_requirements=requirements,
        )
        dataset_identity = _portable_dataset_identity(
            dataset_root=dataset_root,
            manifest=manifest,
            profile_requirements=requirements,
        )
        current_cache_key = _profile_cache_key(
            dataset_root=dataset_root,
            manifest=manifest,
            profile_requirements=requirements,
            shared=shared,
        )
        if current_cache_key != cache_key:
            raise RuntimeError(
                "Profile dataset changed while its persistent cache was being built."
            )
        _write_profile_cache(
            cache_path=cache_path,
            data=source_data,
            cache_key=cache_key,
            dataset_identity=dataset_identity,
        )
        del source_data

    data, passive_maxima, tariff_maxima, dataset_identity = _load_profile_cache(
        cache_path=cache_path,
        cache_key=cache_key,
        flat_devices=flat_devices,
        profile_requirements=requirements,
        manifest=manifest,
        shared=shared,
    )
    return {
        "data": data,
        "path": cache_path,
        "hit": cache_hit,
        "cache_key": cache_key,
        "dataset_root": dataset_root,
        "dataset_identity": dataset_identity,
        "manifest_step": manifest["time_step"],
        "passive_net_max_abs_by_agent": passive_maxima,
        "tariff_max_abs_by_agent": tariff_maxima,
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
