"""Load per-device-type CSV files without expanding shared source profiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias, TypedDict

import numpy as np
import pandas as pd


DEVICE_DATA_SCHEMA: dict[str, dict[str, str]] = {
    "battery": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
        "demand": "demand__kW",
        "solar": "solar__kW",
    },
    "heat_pump": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
        "demand": "demand__kW",
        "solar": "solar__kW",
        "outdoor_temp": "outdoor_temp__degC",
    },
    "gen": {
        "import_price": "import_price__GBP_per_kWh",
        "export_price": "export_price__GBP_per_kWh",
        "demand": "demand__kW",
        "solar": "solar__kW",
    },
}

DeviceAssignment: TypeAlias = dict[str, str | int | bool | Path]
CompactSignalData: TypeAlias = dict[str, dict[str, np.ndarray]]


class DeviceLayout(TypedDict):
    """Static mapping from configured devices to compact source profiles."""

    device_indices: np.ndarray
    source_indices: np.ndarray
    source_ids: tuple[str, ...]


def flatten_config_devices(
    agent_configs: list[dict[str, Any]],
) -> list[dict[str, str | int]]:
    """Return concrete devices in agent order, then local device order."""
    flat_devices: list[dict[str, str | int]] = []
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
                    f"agent_configs[{agent_index}].devices[{local_index}] must be a dict."
                )

            device_type = str(device_config.get("type", "")).strip()
            if device_type not in DEVICE_DATA_SCHEMA:
                raise ValueError(
                    f"agent_configs[{agent_index}].devices[{local_index}] has "
                    f"unsupported type {device_type!r}. Expected one of "
                    f"{tuple(DEVICE_DATA_SCHEMA)}."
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

            flat_devices.append(
                {
                    "global_index": len(flat_devices),
                    "agent_name": agent_name,
                    "device_name": device_name,
                    "device_type": device_type,
                }
            )

    return flat_devices


def _load_device_type_csv(
    *,
    path: Path,
    device_type: str,
    num_config_devices: int,
    shared: bool,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    list[str],
    tuple[str, ...],
    np.ndarray,
]:
    """Load one device type as unique source profiles.

    Returns:
        timeline: int64 array with shape ``(L,)``.
        signals: float32 arrays with shape ``(P, L)``.
        assigned_ids: one source ID for each of the ``N`` configured devices.
        source_ids: the ``P`` unique source IDs stored in ``signals``.
        source_indices: int32 array with shape ``(N,)`` mapping devices to ``P``.
    """
    if path.suffix.lower() != ".csv" or not path.is_file():
        raise FileNotFoundError(
            f"{device_type} data path must be an existing CSV file: {path}"
        )

    schema = DEVICE_DATA_SCHEMA[device_type]
    frame = pd.read_csv(path)
    required_columns = {"time_idx", "device_id", *schema.values()}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{device_type} dataset {path} is missing columns: {missing_columns}"
        )
    if frame.empty:
        raise ValueError(f"{device_type} dataset {path} contains no rows.")

    if frame["device_id"].isna().any():
        raise ValueError(f"{device_type} dataset {path} contains empty device_id values.")
    frame["device_id"] = frame["device_id"].astype(str).str.strip()
    if (frame["device_id"] == "").any():
        raise ValueError(f"{device_type} dataset {path} contains empty device_id values.")

    numeric_time = pd.to_numeric(frame["time_idx"], errors="coerce")
    if numeric_time.isna().any() or not np.isfinite(numeric_time.to_numpy()).all():
        raise ValueError(f"{device_type} dataset {path} has non-numeric time_idx values.")
    if not np.equal(numeric_time, np.floor(numeric_time)).all():
        raise ValueError(f"{device_type} dataset {path} requires integer time_idx values.")
    frame["time_idx"] = numeric_time.astype(np.int64)

    duplicate_rows = frame.duplicated(subset=["device_id", "time_idx"], keep=False)
    if duplicate_rows.any():
        duplicate = frame.loc[duplicate_rows, ["device_id", "time_idx"]].iloc[0]
        raise ValueError(
            f"{device_type} dataset {path} has duplicate rows for "
            f"device_id={duplicate['device_id']!r}, time_idx={int(duplicate['time_idx'])}."
        )

    value_columns = list(schema.values())
    try:
        frame[value_columns] = (
            frame[value_columns]
            .apply(pd.to_numeric, errors="raise")
            .astype(np.float32)
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{device_type} dataset {path} contains non-numeric signal values."
        ) from exc
    numeric_values = frame[value_columns].to_numpy(copy=False)
    if not np.isfinite(numeric_values).all():
        raise ValueError(
            f"{device_type} dataset {path} contains NaN or infinite signal values."
        )

    dataset_device_ids = sorted(frame["device_id"].unique().tolist())
    if shared:
        assigned_ids = [dataset_device_ids[0]] * num_config_devices
    else:
        if len(dataset_device_ids) < num_config_devices:
            raise ValueError(
                f"{device_type} config requires {num_config_devices} device IDs, "
                f"but dataset {path} contains {len(dataset_device_ids)}."
            )
        assigned_ids = dataset_device_ids[:num_config_devices]

    source_ids = tuple(dict.fromkeys(assigned_ids))
    source_id_to_index = {
        source_id: source_index
        for source_index, source_id in enumerate(source_ids)
    }
    source_indices = np.asarray(
        [source_id_to_index[source_id] for source_id in assigned_ids],
        dtype=np.int32,
    )
    selected_rows = frame[frame["device_id"].isin(source_ids)]
    groups = {
        str(device_id): rows.sort_values("time_idx")
        for device_id, rows in selected_rows.groupby("device_id", sort=False)
    }

    timeline: np.ndarray | None = None
    source_values: list[np.ndarray] = []
    for source_id in source_ids:
        rows = groups[source_id]
        source_timeline = rows["time_idx"].to_numpy(dtype=np.int64)
        if source_timeline.size == 0 or np.any(np.diff(source_timeline) != 1):
            raise ValueError(
                f"{device_type} dataset {path} device_id={source_id!r} must "
                "have a contiguous time_idx with step 1."
            )
        if timeline is None:
            timeline = source_timeline
        elif not np.array_equal(timeline, source_timeline):
            raise ValueError(
                f"{device_type} dataset {path} has different time_idx values "
                f"for device_id={source_id!r}."
            )
        # Each source matrix is (L, F) float32.
        source_values.append(rows[value_columns].to_numpy(dtype=np.float32))

    assert timeline is not None
    # Stacked values are (P, L, F); no configured-device broadcasting occurs.
    stacked_values = np.stack(source_values, axis=0)
    signals = {
        signal_name: np.ascontiguousarray(
            stacked_values[:, :, signal_index],
            dtype=np.float32,
        )
        for signal_index, signal_name in enumerate(schema)
    }
    return timeline, signals, assigned_ids, source_ids, source_indices


def load_device_data(
    *,
    agent_configs: list[dict[str, Any]],
    device_data: dict[str, dict[str, Any]],
) -> tuple[
    np.ndarray,
    CompactSignalData,
    dict[str, DeviceLayout],
    list[DeviceAssignment],
]:
    """Load configured CSVs into compact per-type source arrays.

    Returns:
        timeline: int64 array with shape ``(L,)``.
        signals: ``signals[type][name]`` arrays with shape ``(P_type, L)``.
        layouts: static configured-device to source-profile mappings.
        assignments: one source-ID mapping per configured device.
    """
    flat_devices = flatten_config_devices(agent_configs)
    if not flat_devices:
        raise ValueError("agent_configs must contain at least one concrete device.")
    if not isinstance(device_data, dict):
        raise TypeError("config.device_data must be a dict.")

    type_devices = {
        device_type: [
            device
            for device in flat_devices
            if device["device_type"] == device_type
        ]
        for device_type in DEVICE_DATA_SCHEMA
    }
    used_types = tuple(
        device_type for device_type, devices in type_devices.items() if devices
    )
    configured_types = set(device_data)
    if configured_types != set(used_types):
        missing_types = sorted(set(used_types) - configured_types)
        unused_types = sorted(configured_types - set(used_types))
        raise ValueError(
            "config.device_data must match the device types in agent_configs; "
            f"missing={missing_types}, unused={unused_types}."
        )

    compact_signals: CompactSignalData = {}
    device_layouts: dict[str, DeviceLayout] = {}
    assignments: list[DeviceAssignment] = []
    shared_timeline: np.ndarray | None = None

    for device_type in used_types:
        data_config = device_data[device_type]
        if not isinstance(data_config, dict):
            raise TypeError(f"config.device_data[{device_type!r}] must be a dict.")
        if set(data_config) != {"path", "shared"}:
            raise ValueError(
                f"config.device_data[{device_type!r}] must contain exactly "
                "'path' and 'shared'."
            )

        configured_path = data_config["path"]
        if not isinstance(configured_path, (str, Path)):
            raise TypeError(
                f"config.device_data[{device_type!r}]['path'] must be str or Path."
            )
        path = Path(configured_path)
        shared = data_config["shared"]
        if type(shared) is not bool:
            raise TypeError(
                f"config.device_data[{device_type!r}]['shared'] must be bool."
            )

        (
            timeline,
            type_signals,
            assigned_ids,
            source_ids,
            source_indices,
        ) = _load_device_type_csv(
            path=path,
            device_type=device_type,
            num_config_devices=len(type_devices[device_type]),
            shared=shared,
        )
        if shared_timeline is None:
            shared_timeline = timeline
        elif not np.array_equal(shared_timeline, timeline):
            raise ValueError(
                f"{device_type} dataset {path} does not share the same time_idx "
                "as the other configured device datasets."
            )

        devices = type_devices[device_type]
        device_indices = np.asarray(
            [int(device["global_index"]) for device in devices],
            dtype=np.int32,
        )
        compact_signals[device_type] = type_signals
        device_layouts[device_type] = {
            "device_indices": device_indices,
            "source_indices": source_indices,
            "source_ids": source_ids,
        }

        for device, source_id in zip(devices, assigned_ids, strict=True):
            assignments.append(
                {
                    **device,
                    "source_device_id": source_id,
                    "path": path,
                    "shared": shared,
                }
            )

    assert shared_timeline is not None
    assignments.sort(key=lambda assignment: int(assignment["global_index"]))
    return shared_timeline, compact_signals, device_layouts, assignments


def format_device_assignments(assignments: list[DeviceAssignment]) -> str:
    """Format the config-device to CSV-device mapping for startup logs."""
    lines: list[str] = []
    for device_type in DEVICE_DATA_SCHEMA:
        type_assignments = [
            assignment
            for assignment in assignments
            if assignment["device_type"] == device_type
        ]
        if not type_assignments:
            continue

        first = type_assignments[0]
        shared_suffix = " [shared]" if first["shared"] else ""
        lines.append(f"{device_type} data: {first['path']}{shared_suffix}")
        for assignment in type_assignments:
            lines.append(
                f"  {assignment['agent_name']}/{assignment['device_name']} "
                f"-> {assignment['source_device_id']}"
            )

    return "\n".join(lines)
