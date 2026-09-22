"""Materialize compact profile arrays from validated profile CSV sources."""

from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
from typing import Any, TypeAlias, TypedDict

import numpy as np
import pandas as pd

from .profile_manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    ManifestGroup,
    load_profile_manifest,
    parse_profile_config,
)
from .profile_schema import (
    ProfileRequirement,
    ProfileSchema,
    ProfileSignal,
    ResolvedProfilePlan,
    require_non_empty_string,
    resolve_profile_plan,
    validate_profile_requirements,
)


AGENT_DATA_GROUP = "agent"

# Every compact leaf is a float32 array with shape (P_group, L).
CompactProfileData: TypeAlias = dict[str, dict[str, np.ndarray]]
DataAssignment: TypeAlias = dict[str, str | int | Path]
LoadedProfileData: TypeAlias = tuple[
    np.ndarray,  # int64 (L,) shared timeline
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


def flatten_config_devices(
    agent_configs: list[dict[str, Any]],
) -> list[dict[str, str | int]]:
    """Return all concrete devices in agent order, then local device order."""
    flat_devices: list[dict[str, str | int]] = []
    used_agent_names: set[str] = set()

    for agent_index, agent_config in enumerate(agent_configs):
        if not isinstance(agent_config, dict):
            raise TypeError(f"agent_configs[{agent_index}] must be a dict.")

        agent_name = require_non_empty_string(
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
            device_type = require_non_empty_string(
                device_config.get("type"), f"{context}.type"
            )
            device_name = require_non_empty_string(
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


def _load_profile_csv(
    *,
    group_name: str,
    group: ManifestGroup,
    time_column: str,
    time_step: int,
    num_targets: int,
    assignment_mode: str,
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
        column for column, count in Counter(header).items() if count > 1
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
        keep_default_na=False,  # IDs such as "NA" are literal strings.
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
    if assignment_mode == "shared":
        source_ids = (dataset_ids[0],)
    elif assignment_mode == "unique":
        if len(dataset_ids) < num_targets:
            raise ValueError(
                f"{group_name} config requires {num_targets} IDs, but dataset "
                f"{path} contains {len(dataset_ids)}."
            )
        source_ids = tuple(dataset_ids[:num_targets])
    else:
        source_ids = tuple(dataset_ids)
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


def validate_manifest_group_schema(
    group: ManifestGroup,
    schema: ProfileSchema,
) -> None:
    """Require manifest signal names and source units to match their component."""
    actual_signals = set(group["signals"])
    expected_signals = set(schema.signal_names)
    if actual_signals != expected_signals:
        missing = sorted(expected_signals - actual_signals)
        unknown = sorted(actual_signals - expected_signals)
        raise ValueError(
            f"Manifest group {schema.group!r} has invalid schema signals; "
            f"missing={missing}, unknown={unknown}."
        )
    invalid_units: dict[str, dict[str, str]] = {}
    for signal in schema.signals:
        actual_unit = group["signals"][signal.name].split("__", maxsplit=1)[1]
        if actual_unit != signal.unit:
            invalid_units[signal.name] = {
                "expected": signal.unit,
                "actual": actual_unit,
            }
    if invalid_units:
        raise ValueError(
            f"Manifest group {schema.group!r} has invalid source units: "
            f"{invalid_units}"
        )


def resolve_profile_loading(
    *,
    agent_configs: list[dict[str, Any]],
    profile_assignments: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
) -> tuple[
    list[dict[str, str | int]],
    tuple[ProfileRequirement, ...],
    Path,
    dict[str, str],
    int,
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
    dataset_root, assignment, assignment_seed = parse_profile_config(
        profile_assignments,
        profile_requirements,
    )
    manifest = load_profile_manifest(dataset_root)

    missing_groups = sorted(set(required_groups) - set(manifest["groups"]))
    if missing_groups:
        raise ValueError(
            f"{dataset_root / MANIFEST_FILENAME} is missing required groups: "
            f"{missing_groups}"
        )
    for requirement in profile_requirements:
        validate_manifest_group_schema(
            manifest["groups"][requirement.schema.group],
            requirement.schema,
        )

    return (
        flat_devices,
        profile_requirements,
        dataset_root,
        assignment,
        assignment_seed,
        manifest,
    )


def build_profile_layouts(
    *,
    profile_plan: ResolvedProfilePlan,
    manifest: DatasetManifest,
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
            "profile_group": AGENT_DATA_GROUP,
            "target_index": target.target_index,
            "agent_name": target.agent_name,
            "source_id": agent_plan.source_ids[
                int(agent_plan.source_rows[target_position])
            ],
            "path": agent_group["path"],
            "assignment_mode": agent_plan.assignment_mode,
        }
        for target_position, target in enumerate(agent_plan.requirement.targets)
    ]

    device_layouts: dict[str, DeviceLayout] = {}
    for group_plan in profile_plan.groups[1:]:
        group_name = group_plan.group
        group = manifest["groups"][group_name]
        if group_plan.requirement.target_kind == "network":
            assignments.extend(
                {
                    "target_kind": "network",
                    "profile_group": group_name,
                    "target_index": target.target_index,
                    "network_target_name": target.network_target_name or "",
                    "source_id": group_plan.source_ids[
                        int(group_plan.source_rows[target_position])
                    ],
                    "path": group["path"],
                    "assignment_mode": group_plan.assignment_mode,
                }
                for target_position, target in enumerate(
                    group_plan.requirement.targets
                )
            )
            continue
        if group_plan.requirement.target_kind != "device":
            raise ValueError(
                f"Profile group {group_name!r} must target devices or network loads."
            )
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
                "profile_group": group_name,
                "target_index": target.target_index,
                "agent_name": target.agent_name,
                "device_name": target.device_name,
                "device_type": group_name,
                "source_id": group_plan.source_ids[
                    int(group_plan.source_rows[target_position])
                ],
                "path": group["path"],
                "assignment_mode": group_plan.assignment_mode,
            }
            for target_position, target in enumerate(
                group_plan.requirement.targets
            )
        )

    return agent_layout, device_layouts, assignments


def load_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_assignments: dict[str, Any],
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
        assignment,
        assignment_seed,
        manifest,
    ) = resolve_profile_loading(
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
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
            assignment_mode=assignment[group_name],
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
        assignment_by_group=assignment,
        assignment_seed=assignment_seed,
    )
    validate_scaled_profile_values(compact_signals, profile_plan)
    agent_layout, device_layouts, assignments = build_profile_layouts(
        profile_plan=profile_plan,
        manifest=manifest,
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


def aggregate_agent_net_demand_profiles(
    signal_data: CompactProfileData,
    profile_plan: ResolvedProfilePlan,
    start: int,
    end: int,
) -> np.ndarray:
    """Sum declared, scaled device signals into float32 ``(A, end - start)`` kW."""
    num_agents = len(profile_plan.group(AGENT_DATA_GROUP).requirement.targets)
    net_demand = np.zeros((num_agents, end - start), dtype=np.float32)
    for group in profile_plan.groups:
        signal = group.requirement.net_demand_signal
        if signal is None:
            continue
        values = signal_data[group.group][signal][group.source_rows, start:end]
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = values * group.scales[:, None]
            np.add.at(
                net_demand,
                group.owner_indices,
                scaled * group.requirement.net_demand_sign,
            )
    return net_demand


def validate_scaled_profile_values(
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
    validate_scaled_profile_maxima(maxima, profile_plan)


def validate_scaled_profile_maxima(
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


def format_data_assignments(
    assignments: list[DataAssignment], *, max_targets: int | None = None,
) -> str:
    """Format static agent, device, and network source mappings."""
    lines: list[str] = []
    agent_assignments = [
        assignment
        for assignment in assignments
        if assignment["target_kind"] == AGENT_DATA_GROUP
    ]
    first_agent = agent_assignments[0]
    lines.append(
        f"agent data: {first_agent['path']} "
        f"[{first_agent['assignment_mode']}]"
    )
    for assignment in agent_assignments[:max_targets]:
        lines.append(
            f"  {assignment['agent_name']} -> {assignment['source_id']}"
        )
    if max_targets is not None and len(agent_assignments) > max_targets:
        lines.append(f"  ... {len(agent_assignments) - max_targets} more agent targets")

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
        lines.append(
            f"{group_name} data: {first['path']} "
            f"[{first['assignment_mode']}]"
        )
        for assignment in group_assignments[:max_targets]:
            lines.append(
                f"  {assignment['agent_name']}/{assignment['device_name']} "
                f"-> {assignment['source_id']}"
            )
        if max_targets is not None and len(group_assignments) > max_targets:
            lines.append(f"  ... {len(group_assignments) - max_targets} more device targets")

    network_group_order = dict.fromkeys(
        str(assignment["profile_group"])
        for assignment in assignments
        if assignment["target_kind"] == "network"
    )
    for group_name in network_group_order:
        network_assignments = [
            assignment
            for assignment in assignments
            if assignment.get("profile_group") == group_name
        ]
        first = network_assignments[0]
        lines.append(
            f"{group_name} data: {first['path']} "
            f"[{first['assignment_mode']}]"
        )
        for assignment in network_assignments[:max_targets]:
            lines.append(
                f"  {assignment['network_target_name']} -> "
                f"{assignment['source_id']}"
            )
        if max_targets is not None and len(network_assignments) > max_targets:
            lines.append(f"  ... {len(network_assignments) - max_targets} more network targets")

    return "\n".join(lines)
