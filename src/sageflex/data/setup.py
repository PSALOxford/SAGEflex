"""Interactive authoring and content verification for profile packages."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import stat
import subprocess
from uuid import uuid4
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

from .profile_manifest import (
    MANIFEST_FILENAME,
    load_profile_manifest,
    reject_duplicate_json_keys,
    require_exact_keys,
    resolve_config_data_path,
)
from .profile_schema import ProfileRequirement, ProfileSchema
from .profile_source import _load_profile_csv, validate_manifest_group_schema

if TYPE_CHECKING:
    from sageflex.tools.data_terminal import DataTerminalUI


PLAN_FILENAME = "data-plan.json"
REALISTIC_DEFAULT_PROFILE_ROOT = (
    Path(__file__).parent / "envs" / "realistic_default_data"
)
CERTIFICATE_FILENAME = "verification.json"
CERTIFICATE_SCHEMA_VERSION = "1.0.0"


class DataSetupCancelled(RuntimeError):
    """Raised when a user cancels an interactive setup prompt."""


@dataclass(frozen=True, slots=True)
class ProfileDataGroup:
    """One built-in reusable CSV group shown by the authoring command."""

    name: str
    owner: str
    filename: str
    id_column: str
    schema: ProfileSchema


def _build_profile_data_groups(config: Any | None = None) -> dict[str, ProfileDataGroup]:
    from sageflex.envs.device_catalog import AGENT_SPEC, DEVICE_SPECS
    from sageflex.envs.networks.profiles import (
        DISTRIBUTION_DEMAND_SCHEMA,
        TRANSMISSION_DEMAND_SCHEMA,
        build_network_profile_requirements,
    )
    from sageflex.envs.tools.construction import (
        require_environment_class,
        resolve_environment_profile_specs,
    )

    if config is None:
        agent_spec = AGENT_SPEC
        device_specs = DEVICE_SPECS
        network_schemas = (
            DISTRIBUTION_DEMAND_SCHEMA,
            TRANSMISSION_DEMAND_SCHEMA,
        )
    else:
        environment_class = require_environment_class(config)
        agent_spec, device_specs = resolve_environment_profile_specs(
            config,
            environment_class,
        )
        network_schemas = tuple(
            requirement.schema
            for requirement in build_network_profile_requirements(
                config, environment_class
            )
        )

    groups = {
        "agent": ProfileDataGroup(
            "agent",
            "agent",
            "agent.csv",
            "agent_id",
            agent_spec.profile_schema,
        )
    }
    groups.update(
        {
            spec.profile_schema.group: ProfileDataGroup(
                spec.profile_schema.group,
                "device",
                f"{spec.profile_schema.group}.csv",
                "device_id",
                spec.profile_schema,
            )
            for spec in device_specs
            if spec.profile_schema is not None
        }
    )
    for schema in network_schemas:
        groups[schema.group] = ProfileDataGroup(
            schema.group,
            "network",
            f"{schema.group}.csv",
            "network_profile_id",
            schema,
        )
    return groups


def _read_answer(prompt: str, input_function: Callable[[str], str]) -> str:
    answer = input_function(f"{prompt}\n> ").strip()
    if answer.lower() == "esc" or "\x1b" in answer:
        raise DataSetupCancelled("Data setup cancelled; no package was created.")
    return answer


def _positive_integer(answer: str, label: str) -> int:
    try:
        value = int(answer)
    except ValueError as exc:
        raise ValueError(f"{label} must be a positive whole number.") from exc
    if value <= 0:
        raise ValueError(f"{label} must be a positive whole number.")
    return value


def _show_input_error(
    print_function: Callable[[str], None], error: Exception
) -> None:
    print_function(f"ERROR: {error}")


def _ask_positive_integer(
    prompt: str,
    label: str,
    *,
    example: int,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> int:
    prompt = f"{prompt}\nExample answer: {example}"
    while True:
        try:
            return _positive_integer(_read_answer(prompt, input_fn), label)
        except ValueError as exc:
            _show_input_error(print_fn, exc)


def _parse_menu_selection(answer: str, size: int) -> tuple[int, ...]:
    """Parse `1,3,5`, `1-5`, or `1--5` without hidden aliases."""
    selected: set[int] = set()
    for raw_part in answer.replace("--", "-").split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ValueError("Use selections such as 1,3 or 1-3.")
            start, end = (_positive_integer(value, "Menu index") for value in bounds)
            if end < start:
                raise ValueError("A menu range must increase from left to right.")
            selected.update(range(start, end + 1))
        else:
            selected.add(_positive_integer(part, "Menu index"))
    if not selected or min(selected) < 1 or max(selected) > size:
        raise ValueError(f"Choose one or more menu indices between 1 and {size}.")
    return tuple(sorted(selected))


def _parse_yes_no_answer(answer: str, *, default: bool) -> bool:
    normalised = answer.lower()
    if not normalised:
        return default
    if normalised in {"y", "yes"}:
        return True
    if normalised in {"n", "no"}:
        return False
    raise ValueError("Answer yes or no.")


def _ask_yes_no(
    prompt: str,
    *,
    default: bool,
    example: bool,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> bool:
    default_answer = "yes" if default else "no"
    example_answer = "yes" if example else "no"
    prompt = (
        f"{prompt}\n"
        f"Options: yes | no  (default: {default_answer})\n"
        f"Example answer: {example_answer}"
    )
    while True:
        try:
            return _parse_yes_no_answer(
                _read_answer(prompt, input_fn), default=default
            )
        except ValueError as exc:
            _show_input_error(print_fn, exc)


def _ask_menu(
    prompt: str,
    size: int,
    *,
    allow_none: bool,
    example: str,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> tuple[int, ...]:
    formats = "0 | one index | comma-separated indices | an inclusive range"
    if not allow_none:
        formats = "one index | comma-separated indices | an inclusive range"
    prompt = f"{prompt}\nAccepted formats: {formats}\nExample answer: {example}"
    while True:
        answer = _read_answer(prompt, input_fn)
        if allow_none and answer == "0":
            return ()
        try:
            return _parse_menu_selection(answer, size)
        except ValueError as exc:
            _show_input_error(print_fn, exc)


def _choose_profile_sources(
    names: tuple[str, ...],
    *,
    section: str,
    data_groups: dict[str, ProfileDataGroup],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, str]:
    if not names:
        return {}
    default_available = tuple(
        name for name in names if _default_group_available(data_groups[name])
    )
    custom_only = tuple(name for name in names if name not in default_available)
    if custom_only:
        print_fn(
            "No bundled default matches these custom schemas; user data is "
            f"required: {', '.join(custom_only)}"
        )
    if not default_available:
        return dict.fromkeys(names, "user")
    while True:
        answer = _read_answer(
            f"Use bundled default data for all selected {section}?\n"
            "Options: yes (all default) | no (all custom) | mix\n"
            "Example answer: mix",
            input_fn,
        ).lower()
        if answer in {"", "y", "yes", "n", "no", "mix"}:
            break
        _show_input_error(print_fn, ValueError("Answer yes, no, or mix."))
    if answer in {"", "y", "yes"}:
        return {
            name: "default" if name in default_available else "user"
            for name in names
        }
    if answer in {"n", "no"}:
        return dict.fromkeys(names, "user")
    selected_sources: dict[str, str] = {}
    for name in names:
        if name in custom_only:
            selected_sources[name] = "user"
            continue
        use_custom_data = _ask_yes_no(
            f"Provide your own data for {name}?",
            default=False,
            example=False,
            input_fn=input_fn,
            print_fn=print_fn,
        )
        selected_sources[name] = "user" if use_custom_data else "default"
    return selected_sources


def _default_group_available(group: ProfileDataGroup) -> bool:
    manifest = load_profile_manifest(REALISTIC_DEFAULT_PROFILE_ROOT)
    source_group = manifest["groups"].get(group.name)
    if source_group is None:
        return False
    expected = {
        signal.name: f"{signal.name}__{signal.unit}"
        for signal in group.schema.signals
    }
    if source_group["signals"] != expected:
        return False
    try:
        # Use the same source/float32 bounds as verify-data, not just column names.
        _load_profile_csv(
            group_name=group.name,
            group=source_group,
            time_column=manifest["time_column"],
            time_step=manifest["time_step"],
            num_targets=1,
            assignment_mode="shared",
            signals=group.schema.signals,
        )
    except ValueError:
        return False
    return True


def _ask_source_counts(
    custom_groups: tuple[str, ...],
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, int]:
    if not custom_groups:
        return {}
    menu = "\n".join(
        f"  {index}. {name}" for index, name in enumerate(custom_groups, start=1)
    )
    while True:
        answer = _read_answer(
            "How many unique trajectories will you prepare for each custom group?\n"
            f"{menu}\n"
            "Accepted formats: one number for every group | indexed counts\n"
            "Example answer: 100\n"
            "Example indexed answer: 1:100,2:50",
            input_fn,
        )
        try:
            if ":" not in answer:
                count = _positive_integer(answer, "Trajectory count")
                return dict.fromkeys(custom_groups, count)
            counts: dict[str, int] = {}
            for count_entry in answer.split(","):
                try:
                    raw_index, raw_count = count_entry.split(":", maxsplit=1)
                except ValueError as exc:
                    raise ValueError(
                        "Use indexed counts such as 1:100,2:50."
                    ) from exc
                index = _positive_integer(raw_index.strip(), "Group index")
                if index > len(custom_groups) or index in {
                    custom_groups.index(name) + 1 for name in counts
                }:
                    raise ValueError(
                        "Every indexed group must appear exactly once."
                    )
                counts[custom_groups[index - 1]] = _positive_integer(
                    raw_count.strip(), "Trajectory count"
                )
            if set(counts) != set(custom_groups):
                raise ValueError(
                    "Provide a trajectory count for every custom group."
                )
            return counts
        except ValueError as exc:
            _show_input_error(print_fn, exc)


def _choose_data_sources(
    data_groups: dict[str, ProfileDataGroup],
    *,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
) -> dict[str, str]:
    provide_custom = _ask_yes_no(
        "Do you want to provide any custom agent, device, or network data?\n"
        "Answer no to use all compatible bundled defaults and skip the "
        "detailed data menus.",
        default=False,
        example=False,
        input_fn=input_fn,
        print_fn=print_fn,
    )
    if not provide_custom:
        unavailable = tuple(
            name
            for name, group in data_groups.items()
            if not _default_group_available(group)
        )
        if unavailable:
            raise ValueError(
                "Bundled defaults do not match these configured profile schemas: "
                f"{', '.join(unavailable)}. Run init-data again, answer yes, and "
                "provide those groups."
            )
        print_fn("Using bundled defaults for: " + ", ".join(data_groups))
        return dict.fromkeys(data_groups, "default")

    agent_group = data_groups["agent"]
    if _default_group_available(agent_group):
        use_custom_agent_data = _ask_yes_no(
            "Provide your own agent-level price data?",
            default=False,
            example=False,
            input_fn=input_fn,
            print_fn=print_fn,
        )
    else:
        print_fn(
            "The configured custom agent schema has no matching bundled default; "
            "user data is required."
        )
        use_custom_agent_data = True
    selected_sources = {
        "agent": "user" if use_custom_agent_data else "default"
    }

    device_names = tuple(
        name for name, group in data_groups.items() if group.owner == "device"
    )
    if device_names:
        device_menu = "\n".join(
            f"  {index}. {name}"
            for index, name in enumerate(device_names, start=1)
        )
        selected_devices = tuple(
            device_names[index - 1]
            for index in _ask_menu(
                "Which data-backed devices may appear in future experiments?\n"
                f"  0. None\n{device_menu}",
                len(device_names),
                allow_none=True,
                example="1-3",
                input_fn=input_fn,
                print_fn=print_fn,
            )
        )
    else:
        print_fn("The configured device catalog has no external profile schemas.")
        selected_devices = ()
    selected_sources.update(
        _choose_profile_sources(
            selected_devices,
            section="device profiles",
            data_groups=data_groups,
            input_fn=input_fn,
            print_fn=print_fn,
        )
    )

    network_names = tuple(
        name for name, group in data_groups.items() if group.owner == "network"
    )
    if network_names:
        network_menu = "\n".join(
            f"  {index}. {name}"
            for index, name in enumerate(network_names, start=1)
        )
        selected_networks = tuple(
            network_names[index - 1]
            for index in _ask_menu(
                "Which network-owned fixed-demand profiles should be included?\n"
                f"  0. None\n{network_menu}",
                len(network_names),
                allow_none=True,
                example="1,2",
                input_fn=input_fn,
                print_fn=print_fn,
            )
        )
    else:
        selected_networks = ()
    selected_sources.update(
        _choose_profile_sources(
            selected_networks,
            section="network profiles",
            data_groups=data_groups,
            input_fn=input_fn,
            print_fn=print_fn,
        )
    )
    return selected_sources


def _manifest_group(group: ProfileDataGroup) -> dict[str, Any]:
    return {
        "file": group.filename,
        "id_column": group.id_column,
        "signals": {
            signal.name: f"{signal.name}__{signal.unit}"
            for signal in group.schema.signals
        },
    }


def _schema_document(schema: ProfileSchema) -> dict[str, Any]:
    return {
        "group": schema.group,
        "scale_parameter": schema.scale_parameter,
        "signals": [
            {
                "name": signal.name,
                "unit": signal.unit,
                "minimum": signal.minimum,
                "maximum": signal.maximum,
            }
            for signal in schema.signals
        ],
    }


def _write_user_template(path: Path, group: ProfileDataGroup) -> None:
    columns = [
        "time_idx",
        group.id_column,
        *(f"{signal.name}__{signal.unit}" for signal in group.schema.signals),
    ]
    with path.open("w", encoding="utf-8", newline="") as output:
        csv.writer(output).writerow(columns)


def _default_frame(
    group: ProfileDataGroup,
    *,
    interval_seconds: int,
    episode_steps: int,
    episode_count: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    manifest = load_profile_manifest(REALISTIC_DEFAULT_PROFILE_ROOT)
    source_group = manifest["groups"][group.name]
    source = pd.read_csv(source_group["path"], dtype={source_group["id_column"]: str})
    source_ids = sorted(source[source_group["id_column"]].unique())
    source_interval = manifest["interval_seconds"]
    independent_segment_seconds = manifest["independent_segment_seconds"]
    episode_seconds = episode_steps * interval_seconds
    if (
        independent_segment_seconds is not None
        and independent_segment_seconds % episode_seconds != 0
    ):
        segment_hours = independent_segment_seconds / 3600
        episode_hours = episode_seconds / 3600
        raise ValueError(
            f"Bundled {group.name} data contains independent "
            f"{segment_hours:g}-hour segments, so a {episode_hours:g}-hour "
            "episode would cross a source boundary. Choose an episode duration "
            f"that divides {segment_hours:g} hours or provide custom data."
        )
    requested_steps = episode_steps * episode_count
    output_rows: list[pd.DataFrame] = []
    unique_episode_count: int | None = None
    signal_columns = tuple(source_group["signals"].values())
    for source_id in source_ids:
        rows = source[source[source_group["id_column"]] == source_id].sort_values(
            manifest["time_column"]
        )
        values = rows[list(signal_columns)].to_numpy(dtype=np.float64)
        source_segment_seconds = (
            len(rows) * source_interval
            if independent_segment_seconds is None
            else independent_segment_seconds
        )
        source_steps_per_segment = source_segment_seconds // source_interval
        if len(rows) % source_steps_per_segment != 0:
            raise ValueError(
                f"Bundled {group.name} data does not contain complete "
                f"{source_segment_seconds / 3600:g}-hour source segments."
            )
        target_steps_per_segment = source_segment_seconds // interval_seconds
        segment_count = len(rows) // source_steps_per_segment
        available_episodes = int(
            segment_count * target_steps_per_segment // episode_steps
        )
        source_times = (
            np.arange(source_steps_per_segment, dtype=np.float64) * source_interval
        )
        source_times = np.append(source_times, source_segment_seconds)
        target_times = (
            np.arange(target_steps_per_segment, dtype=np.float64) * interval_seconds
        )
        segmented_values = values.reshape(
            segment_count,
            source_steps_per_segment,
            len(signal_columns),
        )
        resampled = np.concatenate(
            [
                np.column_stack(
                    [
                        np.interp(
                            target_times,
                            source_times,
                            np.append(column, column[-1]),
                        )
                        for column in segment.T
                    ]
                )
                for segment in segmented_values
            ],
            axis=0,
        )
        if available_episodes == 0:
            raise ValueError(
                f"Bundled {group.name} data is shorter than one requested episode."
            )
        if unique_episode_count is None:
            unique_episode_count = available_episodes
        elif available_episodes != unique_episode_count:
            raise ValueError(
                f"Bundled {group.name} source IDs have different durations."
            )
        unique_steps = available_episodes * episode_steps
        resampled = resampled[:unique_steps]
        repeats = math.ceil(requested_steps / unique_steps)
        prepared = np.tile(resampled, (repeats, 1))[:requested_steps]
        prepared_frame = pd.DataFrame(prepared, columns=signal_columns)
        prepared_frame.insert(0, group.id_column, source_id)
        prepared_frame.insert(0, "time_idx", np.arange(requested_steps))
        output_rows.append(prepared_frame)
    assert unique_episode_count is not None
    return pd.concat(output_rows, ignore_index=True), {
        "origin": "bundled_default",
        "source_count": len(source_ids),
        "unique_episode_count": unique_episode_count,
        "interpolated": interval_seconds != source_interval,
        "repeated": episode_count > unique_episode_count,
        "source_interval_seconds": source_interval,
    }


def _default_warnings(
    name: str,
    metadata: dict[str, Any],
    *,
    interval_minutes: int,
    episode_count: int,
) -> list[str]:
    warnings: list[str] = []
    if metadata["interpolated"]:
        warnings.append(
            f"{name}: bundled {metadata['source_interval_seconds'] / 60:g}-minute "
            f"data was linearly interpolated to {interval_minutes}-minute data."
        )
    if metadata["repeated"]:
        warnings.append(
            f"{name}: bundled data has only {metadata['unique_episode_count']} "
            f"unique episodes; {episode_count} were requested, so its prepared "
            "episode sequence was repeated. This can cause temporal leakage."
        )
    return warnings


def initialise_data_package(
    output_path: str | Path | None = None,
    *,
    config: Any | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    terminal_ui: DataTerminalUI | None = None,
) -> Path:
    """Run the English interactive setup and create one reusable package."""
    if terminal_ui is None and input_fn is input and print_fn is print:
        from sageflex.tools.data_terminal import DataTerminalUI

        terminal_ui = DataTerminalUI.for_current_terminal()
    if terminal_ui is not None:
        terminal_ui.show_header("Reusable Data Setup", cancellable=True)
        terminal_ui.section(
            1,
            "Package location",
            "Choose an empty directory for the reusable data package.",
        )
        input_fn = terminal_ui.input
        print_fn = terminal_ui.print
    else:
        print_fn("SAGEflex reusable data setup")
        print_fn(
            "Press Esc then Enter at any prompt to cancel before files are written."
        )
    configured_destination: Path | None = None
    if config is not None:
        configured_destination = resolve_config_data_path(
            config.data_path,
            config_path=getattr(config, "config_source_path", None),
        )
        if output_path is not None and resolve_config_data_path(
            output_path,
            config_path=getattr(config, "config_source_path", None),
        ) != configured_destination:
            raise ValueError(
                "output_path must match config.data_path when config is "
                f"used. Configured path: {configured_destination}. Change the "
                "config first so later training reads the initialized package."
            )
        output_path = configured_destination
        print_fn("Using config.data_path: " + str(configured_destination))
    if output_path is None:
        while True:
            candidate = _read_answer(
                "Which subpath below repository data/ should hold the package?\n"
                "Example answer: my-study",
                input_fn,
            )
            try:
                destination = resolve_config_data_path(
                    candidate,
                    config_path=None,
                )
            except (TypeError, ValueError) as exc:
                _show_input_error(print_fn, exc)
                continue
            if not destination.exists() or (
                destination.is_dir() and not any(destination.iterdir())
            ):
                break
            _show_input_error(
                print_fn,
                FileExistsError(
                    f"Data package directory is not empty: {destination}. "
                    "Choose a new directory."
                ),
            )
    else:
        destination = Path(output_path).expanduser().resolve()
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise FileExistsError(
            f"Data package directory is not empty: {destination}. "
            "Choose a new directory."
        )

    if terminal_ui is not None:
        terminal_ui.section(
            2,
            "Experiment timeline",
            "Define one regular timeline that can be reused across experiments.",
        )
    episode_hours = _ask_positive_integer(
        "How many hours are in one episode?",
        "Episode hours",
        example=24,
        input_fn=input_fn,
        print_fn=print_fn,
    )
    while True:
        interval_minutes = _ask_positive_integer(
            "What is your data time resolution in minutes?",
            "Time resolution",
            example=15,
            input_fn=input_fn,
            print_fn=print_fn,
        )
        if 60 * episode_hours % interval_minutes == 0:
            break
        _show_input_error(
            print_fn,
            ValueError(
                "Episode duration must contain a whole number of data intervals."
            ),
        )
    episode_count = _ask_positive_integer(
        "How many chronological episodes should this package contain?\n"
        "Default data is repeated sequentially if this exceeds its real duration.",
        "Episode count",
        example=30,
        input_fn=input_fn,
        print_fn=print_fn,
    )

    if terminal_ui is not None:
        terminal_ui.section(
            3,
            "Data sources",
            "Use bundled defaults directly or open the detailed custom-data menus.",
        )
    data_groups = _build_profile_data_groups(config)
    selected_sources = _choose_data_sources(
        data_groups,
        input_fn=input_fn,
        print_fn=print_fn,
    )
    if "default" in selected_sources.values():
        data_terms_path = REALISTIC_DEFAULT_PROFILE_ROOT / "DATA_LICENSES.md"
        print_fn(
            "Bundled profiles have source-specific data terms, including "
            f"non-commercial solar/weather data. See {data_terms_path}."
        )

    custom_groups = tuple(
        name
        for name, selected_source in selected_sources.items()
        if selected_source == "user"
    )
    custom_counts = _ask_source_counts(custom_groups, input_fn, print_fn)
    interval_seconds = interval_minutes * 60
    episode_steps = episode_hours * 60 // interval_minutes

    prepared: dict[str, tuple[pd.DataFrame | None, dict[str, Any]]] = {}
    warnings: list[str] = []
    for name, selected_source in selected_sources.items():
        group = data_groups[name]
        if selected_source == "user":
            prepared[name] = (
                None,
                {
                    "origin": "user",
                    "requested_source_count": custom_counts[name],
                    "required_steps_per_source": episode_steps * episode_count,
                },
            )
            continue
        frame, metadata = _default_frame(
            group,
            interval_seconds=interval_seconds,
            episode_steps=episode_steps,
            episode_count=episode_count,
        )
        prepared[name] = frame, metadata
        warnings.extend(
            _default_warnings(
                name,
                metadata,
                interval_minutes=interval_minutes,
                episode_count=episode_count,
            )
        )

    if warnings:
        if terminal_ui is not None:
            terminal_ui.warning(warnings)
        else:
            print_fn("\nWARNING: bundled defaults have limited scientific diversity.")
            for warning in warnings:
                print_fn(f"- {warning}")
        proceed = _ask_yes_no(
            "Continue with these explicit transformations?",
            default=False,
            example=True,
            input_fn=input_fn,
            print_fn=print_fn,
        )
        if not proceed:
            raise DataSetupCancelled("Data setup cancelled; no package was created.")

    if terminal_ui is not None:
        terminal_ui.section(
            4,
            "Create package",
            "Writing the exact manifest, plan, instructions, and CSV files.",
        )
    destination.mkdir(parents=True, exist_ok=True)
    time_axis = {
        "column": "time_idx",
        "step": 1,
        "interval_seconds": interval_seconds,
    }
    if "default" in selected_sources.values():
        source_manifest = load_profile_manifest(REALISTIC_DEFAULT_PROFILE_ROOT)
        source_segment_seconds = source_manifest["independent_segment_seconds"]
        if source_segment_seconds is not None:
            time_axis["independent_segment_seconds"] = source_segment_seconds
    manifest = {
        "schema_version": "0.3.0",
        "dataset_id": destination.name,
        "time_axis": time_axis,
        "groups": {
            name: _manifest_group(data_groups[name]) for name in selected_sources
        },
    }
    (destination / MANIFEST_FILENAME).write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    for name, (frame, _) in prepared.items():
        group = data_groups[name]
        path = destination / group.filename
        if frame is None:
            _write_user_template(path, group)
        else:
            frame.to_csv(path, index=False)

    plan = {
        "schema_version": "1.0.0",
        "episode_hours": episode_hours,
        "episode_steps": episode_steps,
        "episode_count": episode_count,
        "interval_minutes": interval_minutes,
        "groups": {name: metadata for name, (_, metadata) in prepared.items()},
        "warnings": warnings,
    }
    (destination / PLAN_FILENAME).write_text(
        json.dumps(plan, indent=2) + "\n",
        encoding="utf-8",
    )
    verification_args = ["sageflex", "verify-data", str(destination)]
    config_source_path = getattr(config, "config_source_path", None)
    if config_source_path is not None:
        verification_args.extend(["--config", str(config_source_path)])
    verification_command = _shell_command(verification_args)
    (destination / "README.md").write_text(
        _package_instructions(
            destination, manifest, plan, data_groups, verification_command,
        ),
        encoding="utf-8",
    )
    if terminal_ui is not None:
        terminal_ui.package_summary(destination, plan, verification_command)
    else:
        print_fn(f"\nCreated data package: {destination}")
        print_fn(f"Read: {destination / 'README.md'}")
        print_fn("Fill every custom CSV template, then run:")
        print_fn(f"  {verification_command}")
    return destination


def _package_instructions(
    destination: Path,
    manifest: dict[str, Any],
    plan: dict[str, Any],
    data_groups: dict[str, ProfileDataGroup],
    verification_command: str,
) -> str:
    lines = [
        f"# Data requirements for {destination.name}",
        "",
        "Keep every source ID chronological. Each ID must contain exactly one row ",
        "per `time_idx`, starting at 0 with no gaps. Do not split episodes into IDs.",
        "",
        f"- Resolution: {plan['interval_minutes']} minutes",
        f"- Rows per source ID: {plan['episode_steps'] * plan['episode_count']}",
        f"- Episode length: {plan['episode_steps']} rows",
        "",
        "## Files",
        "",
    ]
    for name in manifest["groups"]:
        group = data_groups[name]
        bounds = ", ".join(
            f"{signal.name} "
            f"[{signal.minimum if signal.minimum is not None else '-inf'}, "
            f"{signal.maximum if signal.maximum is not None else 'inf'}] {signal.unit}"
            for signal in group.schema.signals
        )
        lines.append(
            f"- `{group.filename}` ({group.owner}-owned): ID column "
            f"`{group.id_column}`; {bounds}."
        )
    lines.extend(
        [
            "",
            "## Verify and use",
            "",
            f"```console\n{verification_command}\n```",
            "",
            "After verification, put this package's subpath in top-level "
            "`data_path` and choose `shared`, `unique`, or "
            "`sample_with_replacement` independently "
            "for agents, "
            "device groups, and network groups. `assignment_seed` fixes replacement "
            "mapping for the complete run; it does not remap each episode.",
            "",
        ]
    )
    return "\n".join(lines)


def _content_sha256(dataset_root: Path) -> tuple[str, dict[str, str]]:
    manifest = load_profile_manifest(dataset_root)
    files = {MANIFEST_FILENAME: dataset_root / MANIFEST_FILENAME}
    plan_path = dataset_root / PLAN_FILENAME
    if plan_path.is_file():
        files[PLAN_FILENAME] = plan_path
    files.update(
        {
            str(path.relative_to(dataset_root)): path
            for path in (group["path"] for group in manifest["groups"].values())
        }
    )
    file_hashes: dict[str, str] = {}
    digest = hashlib.sha256(b"sageflex-verified-profile-data-v1\0")
    for relative_name, path in sorted(files.items()):
        content = path.read_bytes()
        file_hash = hashlib.sha256(content).hexdigest()
        file_hashes[relative_name] = file_hash
        encoded_name = relative_name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest(), file_hashes


def _positive_plan_int(value: Any, context: str) -> int:
    if type(value) is not int or value <= 0:
        raise TypeError(f"{context} must be a positive integer.")
    return value


def _validate_data_plan(
    plan_path: Path,
    *,
    manifest: dict[str, Any],
    timeline_size: int,
    group_reports: dict[str, Any],
) -> None:
    """Validate the exact provenance document emitted by ``init-data``."""
    try:
        plan_value = json.loads(
            plan_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {plan_path}: {exc}") from exc
    plan = require_exact_keys(
        plan_value,
        {
            "schema_version",
            "episode_hours",
            "episode_steps",
            "episode_count",
            "interval_minutes",
            "groups",
            "warnings",
        },
        str(plan_path),
    )
    if plan["schema_version"] != "1.0.0":
        raise ValueError(f"{plan_path} schema_version must be '1.0.0'.")
    episode_hours = _positive_plan_int(
        plan["episode_hours"], f"{plan_path} episode_hours"
    )
    episode_steps = _positive_plan_int(
        plan["episode_steps"], f"{plan_path} episode_steps"
    )
    episode_count = _positive_plan_int(
        plan["episode_count"], f"{plan_path} episode_count"
    )
    interval_minutes = _positive_plan_int(
        plan["interval_minutes"], f"{plan_path} interval_minutes"
    )
    if interval_minutes * 60 != manifest["interval_seconds"]:
        raise ValueError(f"{plan_path} resolution does not match manifest.json.")
    if episode_hours * 60 != episode_steps * interval_minutes:
        raise ValueError(f"{plan_path} episode duration is internally inconsistent.")
    if episode_steps * episode_count != timeline_size:
        raise ValueError(
            f"Package plan requires {episode_steps * episode_count} rows per "
            f"source, but CSV files contain {timeline_size}."
        )

    groups = plan["groups"]
    if not isinstance(groups, dict) or set(groups) != set(manifest["groups"]):
        raise ValueError(
            "data-plan.json groups must exactly match manifest.json groups."
        )
    expected_warnings: list[str] = []
    for name, group_value in groups.items():
        context = f"{plan_path} groups[{name!r}]"
        if not isinstance(group_value, dict):
            raise TypeError(f"{context} must be a dict.")
        origin = group_value.get("origin")
        if origin == "user":
            group = require_exact_keys(
                group_value,
                {"origin", "requested_source_count", "required_steps_per_source"},
                context,
            )
            requested = _positive_plan_int(
                group["requested_source_count"],
                f"{context}.requested_source_count",
            )
            required_steps = _positive_plan_int(
                group["required_steps_per_source"],
                f"{context}.required_steps_per_source",
            )
            if required_steps != timeline_size:
                raise ValueError(f"{context} row requirement is inconsistent.")
            if group_reports[name]["source_count"] < requested:
                raise ValueError(
                    f"Custom group {name!r} requires at least {requested} source "
                    f"IDs; found {group_reports[name]['source_count']}."
                )
            continue
        if origin != "bundled_default":
            raise ValueError(
                f"{context}.origin must be 'user' or 'bundled_default'."
            )
        group = require_exact_keys(
            group_value,
            {
                "origin",
                "source_count",
                "unique_episode_count",
                "interpolated",
                "repeated",
                "source_interval_seconds",
            },
            context,
        )
        source_count = _positive_plan_int(
            group["source_count"], f"{context}.source_count"
        )
        unique_episodes = _positive_plan_int(
            group["unique_episode_count"], f"{context}.unique_episode_count"
        )
        source_interval = _positive_plan_int(
            group["source_interval_seconds"],
            f"{context}.source_interval_seconds",
        )
        if source_count != group_reports[name]["source_count"]:
            raise ValueError(f"{context}.source_count does not match its CSV.")
        if (
            type(group["interpolated"]) is not bool
            or type(group["repeated"]) is not bool
        ):
            raise TypeError(f"{context} interpolation/repetition flags must be bool.")
        if group["interpolated"] != (source_interval != manifest["interval_seconds"]):
            raise ValueError(f"{context}.interpolated is inconsistent.")
        if group["repeated"] != (episode_count > unique_episodes):
            raise ValueError(f"{context}.repeated is inconsistent.")
        expected_warnings.extend(
            _default_warnings(
                name,
                group,
                interval_minutes=interval_minutes,
                episode_count=episode_count,
            )
        )

    warnings = plan["warnings"]
    if not isinstance(warnings, list) or any(
        not isinstance(warning, str) for warning in warnings
    ):
        raise TypeError(f"{plan_path} warnings must be a list of strings.")
    if warnings != expected_warnings:
        raise ValueError(f"{plan_path} warnings do not match its transformations.")


def _shell_command(arguments: list[str]) -> str:
    """Quote copyable CLI arguments for the user's platform."""
    return subprocess.list2cmdline(arguments) if os.name == "nt" else shlex.join(arguments)


def verify_data_package(
    dataset_path: str | Path,
    *,
    config: Any | None = None,
    write_certificate: bool = True,
    print_fn: Callable[[str], None] = print,
    terminal_ui: DataTerminalUI | None = None,
) -> dict[str, Any]:
    """Validate all package groups and optionally write a passed certificate."""
    if terminal_ui is None and print_fn is print:
        from sageflex.tools.data_terminal import DataTerminalUI

        terminal_ui = DataTerminalUI.for_current_terminal()
    if terminal_ui is not None:
        terminal_ui.show_header("Verify Profile Data", cancellable=False)
        terminal_ui.section(
            1,
            "Inspect package",
            "Checking schemas, timelines, numerical bounds, and source capacity.",
        )
        print_fn = terminal_ui.print
    dataset_root = Path(dataset_path).expanduser().resolve()
    plan_path = dataset_root / PLAN_FILENAME
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Profile data was not created by init-data: missing {plan_path}. "
            "Bundled source CSVs cannot be verified directly. Run "
            "`sageflex init-data --config <config.py>` first."
        )
    certificate_path = dataset_root / CERTIFICATE_FILENAME
    manifest = load_profile_manifest(dataset_root)
    # A reusable pool may include built-in groups unused by this experiment.
    data_groups = _build_profile_data_groups()
    if config is not None:
        data_groups.update(_build_profile_data_groups(config))
    unknown = sorted(set(manifest["groups"]) - set(data_groups))
    if unknown:
        raise ValueError(
            f"verify-data does not know schemas for manifest groups: {unknown}."
        )

    shared_timeline: np.ndarray | None = None
    group_reports: dict[str, Any] = {}
    for name, manifest_group in manifest["groups"].items():
        group = data_groups[name]
        validate_manifest_group_schema(manifest_group, group.schema)
        timeline, _, source_ids = _load_profile_csv(
            group_name=name,
            group=manifest_group,
            time_column=manifest["time_column"],
            time_step=manifest["time_step"],
            num_targets=1,
            assignment_mode="sample_with_replacement",
            signals=group.schema.signals,
        )
        if shared_timeline is None:
            shared_timeline = timeline
        elif not np.array_equal(shared_timeline, timeline):
            raise ValueError(
                f"Profile group {name!r} does not share the package timeline."
            )
        group_reports[name] = {
            "owner": group.owner,
            "source_count": len(source_ids),
            "schema": _schema_document(group.schema),
            "capacity": {
                "shared": "not_limited_by_source_count",
                "sample_with_replacement": "not_limited_by_source_count",
                "unique": len(source_ids),
            },
        }
    assert shared_timeline is not None

    _validate_data_plan(
        plan_path,
        manifest=manifest,
        timeline_size=int(shared_timeline.size),
        group_reports=group_reports,
    )

    content_sha256, file_hashes = _content_sha256(dataset_root)
    certificate_time_axis = {
        "step": manifest["time_step"],
        "interval_seconds": manifest["interval_seconds"],
        "num_steps": int(shared_timeline.size),
    }
    if manifest["independent_segment_seconds"] is not None:
        certificate_time_axis["independent_segment_seconds"] = manifest[
            "independent_segment_seconds"
        ]
    certificate = {
        "schema_version": CERTIFICATE_SCHEMA_VERSION,
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_id": manifest["dataset_id"],
        "content_sha256": content_sha256,
        "files": file_hashes,
        "time_axis": certificate_time_axis,
        "groups": group_reports,
    }
    if write_certificate:
        # Publish only a complete successful verification. A failed attempt must
        # not revoke another experiment's certificate; runtime still checks hashes.
        temporary_path = dataset_root / f".verification-{uuid4().hex}.tmp"
        output = temporary_path.open("x", encoding="utf-8")
        try:
            with output:
                output.write(json.dumps(certificate, indent=2, sort_keys=True) + "\n")
            if certificate_path.exists():
                temporary_path.chmod(stat.S_IMODE(certificate_path.stat().st_mode))
            temporary_path.replace(certificate_path)
        finally:
            temporary_path.unlink(missing_ok=True)
    if terminal_ui is not None and write_certificate:
        terminal_ui.verification_summary(dataset_root, certificate)
    else:
        print_fn(f"✓ VERIFICATION PASSED: {dataset_root}")
        print_fn(
            f"Timeline: {shared_timeline.size} steps at "
            f"{manifest['interval_seconds'] / 60:g} minutes"
        )
        for name, report in group_reports.items():
            print_fn(
                f"- {name} ({report['owner']}): "
                f"{report['source_count']} unique IDs; "
                "shared/sample_with_replacement are not limited by source count, "
                f"unique<={report['source_count']} targets"
            )
        if write_certificate:
            print_fn(f"Certificate: {certificate_path}")
    print_fn(
        "Scope: package contents and component schemas passed. "
        "Training also checks dt, episode duration, and assignment capacity."
    )
    return certificate


def require_verified_data(
    dataset_path: str | Path,
    profile_requirements: tuple[ProfileRequirement, ...],
    *,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Reject missing or stale certificates before runtime/JAX construction."""
    dataset_root = Path(dataset_path).expanduser().resolve()
    config_option = (
        "<config.py>" if config_path is None else str(Path(config_path).resolve())
    )
    init_command = _shell_command(["sageflex", "init-data", "--config", config_option])
    verify_command = _shell_command([
        "sageflex", "verify-data", str(dataset_root), "--config", config_option,
    ])
    plan_path = dataset_root / PLAN_FILENAME
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"No initialized profile package exists at {dataset_root}: missing "
            f"{PLAN_FILENAME}. Run `{init_command}` "
            f"and then `{verify_command}` before this experiment."
        )
    certificate_path = dataset_root / CERTIFICATE_FILENAME
    if not certificate_path.is_file():
        raise FileNotFoundError(
            f"Profile data has not been verified: {certificate_path}. Run "
            f"`{verify_command}` first."
        )
    certificate = json.loads(certificate_path.read_text(encoding="utf-8"))
    if (
        certificate.get("schema_version") != CERTIFICATE_SCHEMA_VERSION
        or certificate.get("status") != "passed"
    ):
        raise ValueError(
            f"Invalid data verification certificate: {certificate_path}."
        )
    certificate_groups = certificate.get("groups")
    if not isinstance(certificate_groups, dict):
        raise ValueError(
            f"Invalid data verification certificate groups: {certificate_path}."
        )
    for requirement in profile_requirements:
        group_name = requirement.schema.group
        group = certificate_groups.get(group_name)
        if not isinstance(group, dict):
            raise ValueError(
                f"Verification certificate is missing required group {group_name!r}."
            )
        if group.get("owner") != requirement.target_kind or group.get(
            "schema"
        ) != _schema_document(requirement.schema):
            raise ValueError(
                f"Verification certificate schema for {group_name!r} does not "
                "match the configured agent/device/network definition. Run "
                f"`{verify_command}` with the current config."
            )
    current_sha256, current_files = _content_sha256(dataset_root)
    if (
        certificate.get("content_sha256") != current_sha256
        or certificate.get("files") != current_files
    ):
        raise ValueError(
            f"Profile data changed after verification: {dataset_root}. Run "
            f"`{verify_command}` again."
        )
    return certificate
