"""Verify profile packages and their content-bound certificates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import stat
import subprocess
from typing import TYPE_CHECKING, Any, Callable
from uuid import uuid4

import numpy as np

from .profile_manifest import (
    DatasetManifest,
    MANIFEST_FILENAME,
    load_profile_manifest,
    reject_duplicate_json_keys,
    require_exact_keys,
)
from .profile_schema import ProfileRequirement, ProfileSchema
from .profile_source import _load_profile_csv, validate_manifest_group_schema

if TYPE_CHECKING:
    from sageflex.data.terminal import DataTerminalUI


PLAN_FILENAME = "data-plan.json"
CERTIFICATE_FILENAME = "verification.json"
CERTIFICATE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class ProfileDataGroup:
    """One built-in reusable CSV group shown by the authoring command."""

    name: str
    owner: str
    filename: str
    id_column: str
    schema: ProfileSchema


def _build_profile_data_groups(config: Any | None = None) -> dict[str, ProfileDataGroup]:
    from sageflex.agents.agent import AGENT_SPEC
    from sageflex.devices import DEVICE_SPECS
    from sageflex.networks.profiles import (
        DISTRIBUTION_DEMAND_SCHEMA,
        TRANSMISSION_DEMAND_SCHEMA,
        build_network_profile_requirements,
    )


    if config is None:
        agent_spec = AGENT_SPEC
        device_specs = DEVICE_SPECS
        network_schemas = (
            DISTRIBUTION_DEMAND_SCHEMA,
            TRANSMISSION_DEMAND_SCHEMA,
        )
    else:
        environment_class = config.environment
        agent_spec, device_specs = (environment_class.agent_spec, environment_class.device_specs)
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


def _content_sha256(dataset_root: Path, manifest: DatasetManifest) -> tuple[str, dict[str, str]]:
    files = {MANIFEST_FILENAME: dataset_root / MANIFEST_FILENAME}
    plan_path = dataset_root / PLAN_FILENAME
    if plan_path.is_file():
        files[PLAN_FILENAME] = plan_path
    files.update(
        {
            path.relative_to(dataset_root).as_posix(): path
            for path in (group["path"] for group in manifest["groups"].values())
        }
    )
    file_hashes: dict[str, str] = {}
    digest = hashlib.sha256(b"sageflex-verified-profile-data-v1\0")
    for relative_name, path in sorted(files.items()):
        file_digest = hashlib.sha256()
        encoded_name = relative_name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(8, "big"))
        digest.update(encoded_name)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                file_digest.update(chunk)
                digest.update(chunk)
        file_hashes[relative_name] = file_digest.hexdigest()
    return digest.hexdigest(), file_hashes


def _positive_plan_int(value: Any, context: str) -> int:
    if type(value) is not int or value <= 0:
        raise TypeError(f"{context} must be a positive integer.")
    return value


def _validate_data_plan(
    plan_path: Path,
    *,
    manifest: DatasetManifest,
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
        from sageflex.data.terminal import DataTerminalUI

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

    content_sha256, file_hashes = _content_sha256(dataset_root, manifest)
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


def profile_file_hashes(
    root: Path, manifest: DatasetManifest, requirements: tuple[ProfileRequirement, ...]
) -> dict[str, str]:
    """Hash the experiment inputs once, including the time axis and data plan."""
    paths = [root / MANIFEST_FILENAME, root / PLAN_FILENAME]
    paths.extend(manifest["groups"][req.schema.group]["path"] for req in requirements)
    hashes = {}
    for path in dict.fromkeys(paths):
        with path.open("rb") as stream:
            hashes[path.relative_to(root).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def require_verified_data(
    dataset_path: str | Path,
    profile_requirements: tuple[ProfileRequirement, ...],
    *,
    config_path: str | Path | None = None,
    manifest: DatasetManifest | None = None,
) -> dict[str, str]:
    """Return the hashes of the requested inputs after checking the certificate."""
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
    if manifest is None:
        manifest = load_profile_manifest(dataset_root)
    file_hashes = profile_file_hashes(dataset_root, manifest, profile_requirements)
    if any(certificate["files"].get(name) != digest for name, digest in file_hashes.items()):
        raise ValueError(
            f"Profile data changed after verification: {dataset_root}. Run "
            f"`{verify_command}` again."
        )
    return file_hashes
