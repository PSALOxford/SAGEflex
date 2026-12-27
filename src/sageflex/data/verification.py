"""Verify profile packages and their content-bound certificates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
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
    MANIFEST_SCHEMA_VERSION,
)
from .profile_schema import ProfileRequirement, ProfileSchema
from .profile_source import _load_profile_csv, validate_manifest_group_schema

if TYPE_CHECKING:
    from sageflex.data.terminal import DataTerminalUI


CERTIFICATE_FILENAME = "verification.json"
CERTIFICATE_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class ProfileDataGroup:
    """CSV conventions and signals for one component."""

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
            "agent.csv",
            "agent_id",
            agent_spec.profile_schema,
        )
    }
    groups.update(
        {
            spec.profile_schema.group: ProfileDataGroup(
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


def _content_sha256(
    dataset_root: Path, manifest: DatasetManifest, manifest_bytes: bytes
) -> tuple[str, dict[str, str]]:
    files = {MANIFEST_FILENAME: dataset_root / MANIFEST_FILENAME}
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
        is_manifest = relative_name == MANIFEST_FILENAME
        size = len(manifest_bytes) if is_manifest else path.stat().st_size
        digest.update(size.to_bytes(8, "big"))
        with (BytesIO(manifest_bytes) if is_manifest else path.open("rb")) as stream:
            while chunk := stream.read(1024 * 1024):
                file_digest.update(chunk)
                digest.update(chunk)
        file_hashes[relative_name] = file_digest.hexdigest()
    return digest.hexdigest(), file_hashes


def _shell_command(arguments: list[str]) -> str:
    """Quote copyable CLI arguments for the user's platform."""
    return subprocess.list2cmdline(arguments) if os.name == "nt" else shlex.join(arguments)


def verify_data_package(
    dataset_path: str | Path,
    *,
    config: Any | None = None,
    interval_seconds: int | None = None,
    independent_segment_seconds: int | None = None,
    write_certificate: bool = True,
    print_fn: Callable[[str], None] = print,
    terminal_ui: DataTerminalUI | None = None,
) -> dict[str, Any]:
    """Validate all package groups and optionally write a passed certificate."""
    if terminal_ui is None and print_fn is print:
        from sageflex.data.terminal import DataTerminalUI

        terminal_ui = DataTerminalUI.for_current_terminal()
    if terminal_ui is not None:
        terminal_ui.show_header("Verify Profile Data")
        terminal_ui.section(
            1,
            "Inspect package",
            "Checking schemas, timelines, numerical bounds, and source capacity.",
        )
        print_fn = terminal_ui.print
    dataset_root = Path(dataset_path).expanduser().resolve()
    manifest_path = dataset_root / MANIFEST_FILENAME
    certificate_path = dataset_root / CERTIFICATE_FILENAME
    # A reusable pool may include built-in groups unused by this experiment.
    data_groups = _build_profile_data_groups()
    if config is not None:
        data_groups.update(_build_profile_data_groups(config))
    authored = manifest_path.exists()
    if authored:
        manifest_bytes = manifest_path.read_bytes()
    else:
        if interval_seconds is None:
            raise ValueError("Specify interval_seconds (--interval-seconds) for CSVs without manifest.json.")
        unknown_csvs = {path.name for path in dataset_root.glob("*.csv")} - {
            group.filename for group in data_groups.values()
        }
        if unknown_csvs:
            raise ValueError(
                f"No profile schema for {sorted(unknown_csvs)}. "
                "Supply the custom configuration or a manifest with the file mapping."
            )
        time_axis = {"column": "time_idx", "step": 1, "interval_seconds": interval_seconds}
        if independent_segment_seconds is not None:
            time_axis["independent_segment_seconds"] = independent_segment_seconds
        document = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "dataset_id": dataset_root.name,
            "time_axis": time_axis,
            "groups": {
                name: {
                    "file": group.filename,
                    "id_column": group.id_column,
                    "signals": {
                        signal.name: f"{signal.name}__{signal.unit}"
                        for signal in group.schema.signals
                    },
                }
                for name, group in data_groups.items()
                if (dataset_root / group.filename).is_file()
            },
        }
        manifest_bytes = (json.dumps(document, indent=2) + "\n").encode()
    manifest = load_profile_manifest(dataset_root, content=manifest_bytes)
    if interval_seconds is not None and interval_seconds != manifest["interval_seconds"]:
        raise ValueError("interval_seconds differs from manifest.json.")
    if (
        independent_segment_seconds is not None
        and independent_segment_seconds != manifest["independent_segment_seconds"]
    ):
        raise ValueError("independent_segment_seconds differs from manifest.json.")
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

    content_sha256, file_hashes = _content_sha256(dataset_root, manifest, manifest_bytes)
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
        if not authored:
            manifest_path.write_bytes(manifest_bytes)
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
    """Hash the experiment inputs once, including the time axis."""
    paths = [root / MANIFEST_FILENAME]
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
    verify_command = _shell_command([
        "sageflex", "verify-data", str(dataset_root), "--config", config_option,
    ])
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
