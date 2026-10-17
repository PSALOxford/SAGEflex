"""Persist validated compact profile arrays in the operating-system user cache."""

from __future__ import annotations

import errno
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from platformdirs import user_cache_path

from .profile_manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    require_episode_within_profile_segment,
)
from .profile_schema import (
    ProfileRequirement,
    resolve_profile_plan,
)
from .profile_source import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    LoadedProfileData,
    aggregate_agent_net_demand_profiles,
    build_data_assignments,
    load_resolved_profile_data,
    resolve_profile_loading,
)
from .scenario import DatasetIdentity


PROFILE_CACHE_FORMAT_VERSION = "5"
PROFILE_CACHE_MANIFEST = "cache.json"


class LoadedProfileCache(TypedDict):
    """Persistent compact arrays and cache provenance for one load request."""

    profile_data: LoadedProfileData
    path: Path
    cache_hit: bool
    cache_key: str
    dataset_root: Path
    dataset_identity: DatasetIdentity
    manifest_step: int
    interval_seconds: int
    independent_segment_seconds: int | None
    passive_net_max_abs_by_agent: np.ndarray  # float32 (A,)
    tariff_max_abs_by_agent: np.ndarray  # float32 (A,)


def resolve_profile_cache_directory() -> Path:
    """Return the versioned cache root outside datasets and installed packages."""
    return (
        user_cache_path("sageflex", appauthor=False)
        / "profiles"
        / PROFILE_CACHE_FORMAT_VERSION
    )


def build_portable_dataset_identity(
    *,
    dataset_root: Path,
    manifest: DatasetManifest,
    profile_requirements: tuple[ProfileRequirement, ...],
) -> DatasetIdentity:
    """Hash source bytes without including their local paths or timestamps."""
    digest = hashlib.sha256()
    digest.update(b"sageflex-profile-dataset-v1\0")
    plan_path = dataset_root / "data-plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Profile data was not created by init-data: missing {plan_path}."
        )
    required_files = [
        ("manifest", dataset_root / MANIFEST_FILENAME),
        ("data-plan", plan_path),
    ]
    required_files.extend(
        (group_name, manifest["groups"][group_name]["path"])
        for group_name in sorted(
            requirement.schema.group for requirement in profile_requirements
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
    assignment: dict[str, str],
    assignment_seed: int,
) -> str:
    """Identify source files and assignment choices that affect compact arrays."""
    manifest_path = dataset_root / MANIFEST_FILENAME
    plan_path = dataset_root / "data-plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"Profile data was not created by init-data: missing {plan_path}."
        )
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
        "data_plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "source_files": source_files,
        "required_groups": required_groups,
        "profile_schemas": [
            {
                "group": requirement.schema.group,
                "target_kind": requirement.target_kind,
                "scale_parameter": requirement.schema.scale_parameter,
                "net_demand_signal": requirement.net_demand_signal,
                "net_demand_sign": requirement.net_demand_sign,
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
        "assignment": {
            group_name: assignment[group_name] for group_name in required_groups
        },
        "assignment_seed": assignment_seed,
    }
    encoded_request = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded_request).hexdigest()


def _profile_cache_metadata(
    profile_data: LoadedProfileData,
    cache_key: str,
    dataset_identity: DatasetIdentity,
) -> dict[str, Any]:
    """Describe one int64 ``(L,)`` timeline and float32 ``(P_group, L)`` leaves."""
    timeline = profile_data.timeline
    signals = profile_data.signals
    profile_plan = profile_data.profile_plan
    source_ids_by_group = {
        group.group: group.source_ids for group in profile_plan.groups
    }
    groups: dict[str, Any] = {}
    for group_index, (group_name, group_signals) in enumerate(signals.items()):
        signal_specs = {}
        for signal_index, (signal_name, values) in enumerate(group_signals.items()):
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
            _passive_net_max_abs_by_agent(profile_data).tolist()
        ),
    }


def _passive_net_max_abs_by_agent(
    profile_data: LoadedProfileData,
) -> np.ndarray:
    """Validate and summarize declared net-demand signals when building a cache."""
    timeline = profile_data.timeline
    signals = profile_data.signals
    profile_plan = profile_data.profile_plan
    agent_targets = profile_plan.group(AGENT_DATA_GROUP).requirement.targets
    maxima = np.zeros((len(agent_targets),), dtype=np.float32)  # float32 (A,)
    chunk_size = 65_536
    for start in range(0, int(timeline.shape[0]), chunk_size):
        end = min(start + chunk_size, int(timeline.shape[0]))
        aggregate = aggregate_agent_net_demand_profiles(
            signals,
            profile_plan,
            start,
            end,
        )
        invalid = np.argwhere(~np.isfinite(aggregate))
        if invalid.size:
            agent_index, local_time = (int(value) for value in invalid[0])
            raise ValueError(
                "Aggregated net-demand profiles must remain finite "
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
    profile_data: LoadedProfileData,
    cache_key: str,
    dataset_identity: DatasetIdentity,
) -> None:
    """Atomically persist one validated compact profile-data result."""
    cache_root = cache_path.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata = _profile_cache_metadata(profile_data, cache_key, dataset_identity)
    timeline = profile_data.timeline
    signals = profile_data.signals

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


def _close_compact_memmaps(signal_data: CompactProfileData) -> None:
    for group_signals in signal_data.values():
        for values in group_signals.values():
            if isinstance(values, np.memmap) and values._mmap is not None:
                values._mmap.close()


def _load_profile_cache(
    *,
    cache_path: Path,
    flat_devices: list[dict[str, str | int]],
    profile_requirements: tuple[ProfileRequirement, ...],
    manifest: DatasetManifest,
    assignment: dict[str, str],
    assignment_seed: int,
) -> tuple[LoadedProfileData, np.ndarray, np.ndarray, DatasetIdentity]:
    """Read the compact arrays written by `_write_profile_cache`."""
    cache = json.loads(
        (cache_path / PROFILE_CACHE_MANIFEST).read_text(encoding="utf-8")
    )
    dataset_identity = DatasetIdentity(**cache["dataset_identity"])
    timeline = np.load(cache_path / cache["timeline"]["file"], allow_pickle=False)
    timeline.setflags(write=False)
    compact_signals: CompactProfileData = {}
    source_ids_by_group: dict[str, tuple[str, ...]] = {}
    maxima_by_group: dict[str, dict[str, np.ndarray]] = {}
    try:
        for requirement in profile_requirements:
            group_name = requirement.schema.group
            group = cache["groups"][group_name]
            source_ids_by_group[group_name] = tuple(group["source_ids"])
            compact_signals[group_name] = {}
            maxima_by_group[group_name] = {}
            for signal_name in requirement.schema.signal_names:
                maxima = np.asarray(
                    group["max_abs_by_source"][signal_name], dtype=np.float32
                )
                maxima.setflags(write=False)
                maxima_by_group[group_name][signal_name] = maxima
                compact_signals[group_name][signal_name] = np.load(
                    cache_path / group["signals"][signal_name]["file"],
                    mmap_mode="r",
                    allow_pickle=False,
                )
        profile_plan = resolve_profile_plan(
            profile_requirements,
            source_ids_by_group=source_ids_by_group,
            assignment_by_group=assignment,
            assignment_seed=assignment_seed,
        )
        assignments = build_data_assignments(
            profile_plan=profile_plan, manifest=manifest
        )
        passive_maxima = np.asarray(
            cache["passive_net_max_abs_by_agent"], dtype=np.float32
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
        profile_data = LoadedProfileData(
            timeline=timeline,
            signals=compact_signals,
            profile_plan=profile_plan,
            assignments=assignments,
            num_devices=len(flat_devices),
        )
        return profile_data, passive_maxima, tariff_maxima, dataset_identity
    except Exception:
        _close_compact_memmaps(compact_signals)
        raise


def load_cached_profile_data(
    *,
    agent_configs: list[dict[str, Any]],
    profile_assignments: dict[str, Any],
    profile_requirements: tuple[ProfileRequirement, ...],
    episode_length: int | None = None,
) -> LoadedProfileCache:
    """Load compact NPY data and its portable and local source identities.

    Cache hits trust the cheap local ``cache_key`` and reuse the stored source
    digest, so disk-mode startup does not scan every large CSV byte.
    """
    request = resolve_profile_loading(
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=profile_requirements,
    )
    if episode_length is not None:
        require_episode_within_profile_segment(request.manifest, episode_length)
    cache_key = _profile_cache_key(
        dataset_root=request.dataset_root,
        manifest=request.manifest,
        profile_requirements=request.requirements,
        assignment=request.assignment,
        assignment_seed=request.assignment_seed,
    )
    cache_path = resolve_profile_cache_directory() / cache_key
    cache_hit = cache_path.is_dir()
    if not cache_hit:
        source_data = load_resolved_profile_data(request)
        dataset_identity = build_portable_dataset_identity(
            dataset_root=request.dataset_root,
            manifest=request.manifest,
            profile_requirements=request.requirements,
        )
        current_cache_key = _profile_cache_key(
            dataset_root=request.dataset_root,
            manifest=request.manifest,
            profile_requirements=request.requirements,
            assignment=request.assignment,
            assignment_seed=request.assignment_seed,
        )
        if current_cache_key != cache_key:
            raise RuntimeError(
                "Profile dataset changed while its persistent cache was being built."
            )
        _write_profile_cache(
            cache_path=cache_path,
            profile_data=source_data,
            cache_key=cache_key,
            dataset_identity=dataset_identity,
        )
        del source_data

    profile_data, passive_maxima, tariff_maxima, dataset_identity = _load_profile_cache(
        cache_path=cache_path,
        flat_devices=request.flat_devices,
        profile_requirements=request.requirements,
        manifest=request.manifest,
        assignment=request.assignment,
        assignment_seed=request.assignment_seed,
    )
    return {
        "profile_data": profile_data,
        "path": cache_path,
        "cache_hit": cache_hit,
        "cache_key": cache_key,
        "dataset_root": request.dataset_root,
        "dataset_identity": dataset_identity,
        "manifest_step": request.manifest["time_step"],
        "interval_seconds": request.manifest["interval_seconds"],
        "independent_segment_seconds": request.manifest["independent_segment_seconds"],
        "passive_net_max_abs_by_agent": passive_maxima,
        "tariff_max_abs_by_agent": tariff_maxima,
    }
