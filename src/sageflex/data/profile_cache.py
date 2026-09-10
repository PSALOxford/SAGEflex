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
    reject_duplicate_json_keys,
    require_exact_keys,
    require_episode_within_profile_segment,
)
from .profile_schema import (
    ProfileRequirement,
    ResolvedProfilePlan,
    require_non_empty_string,
    resolve_profile_plan,
)
from .profile_source import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    LoadedProfileData,
    build_profile_layouts,
    load_profile_data,
    resolve_profile_loading,
    validate_scaled_profile_maxima,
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
    timeline, signals, profile_plan, *_ = profile_data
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
            _passive_net_max_abs_by_agent(profile_data).tolist()
        ),
    }


def _passive_net_max_abs_by_agent(
    profile_data: LoadedProfileData,
) -> np.ndarray:
    """Validate and summarize demand-minus-solar once while building a cache."""
    timeline, signals, profile_plan, _, device_layouts, _, _ = profile_data
    agent_targets = profile_plan.group(AGENT_DATA_GROUP).requirement.targets
    maxima = np.zeros((len(agent_targets),), dtype=np.float32)  # float32 (A,)
    chunk_size = 65_536
    for start in range(0, int(timeline.shape[0]), chunk_size):
        end = min(start + chunk_size, int(timeline.shape[0]))
        # Temporary passive net demand is float32 (A, chunk_length).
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
    profile_data: LoadedProfileData,
    cache_key: str,
    dataset_identity: DatasetIdentity,
) -> None:
    """Atomically persist one validated compact profile-data result."""
    cache_root = cache_path.parent
    cache_root.mkdir(parents=True, exist_ok=True)
    metadata = _profile_cache_metadata(
        profile_data, cache_key, dataset_identity
    )
    timeline, signals, *_ = profile_data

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
    spec_dict = require_exact_keys(
        spec,
        {"file", "dtype", "shape"},
        f"{cache_path / PROFILE_CACHE_MANIFEST} array",
    )
    filename = require_non_empty_string(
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
    assignment: dict[str, str],
    assignment_seed: int,
) -> tuple[LoadedProfileData, np.ndarray, np.ndarray, DatasetIdentity]:
    """Open int64 ``(L,)`` time and mmap-backed float32 ``(P_group, L)`` leaves."""
    cache_manifest_path = cache_path / PROFILE_CACHE_MANIFEST
    try:
        cache_value = json.loads(
            cache_manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_json_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {cache_manifest_path}: {exc}") from exc
    cache = require_exact_keys(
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

    raw_identity = require_exact_keys(
        cache["dataset_identity"],
        {"dataset_id", "content_sha256", "portable"},
        f"{cache_manifest_path} dataset_identity",
    )
    dataset_id = require_non_empty_string(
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
            raw_group = require_exact_keys(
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
            assignment_by_group=assignment,
            assignment_seed=assignment_seed,
        )
        validate_scaled_profile_maxima(maxima_by_group, profile_plan)
        agent_layout, device_layouts, assignments = build_profile_layouts(
            profile_plan=profile_plan,
            manifest=manifest,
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
    profile_data = (
        timeline,
        compact_signals,
        profile_plan,
        agent_layout,
        device_layouts,
        assignments,
        len(flat_devices),
    )
    return profile_data, passive_maxima, tariff_maxima, dataset_identity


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
    (
        flat_devices,
        requirements,
        dataset_root,
        assignment,
        assignment_seed,
        manifest,
    ) = resolve_profile_loading(
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=profile_requirements,
    )
    if episode_length is not None:
        require_episode_within_profile_segment(manifest, episode_length)
    cache_key = _profile_cache_key(
        dataset_root=dataset_root,
        manifest=manifest,
        profile_requirements=requirements,
        assignment=assignment,
        assignment_seed=assignment_seed,
    )
    cache_path = resolve_profile_cache_directory() / cache_key
    cache_hit = cache_path.is_dir()
    if not cache_hit:
        source_data = load_profile_data(
            agent_configs=agent_configs,
            profile_assignments=profile_assignments,
            profile_requirements=requirements,
        )
        dataset_identity = build_portable_dataset_identity(
            dataset_root=dataset_root,
            manifest=manifest,
            profile_requirements=requirements,
        )
        current_cache_key = _profile_cache_key(
            dataset_root=dataset_root,
            manifest=manifest,
            profile_requirements=requirements,
            assignment=assignment,
            assignment_seed=assignment_seed,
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

    profile_data, passive_maxima, tariff_maxima, dataset_identity = (
        _load_profile_cache(
            cache_path=cache_path,
            cache_key=cache_key,
            flat_devices=flat_devices,
            profile_requirements=requirements,
            manifest=manifest,
            assignment=assignment,
            assignment_seed=assignment_seed,
        )
    )
    return {
        "profile_data": profile_data,
        "path": cache_path,
        "cache_hit": cache_hit,
        "cache_key": cache_key,
        "dataset_root": dataset_root,
        "dataset_identity": dataset_identity,
        "manifest_step": manifest["time_step"],
        "interval_seconds": manifest["interval_seconds"],
        "independent_segment_seconds": manifest["independent_segment_seconds"],
        "passive_net_max_abs_by_agent": passive_maxima,
        "tariff_max_abs_by_agent": tariff_maxima,
    }
