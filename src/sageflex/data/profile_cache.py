"""Persist validated compact profile arrays in the operating-system user cache."""

from __future__ import annotations

import errno
from copy import deepcopy
from dataclasses import asdict
from itertools import chain
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from platformdirs import user_cache_path

from .profile_manifest import (
    MANIFEST_FILENAME,
    DatasetManifest,
    require_episode_within_profile_segment,
    require_matching_profile_interval,
)
from .profile_schema import (
    ProfileRequirement,
    ResolvedProfilePlan,
    resolve_profile_plan,
)
from .profile_source import (
    AGENT_DATA_GROUP,
    CompactProfileData,
    LoadedProfileData,
    agent_net_demand_profile_extrema,
    build_data_assignments,
    load_resolved_profile_data,
    resolve_profile_loading,
)
from .scenario import DatasetIdentity
from .verification import profile_file_hashes, require_verified_data


PROFILE_CACHE_FORMAT_VERSION = "6"
PROFILE_CACHE_MANIFEST = "cache.json"


def prepare_profile_cache(config: Any) -> LoadedProfileCache:
    """Prepare compact profiles without constructing an environment or learner.

    ``config`` is a loaded experiment configuration for verified data. This host
    operation returns the same cache record used by the episode provider. It
    preserves device targets, scales and assignments; it does not fit training
    normalization. Source arrays have shape ``(P_group, L)`` and dtype float32.
    """
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.data.profile_manifest import resolve_config_data_path
    from sageflex.networks.profiles import build_network_profile_requirements

    environment = config.environment
    requirements = (
        *build_profile_requirements(
            config.agent_configs, environment.device_specs, environment.agent_spec
        ),
        *build_network_profile_requirements(config, environment),
    )
    assignments = deepcopy(config.profile_assignments)
    assignments["path"] = str(
        resolve_config_data_path(
            config.data_path,
            config_path=config.config_source_path,
        )
    )
    return load_cached_profile_data(
        agent_configs=config.agent_configs,
        profile_assignments=assignments,
        profile_requirements=requirements,
        episode_length=config.episode_length,
    )


def _portable_cache_request_sha256(
    profile_plan: ResolvedProfilePlan, assignment_seed: int
) -> str:
    """Identify the complete resolved request independently of host paths."""
    digest = hashlib.sha256(b"sageflex-portable-profile-cache-v1\0")
    digest.update(str(assignment_seed).encode())
    for group in profile_plan.groups:
        requirement = group.requirement
        header = dict(
            schema=asdict(requirement.schema),
            target_kind=requirement.target_kind,
            net_demand_signal=requirement.net_demand_signal,
            net_demand_sign=requirement.net_demand_sign,
            assignment_mode=group.assignment_mode,
            source_ids=group.source_ids,
        )
        for document in chain(
            (header,), (asdict(target) for target in requirement.targets)
        ):
            encoded = json.dumps(
                document, sort_keys=True, separators=(",", ":")
            ).encode()
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        digest.update(group.source_rows.astype("<i4").tobytes())
    return digest.hexdigest()


def export_profile_cache(config: Any, directory: str | Path) -> Path:
    """Export compact arrays for the same experiment request on another host.

    Creates a new directory with NPY arrays and a checksummed ``provenance.json``.
    Training normalization is not included. Install with ``install_profile_cache``;
    both hosts must have identical verified CSV bytes and target assignments.
    """
    cache = prepare_profile_cache(config)
    destination = Path(directory)
    destination.mkdir(parents=True)
    metadata = json.loads((cache["path"] / PROFILE_CACHE_MANIFEST).read_text())
    filenames = [PROFILE_CACHE_MANIFEST, metadata["timeline"]["file"]]
    filenames.extend(
        signal["file"]
        for group in metadata["groups"].values()
        for signal in group["signals"].values()
    )
    hashes = {}
    for filename in filenames:
        shutil.copyfile(cache["path"] / filename, destination / filename)
        with (destination / filename).open("rb") as stream:
            hashes[filename] = hashlib.file_digest(stream, "sha256").hexdigest()
    provenance = dict(
        format_version=PROFILE_CACHE_FORMAT_VERSION,
        dataset_identity=asdict(cache["dataset_identity"]),
        portable_request_sha256=_portable_cache_request_sha256(
            cache["profile_data"].profile_plan,
            config.profile_assignments["assignment_seed"],
        ),
        files=hashes,
    )
    (destination / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    _close_compact_memmaps(cache["profile_data"].signals)
    return destination


def install_profile_cache(config: Any, directory: str | Path) -> Path:
    """Install an exported cache for an identical request; never overwrite a cache.

    Source bytes, schema, assignment, scales and ownership must match. Array
    checksums are verified before the host-local cache key is substituted.
    The operation is host-only and raises on a mismatched bundle.
    """
    from sageflex.data.assignments import build_profile_requirements
    from sageflex.data.profile_manifest import resolve_config_data_path
    from sageflex.networks.profiles import build_network_profile_requirements

    bundle = Path(directory)
    provenance = json.loads((bundle / "provenance.json").read_text())
    environment = config.environment
    requirements = (
        *build_profile_requirements(
            config.agent_configs, environment.device_specs, environment.agent_spec
        ),
        *build_network_profile_requirements(config, environment),
    )
    assignments = deepcopy(config.profile_assignments)
    assignments["path"] = str(
        resolve_config_data_path(
            config.data_path, config_path=config.config_source_path
        )
    )
    request = resolve_profile_loading(
        agent_configs=config.agent_configs,
        profile_assignments=assignments,
        profile_requirements=requirements,
    )
    hashes = profile_file_hashes(request.dataset_root, request.manifest, requirements)
    identity = build_portable_dataset_identity(
        file_hashes=hashes,
        dataset_root=request.dataset_root,
        manifest=request.manifest,
        profile_requirements=requirements,
    )
    metadata = json.loads((bundle / PROFILE_CACHE_MANIFEST).read_text())
    plan = resolve_profile_plan(
        requirements,
        source_ids_by_group={
            name: tuple(group["source_ids"])
            for name, group in metadata["groups"].items()
        },
        assignment_by_group=request.assignment,
        assignment_seed=request.assignment_seed,
    )
    fingerprint = _portable_cache_request_sha256(
        plan,
        request.assignment_seed,
    )
    if (
        provenance["format_version"] != PROFILE_CACHE_FORMAT_VERSION
        or provenance["dataset_identity"] != asdict(identity)
        or provenance["portable_request_sha256"] != fingerprint
    ):
        raise ValueError(
            "The exported profile cache does not match this dataset and target assignment."
        )
    original_checksum = metadata.pop("checksum")
    if original_checksum != _cache_checksum(bundle, metadata):
        raise ValueError(f"Profile cache checksum mismatch: {bundle}")
    for filename, expected in provenance["files"].items():
        if Path(filename).name != filename or (bundle / filename).resolve().parent != bundle.resolve():
            raise ValueError(f"Profile cache file leaves the bundle: {filename}")
        with (bundle / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Profile cache checksum mismatch: {filename}")
    key = _profile_cache_key(
        file_hashes=hashes,
        dataset_root=request.dataset_root,
        profile_requirements=requirements,
        assignment=request.assignment,
        assignment_seed=request.assignment_seed,
    )
    destination = resolve_profile_cache_directory() / key
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".installing-", dir=destination.parent
    ) as temporary:
        staging = Path(temporary) / "cache"
        staging.mkdir()
        for filename in provenance["files"]:
            if filename != PROFILE_CACHE_MANIFEST:
                shutil.copyfile(bundle / filename, staging / filename)
        metadata["cache_key"] = key
        metadata["checksum"] = _cache_checksum(staging, metadata)
        (staging / PROFILE_CACHE_MANIFEST).write_text(
            json.dumps(metadata, indent=2) + "\n"
        )
        staging.rename(destination)
    return destination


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
    file_hashes: dict[str, str],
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
        file_digest = hashlib.sha256()
        with path.open("rb") as source_file:
            while chunk := source_file.read(1024 * 1024):
                digest.update(chunk)
                file_digest.update(chunk)
        if file_digest.hexdigest() != file_hashes[path.relative_to(dataset_root).as_posix()]:
            raise RuntimeError("Profile dataset changed while its cache was being built.")

    return DatasetIdentity(
        dataset_id=manifest["dataset_id"],
        content_sha256=digest.hexdigest(),
        portable=True,
    )


def _profile_cache_key(
    *,
    dataset_root: Path,
    profile_requirements: tuple[ProfileRequirement, ...],
    assignment: dict[str, str],
    assignment_seed: int,
    file_hashes: dict[str, str],
) -> str:
    """Identify source files and assignment choices that affect compact arrays."""
    required_groups = tuple(req.schema.group for req in profile_requirements)
    request = {
        "cache_format_version": PROFILE_CACHE_FORMAT_VERSION,
        "dataset_root": str(dataset_root.resolve()),
        "source_sha256": file_hashes,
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
    minimum, maximum = agent_net_demand_profile_extrema(
        profile_data.signals,
        profile_data.profile_plan,
        [(0, len(profile_data.timeline))],
    )
    maxima = np.maximum(np.abs(minimum), np.abs(maximum))
    maxima.setflags(write=False)
    return maxima


def _cache_checksum(directory: Path, metadata: dict[str, Any]) -> str:
    """Bind the cache header and the exact NPY files opened by the provider."""
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode())
    filenames = [metadata["timeline"]["file"]]
    for group in metadata["groups"].values():
        filenames.extend(signal["file"] for signal in group["signals"].values())
    for filename in sorted(filenames):
        path = directory / filename
        if path.resolve().parent != directory.resolve():
            raise ValueError(f"Profile cache file leaves the cache directory: {filename}")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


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
        metadata["checksum"] = _cache_checksum(temporary_path, metadata)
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
    num_devices: int,
    profile_requirements: tuple[ProfileRequirement, ...],
    manifest: DatasetManifest,
    assignment: dict[str, str],
    assignment_seed: int,
) -> tuple[LoadedProfileData, np.ndarray, np.ndarray, DatasetIdentity]:
    """Read the compact arrays written by `_write_profile_cache`."""
    cache = json.loads(
        (cache_path / PROFILE_CACHE_MANIFEST).read_text(encoding="utf-8")
    )
    checksum = cache.pop("checksum")
    if cache["cache_key"] != cache_path.name or checksum != _cache_checksum(cache_path, cache):
        raise ValueError(f"Profile cache checksum mismatch: {cache_path}")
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
            num_devices=num_devices,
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
    dt: float | None = None,
    verify: bool = False,
    config_path: Path | None = None,
) -> LoadedProfileCache:
    """Bind compact arrays to the actual input bytes, schema and assignments."""
    request = resolve_profile_loading(
        agent_configs=agent_configs,
        profile_assignments=profile_assignments,
        profile_requirements=profile_requirements,
    )
    if dt is not None:
        require_matching_profile_interval(request.manifest["interval_seconds"], dt)
    if episode_length is not None:
        require_episode_within_profile_segment(request.manifest, episode_length)
    if verify:
        hashes = require_verified_data(
            request.dataset_root, request.requirements,
            config_path=config_path, manifest=request.manifest,
        )
    else:
        hashes = profile_file_hashes(request.dataset_root, request.manifest, request.requirements)
    cache_key = _profile_cache_key(
        file_hashes=hashes,
        dataset_root=request.dataset_root,
        profile_requirements=request.requirements,
        assignment=request.assignment,
        assignment_seed=request.assignment_seed,
    )
    cache_path = resolve_profile_cache_directory() / cache_key
    cache_hit = cache_path.is_dir()
    if not cache_hit:
        source_data = load_resolved_profile_data(request)
        dataset_identity = build_portable_dataset_identity(
            file_hashes=hashes,
            dataset_root=request.dataset_root,
            manifest=request.manifest,
            profile_requirements=request.requirements,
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
        num_devices=request.num_devices,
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
