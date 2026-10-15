"""Versioned, local-first artifacts for reproducible SAGEflex runs.

This module is intentionally host-only.  It stores JSON provenance and opaque
algorithm bytes, but never imports a learner, rebuilds an environment, or
touches accelerator arrays.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, is_dataclass
from functools import lru_cache
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import platform
import re
import struct
import subprocess
import shutil
import sys
import tempfile
from typing import TYPE_CHECKING, Any, TypeVar, cast

from jsonschema import Draft202012Validator
import numpy as np

from sageflex.utils.local_imports import CONFIG_MODULE_NAME

if TYPE_CHECKING:
    from ..algorithms.api import EnvironmentMetadata, PolicyArtifact


type EpisodeId = int | str
T = TypeVar("T")

RUN_BUNDLE_VERSION = "1.0.0"
CHECKPOINT_FORMAT_VERSION = "1.0.0"
POLICY_FORMAT_VERSION = "1.0.0"
METRIC_SCHEMA_VERSION = "1.0.0"

_CHECKPOINT_MAGIC = b"SAGEFLEX-CHECKPOINT-V1\n"
_POLICY_MAGIC = b"SAGEFLEX-POLICY-V1\n"
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_GIT_COMMIT_PATTERN = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
_SCHEMA_DIR = Path(__file__).with_name("schemas")
_OPERATIONAL_CONFIG_FIELDS = {
    "checkpoint_interval_chunks",
    "max_resume_checkpoints",
    "evaluation_batch_size",
    "data_storage",
    "log_each_update",
    "run_name",
    "runs_directory",
    "tracking_mode",
    "tracking_entity",
    "tracking_project",
}

# Only numerical-runtime variables that can change compilation, device
# selection, or allocator measurements are retained. Arbitrary environment
# variables may contain secrets and are deliberately excluded.
NUMERICAL_RUNTIME_ENV_VARS = (
    "BLIS_NUM_THREADS",
    "CUBLAS_WORKSPACE_CONFIG",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_CACHE_DISABLE",
    "CUDA_DEVICE_ORDER",
    "CUDA_MODULE_LOADING",
    "JAX_COMPILATION_CACHE_DIR",
    "JAX_CHECK_TRACER_LEAKS",
    "JAX_DEFAULT_MATMUL_PRECISION",
    "JAX_DEFAULT_PRNG_IMPL",
    "JAX_DEBUG_INFS",
    "JAX_DEBUG_NANS",
    "JAX_DISABLE_JIT",
    "JAX_ENABLE_COMPILATION_CACHE",
    "JAX_ENABLE_X64",
    "JAX_OPTIMIZATION_LEVEL",
    "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS",
    "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES",
    "JAX_PLATFORM_NAME",
    "JAX_PLATFORMS",
    "JAX_RANDOM_SEED_OFFSET",
    "JAX_THREEFRY_GPU_KERNEL_LOWERING",
    "MKL_NUM_THREADS",
    "NVIDIA_TF32_OVERRIDE",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PF_NR_BLOCK_REG",
    "PF_NR_DAMPING",
    "PF_NR_GMRES_ATOL",
    "PF_NR_GMRES_MAXITER",
    "PF_NR_GMRES_RESTART",
    "PF_NR_GMRES_TOL",
    "PYTHONPATH",
    "SPINEAX_FACTOR_CACHE",
    "TF_GPU_ALLOCATOR",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "XLA_FLAGS",
    "XLA_PYTHON_CLIENT_ALLOCATOR",
    "XLA_PYTHON_CLIENT_MEM_FRACTION",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
)
# Reference measurements must not depend on an unrecorded external PJRT plugin
# or host dynamic-library search path.  Keep this contract beside the captured
# numerical variables so every benchmark surface can enforce the same boundary.
REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS = (
    "DYLD_FALLBACK_FRAMEWORK_PATH",
    "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "LD_AUDIT",
    "LD_DEBUG",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "PJRT_NAMES_AND_LIBRARY_PATHS",
)
REFERENCE_FORBIDDEN_RUNTIME_ENV_PREFIXES = (
    "DYLD_",
    "LD_",
)
REFERENCE_REPLAY_CLEAR_ENV_VARS = (
    *NUMERICAL_RUNTIME_ENV_VARS,
    *REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS,
)
# JAX may set this after process start; it changes log verbosity only, not
# compilation, device selection, allocation, or numerical results.
NON_NUMERICAL_RUNTIME_ENV_VARS = frozenset({"TF_CPP_MIN_LOG_LEVEL"})
REFERENCE_RUNTIME_ENV_PREFIXES = (
    "BLIS_",
    "CUBLAS_",
    "CUDA_",
    "CUDNN_",
    "HIP_",
    "JAX_",
    "MKL_",
    "NCCL_",
    "NUMEXPR_",
    "NVIDIA_",
    "OMP_",
    "OPENBLAS_",
    "PJRT_",
    "PF_",
    "ROCM_",
    "SPINEAX_",
    "TF_",
    "VECLIB_",
    "XLA_",
)
CORE_NUMERICAL_PACKAGES = (
    "flax",
    "grain",
    "jax",
    "jaxlib",
    "numpy",
    "optax",
    "sageflex",
)
ACCELERATOR_PACKAGES = {
    "gpu": (
        "jax-cuda12-pjrt",
        "jax-cuda12-plugin",
        "jax-cuda13-pjrt",
        "jax-cuda13-plugin",
        "spineax",
    ),
    "tpu": ("libtpu",),
}


def capture_numerical_environment(
    environment: Mapping[str, str],
) -> dict[str, Any]:
    """Capture allowed values and name-only evidence for excluded controls."""
    supported = set(NUMERICAL_RUNTIME_ENV_VARS)
    forbidden = {
        name
        for name in environment
        if name in REFERENCE_FORBIDDEN_RUNTIME_ENV_VARS
        or name.startswith(REFERENCE_FORBIDDEN_RUNTIME_ENV_PREFIXES)
    }
    return {
        "compile_environment": {
            name: environment[name]
            for name in NUMERICAL_RUNTIME_ENV_VARS
            if name in environment
        },
        "forbidden_environment_variables": sorted(forbidden),
        "uncaptured_numerical_environment_variables": sorted(
            name
            for name in environment
            if name not in supported
            and name not in forbidden
            and name not in NON_NUMERICAL_RUNTIME_ENV_VARS
            and name.startswith(REFERENCE_RUNTIME_ENV_PREFIXES)
        ),
    }


def canonical_json(value: Any) -> bytes:
    """Return the sole canonical JSON representation used for fingerprints."""
    try:
        text = json.dumps(
            value,
            allow_nan=False,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "Artifact values must be finite, directly JSON-serializable data."
        ) from error
    return text.encode("utf-8")


def fingerprint_json(value: Any) -> str:
    """Hash canonical JSON with SHA-256."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


def without_wall_times(document: Any) -> Any:
    """Exclude elapsed-time measurements from evaluation content identity."""
    if isinstance(document, dict):
        return {
            name: without_wall_times(field)
            for name, field in document.items()
            if name != "wall_time_seconds"
        }
    if isinstance(document, list):
        return [without_wall_times(field) for field in document]
    return document


def evaluation_report_fingerprint(report: Mapping[str, Any]) -> str:
    """Identify an immutable report, including its actual numerical execution.

    Version 1.0 reports were addressed by protocol alone. Version 1.1 also
    binds runtime provenance and results: normal floating-point differences
    produce separate evidence, while identical repetitions remain idempotent.
    """
    if report.get("schema_version") == "1.0.0":
        return fingerprint_json(report["protocol"])
    if report.get("schema_version") != "1.1.0":
        raise ValueError("Unsupported evaluation report schema_version.")
    content = {name: field for name, field in report.items() if name != "evaluation_id"}
    return fingerprint_json(without_wall_times(content))


def file_sha256(path: str | Path) -> str:
    """Hash a file without loading all of its bytes into memory."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Artifact file is unavailable: {file_path}")
    with file_path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_run_artifact(
    run_directory: str | Path,
    relative_path: str,
    *,
    label: str = "Run artifact",
) -> Path:
    """Resolve one canonical file path that must remain inside a run bundle."""
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError(f"{label} path must be non-empty text.")
    portable = PurePosixPath(relative_path)
    if (
        portable.is_absolute()
        or ".." in portable.parts
        or "\\" in relative_path
        or portable.as_posix() != relative_path
    ):
        raise ValueError(f"{label} must be a canonical path inside the run.")
    run_path = Path(run_directory).resolve()
    artifact_path = (run_path / Path(*portable.parts)).resolve()
    try:
        artifact_path.relative_to(run_path)
    except ValueError as error:
        raise ValueError(f"{label} resolves outside the run directory.") from error
    if not artifact_path.is_file():
        raise FileNotFoundError(f"{label} is unavailable: {artifact_path}")
    return artifact_path


def write_json_document(path: str | Path, document: Mapping[str, Any]) -> None:
    """Atomically write one finite canonical JSON object with a final newline."""
    if not isinstance(document, Mapping):
        raise TypeError("document must be a mapping.")
    payload = canonical_json(dict(document)) + b"\n"
    _atomic_write(Path(path), payload)


def fingerprint_environment_metadata(metadata: Any) -> str:
    """Fingerprint an explicit JSON description of public environment metadata."""
    return fingerprint_json(metadata)


def environment_metadata_document(metadata: EnvironmentMetadata) -> dict[str, Any]:
    """Convert the complete public environment contract to canonical JSON data."""
    def spec_document(spec: Any) -> dict[str, Any]:
        return {"shape": list(spec.shape), "dtype": np.dtype(spec.dtype).name}

    return {
        "environment_name": metadata.environment_name,
        "network_name": metadata.network_name,
        "agent_names": list(metadata.agent_names),
        "observation_specs": [
            spec_document(spec) for spec in metadata.observation_specs
        ],
        "action_specs": [spec_document(spec) for spec in metadata.action_specs],
        "global_observation_spec": spec_document(
            metadata.global_observation_spec
        ),
        "action_type": metadata.action_type,
        "action_cardinalities": [
            list(cardinalities) for cardinalities in metadata.action_cardinalities
        ],
        "agent_constraint_names": list(metadata.agent_constraint_names),
        "global_constraint_names": list(metadata.global_constraint_names),
    }


@dataclass(frozen=True, slots=True)
class NormalizationProvenance:
    """Training-only statistics and the source episodes used to fit them."""

    parameters: Mapping[str, Any]
    training_episode_ids: tuple[EpisodeId, ...]

    def __post_init__(self) -> None:
        _validate_episode_ids(self.training_episode_ids, "training_episode_ids")
        canonical_json(self.parameters)

    def to_document(self) -> dict[str, Any]:
        return {
            "parameters": dict(self.parameters),
            "training_episode_ids": list(self.training_episode_ids),
        }


@dataclass(frozen=True, slots=True)
class DatasetProvenance:
    """Portable dataset identity kept separate from the machine-local cache."""

    release_id: str
    content_digest: str
    portable: bool
    local_cache_key: str
    local_path: str
    split_episode_ids: Mapping[str, tuple[EpisodeId, ...]]

    def __post_init__(self) -> None:
        _require_text(self.release_id, "release_id")
        _require_sha256(self.content_digest, "content_digest")
        if type(self.portable) is not bool:
            raise TypeError("DatasetProvenance.portable must be a Boolean.")
        _require_text(self.local_cache_key, "local_cache_key")
        _require_text(self.local_path, "local_path")
        if "train" not in self.split_episode_ids:
            raise ValueError("split_episode_ids must contain the training split.")
        unknown = set(self.split_episode_ids) - {"train", "validation", "test"}
        if unknown:
            raise ValueError(f"Unknown dataset splits: {sorted(unknown)}")
        for split, episode_ids in self.split_episode_ids.items():
            _validate_episode_ids(episode_ids, f"split_episode_ids[{split!r}]")
        all_ids = [
            episode_id
            for episode_ids in self.split_episode_ids.values()
            for episode_id in episode_ids
        ]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Dataset split episode IDs must be disjoint.")

    def to_document(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "content_digest": self.content_digest,
            "portable": self.portable,
            "local_cache_key": self.local_cache_key,
            "local_path": self.local_path,
            "split_episode_ids": {
                split: list(episode_ids)
                for split, episode_ids in sorted(self.split_episode_ids.items())
            },
        }


@dataclass(frozen=True, slots=True)
class CallableProvenance:
    """Source identity for one custom callable."""

    name: str
    module: str | None
    qualified_name: str | None
    config_source_path: str | None
    source_sha256: str | None
    reconstructable: bool
    reason: str | None

    def __post_init__(self) -> None:
        _require_text(self.name, "CallableProvenance.name")
        if self.source_sha256 is not None:
            _require_sha256(self.source_sha256, "source_sha256")
        if self.reconstructable and self.reason is not None:
            raise ValueError("A reconstructable callable cannot have a failure reason.")
        if not self.reconstructable:
            _require_text(self.reason, "non-reconstructable callable reason")

    def to_document(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class SourceProvenance:
    """Full source provenance, with a portable package-content identity."""

    kind: str
    commit: str | None
    package_version: str | None
    package_digest: str | None
    dirty: bool
    tracked_patch_sha256: str | None
    callables: tuple[CallableProvenance, ...]
    reconstructable: bool
    non_reconstructable_reasons: tuple[str, ...]
    captured_files: Mapping[str, str] = field(default_factory=dict)
    package_tree_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"git_checkout", "installed_package"}:
            raise ValueError(
                "source kind must be 'git_checkout' or 'installed_package'."
            )
        if self.kind == "git_checkout":
            if (
                not isinstance(self.commit, str)
                or _GIT_COMMIT_PATTERN.fullmatch(self.commit) is None
            ):
                raise ValueError("Git source requires a full commit object ID.")
            if self.package_version is not None or self.package_digest is not None:
                raise ValueError("Git source cannot declare installed-package fields.")
        else:
            if self.commit is not None or self.dirty or self.tracked_patch_sha256:
                raise ValueError(
                    "Installed-package source cannot declare Git state."
                )
            _require_text(self.package_version, "package_version")
            _require_sha256(self.package_digest, "package_digest")
        if type(self.dirty) is not bool:
            raise TypeError("SourceProvenance.dirty must be a Boolean.")
        if self.tracked_patch_sha256 is not None:
            _require_sha256(self.tracked_patch_sha256, "tracked_patch_sha256")
        if self.reconstructable != all(
            callable_record.reconstructable
            for callable_record in self.callables
        ):
            raise ValueError(
                "SourceProvenance.reconstructable must match its callable records."
            )
        expected_reasons = tuple(
            callable_record.reason
            for callable_record in self.callables
            if callable_record.reason is not None
        )
        if self.non_reconstructable_reasons != expected_reasons:
            raise ValueError(
                "non_reconstructable_reasons must list callable failures in order."
            )
        for path, digest in self.captured_files.items():
            _validate_captured_path(path)
            _require_sha256(digest, f"captured file {path!r}")
        if self.package_tree_sha256 is not None:
            _require_sha256(self.package_tree_sha256, "package_tree_sha256")

    def to_document(self) -> dict[str, Any]:
        document = {
            "kind": self.kind,
            "commit": self.commit,
            "package_version": self.package_version,
            "package_digest": self.package_digest,
            "dirty": self.dirty,
            "tracked_patch_sha256": self.tracked_patch_sha256,
            "callables": [
                callable_record.to_document()
                for callable_record in self.callables
            ],
            "reconstructable": self.reconstructable,
            "non_reconstructable_reasons": list(
                self.non_reconstructable_reasons
            ),
            "captured_files": dict(self.captured_files),
        }
        if self.package_tree_sha256 is not None:
            document["package_tree_sha256"] = self.package_tree_sha256
        return document


@dataclass(frozen=True, slots=True)
class SeedRecord:
    """Independent random streams needed to interpret a run."""

    training: int
    training_episode_order: int
    evaluation_action: int
    evaluation_environment: int
    independent_run: int
    validation: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "training",
            "training_episode_order",
            "evaluation_action",
            "evaluation_environment",
            "independent_run",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"SeedRecord.{name} must be a non-negative integer.")
        if type(self.validation) is not tuple:
            raise TypeError("SeedRecord.validation must be a tuple of integers.")
        if any(type(seed) is not int or seed < 0 for seed in self.validation):
            raise ValueError(
                "SeedRecord.validation must contain non-negative integers."
            )
        if len(set(self.validation)) != len(self.validation):
            raise ValueError("SeedRecord.validation seeds must be unique.")

    def to_document(self) -> dict[str, Any]:
        document = asdict(self)
        document["validation"] = list(self.validation)
        return document


@dataclass(frozen=True, slots=True)
class RunIdentity:
    """Compatibility identity checked before checkpoint deserialization."""

    algorithm: str
    environment_fingerprint: str
    shape_fingerprint: str
    source_fingerprint: str
    dataset_fingerprint: str
    normalization_fingerprint: str
    config_fingerprint: str

    def __post_init__(self) -> None:
        _require_text(self.algorithm, "RunIdentity.algorithm")
        for name, value in asdict(self).items():
            if name != "algorithm":
                _require_sha256(value, f"RunIdentity.{name}")

    @property
    def fingerprint(self) -> str:
        return fingerprint_json(self.to_document())

    def to_document(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "RunIdentity":
        return cls(**dict(document))


def execution_source_fingerprint(source: Mapping[str, Any]) -> str:
    """Compare execution content, not Git history or installation location.

    Legacy bundles without a package-tree digest retain their exact-provenance
    identity. Their missing content evidence is not inferred or rewritten.
    """
    if "package_tree_sha256" not in source:
        return fingerprint_json(source)
    return fingerprint_json({
        "package_tree_sha256": source["package_tree_sha256"],
        "captured_files": source["captured_files"],
        "callables": [
            {key: record[key] for key in (
                "name", "module", "qualified_name", "source_sha256",
            )}
            for record in source["callables"]
        ],
    })


def build_run_identity(
    algorithm: str,
    environment: Mapping[str, Any],
    shapes: Mapping[str, Any],
    normalization: NormalizationProvenance,
    resolved_config: Mapping[str, Any],
    dataset: DatasetProvenance,
    source: SourceProvenance,
) -> RunIdentity:
    """Build the current compatibility identity without creating a run directory."""
    _require_text(algorithm, "algorithm")
    normalization_document = normalization.to_document()
    dataset_document = dataset.to_document()
    _validate_normalization_split(dataset_document, normalization_document)
    return RunIdentity(
        algorithm=algorithm,
        environment_fingerprint=fingerprint_json(environment),
        shape_fingerprint=fingerprint_json(shapes),
        source_fingerprint=execution_source_fingerprint(source.to_document()),
        dataset_fingerprint=fingerprint_json(
            _portable_dataset_document(dataset_document)
        ),
        normalization_fingerprint=fingerprint_json(normalization_document),
        config_fingerprint=fingerprint_json(
            _identity_config_document(resolved_config)
        ),
    )


def validate_run_bundle_core_documents(
    documents: Mapping[str, Mapping[str, Any]],
) -> RunIdentity:
    """Validate the four immutable core documents and reconstruct their identity."""
    expected_names = {
        "metadata.json",
        "resolved_config.json",
        "dataset.json",
        "source.json",
    }
    if set(documents) != expected_names:
        raise ValueError(
            "Run-bundle core document set is incomplete; "
            f"missing={sorted(expected_names - set(documents))}, "
            f"unknown={sorted(set(documents) - expected_names)}."
        )
    for file_name, document in documents.items():
        _validate_document(file_name, document)

    metadata = documents["metadata.json"]
    dataset = documents["dataset.json"]["dataset"]
    source = documents["source.json"]["source"]
    resolved_config = documents["resolved_config.json"]["config"]
    _validate_normalization_split(dataset, metadata["normalization"])
    stored_identity = RunIdentity.from_document(metadata["identity"])
    computed_identity = RunIdentity(
        algorithm=metadata["algorithm"],
        environment_fingerprint=fingerprint_json(metadata["environment"]),
        shape_fingerprint=fingerprint_json(metadata["shapes"]),
        source_fingerprint=execution_source_fingerprint(source),
        dataset_fingerprint=fingerprint_json(
            _portable_dataset_document(dataset)
        ),
        normalization_fingerprint=fingerprint_json(metadata["normalization"]),
        config_fingerprint=fingerprint_json(
            _identity_config_document(resolved_config)
        ),
    )
    _assert_compatible(stored_identity, computed_identity)
    return stored_identity


@dataclass(frozen=True, slots=True)
class RunBundle:
    """A validated version-1 run directory."""

    path: Path
    identity: RunIdentity

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        algorithm: str,
        environment: Mapping[str, Any],
        shapes: Mapping[str, Any],
        normalization: NormalizationProvenance,
        resolved_config: Mapping[str, Any],
        dataset: DatasetProvenance,
        source: SourceProvenance,
        seeds: SeedRecord,
        runtime: Mapping[str, Any],
        details: Mapping[str, Any],
        config_text: str | None = None,
        tracked_source_patch: bytes | None = None,
        local_sources: Mapping[str, bytes] | None = None,
    ) -> "RunBundle":
        """Publish a complete bundle directory with one atomic rename."""
        destination = Path(path)
        if destination.exists():
            raise FileExistsError(f"Run bundle already exists: {destination}")

        normalization_document = normalization.to_document()
        dataset_document = dataset.to_document()
        source_document = source.to_document()
        config_document = dict(resolved_config)
        identity = build_run_identity(
            algorithm,
            environment,
            shapes,
            normalization,
            resolved_config,
            dataset,
            source,
        )
        metadata_document = {
            "schema_version": RUN_BUNDLE_VERSION,
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
            "policy_format_version": POLICY_FORMAT_VERSION,
            "algorithm": algorithm,
            "identity": identity.to_document(),
            "environment": dict(environment),
            "shapes": dict(shapes),
            "normalization": normalization_document,
            "seeds": seeds.to_document(),
            "runtime": dict(runtime),
            "details": dict(details),
        }
        documents = {
            "metadata.json": metadata_document,
            "resolved_config.json": {
                "schema_version": RUN_BUNDLE_VERSION,
                "config": config_document,
            },
            "dataset.json": {
                "schema_version": RUN_BUNDLE_VERSION,
                "dataset": dataset_document,
            },
            "source.json": {
                "schema_version": RUN_BUNDLE_VERSION,
                "source": source_document,
            },
        }
        for file_name, document in documents.items():
            _validate_document(file_name, document)
        _validate_source_patch(source, tracked_source_patch)
        if config_text is not None and not isinstance(config_text, str):
            raise TypeError("config_text must be text or None.")
        source_files = dict(local_sources or {})
        _validate_captured_files(
            source,
            config_text=config_text,
            local_sources=source_files,
        )

        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
            )
        )
        try:
            for file_name, document in documents.items():
                _atomic_write(staging / file_name, canonical_json(document) + b"\n")
            if config_text is not None:
                _atomic_write(staging / "config.py", config_text.encode("utf-8"))
            if tracked_source_patch is not None:
                _atomic_write(staging / "source.patch", tracked_source_patch)
            for relative_path, source_bytes in source_files.items():
                _atomic_write(staging / relative_path, source_bytes)
            for directory in ("checkpoints", "policies", "figures"):
                (staging / directory).mkdir()
            os.replace(staging, destination)
            _fsync_directory(destination.parent)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return cls(path=destination, identity=identity)

    @classmethod
    def open(cls, path: str | Path) -> "RunBundle":
        """Validate schemas and all identity fingerprints in an existing bundle."""
        bundle_path = Path(path)
        documents = {
            name: _read_json(bundle_path / name)
            for name in (
                "metadata.json",
                "resolved_config.json",
                "dataset.json",
                "source.json",
            )
        }
        stored_identity = validate_run_bundle_core_documents(documents)
        _validate_stored_source_patch(
            bundle_path, documents["source.json"]["source"]
        )
        _validate_stored_captured_files(
            bundle_path, documents["source.json"]["source"]
        )
        return cls(path=bundle_path, identity=stored_identity)

    def update_details(self, details: Mapping[str, Any]) -> None:
        """Atomically merge runtime details without changing run identity."""
        validated_bundle = RunBundle.open(self.path)
        _assert_compatible(self.identity, validated_bundle.identity)
        metadata_path = self.path / "metadata.json"
        metadata = _read_json(metadata_path)
        merged_details = dict(metadata["details"])
        merged_details.update(details)
        metadata["details"] = merged_details
        _validate_document("metadata.json", metadata)
        _atomic_write(metadata_path, canonical_json(metadata) + b"\n")


@dataclass(frozen=True, slots=True)
class RunnerCounters:
    """Host runner progress stored outside opaque learner bytes."""

    update_count: int
    sample_count: int
    chunk_count: int
    schedules: Mapping[str, Any]

    def __post_init__(self) -> None:
        for name in ("update_count", "sample_count", "chunk_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"RunnerCounters.{name} must be non-negative.")
        canonical_json(self.schedules)

    def to_document(self) -> dict[str, Any]:
        return {
            "update_count": self.update_count,
            "sample_count": self.sample_count,
            "chunk_count": self.chunk_count,
            "schedules": dict(self.schedules),
        }


@dataclass(frozen=True, slots=True)
class EpisodeScheduleState:
    """Lossless host copy of ``data.scenario.EpisodeScheduleSnapshot``.

    ``order`` is a permutation of source block IDs, not a batch tensor.  These
    fields recreate Grain's schedule without serializing a Grain reader.
    """

    split: str
    order: tuple[int, ...]
    cursor: int
    repeat_count: int
    batch_size: int
    seed: int
    shuffle: bool
    repeat: bool

    def __post_init__(self) -> None:
        _require_text(self.split, "EpisodeScheduleState.split")
        if not self.order or any(
            type(value) is not int or value < 0 for value in self.order
        ):
            raise ValueError(
                "EpisodeScheduleState.order must contain non-negative integers."
            )
        if len(set(self.order)) != len(self.order):
            raise ValueError(
                "EpisodeScheduleState.order must not contain duplicates."
            )
        for name in ("cursor", "repeat_count", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(
                    f"EpisodeScheduleState.{name} must be non-negative."
                )
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError("EpisodeScheduleState.batch_size must be positive.")
        if type(self.shuffle) is not bool or type(self.repeat) is not bool:
            raise TypeError(
                "EpisodeScheduleState.shuffle and repeat must be Boolean."
            )
        if self.repeat and self.cursor >= len(self.order):
            raise ValueError("A repeating episode cursor must index order.")
        if not self.repeat and self.cursor > len(self.order):
            raise ValueError(
                "A finite episode cursor cannot exceed order length."
            )
        if not self.repeat and self.repeat_count != 0:
            raise ValueError("A finite episode schedule must have repeat_count=0.")

    @classmethod
    def from_snapshot(cls, snapshot: Any) -> "EpisodeScheduleState":
        """Copy all fields from the provider's host snapshot type."""
        from ..data.scenario import EpisodeScheduleSnapshot

        if type(snapshot) is not EpisodeScheduleSnapshot:
            raise TypeError(
                "snapshot must be data.scenario.EpisodeScheduleSnapshot."
            )
        return cls(**asdict(snapshot))

    def to_snapshot(self) -> Any:
        """Recreate the exact host snapshot accepted by the episode provider."""
        from ..data.scenario import EpisodeScheduleSnapshot

        return EpisodeScheduleSnapshot(**asdict(self))

    def to_document(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "order": list(self.order),
            "cursor": self.cursor,
            "repeat_count": self.repeat_count,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "repeat": self.repeat,
        }


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Opaque learner bytes plus every host-owned resume field."""

    identity: RunIdentity
    learner_bytes: bytes
    runner: RunnerCounters
    episode_schedule: EpisodeScheduleState
    normalization: NormalizationProvenance

    def __post_init__(self) -> None:
        if not isinstance(self.learner_bytes, bytes) or not self.learner_bytes:
            raise ValueError("Checkpoint learner_bytes must be non-empty bytes.")
        if (
            fingerprint_json(self.normalization.to_document())
            != self.identity.normalization_fingerprint
        ):
            raise ValueError(
                "Checkpoint normalization does not match its run identity."
            )


@dataclass(frozen=True, slots=True)
class RestoredCheckpoint:
    """Deserialized learner state with validated host resume fields."""

    learner_state: Any
    runner: RunnerCounters
    episode_schedule: EpisodeScheduleState
    normalization: NormalizationProvenance


def save_checkpoint(path: str | Path, checkpoint: CheckpointRecord) -> None:
    """Atomically publish one resumable checkpoint."""
    header = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "identity": checkpoint.identity.to_document(),
        "learner_sha256": hashlib.sha256(checkpoint.learner_bytes).hexdigest(),
        "runner": checkpoint.runner.to_document(),
        "episode_schedule": checkpoint.episode_schedule.to_document(),
        "normalization": checkpoint.normalization.to_document(),
    }
    _validate_schema("checkpoint-header-v1.schema.json", header)
    payload = _encode_frame(_CHECKPOINT_MAGIC, header, checkpoint.learner_bytes)
    _atomic_write(Path(path), payload)


def prune_resume_checkpoints(
    run_directory: Path, identity: RunIdentity, *, keep: int,
) -> None:
    """Remove older owned resume files without reading their large learner buffers."""
    checkpoints = []
    for path in (run_directory / "checkpoints").glob("resume_*.msgpack"):
        step = path.stem.removeprefix("resume_")
        if (
            not step.isdigit() or step != f"{int(step):08d}"
            or path.is_symlink() or not path.is_file()
        ):
            continue
        with path.open("rb") as stream:
            prefix = stream.read(len(_CHECKPOINT_MAGIC) + 8)
            if len(prefix) != len(_CHECKPOINT_MAGIC) + 8 or not prefix.startswith(_CHECKPOINT_MAGIC):
                continue
            header_size = struct.unpack(">Q", prefix[-8:])[0]
            if not 0 < header_size < os.fstat(stream.fileno()).st_size - len(prefix):
                continue
            try:
                header = json.loads(stream.read(header_size))
            except (ValueError, UnicodeError):
                continue
        if not isinstance(header, dict) or not isinstance(header.get("runner"), dict):
            continue
        if (
            header.get("format_version") == CHECKPOINT_FORMAT_VERSION
            and header.get("identity") == identity.to_document()
            and header["runner"].get("update_count") == int(step)
        ):
            checkpoints.append((int(step), path))
    checkpoints.sort()
    for _, path in checkpoints[:-keep]:
        path.unlink()


def load_checkpoint(
    path: str | Path,
    *,
    expected_identity: RunIdentity,
    deserialize_learner: Callable[[bytes], T],
) -> RestoredCheckpoint:
    """Check every compatibility field before invoking learner deserialization."""
    header, learner_bytes = _read_frame(Path(path), _CHECKPOINT_MAGIC)
    _validate_schema("checkpoint-header-v1.schema.json", header)
    if header.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format {header.get('format_version')!r}."
        )
    stored_identity = RunIdentity.from_document(header["identity"])
    _assert_compatible(expected_identity, stored_identity)
    if hashlib.sha256(learner_bytes).hexdigest() != header.get("learner_sha256"):
        raise ValueError("Checkpoint learner payload hash does not match its header.")

    normalization = NormalizationProvenance(
        parameters=header["normalization"]["parameters"],
        training_episode_ids=tuple(
            header["normalization"]["training_episode_ids"]
        ),
    )
    if (
        fingerprint_json(normalization.to_document())
        != stored_identity.normalization_fingerprint
    ):
        raise ValueError("Checkpoint normalization provenance is incompatible.")
    runner = RunnerCounters(**header["runner"])
    episode_schedule = EpisodeScheduleState(
        split=header["episode_schedule"]["split"],
        order=tuple(header["episode_schedule"]["order"]),
        cursor=header["episode_schedule"]["cursor"],
        repeat_count=header["episode_schedule"]["repeat_count"],
        batch_size=header["episode_schedule"]["batch_size"],
        seed=header["episode_schedule"]["seed"],
        shuffle=header["episode_schedule"]["shuffle"],
        repeat=header["episode_schedule"]["repeat"],
    )
    learner_state = deserialize_learner(learner_bytes)
    return RestoredCheckpoint(
        learner_state, runner, episode_schedule, normalization
    )


@dataclass(frozen=True, slots=True)
class InferencePolicyArtifact:
    """Policy artifact whose environment contract was verified on load."""

    policy: PolicyArtifact
    environment_metadata_fingerprint: str
    artifact_sha256: str

    def __post_init__(self) -> None:
        _require_sha256(
            self.environment_metadata_fingerprint,
            "environment_metadata_fingerprint",
        )
        _require_sha256(self.artifact_sha256, "artifact_sha256")


def save_policy_artifact(
    path: str | Path,
    artifact: PolicyArtifact,
    *,
    environment_metadata: Mapping[str, Any],
) -> None:
    """Atomically save inference bytes and a typed JSON policy configuration."""
    if not is_dataclass(artifact.policy_config) or isinstance(
        artifact.policy_config, type
    ):
        raise TypeError("PolicyArtifact.policy_config must be a dataclass instance.")
    policy_config_class = type(artifact.policy_config)
    header = {
        "format_version": POLICY_FORMAT_VERSION,
        "algorithm": artifact.algorithm,
        "environment_metadata_fingerprint": fingerprint_environment_metadata(
            environment_metadata
        ),
        "policy_config_type": (
            f"{policy_config_class.__module__}:"
            f"{policy_config_class.__qualname__}"
        ),
        "policy_config": asdict(artifact.policy_config),
        "payload_sha256": hashlib.sha256(artifact.parameter_bytes).hexdigest(),
    }
    _validate_schema("policy-header-v1.schema.json", header)
    _atomic_write(
        Path(path),
        _encode_frame(_POLICY_MAGIC, header, artifact.parameter_bytes),
    )


def load_policy_artifact(
    path: str | Path,
    *,
    expected_algorithm: str,
    expected_environment_metadata: Mapping[str, Any],
    decode_policy_config: Callable[[str, Mapping[str, Any]], Any],
) -> InferencePolicyArtifact:
    """Validate algorithm and environment before decoding algorithm config."""
    from ..algorithms.api import PolicyArtifact

    header, payload, artifact_sha256 = _read_frame_with_sha256(
        Path(path), _POLICY_MAGIC
    )
    _validate_schema("policy-header-v1.schema.json", header)
    if header.get("format_version") != POLICY_FORMAT_VERSION:
        raise ValueError(f"Unsupported policy format {header.get('format_version')!r}.")
    if header.get("algorithm") != expected_algorithm:
        raise ValueError(
            "Policy algorithm is incompatible: "
            f"expected {expected_algorithm!r}, found {header.get('algorithm')!r}."
        )
    expected_env_fingerprint = fingerprint_environment_metadata(
        expected_environment_metadata
    )
    stored_env_fingerprint = cast(
        str,
        header["environment_metadata_fingerprint"],
    )
    if stored_env_fingerprint != expected_env_fingerprint:
        raise ValueError("Policy environment metadata fingerprint is incompatible.")
    if hashlib.sha256(payload).hexdigest() != header.get("payload_sha256"):
        raise ValueError("Policy payload hash does not match its header.")

    policy_config = decode_policy_config(
        header["policy_config_type"], header["policy_config"]
    )
    artifact = PolicyArtifact(
        algorithm=header["algorithm"],
        parameter_bytes=payload,
        policy_config=policy_config,
    )
    return InferencePolicyArtifact(
        artifact,
        stored_env_fingerprint,
        artifact_sha256,
    )


@dataclass(frozen=True, slots=True)
class MetricRecord:
    """One common train/evaluation metrics line."""

    kind: str
    split: str
    step: int
    sample_count: int
    seed: int
    episode_ids: tuple[EpisodeId, ...]
    metrics: Mapping[str, float]
    wall_time_seconds: float
    evaluation_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"train", "evaluation"}:
            raise ValueError("MetricRecord.kind must be 'train' or 'evaluation'.")
        if self.split not in {"train", "validation", "test"}:
            raise ValueError("MetricRecord.split is not a public data split.")
        for name in ("step", "sample_count", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"MetricRecord.{name} must be non-negative.")
        _validate_episode_ids(self.episode_ids, "MetricRecord.episode_ids")
        if not self.metrics:
            raise ValueError("MetricRecord.metrics must be non-empty.")
        for name, value in self.metrics.items():
            _require_text(name, "metric name")
            if type(value) not in {int, float} or not _finite(value):
                raise ValueError(f"Metric {name!r} must be a finite real number.")
        if type(self.wall_time_seconds) not in {int, float} or not _finite(
            self.wall_time_seconds
        ) or self.wall_time_seconds < 0:
            raise ValueError("wall_time_seconds must be finite and non-negative.")
        if self.kind == "train" and self.evaluation_id is not None:
            raise ValueError("Training metric records cannot have an evaluation_id.")
        if self.kind == "evaluation" and self.split == "test":
            _require_sha256(self.evaluation_id, "test evaluation_id")
        elif self.evaluation_id is not None:
            _require_sha256(self.evaluation_id, "evaluation_id")

    def to_document(self) -> dict[str, Any]:
        return {
            "schema_version": METRIC_SCHEMA_VERSION,
            "kind": self.kind,
            "split": self.split,
            "step": self.step,
            "sample_count": self.sample_count,
            "seed": self.seed,
            "episode_ids": list(self.episode_ids),
            "metrics": dict(self.metrics),
            "wall_time_seconds": self.wall_time_seconds,
            "evaluation_id": self.evaluation_id,
        }

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> "MetricRecord":
        values = dict(document)
        values.pop("schema_version")
        values["episode_ids"] = tuple(values["episode_ids"])
        return cls(**values)


def append_metric(path: str | Path, record: MetricRecord) -> None:
    """Append and fsync one record, discarding a previous truncated tail."""
    metric_path = Path(path)
    document = record.to_document()
    _validate_schema("metric-record-v1.schema.json", document)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "r+b" if metric_path.exists() else "w+b"
    with metric_path.open(mode) as stream:
        complete_length, last_line = _jsonl_append_position(stream)
        if last_line:
            _parse_complete_metric_lines(last_line + b"\n")
        stream.truncate(complete_length)
        stream.seek(complete_length)
        stream.write(canonical_json(document) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_metrics(path: str | Path) -> tuple[MetricRecord, ...]:
    """Read complete records; a non-newline-terminated final fragment is ignored."""
    metric_path = Path(path)
    if not metric_path.exists():
        raise FileNotFoundError(metric_path)
    return tuple(_parse_complete_metric_lines(metric_path.read_bytes()))


def truncate_metrics(path: str | Path, *, max_step: int) -> None:
    """Atomically discard metric records newer than a resumed checkpoint."""
    if type(max_step) is not int or max_step < 0:
        raise ValueError("max_step must be a non-negative integer.")
    metric_path = Path(path)
    records = read_metrics(metric_path)
    if any(
        later.step < earlier.step
        for earlier, later in zip(records, records[1:], strict=False)
    ):
        raise ValueError("Metric record steps must be non-decreasing.")
    retained = tuple(record for record in records if record.step <= max_step)
    payload = b"".join(
        canonical_json(record.to_document()) + b"\n" for record in retained
    )
    _atomic_write(metric_path, payload)


def replace_evaluation_metrics(
    path: str | Path,
    records: tuple[MetricRecord, ...],
) -> None:
    """Atomically replace evaluation rows for the same split, step, and seeds."""
    if not records or any(record.kind != "evaluation" for record in records):
        raise ValueError("records must contain evaluation metrics only.")
    splits = {record.split for record in records}
    steps = {record.step for record in records}
    evaluation_ids = {record.evaluation_id for record in records}
    if len(splits) != 1 or len(steps) != 1 or len(evaluation_ids) != 1:
        raise ValueError(
            "Replacement records must share one split, step, and evaluation ID."
        )
    split = records[0].split
    step = records[0].step
    evaluation_id = records[0].evaluation_id
    seeds = {record.seed for record in records}
    metric_path = Path(path)
    existing = read_metrics(metric_path) if metric_path.exists() else ()
    retained = tuple(
        record
        for record in existing
        if not (
            record.kind == "evaluation"
            and record.split == split
            and record.step == step
            and record.evaluation_id == evaluation_id
            and record.seed in seeds
        )
    )
    payload = b"".join(
        canonical_json(record.to_document()) + b"\n"
        for record in (*retained, *records)
    )
    _atomic_write(metric_path, payload)


def capture_callable_provenance(
    name: str,
    value: Callable[..., Any],
    *,
    repository: str | Path,
    config_path: str | Path | None = None,
) -> CallableProvenance:
    """Describe whether one callable can be reconstructed from Git plus patch."""
    git_root = _find_git_root(Path(repository))
    source_root = (
        git_root
        if git_root is not None
        else Path(__file__).resolve().parents[1].parent
    )
    record, _ = _capture_callable_provenance(
        name,
        value,
        repository=source_root,
        config_path=config_path,
        require_git_tracking=git_root is not None,
    )
    return record


def _capture_callable_provenance(
    name: str,
    value: Callable[..., Any],
    *,
    repository: str | Path,
    config_path: str | Path | None,
    require_git_tracking: bool,
) -> tuple[CallableProvenance, tuple[str, bytes] | None]:
    """Return provenance and one selectively captured config-local module."""
    _require_text(name, "callable provenance name")
    repository_path = Path(repository).resolve()
    module = getattr(value, "__module__", None)
    qualified_name = getattr(value, "__qualname__", None)
    resolved_config_path = (
        None if config_path is None else Path(config_path).resolve()
    )
    source_file: str | None = None
    source: str | None = None
    if (
        inspect.isclass(value)
        and module is not None
        and qualified_name is not None
        and resolved_config_path is not None
    ):
        recovered = _config_local_definition_source(
            module,
            qualified_name,
            config_path=resolved_config_path,
        )
        if recovered is not None:
            source_file, source = recovered
    if source_file is None or source is None:
        try:
            source_file = inspect.getsourcefile(value)
            source = inspect.getsource(value)
        except (OSError, TypeError):
            source_file = None
            source = None

    reason: str | None = None
    relative_source: str | None = None
    captured_source: tuple[str, bytes] | None = None
    if not callable(value):
        reason = "object is not callable"
    elif module is None or qualified_name is None:
        reason = "callable has no stable module and qualified name"
    elif "<lambda>" in qualified_name:
        reason = "lambda callables have no importable qualified name"
    elif "<locals>" in qualified_name:
        reason = "local or closure callables have no importable qualified name"
    elif inspect.isfunction(value) and value.__closure__:
        reason = "closure state is not represented by source text"
    elif source_file is None or source is None:
        reason = "callable source text is unavailable"
    else:
        config_source_path = Path(source_file).resolve()
        if config_source_path == resolved_config_path:
            relative_source = "config.py"
        elif (
            resolved_config_path is not None
            and _is_relative_to(config_source_path, resolved_config_path.parent)
            and module != "sageflex"
            and not module.startswith("sageflex.")
        ):
            captured_path = _captured_module_path(module, config_source_path)
            if captured_path is None:
                reason = (
                    "config-local callable source has no importable Python "
                    "module path"
                )
            else:
                source_bytes = config_source_path.read_bytes()
                relative_source = captured_path
                captured_source = (captured_path, source_bytes)
        else:
            try:
                repository_relative = config_source_path.relative_to(repository_path)
            except ValueError:
                captured_path = _captured_module_path(module, config_source_path)
                config_directory = (
                    resolved_config_path.parent
                    if resolved_config_path is not None
                    else None
                )
                if (
                    captured_path is not None
                    and config_directory is not None
                    and _is_relative_to(config_source_path, config_directory)
                ):
                    source_bytes = config_source_path.read_bytes()
                    relative_source = captured_path
                    captured_source = (captured_path, source_bytes)
                else:
                    reason = "callable source is outside the recorded repository"
            else:
                relative_source = repository_relative.as_posix()
                if require_git_tracking:
                    if not _git_tracks(repository_path, config_source_path):
                        captured_path = _captured_module_path(module, config_source_path)
                        if captured_path is None:
                            reason = (
                                "untracked callable source has no importable "
                                "Python module path"
                            )
                        elif module == "sageflex" or module.startswith("sageflex."):
                            reason = (
                                "untracked sageflex package modules cannot be "
                                "reconstructed from local_source"
                            )
                        else:
                            source_bytes = config_source_path.read_bytes()
                            relative_source = captured_path
                            captured_source = (captured_path, source_bytes)
                elif not relative_source.startswith("sageflex/"):
                    captured_path = _captured_module_path(module, config_source_path)
                    config_directory = (
                        resolved_config_path.parent
                        if resolved_config_path is not None
                        else None
                    )
                    if (
                        captured_path is not None
                        and config_directory is not None
                        and _is_relative_to(config_source_path, config_directory)
                    ):
                        source_bytes = config_source_path.read_bytes()
                        relative_source = captured_path
                        captured_source = (captured_path, source_bytes)
                    else:
                        reason = "callable source is outside the installed package"

    return CallableProvenance(
        name=name,
        module=module,
        qualified_name=qualified_name,
        config_source_path=relative_source,
        source_sha256=(
            hashlib.sha256(source.encode("utf-8")).hexdigest()
            if source is not None
            else None
        ),
        reconstructable=reason is None,
        reason=reason,
    ), captured_source


def _config_local_definition_source(
    module: str,
    qualified_name: str,
    *,
    config_path: Path,
) -> tuple[str, str] | None:
    """Recover a class definition after isolated config-module cleanup."""
    if module == CONFIG_MODULE_NAME:
        config_source_path = config_path
    else:
        bundled_source = config_path.parent / "local_source"
        local_source = (
            bundled_source if bundled_source.is_dir() else config_path.parent
        )
        config_source_path = _module_source_path(module, local_source=local_source)
    if config_source_path is None or not _is_relative_to(
        config_source_path, config_path.parent
    ):
        return None

    source_text = config_source_path.read_text(encoding="utf-8")
    tree = ast.parse(source_text, filename=str(config_source_path))
    body: list[ast.stmt] = tree.body
    definition: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for part in qualified_name.split("."):
        definition = next(
            (
                node
                for node in body
                if isinstance(
                    node,
                    (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
                )
                and node.name == part
            ),
            None,
        )
        if definition is None:
            return None
        body = definition.body
    if definition is None:
        return None

    start_line = min(
        (
            decorator.lineno
            for decorator in definition.decorator_list
        ),
        default=definition.lineno,
    )
    end_line = definition.end_lineno
    if end_line is None:
        return None
    source_lines = source_text.splitlines(keepends=True)
    return str(config_source_path), "".join(source_lines[start_line - 1 : end_line])


def capture_source_provenance(
    repository: str | Path,
    callables: Mapping[str, Callable[..., Any]],
    *,
    config_path: str | Path | None = None,
) -> tuple[SourceProvenance, bytes | None, dict[str, bytes]]:
    """Capture one exact Git checkout or installed package."""
    git_root = _tracked_package_git_root(Path(repository))
    package_root = Path(__file__).resolve().parents[1]
    package_tree_sha256 = _package_tree_digest(package_root)
    if git_root is None:
        source_root = package_root.parent
        kind = "installed_package"
        commit = None
        package_version = importlib.metadata.version("sageflex")
        package_digest = package_tree_sha256
        patch = b""
        status = b""
    else:
        source_root = git_root
        kind = "git_checkout"
        commit = _run_git(git_root, "rev-parse", "HEAD").decode().strip()
        package_version = None
        package_digest = None
        patch = _run_git(git_root, "diff", "--binary", "HEAD")
        status = _run_git(
            git_root, "status", "--porcelain", "--untracked-files=all"
        )
    captures = tuple(
        _capture_callable_provenance(
            name,
            value,
            repository=source_root,
            config_path=config_path,
            require_git_tracking=git_root is not None,
        )
        for name, value in sorted(callables.items())
    )
    callable_records = tuple(record for record, _ in captures)
    local_sources = _capture_config_local_modules(
        config_path,
        source_root=source_root,
        git_root=git_root,
    )
    for _, captured_source in captures:
        if captured_source is None:
            continue
        path, source_bytes = captured_source
        existing = local_sources.setdefault(path, source_bytes)
        if existing != source_bytes:
            raise ValueError(f"Conflicting captured source module: {path}")
    captured_files: dict[str, str] = {}
    if config_path is not None:
        config_payload = Path(config_path).read_text(
            encoding="utf-8"
        ).encode("utf-8")
        captured_files["config.py"] = hashlib.sha256(config_payload).hexdigest()
    captured_files.update(
        (path, hashlib.sha256(source_bytes).hexdigest())
        for path, source_bytes in sorted(local_sources.items())
    )
    reasons = tuple(
        callable_record.reason
        for callable_record in callable_records
        if callable_record.reason is not None
    )
    provenance = SourceProvenance(
        kind=kind,
        commit=commit,
        package_version=package_version,
        package_digest=package_digest,
        dirty=bool(status),
        tracked_patch_sha256=(hashlib.sha256(patch).hexdigest() if patch else None),
        callables=callable_records,
        reconstructable=not reasons,
        non_reconstructable_reasons=reasons,
        captured_files=captured_files,
        package_tree_sha256=package_tree_sha256,
    )
    return provenance, patch or None, local_sources


def _capture_config_local_modules(
    config_path: str | Path | None,
    *,
    source_root: Path,
    git_root: Path | None,
) -> dict[str, bytes]:
    """Copy imported project modules; package code has its own content digest."""
    if config_path is None:
        return {}
    config_file = Path(config_path).resolve()
    pending = list(_source_imports(config_file, package=None))
    visited: set[str] = set()
    captured: dict[str, bytes] = {}
    package_root = Path(__file__).resolve().parents[1]
    bundled_source = config_file.parent / "local_source"
    config_source_root = (
        bundled_source if bundled_source.is_dir() else config_file.parent
    )

    while pending:
        module_name = pending.pop()
        if module_name in visited:
            continue
        visited.add(module_name)
        top_level_name = module_name.split(".", 1)[0]
        local_top_level = any(
            candidate.is_file()
            for candidate in (
                config_source_root / f"{top_level_name}.py",
                config_source_root / top_level_name / "__init__.py",
            )
        )
        config_source_path = _module_source_path(
            module_name,
            local_source=config_source_root,
            search_imports=not local_top_level,
        )
        if config_source_path is None:
            continue

        # Installed dependencies are represented by runtime and lock
        # provenance. A checkout-local virtual environment may itself sit
        # below ``source_root``; never copy or recursively inspect it as
        # project source.
        if {"site-packages", "dist-packages"}.intersection(config_source_path.parts):
            continue

        in_source_tree = _is_relative_to(config_source_path, source_root)
        beside_config = _is_relative_to(config_source_path, config_file.parent)
        if not in_source_tree and not beside_config:
            # Standard-library and installed dependency versions are recorded
            # by runtime/lock provenance rather than copied into each run.
            continue
        if _is_relative_to(config_source_path, package_root):
            if git_root is not None and not _git_tracks(git_root, config_source_path):
                raise ValueError(
                    "Config imports an untracked sageflex package module; "
                    "commit it or move the research extension beside the config: "
                    f"{module_name}"
                )
            continue
        captured_path = _captured_module_path(module_name, config_source_path)
        if captured_path is None:
            raise ValueError(
                "Config imports a local module without a portable Python source "
                f"path: {module_name}"
            )
        source_bytes = config_source_path.read_bytes()
        previous = captured.setdefault(captured_path, source_bytes)
        if previous != source_bytes:
            raise ValueError(f"Conflicting local module sources: {module_name}")

        package = (
            module_name
            if config_source_path.name == "__init__.py"
            else module_name.rpartition(".")[0] or None
        )
        pending.extend(_source_imports(config_source_path, package=package))
        parent = module_name.rpartition(".")[0]
        if parent:
            pending.append(parent)

    return captured


def _source_imports(path: Path, *, package: str | None) -> tuple[str, ...]:
    """Return static imports needed to reconstruct one Python source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
            continue
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level:
            if package is None:
                raise ValueError(
                    f"Copied config cannot use a relative import: {path}"
                )
            relative = "." * node.level + (node.module or "")
            base = importlib.util.resolve_name(relative, package)
        else:
            if node.module is None:
                continue
            base = node.module
        imported.append(base)
        for alias in node.names:
            candidate = f"{base}.{alias.name}"
            imported.append(candidate)
    return tuple(imported)


def _module_source_path(
    module_name: str,
    *,
    local_source: Path | None = None,
    search_imports: bool = True,
) -> Path | None:
    """Resolve Python module source without treating built-ins as local files."""
    if local_source is not None:
        relative = Path(*module_name.split("."))
        candidates = (
            local_source / relative.with_suffix(".py"),
            local_source / relative / "__init__.py",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
    if not search_imports:
        return None
    module = sys.modules.get(module_name)
    spec = getattr(module, "__spec__", None)
    if spec is None:
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            return None
    origin = getattr(spec, "origin", None)
    if not isinstance(origin, str) or origin in {"built-in", "frozen"}:
        return None
    path = Path(origin).resolve()
    return path if path.suffix in {".py", ".pyw"} and path.is_file() else None


def _captured_module_path(module_name: str, config_source_path: Path) -> str | None:
    """Map an importable module name to its run-local source path."""
    parts = module_name.split(".")
    if not parts or any(not part.isidentifier() for part in parts):
        return None
    if config_source_path.name == "__init__.py":
        relative = PurePosixPath(*parts, "__init__.py")
    elif config_source_path.suffix in {".py", ".pyw"}:
        relative = PurePosixPath(*parts).with_suffix(".py")
    else:
        return None
    return str(PurePosixPath("local_source") / relative)


def _git_tracks(repository: Path, config_source_path: Path) -> bool:
    """Return whether one source file is represented by commit plus patch."""
    try:
        relative = config_source_path.resolve().relative_to(repository.resolve())
    except ValueError:
        return False
    git_query = subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "ls-files",
            "--error-unmatch",
            "--",
            relative.as_posix(),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return git_query.returncode == 0


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _tracked_package_git_root(repository: Path) -> Path | None:
    """Return Git provenance only when this SAGEflex package is tracked there."""
    package_root = Path(__file__).resolve().parents[1]
    requested_root = _find_git_root(repository)
    package_git_root = _find_git_root(package_root)
    if (
        requested_root is None
        or package_git_root is None
        or package_git_root != requested_root
    ):
        return None
    package_marker = package_root / "__init__.py"
    try:
        relative_marker = package_marker.relative_to(package_git_root)
    except ValueError:
        return None
    tracked = subprocess.run(
        [
            "git",
            "-C",
            str(package_git_root),
            "ls-files",
            "--error-unmatch",
            "--",
            relative_marker.as_posix(),
        ],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return package_git_root if tracked.returncode == 0 else None


def _find_git_root(path: Path) -> Path | None:
    """Find checkout provenance when Git is available on the user's machine."""
    try:
        git_query = subprocess.run(
            ["git", "-C", str(path.resolve()), "rev-parse", "--show-toplevel"],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        # Installed-package provenance still records exact source hashes.
        return None
    if git_query.returncode != 0:
        return None
    return Path(git_query.stdout.strip()).resolve()


def _package_tree_digest(package_root: Path) -> str:
    """Hash installed package files by portable relative path and bytes."""
    digest = hashlib.sha256()
    for path in sorted(
        candidate
        for candidate in package_root.rglob("*")
        if candidate.is_file()
        and "__pycache__" not in candidate.parts
        and candidate.suffix != ".pyc"
    ):
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        payload = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


def _accelerator_driver(backend: str) -> dict[str, str | None]:
    """Return a transparent driver record without making it mandatory."""
    if backend != "gpu":
        return {
            "version": None,
            "source": None,
            "reason": f"The {backend} backend does not use an NVIDIA GPU driver.",
        }

    try:
        driver_query = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as error:
        return {
            "version": None,
            "source": None,
            "reason": f"nvidia-smi was unavailable: {type(error).__name__}.",
        }
    versions = {
        line.strip()
        for line in driver_query.stdout.splitlines()
        if line.strip()
    }
    if driver_query.returncode != 0 or len(versions) != 1:
        return {
            "version": None,
            "source": None,
            "reason": "nvidia-smi did not report one system driver version.",
        }
    return {"version": versions.pop(), "source": "nvidia-smi", "reason": None}


def capture_runtime_provenance() -> dict[str, Any]:
    """Capture numerical runtime state without recording arbitrary environment data."""
    import jax

    devices = jax.devices()
    if not devices:
        raise RuntimeError("JAX reported no runtime devices.")
    client = devices[0].client
    backend = jax.default_backend()
    accelerator_packages: dict[str, str] = {}
    for name in ACCELERATOR_PACKAGES.get(backend, ()):
        try:
            accelerator_packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    runtime_environment = capture_numerical_environment(os.environ)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {
            name: importlib.metadata.version(name)
            for name in CORE_NUMERICAL_PACKAGES
        },
        "accelerator_packages": accelerator_packages,
        "jax": {
            "backend": backend,
            "enable_x64": bool(jax.config.jax_enable_x64),
            "default_matmul_precision": str(
                jax.config.jax_default_matmul_precision
            ),
            "default_prng_impl": str(jax.config.jax_default_prng_impl),
            "platform_version": str(client.platform_version),
            "devices": [
                {
                    "id": int(device.id),
                    "platform": str(device.platform),
                    "kind": str(device.device_kind),
                    "process_index": int(device.process_index),
                }
                for device in devices
            ],
        },
        "accelerator_driver": _accelerator_driver(backend),
        **runtime_environment,
    }


def _parse_complete_metric_lines(metric_bytes: bytes) -> list[MetricRecord]:
    complete_end = metric_bytes.rfind(b"\n")
    if complete_end < 0:
        return []
    records: list[MetricRecord] = []
    for line_number, line in enumerate(
        metric_bytes[:complete_end].split(b"\n"),
        start=1,
    ):
        try:
            document = _decode_json(line)
            _validate_schema("metric-record-v1.schema.json", document)
            records.append(MetricRecord.from_document(document))
        except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
            raise ValueError(
                f"Invalid complete metrics record at line {line_number}."
            ) from error
    return records


def _jsonl_append_position(stream: Any) -> tuple[int, bytes]:
    """Return the complete prefix length and its final line in bounded I/O."""
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    if size == 0:
        return 0, b""
    stream.seek(size - 1)
    if stream.read(1) == b"\n":
        final_newline = size - 1
    else:
        final_newline = _previous_newline(stream, size)
    if final_newline < 0:
        return 0, b""
    previous_newline = _previous_newline(stream, final_newline)
    line_start = previous_newline + 1
    stream.seek(line_start)
    return final_newline + 1, stream.read(final_newline - line_start)


def _previous_newline(stream: Any, before: int) -> int:
    """Find the final newline before one byte offset without reading the file."""
    position = before
    while position > 0:
        start = max(0, position - 65_536)
        stream.seek(start)
        block = stream.read(position - start)
        index = block.rfind(b"\n")
        if index >= 0:
            return start + index
        position = start
    return -1


def _encode_frame(magic: bytes, header: Mapping[str, Any], payload: bytes) -> bytes:
    header_bytes = canonical_json(header)
    return magic + struct.pack(">Q", len(header_bytes)) + header_bytes + payload


def _read_frame(path: Path, magic: bytes) -> tuple[dict[str, Any], bytes]:
    return _decode_frame(path.read_bytes(), magic, path)


def _read_frame_with_sha256(
    path: Path,
    magic: bytes,
) -> tuple[dict[str, Any], bytes, str]:
    """Read an artifact once and bind its decoded payload to the same bytes."""
    artifact_bytes = path.read_bytes()
    header, payload = _decode_frame(artifact_bytes, magic, path)
    return header, payload, hashlib.sha256(artifact_bytes).hexdigest()


def _decode_frame(
    artifact_bytes: bytes,
    magic: bytes,
    path: Path,
) -> tuple[dict[str, Any], bytes]:
    prefix_size = len(magic) + 8
    if (
        len(artifact_bytes) < prefix_size
        or artifact_bytes[: len(magic)] != magic
    ):
        raise ValueError(f"Invalid artifact framing: {path}")
    header_size = struct.unpack(
        ">Q", artifact_bytes[len(magic) : prefix_size]
    )[0]
    header_end = prefix_size + header_size
    if header_size == 0 or header_end >= len(artifact_bytes):
        raise ValueError(f"Truncated artifact frame: {path}")
    header = _decode_json(artifact_bytes[prefix_size:header_end])
    if not isinstance(header, dict):
        raise ValueError("Artifact frame header must be a JSON object.")
    return header, artifact_bytes[header_end:]


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def _fsync_directory(path: Path) -> None:
    # Windows cannot open a directory with os.open; file contents are already
    # flushed before os.replace, while POSIX also permits syncing the rename.
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_source_patch(
    source: SourceProvenance,
    tracked_source_patch: bytes | None,
) -> None:
    expected = source.tracked_patch_sha256
    actual = (
        hashlib.sha256(tracked_source_patch).hexdigest()
        if tracked_source_patch is not None
        else None
    )
    if actual != expected:
        raise ValueError("Tracked source patch does not match source provenance.")


def _validate_stored_source_patch(
    bundle_path: Path, source: Mapping[str, Any]
) -> None:
    patch_path = bundle_path / "source.patch"
    expected = source["tracked_patch_sha256"]
    actual = (
        hashlib.sha256(patch_path.read_bytes()).hexdigest()
        if patch_path.exists()
        else None
    )
    if actual != expected:
        raise ValueError("Stored source.patch does not match source provenance.")


def _validate_captured_files(
    source: SourceProvenance,
    *,
    config_text: str | None,
    local_sources: Mapping[str, bytes],
) -> None:
    actual: dict[str, str] = {}
    if config_text is not None:
        actual["config.py"] = hashlib.sha256(
            config_text.encode("utf-8")
        ).hexdigest()
    for path, source_bytes in local_sources.items():
        _validate_captured_path(path)
        if not isinstance(source_bytes, bytes):
            raise TypeError(f"Captured source {path!r} must contain bytes.")
        actual[path] = hashlib.sha256(source_bytes).hexdigest()
    if actual != dict(source.captured_files):
        raise ValueError("Captured source files do not match source provenance.")


def _validate_stored_captured_files(
    bundle_path: Path,
    source: Mapping[str, Any],
) -> None:
    declared = source["captured_files"]
    for relative_path, expected_digest in declared.items():
        _validate_captured_path(relative_path)
        path = bundle_path / relative_path
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"Captured source file is missing: {path}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_digest:
            raise ValueError(f"Captured source file was modified: {path}")
    actual: set[str] = set()
    config_path = bundle_path / "config.py"
    if config_path.exists():
        if config_path.is_symlink() or not config_path.is_file():
            raise ValueError("Captured config.py must be a regular file.")
        actual.add("config.py")
    local_source = bundle_path / "local_source"
    if local_source.exists():
        if local_source.is_symlink() or not local_source.is_dir():
            raise ValueError("Captured local_source must be a regular directory.")
        for path in local_source.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"Captured source cannot be a symlink: {path}")
            if path.is_file():
                if path.suffix != ".py":
                    raise ValueError(
                        f"Captured local source must be Python text: {path}"
                    )
                actual.add(path.relative_to(bundle_path).as_posix())
    if actual != set(declared):
        undeclared = sorted(actual - set(declared))
        missing = sorted(set(declared) - actual)
        raise ValueError(
            "Captured source file set differs from source provenance: "
            f"undeclared={undeclared}, missing={missing}"
        )


def _validate_captured_path(path: str) -> None:
    if not isinstance(path, str) or not path:
        raise ValueError("Captured source paths must be non-empty text.")
    pure = PurePosixPath(path)
    if pure.is_absolute() or ".." in pure.parts or str(pure) != path:
        raise ValueError(f"Captured source path must be canonical and relative: {path!r}")
    if path != "config.py" and not path.startswith("local_source/"):
        raise ValueError(
            "Captured sources must be config.py or live below local_source/."
        )
    if path.startswith("local_source/") and pure.suffix != ".py":
        raise ValueError("Captured local source paths must end in .py.")


def _validate_normalization_split(
    dataset: Mapping[str, Any], normalization: Mapping[str, Any]
) -> None:
    train_ids = set(dataset["split_episode_ids"]["train"])
    fitted_ids = set(normalization["training_episode_ids"])
    if not fitted_ids <= train_ids:
        raise ValueError("Normalization provenance may reference training IDs only.")


def _portable_dataset_document(dataset: Mapping[str, Any]) -> dict[str, Any]:
    """Exclude the machine-local cache key from scientific compatibility."""
    return {
        "release_id": dataset["release_id"],
        "content_digest": dataset["content_digest"],
        "portable": dataset["portable"],
        "split_episode_ids": dataset["split_episode_ids"],
    }


def _identity_config_document(config: Mapping[str, Any]) -> dict[str, Any]:
    """Remove output and storage controls that cannot change research results."""
    identity = {
        name: value
        for name, value in config.items()
        if name not in _OPERATIONAL_CONFIG_FIELDS
    }
    profile_assignments = identity.get("profile_assignments")
    if isinstance(profile_assignments, Mapping):
        identity["profile_assignments"] = {
            name: value for name, value in profile_assignments.items() if name != "path"
        }
    return identity


def _assert_compatible(expected: RunIdentity, actual: RunIdentity) -> None:
    mismatches = [
        name
        for name in asdict(expected)
        if getattr(expected, name) != getattr(actual, name)
    ]
    if mismatches:
        raise ValueError(
            "Artifact compatibility mismatch: " + ", ".join(mismatches)
        )


def _validate_episode_ids(values: tuple[EpisodeId, ...], name: str) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple.")
    if any(type(value) not in {int, str} for value in values):
        raise TypeError(f"{name} entries must be integer or string IDs.")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicate episode IDs.")


def _require_text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be non-empty text.")


def _require_sha256(value: Any, name: str) -> None:
    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")


def _finite(value: int | float) -> bool:
    return value == value and value not in {float("inf"), float("-inf")}


def _read_json(path: Path) -> dict[str, Any]:
    document = _decode_json(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f"Artifact JSON must contain an object: {path}")
    return document


def _decode_json(data: bytes) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant {value!r} is forbidden.")

    return json.loads(data.decode("utf-8"), parse_constant=reject_constant)


def _validate_document(file_name: str, document: Mapping[str, Any]) -> None:
    schema_names = {
        "metadata.json": "run-metadata-v1.schema.json",
        "resolved_config.json": "resolved-config-v1.schema.json",
        "dataset.json": "dataset-v1.schema.json",
        "source.json": "source-v1.schema.json",
    }
    _validate_schema(schema_names[file_name], document)


@lru_cache(maxsize=None)
def _validator(schema_name: str) -> Draft202012Validator:
    schema = _read_json(_SCHEMA_DIR / schema_name)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _validate_schema(schema_name: str, document: Any) -> None:
    errors = sorted(_validator(schema_name).iter_errors(document), key=str)
    if errors:
        raise ValueError(f"Invalid {schema_name}: {errors[0].message}")


def _run_git(repository: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout
