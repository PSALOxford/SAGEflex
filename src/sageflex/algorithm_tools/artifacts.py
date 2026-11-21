"""Versioned, local-first artifacts for reproducible SAGEflex runs.

This module is intentionally host-only.  It stores JSON provenance and opaque
algorithm bytes, but never imports a learner, rebuilds an environment, or
touches accelerator arrays.
Source discovery and runtime capture belong to ``provenance``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import gzip
import io
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import struct
import tempfile
from typing import TYPE_CHECKING, Any, TypeVar, cast

from sageflex.data.scenario import EpisodeScheduleSnapshot

import numpy as np

if TYPE_CHECKING:
    from ..algorithms.api import EnvironmentMetadata, PolicyArtifact


type EpisodeId = int | str
T = TypeVar("T")

RUN_BUNDLE_VERSION = "1.1.0"
CHECKPOINT_FORMAT_VERSION = "1.0.0"
POLICY_FORMAT_VERSION = "1.0.0"
METRIC_SCHEMA_VERSION = "1.0.0"

_CHECKPOINT_MAGIC = b"SAGEFLEX-CHECKPOINT-V1\n"
_POLICY_MAGIC = b"SAGEFLEX-POLICY-V1\n"
_OPERATIONAL_CONFIG_FIELDS = {
    "checkpoint_interval_chunks",
    "max_resume_checkpoints",
    "evaluation_batch_size",
    "data_storage",
    "training_device_ids",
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
    "SPARSAX_NUM_THREADS",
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
    "SPARSAX_",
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
    "cpu": ("sparsax",),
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
    return json.dumps(
        value,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def fingerprint_json(value: Any) -> str:
    """Hash canonical JSON with SHA-256."""
    return hashlib.sha256(canonical_json(value)).hexdigest()


class ArtifactReference(dict):
    """Small JSON identity with a lossless host payload.

    The payload is not part of the dictionary. Hashing and comparisons use
    only the descriptor; run creation writes each distinct payload once.
    """

    def __init__(self, descriptor, payload):
        super().__init__(__sageflex_artifact__=descriptor)
        self.payload = payload


def sequence_document(sequence, encode=lambda entry: entry):
    """Keep small sequences inline; stream large ordered sequences as JSONL."""
    if len(sequence) < 2048:
        return [encode(entry) for entry in sequence]

    payload = io.BytesIO()
    digest = hashlib.sha256()
    with gzip.GzipFile(fileobj=payload, mode="wb", compresslevel=1, mtime=0) as stream:
        for entry in sequence:
            line = canonical_json(encode(entry)) + b"\n"
            digest.update(line)
            stream.write(line)
    checksum = digest.hexdigest()
    return ArtifactReference(
        dict(encoding="jsonl.gz", count=len(sequence), sha256=checksum,
             path=f"arrays/{checksum}.jsonl.gz"), payload.getvalue(),
    )


def array_document(array):
    """Describe a host array without expanding its elements into Python objects."""
    array = np.asarray(array)
    if array.size < 2048:
        return array.tolist()
    array = np.ascontiguousarray(array)
    checksum = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    descriptor = dict(encoding="npy", dtype=array.dtype.str, shape=list(array.shape),
                      sha256=checksum)
    # Include shape and dtype in the filename, not only the raw byte hash.
    descriptor["path"] = f"arrays/{fingerprint_json(descriptor)}.npy"
    return ArtifactReference(descriptor, array)


def _write_artifact_payloads(directory, document):
    if isinstance(document, ArtifactReference):
        descriptor = document["__sageflex_artifact__"]
        path = directory / descriptor["path"]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            if descriptor["encoding"] == "npy":
                np.save(path, document.payload, allow_pickle=False)
            else:
                path.write_bytes(document.payload)
    elif isinstance(document, Mapping):
        for field in document.values():
            _write_artifact_payloads(directory, field)
    elif isinstance(document, (list, tuple)):
        for field in document:
            _write_artifact_payloads(directory, field)


def _verify_artifact_payloads(directory, document, checked):
    if isinstance(document, dict) and set(document) == {"__sageflex_artifact__"}:
        descriptor = document["__sageflex_artifact__"]
        relative_path = descriptor["path"]
        identity = fingerprint_json(descriptor)
        if identity in checked:
            return
        path = resolve_run_artifact(directory, relative_path, label="Array payload")
        if descriptor["encoding"] == "npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            digest = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
            if array.dtype.str != descriptor["dtype"] or list(array.shape) != descriptor["shape"]:
                raise ValueError(f"Array payload shape or dtype differs: {path}")
        else:
            checksum = hashlib.sha256()
            count = 0
            with gzip.open(path, "rb") as stream:
                for line in stream:
                    checksum.update(line)
                    count += 1
            digest = checksum.hexdigest()
            if count != descriptor["count"]:
                raise ValueError(f"Sequence payload length differs: {path}")
        if digest != descriptor["sha256"]:
            raise ValueError(f"Artifact payload checksum differs: {path}")
        checked.add(identity)
    elif isinstance(document, dict):
        for field in document.values():
            _verify_artifact_payloads(directory, field, checked)
    elif isinstance(document, list):
        for field in document:
            _verify_artifact_payloads(directory, field, checked)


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
    _write_artifact_payloads(Path(path).parent, document)
    payload = canonical_json(dict(document)) + b"\n"
    _atomic_write(Path(path), payload)


def environment_metadata_document(metadata: EnvironmentMetadata) -> dict[str, Any]:
    """Convert the complete public environment contract to canonical JSON data."""

    def spec_document(spec: Any) -> dict[str, Any]:
        return {"shape": list(spec.shape), "dtype": np.dtype(spec.dtype).name}

    return {
        "environment_name": metadata.environment_name,
        "network_name": metadata.network_name,
        "agent_names": sequence_document(metadata.agent_names),
        "observation_specs": sequence_document(metadata.observation_specs, spec_document),
        "action_specs": sequence_document(metadata.action_specs, spec_document),
        "global_observation_spec": spec_document(metadata.global_observation_spec),
        "action_type": metadata.action_type,
        "action_cardinalities": sequence_document(metadata.action_cardinalities, list),
        "agent_constraint_names": list(metadata.agent_constraint_names),
        "global_constraint_names": list(metadata.global_constraint_names),
    }


@dataclass(frozen=True, slots=True)
class NormalizationProvenance:
    """Training-only statistics and the source episodes used to fit them."""

    parameters: Mapping[str, Any]
    training_episode_ids: tuple[EpisodeId, ...]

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
    profile_mapping: Mapping[str, Any] = field(default_factory=dict)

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
            "profile_mapping": dict(self.profile_mapping),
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

    def to_document(self) -> dict[str, Any]:
        document = {
            "kind": self.kind,
            "commit": self.commit,
            "package_version": self.package_version,
            "package_digest": self.package_digest,
            "dirty": self.dirty,
            "tracked_patch_sha256": self.tracked_patch_sha256,
            "callables": [
                callable_record.to_document() for callable_record in self.callables
            ],
            "reconstructable": self.reconstructable,
            "non_reconstructable_reasons": list(self.non_reconstructable_reasons),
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
    return fingerprint_json(
        {
            "package_tree_sha256": source["package_tree_sha256"],
            "captured_files": source["captured_files"],
            "callables": [
                {
                    key: record[key]
                    for key in (
                        "name",
                        "module",
                        "qualified_name",
                        "source_sha256",
                    )
                }
                for record in source["callables"]
            ],
        }
    )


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
        config_fingerprint=fingerprint_json(_identity_config_document(resolved_config)),
    )


def validate_run_bundle_core_documents(
    documents: Mapping[str, Mapping[str, Any]],
) -> RunIdentity:
    """Validate the four immutable core documents and reconstruct their identity."""
    for name, document in documents.items():
        if document["schema_version"] != RUN_BUNDLE_VERSION:
            raise ValueError(
                f"Unsupported run format in {name}: {document['schema_version']!r}."
            )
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
        dataset_fingerprint=fingerprint_json(_portable_dataset_document(dataset)),
        normalization_fingerprint=fingerprint_json(metadata["normalization"]),
        config_fingerprint=fingerprint_json(_identity_config_document(resolved_config)),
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
        """Write one new run directory and its source records."""
        destination = Path(path)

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
        source_files = dict(local_sources or {})
        destination.mkdir(parents=True)
        for file_name, document in documents.items():
            write_json_document(destination / file_name, document)
        if config_text is not None:
            (destination / "config.py").write_bytes(config_text.encode("utf-8"))
        if tracked_source_patch is not None:
            (destination / "source.patch").write_bytes(tracked_source_patch)
        for relative_path, source_bytes in source_files.items():
            _validate_captured_path(relative_path)
            source_path = destination / relative_path
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_bytes(source_bytes)
        for directory in ("checkpoints", "policies", "figures"):
            (destination / directory).mkdir()
        return cls(path=destination, identity=identity)

    @classmethod
    def open(cls, path: str | Path) -> "RunBundle":
        """Check format versions, provenance, and scientific identity."""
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
        _verify_artifact_payloads(bundle_path, documents, set())
        _validate_stored_source_patch(bundle_path, documents["source.json"]["source"])
        _validate_stored_captured_files(bundle_path, documents["source.json"]["source"])
        return cls(path=bundle_path, identity=stored_identity)

    def update_details(self, details: Mapping[str, Any]) -> None:
        """Atomically merge runtime details without changing run identity."""
        metadata_path = self.path / "metadata.json"
        metadata = _read_json(metadata_path)
        metadata["details"].update(details)
        write_json_document(metadata_path, metadata)


@dataclass(frozen=True, slots=True)
class RunnerCounters:
    """Host runner progress stored outside opaque learner bytes."""

    update_count: int
    sample_count: int
    chunk_count: int
    schedules: Mapping[str, Any]

    def to_document(self) -> dict[str, Any]:
        return {
            "update_count": self.update_count,
            "sample_count": self.sample_count,
            "chunk_count": self.chunk_count,
            "schedules": dict(self.schedules),
        }


@dataclass(frozen=True, slots=True)
class CheckpointRecord:
    """Opaque learner bytes plus every host-owned resume field."""

    identity: RunIdentity
    learner_bytes: bytes
    runner: RunnerCounters
    episode_schedule: EpisodeScheduleSnapshot
    normalization: NormalizationProvenance


@dataclass(frozen=True, slots=True)
class RestoredCheckpoint:
    """Deserialized learner state with validated host resume fields."""

    learner_state: Any
    runner: RunnerCounters
    episode_schedule: EpisodeScheduleSnapshot
    normalization: NormalizationProvenance


def save_checkpoint(path: str | Path, checkpoint: CheckpointRecord) -> None:
    """Atomically publish one resumable checkpoint."""
    header = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "identity": checkpoint.identity.to_document(),
        "learner_sha256": hashlib.sha256(checkpoint.learner_bytes).hexdigest(),
        "runner": checkpoint.runner.to_document(),
        "episode_schedule": {
            **asdict(checkpoint.episode_schedule),
            "order": list(checkpoint.episode_schedule.order),
        },
        "normalization": checkpoint.normalization.to_document(),
    }
    payload = _encode_frame(_CHECKPOINT_MAGIC, header, checkpoint.learner_bytes)
    _write_artifact_payloads(Path(path).parent, header)
    _atomic_write(Path(path), payload)


def prune_resume_checkpoints(
    run_directory: Path,
    identity: RunIdentity,
    *,
    keep: int,
) -> None:
    """Remove older owned resume files without reading their large learner buffers."""
    checkpoints = []
    for path in (run_directory / "checkpoints").glob("resume_*.msgpack"):
        step = path.stem.removeprefix("resume_")
        if (
            not step.isdigit()
            or step != f"{int(step):08d}"
            or path.is_symlink()
            or not path.is_file()
        ):
            continue
        with path.open("rb") as stream:
            prefix = stream.read(len(_CHECKPOINT_MAGIC) + 8)
            if len(prefix) != len(_CHECKPOINT_MAGIC) + 8 or not prefix.startswith(
                _CHECKPOINT_MAGIC
            ):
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
    checkpoint_path = Path(path)
    header, learner_bytes = _decode_frame(
        checkpoint_path.read_bytes(), _CHECKPOINT_MAGIC, checkpoint_path
    )
    if header.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Unsupported checkpoint format {header.get('format_version')!r}."
        )
    stored_identity = RunIdentity.from_document(header["identity"])
    _assert_compatible(expected_identity, stored_identity)
    if hashlib.sha256(learner_bytes).hexdigest() != header.get("learner_sha256"):
        raise ValueError("Checkpoint learner payload hash does not match its header.")
    _verify_artifact_payloads(checkpoint_path.parent, header["normalization"], set())

    normalization = NormalizationProvenance(
        parameters=header["normalization"]["parameters"],
        training_episode_ids=tuple(header["normalization"]["training_episode_ids"]),
    )
    if (
        fingerprint_json(normalization.to_document())
        != stored_identity.normalization_fingerprint
    ):
        raise ValueError("Checkpoint normalization provenance is incompatible.")
    runner = RunnerCounters(**header["runner"])
    episode_schedule = EpisodeScheduleSnapshot(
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
    return RestoredCheckpoint(learner_state, runner, episode_schedule, normalization)


@dataclass(frozen=True, slots=True)
class InferencePolicyArtifact:
    """Policy artifact whose environment contract was verified on load."""

    policy: PolicyArtifact
    environment_metadata_fingerprint: str
    artifact_sha256: str


def save_policy_artifact(
    path: str | Path,
    artifact: PolicyArtifact,
    *,
    environment_metadata: Mapping[str, Any],
) -> None:
    """Atomically save inference bytes and a typed JSON policy configuration."""
    policy_config_class = type(artifact.policy_config)
    header = {
        "format_version": POLICY_FORMAT_VERSION,
        "algorithm": artifact.algorithm,
        "environment_metadata_fingerprint": fingerprint_json(environment_metadata),
        "policy_config_type": (
            f"{policy_config_class.__module__}:{policy_config_class.__qualname__}"
        ),
        "policy_config": asdict(artifact.policy_config),
        "payload_sha256": hashlib.sha256(artifact.parameter_bytes).hexdigest(),
    }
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
    if header.get("format_version") != POLICY_FORMAT_VERSION:
        raise ValueError(f"Unsupported policy format {header.get('format_version')!r}.")
    if header.get("algorithm") != expected_algorithm:
        raise ValueError(
            "Policy algorithm is incompatible: "
            f"expected {expected_algorithm!r}, found {header.get('algorithm')!r}."
        )
    expected_env_fingerprint = fingerprint_json(expected_environment_metadata)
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
    """Append one JSONL record without inspecting or repairing earlier records."""
    metric_path = Path(path)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    with metric_path.open("ab") as stream:
        stream.write(canonical_json(record.to_document()) + b"\n")


def read_metrics(path: str | Path) -> tuple[MetricRecord, ...]:
    """Read the recorded JSONL metrics. Invalid JSON raises its parsing error."""
    with Path(path).open("rb") as stream:
        return tuple(MetricRecord.from_document(json.loads(line)) for line in stream)


def truncate_metrics(path: str | Path, *, max_step: int) -> None:
    """Discard metric records newer than an explicitly resumed checkpoint."""
    payload = b"".join(
        canonical_json(record.to_document()) + b"\n"
        for record in read_metrics(path)
        if record.step <= max_step
    )
    _atomic_write(Path(path), payload)


def replace_evaluation_metrics(
    path: str | Path,
    records: tuple[MetricRecord, ...],
) -> None:
    """Atomically replace evaluation rows for the same split, step, and seeds."""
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
        canonical_json(record.to_document()) + b"\n" for record in (*retained, *records)
    )
    _atomic_write(metric_path, payload)


def _encode_frame(magic: bytes, header: Mapping[str, Any], payload: bytes) -> bytes:
    header_bytes = canonical_json(header)
    return magic + struct.pack(">Q", len(header_bytes)) + header_bytes + payload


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
    if len(artifact_bytes) < prefix_size or artifact_bytes[: len(magic)] != magic:
        raise ValueError(f"Invalid artifact framing: {path}")
    header_size = struct.unpack(">Q", artifact_bytes[len(magic) : prefix_size])[0]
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


def _validate_stored_source_patch(bundle_path: Path, source: Mapping[str, Any]) -> None:
    patch_path = bundle_path / "source.patch"
    expected = source["tracked_patch_sha256"]
    actual = (
        hashlib.sha256(patch_path.read_bytes()).hexdigest()
        if patch_path.exists()
        else None
    )
    if actual != expected:
        raise ValueError("Stored source.patch does not match source provenance.")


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
        raise ValueError(
            f"Captured source path must be canonical and relative: {path!r}"
        )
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
    identity = {
        "release_id": dataset["release_id"],
        "content_digest": dataset["content_digest"],
        "portable": dataset["portable"],
        "split_episode_ids": dataset["split_episode_ids"],
    }
    if "profile_mapping" in dataset:
        identity["profile_mapping"] = dataset["profile_mapping"]
    return identity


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
        raise ValueError("Artifact compatibility mismatch: " + ", ".join(mismatches))


def _read_json(path: Path) -> dict[str, Any]:
    document = _decode_json(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError(f"Artifact JSON must contain an object: {path}")
    return document


def _decode_json(data: bytes) -> Any:
    def reject_constant(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant {value!r} is forbidden.")

    return json.loads(data.decode("utf-8"), parse_constant=reject_constant)
