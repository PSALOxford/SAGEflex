"""Capture source/runtime evidence and describe experiments as JSON.

This module reads the implementation and runtime. ``artifacts`` defines the
saved records and writes them; it does not discover source files or query Git.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
import hashlib
import importlib.metadata
import inspect
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
import tomllib
from typing import Any

import jax
import numpy as np

from sageflex.algorithms.api import EnvironmentMetadata
from sageflex.project import project_root, source_root as config_import_root
from sageflex.data.providers import BaseEpisodeProvider
from sageflex.data.profile_schema import profile_plan_manifest
from sageflex.algorithm_tools.configuration import CONFIG_MODULE_NAME

from .artifacts import (
    CallableProvenance,
    SourceProvenance,
    capture_numerical_environment,
    ACCELERATOR_PACKAGES,
    CORE_NUMERICAL_PACKAGES,
    DatasetProvenance,
    NormalizationProvenance,
    array_document,
    file_sha256,
    sequence_document,
)


def _is_json_literal(setting: Any) -> bool:
    """Only plain JSON settings round-trip through the compressed fleet file."""
    if isinstance(setting, dict):
        return all(_is_json_literal(entry) for entry in setting.values())
    if isinstance(setting, list):
        return all(_is_json_literal(entry) for entry in setting)
    return setting is None or type(setting) in (str, float, int, bool)


def to_json_value(value: Any, *, path: str = "value", compact: bool = False) -> Any:
    """Convert supported research config values to finite canonical JSON data.

    This is deliberately strict. New config-domain objects must define a clear
    representation here instead of being silently stringified.
    """
    if value is None or type(value) in {bool, int, str}:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"{path} must be finite.")
        return value
    if isinstance(value, (np.ndarray, jax.Array)):
        # Configured network/device parameters may be arrays. Keep shape and
        # dtype in their identity; nested lists alone lose both for empty arrays.
        array = np.asarray(value)
        if compact and array.size >= 2048 and array.dtype.kind in "biufc" and array.dtype.isbuiltin:
            if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                raise ValueError(f"{path} must be finite.")
            document = array_document(array)
            if isinstance(value, jax.Array) and value.weak_type:
                document["__sageflex_artifact__"]["weak_type"] = True
            return document
        array_description: dict[str, Any] = {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
        }
        if np.iscomplexobj(array):
            array_description["real"] = to_json_value(
                np.real(array).tolist(),
                path=f"{path}.real",
                compact=False,
            )
            array_description["imag"] = to_json_value(
                np.imag(array).tolist(),
                path=f"{path}.imag",
                compact=False,
            )
        else:
            array_description["values"] = to_json_value(array.tolist(), path=path, compact=False)
        if isinstance(value, jax.Array) and value.weak_type:
            array_description["weak_type"] = True
        return {"array": array_description}
    if isinstance(value, np.generic):
        return to_json_value(value.item(), path=path)
    if isinstance(value, np.dtype):
        return str(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        document: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise TypeError(f"{path} mapping keys must be non-empty strings.")
            document[key] = to_json_value(item, path=f"{path}.{key}", compact=compact)
        return document
    if isinstance(value, (list, tuple)):
        if compact and len(value) >= 2048 and all(_is_json_literal(entry) for entry in value):
            return sequence_document(value, lambda entry: to_json_value(entry, path=path, compact=False))
        return [
            to_json_value(item, path=f"{path}[{index}]", compact=compact)
            for index, item in enumerate(value)
        ]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_json_value(
                getattr(value, field.name),
                path=f"{path}.{field.name}",
                compact=compact,
            )
            for field in fields(value)
            if (field.init or field.metadata.get("resolved", False))
            and field.metadata.get("artifact", True)
        }
    if callable(value):
        module = getattr(value, "__module__", None)
        qualified_name = getattr(value, "__qualname__", None)
        if not module or not qualified_name:
            raise TypeError(f"{path} callable has no stable source name.")
        return {"callable": f"{module}:{qualified_name}"}
    raise TypeError(f"{path} has unsupported artifact type {type(value).__name__}.")


def resolved_config_document(config: Any) -> dict[str, Any]:
    """Describe one effective algorithm config without runtime objects."""
    document = to_json_value(config, path="config", compact=True)
    document["episode_length"] = config.episode_length
    document["algorithm"] = config.algorithm_name
    document["constraint_mode"] = config.constraint_mode
    return document


def environment_document(
    metadata: EnvironmentMetadata,
    env: Any,
) -> dict[str, Any]:
    """Describe the policy/environment compatibility boundary."""
    mapping = env.mapping
    network_precision = getattr(env.network, "numeric_precision", None)
    precision_document = (
        {"declared": False}
        if network_precision is None
        else {
            "declared": True,
            **to_json_value(
                network_precision,
                path="environment.network_numeric_precision",
            ),
        }
    )
    return {
        "environment_name": metadata.environment_name,
        "network_name": metadata.network_name,
        "environment_type": _type_name(type(env)),
        "network_type": _type_name(type(env.network)),
        "numerical_precision": {
            "physical_float_dtype": "float32",
            "network": precision_document,
        },
        "environment_parameters": to_json_value(
            env.environment_parameters,
            path="environment.parameters",
            compact=True,
        ),
        "agent_names": sequence_document(metadata.agent_names),
        "action_type": metadata.action_type,
        "observation_specs": sequence_document(metadata.observation_specs, _array_spec),
        "action_specs": sequence_document(metadata.action_specs, _array_spec),
        "global_observation_spec": _array_spec(metadata.global_observation_spec),
        "action_cardinalities": sequence_document(metadata.action_cardinalities, list),
        "layout": {
            "num_agents": mapping.num_agents,
            "num_devices": mapping.num_devices,
            "num_controllable_devices": mapping.num_controllable_devices,
            "device_to_agent": array_document(mapping.device_to_agent),
            "controllable_device_indices": array_document(mapping.controllable_device_indices),
            "device_types": to_json_value(
                env.agent_device_types, path="environment.device_types", compact=True
            ),
            "device_names": to_json_value(
                env.agent_device_names, path="environment.device_names", compact=True
            ),
        },
        "agent_constraint_names": list(metadata.agent_constraint_names),
        "global_constraint_names": list(metadata.global_constraint_names),
    }


def shape_document(
    metadata: EnvironmentMetadata,
    env: Any,
    provider: BaseEpisodeProvider,
    learner_batch_size: int,
) -> dict[str, Any]:
    """Record exact static policy, layout, and learner-input shapes."""
    mapping = env.mapping
    profile_shapes = {
        group_name: {
            signal_name: {
                "dtype": "float32",
                "shape": [
                    learner_batch_size,
                    source_shape[0],
                    provider.episode_length,
                ],
            }
            for signal_name, source_shape in group_signals.items()
        }
        for group_name, group_signals in provider.profile_shapes.items()
    }
    return {
        "observation_specs": sequence_document(metadata.observation_specs, _array_spec),
        "action_specs": sequence_document(metadata.action_specs, _array_spec),
        "global_observation_spec": _array_spec(metadata.global_observation_spec),
        "action_cardinalities": sequence_document(metadata.action_cardinalities, list),
        "layout": {
            "num_agents": mapping.num_agents,
            "num_devices": mapping.num_devices,
            "num_controllable_devices": mapping.num_controllable_devices,
            "device_to_agent": array_document(mapping.device_to_agent),
            "controllable_device_indices": array_document(mapping.controllable_device_indices),
            "device_types": to_json_value(
                env.agent_device_types, path="shapes.device_types", compact=True
            ),
            "device_names": to_json_value(
                env.agent_device_names, path="shapes.device_names", compact=True
            ),
        },
        # Each leaf enters a learner update as float32 (B, P_group, T).
        "episode_batch": profile_shapes,
    }


def dataset_provenance(provider: BaseEpisodeProvider) -> DatasetProvenance:
    """Build portable and local dataset records without conflating identities."""
    identity = provider.dataset_identity
    return DatasetProvenance(
        release_id=identity.dataset_id,
        content_digest=identity.content_sha256,
        portable=identity.portable,
        local_cache_key=provider.cache_key,
        local_path=str(provider.dataset_root),
        split_episode_ids=provider.dataset_splits,
        profile_mapping=profile_plan_manifest(provider.profile_plan),
    )


def normalization_provenance(
    provider: BaseEpisodeProvider,
) -> NormalizationProvenance:
    """Store train-fitted normalization vectors once at run construction."""
    host_stats = jax.device_get(provider.get_normalization_stats("train"))
    parameters = {
        name: array_document(values) for name, values in sorted(host_stats.items())
    }
    return NormalizationProvenance(
        parameters=parameters,
        training_episode_ids=provider.get_split_episode_ids("train"),
    )


def collect_runtime_callables(runtime: Any) -> dict[str, Callable[..., Any]]:
    """Collect every Python callable that changes compiled experiment logic."""
    callables: dict[str, Callable[..., Any]] = {
        "algorithm.learn": runtime.algorithm_definition.learn,
        "algorithm.build_learner": runtime.algorithm_definition.build_learner,
        "algorithm.load_policy": runtime.algorithm_definition.load_policy,
        "algorithm.decode_policy_config": (
            runtime.algorithm_definition.decode_policy_config
        ),
        "environment.type": type(runtime.environment),
        "network.type": type(runtime.environment.network),
        "provider.type": type(runtime.episode_provider),
    }
    if runtime.config.episode_provider_factory is not None:
        callables["provider.factory"] = runtime.config.episode_provider_factory
    for spec in runtime.environment.device_specs:
        callables[f"device.{spec.type_name}"] = spec.block_class
    return callables


def lockfile_record(repository: str | Path) -> dict[str, Any]:
    """Record the canonical lock hash when the source checkout provides one."""
    lock_path = Path(repository) / "uv.lock"
    if not lock_path.is_file():
        return {
            "path": None,
            "sha256": None,
            "locked_numerical_versions": {},
            "installed_deviations": {},
        }
    numerical_packages = CORE_NUMERICAL_PACKAGES + tuple(
        name
        for backend_packages in ACCELERATOR_PACKAGES.values()
        for name in backend_packages
    )
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    numerical_names = set(numerical_packages)
    locked_version_sets: dict[str, set[str]] = {}
    for package in lock["package"]:
        name = package["name"]
        if name in numerical_names:
            locked_version_sets.setdefault(name, set()).add(package["version"])
    locked_versions = {
        name: sorted(versions) for name, versions in locked_version_sets.items()
    }
    installed: dict[str, str] = {}
    for name in numerical_packages:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {
        "path": "uv.lock",
        "sha256": file_sha256(lock_path),
        "locked_numerical_versions": locked_versions,
        "installed_deviations": {
            name: {
                "installed": installed[name],
                "locked": locked_versions[name],
            }
            for name in installed
            if name in locked_versions and installed[name] not in locked_versions[name]
        },
    }


def _array_spec(spec: Any) -> dict[str, Any]:
    return {"shape": list(spec.shape), "dtype": str(spec.dtype)}


def _type_name(value: type[Any]) -> str:
    return f"{value.__module__}:{value.__qualname__}"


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
        git_root if git_root is not None else Path(__file__).resolve().parents[1].parent
    )
    return _capture_callable_provenance(
        name,
        value,
        repository=source_root,
        config_path=config_path,
        require_git_tracking=git_root is not None,
    )


def _capture_callable_provenance(
    name: str,
    value: Callable[..., Any],
    *,
    repository: str | Path,
    config_path: str | Path | None,
    require_git_tracking: bool,
    local_root: Path | None = None,
) -> CallableProvenance:
    """Identify the implementation without packaging the researcher's project."""
    repository_path = Path(repository).resolve()
    module = getattr(value, "__module__", None)
    qualified_name = getattr(value, "__qualname__", None)
    resolved_config_path = None if config_path is None else Path(config_path).resolve()
    if local_root is None and resolved_config_path is not None:
        local_root = config_import_root(resolved_config_path)
    # Project modules may no longer be in sys.modules after load_config.
    # Include module constants that affect the equations as well as the class.
    project_file = None
    if module and local_root is not None:
        path = local_root.joinpath(*module.split("."))
        project_file = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        if module == CONFIG_MODULE_NAME:
            project_file = resolved_config_path
    if project_file is not None and project_file.is_file():
        source_file = str(project_file)
        source = project_file.read_text(encoding="utf-8")
    else:
        try:
            source_file = inspect.getsourcefile(value)
            source = inspect.getsource(value)
        except (OSError, TypeError):
            source_file = None
            source = None

    reason: str | None = None
    relative_source: str | None = None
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
        if module == "sageflex" or module.startswith("sageflex."):
            relative_source = config_source_path.relative_to(repository_path).as_posix()
            if require_git_tracking and not _git_tracks(repository_path, config_source_path):
                reason = "untracked sageflex package module"
        elif local_root is not None and config_source_path.is_relative_to(local_root):
            relative_source = config_source_path.relative_to(local_root).as_posix()
            reason = "project source must be supplied by the researcher"
        else:
            reason = "callable source is outside the recorded package"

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
    )


def project_source_hashes(config_path, loaded_source_hashes) -> dict[str, str]:
    """Use portable paths for imported project modules, including deferred imports."""
    if not loaded_source_hashes:
        return {}
    root = config_import_root(Path(config_path)) if config_path else project_root()
    return {
        Path(path).relative_to(root).as_posix(): digest
        for path, digest in loaded_source_hashes.items()
        if Path(path) != config_path and Path(path).is_relative_to(root)
    }


def capture_source_provenance(
    repository: str | Path,
    callables: Mapping[str, Callable[..., Any]],
    *,
    config_path: str | Path | None = None,
    loaded_source_hashes: Mapping[str, str] | None = None,
) -> tuple[SourceProvenance, bytes | None]:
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
        patch = _run_git(git_root, "diff", "--binary", "HEAD", "--", "src/sageflex", "pyproject.toml", "uv.lock")
        status = _run_git(git_root, "status", "--porcelain", "--untracked-files=all")
    local_root = project_root() if config_path is None else config_import_root(Path(config_path).resolve())
    callable_records = tuple(
        _capture_callable_provenance(
            name,
            value,
            repository=source_root,
            config_path=config_path,
            local_root=local_root,
            require_git_tracking=git_root is not None,
        )
        for name, value in sorted(callables.items())
    )
    reasons = tuple(
        callable_record.reason
        for callable_record in callable_records
        if callable_record.reason is not None
    )
    if git_root is not None and _run_git(
        git_root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        package_root.relative_to(git_root).as_posix(),
    ):
        reasons += (
            "Untracked package source is identified by its content digest "
            "but is not contained in the Git patch.",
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
        package_tree_sha256=package_tree_sha256,
        project_files=project_source_hashes(config_path, loaded_source_hashes),
    )
    return provenance, patch or None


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
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(path.stat().st_size.to_bytes(8, "big"))
        with path.open("rb") as stream:
            hashlib.file_digest(stream, lambda: digest)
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
        line.strip() for line in driver_query.stdout.splitlines() if line.strip()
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
            name: importlib.metadata.version(name) for name in CORE_NUMERICAL_PACKAGES
        },
        "accelerator_packages": accelerator_packages,
        "jax": {
            "backend": backend,
            "enable_x64": bool(jax.config.jax_enable_x64),
            "default_matmul_precision": str(jax.config.jax_default_matmul_precision),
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


def _run_git(repository: Path, *arguments: str) -> bytes:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout
