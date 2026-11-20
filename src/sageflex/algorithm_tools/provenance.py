"""Capture source/runtime evidence and describe experiments as JSON.

This module reads the implementation and runtime. ``artifacts`` defines the
saved records and writes them; it does not discover source files or query Git.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
import ast
import hashlib
import importlib.metadata
import importlib.util
import inspect
import math
import os
import platform
import subprocess
import sys
from pathlib import Path, PurePosixPath
import tomllib
from typing import Any

import jax
import numpy as np

from sageflex.algorithms.api import EnvironmentMetadata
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
    sequence_document,
)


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
        if compact and len(value) >= 2048:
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
    """Describe one immutable algorithm config without runtime objects."""
    document = to_json_value(config, path="config", compact=True)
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
        "sha256": hashlib.sha256(lock_path.read_bytes()).hexdigest(),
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
    repository_path = Path(repository).resolve()
    module = getattr(value, "__module__", None)
    qualified_name = getattr(value, "__qualname__", None)
    resolved_config_path = None if config_path is None else Path(config_path).resolve()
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
                    "config-local callable source has no importable Python module path"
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
                        captured_path = _captured_module_path(
                            module, config_source_path
                        )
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
        local_source = bundled_source if bundled_source.is_dir() else config_path.parent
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
        (decorator.lineno for decorator in definition.decorator_list),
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
        status = _run_git(git_root, "status", "--porcelain", "--untracked-files=all")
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
        config_payload = Path(config_path).read_text(encoding="utf-8").encode("utf-8")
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
        captured_files=captured_files,
        package_tree_sha256=package_tree_sha256,
    )
    return provenance, patch or None, local_sources


def _capture_config_local_modules(
    config_path: str | Path | None,
    *,
    source_root: Path,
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
                raise ValueError(f"Copied config cannot use a relative import: {path}")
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
