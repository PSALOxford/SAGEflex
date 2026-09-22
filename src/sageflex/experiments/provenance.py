"""Explicit JSON descriptions used by run identities and reports."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields, is_dataclass
import hashlib
import importlib.metadata
import math
from pathlib import Path
import tomllib
from typing import Any

import jax
import numpy as np

from sageflex.algorithms.api import EnvironmentMetadata
from sageflex.data.providers import GrainEpisodeProvider

from .artifacts import (
    ACCELERATOR_PACKAGES,
    CORE_NUMERICAL_PACKAGES,
    DatasetProvenance,
    NormalizationProvenance,
)


def to_json_value(value: Any, *, path: str = "value") -> Any:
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
        array_description: dict[str, Any] = {
            "dtype": str(array.dtype), "shape": list(array.shape),
        }
        if np.iscomplexobj(array):
            array_description["real"] = to_json_value(
                np.real(array).tolist(), path=f"{path}.real",
            )
            array_description["imag"] = to_json_value(
                np.imag(array).tolist(), path=f"{path}.imag",
            )
        else:
            array_description["values"] = to_json_value(array.tolist(), path=path)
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
            document[key] = to_json_value(item, path=f"{path}.{key}")
        return document
    if isinstance(value, (list, tuple)):
        return [
            to_json_value(item, path=f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: to_json_value(
                getattr(value, field.name),
                path=f"{path}.{field.name}",
            )
            for field in fields(value)
            if (
                field.init or field.metadata.get("resolved", False)
            ) and field.metadata.get("artifact", True)
        }
    if callable(value):
        module = getattr(value, "__module__", None)
        qualified_name = getattr(value, "__qualname__", None)
        if not module or not qualified_name:
            raise TypeError(f"{path} callable has no stable source name.")
        return {"callable": f"{module}:{qualified_name}"}
    raise TypeError(
        f"{path} has unsupported artifact type {type(value).__name__}."
    )


def resolved_config_document(config: Any) -> dict[str, Any]:
    """Describe one immutable algorithm config without runtime objects."""
    document = to_json_value(config, path="config")
    if not isinstance(document, dict):
        raise TypeError("The resolved experiment config must be a dataclass object.")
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
        ),
        "agent_names": list(metadata.agent_names),
        "action_type": metadata.action_type,
        "observation_specs": [_array_spec(spec) for spec in metadata.observation_specs],
        "action_specs": [_array_spec(spec) for spec in metadata.action_specs],
        "global_observation_spec": _array_spec(metadata.global_observation_spec),
        "action_cardinalities": [
            list(values) for values in metadata.action_cardinalities
        ],
        "layout": {
            "num_agents": mapping.num_agents,
            "num_devices": mapping.num_devices,
            "num_controllable_devices": mapping.num_controllable_devices,
            "device_to_agent": np.asarray(mapping.device_to_agent).tolist(),
            "controllable_device_indices": np.asarray(
                mapping.controllable_device_indices
            ).tolist(),
            "device_types": to_json_value(
                env.agent_device_types, path="environment.device_types"
            ),
            "device_names": to_json_value(
                env.agent_device_names, path="environment.device_names"
            ),
        },
        "agent_constraint_names": list(metadata.agent_constraint_names),
        "global_constraint_names": list(metadata.global_constraint_names),
    }


def shape_document(
    metadata: EnvironmentMetadata,
    env: Any,
    provider: GrainEpisodeProvider,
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
        "observation_specs": [_array_spec(spec) for spec in metadata.observation_specs],
        "action_specs": [_array_spec(spec) for spec in metadata.action_specs],
        "global_observation_spec": _array_spec(metadata.global_observation_spec),
        "action_cardinalities": [list(values) for values in metadata.action_cardinalities],
        "layout": {
            "num_agents": mapping.num_agents,
            "num_devices": mapping.num_devices,
            "num_controllable_devices": mapping.num_controllable_devices,
            "device_to_agent": np.asarray(mapping.device_to_agent).tolist(),
            "controllable_device_indices": np.asarray(
                mapping.controllable_device_indices
            ).tolist(),
            "device_types": to_json_value(
                env.agent_device_types, path="shapes.device_types"
            ),
            "device_names": to_json_value(
                env.agent_device_names, path="shapes.device_names"
            ),
        },
        # Each leaf enters a learner update as float32 (B, P_group, T).
        "episode_batch": profile_shapes,
    }


def dataset_provenance(provider: GrainEpisodeProvider) -> DatasetProvenance:
    """Build portable and local dataset records without conflating identities."""
    identity = provider.dataset_identity
    return DatasetProvenance(
        release_id=identity.dataset_id,
        content_digest=identity.content_sha256,
        portable=identity.portable,
        local_cache_key=provider.cache_key,
        local_path=str(provider.dataset_root),
        split_episode_ids=provider._dataset_splits(),
    )


def normalization_provenance(
    provider: GrainEpisodeProvider,
) -> NormalizationProvenance:
    """Copy the small train-fitted vectors once at run construction."""
    host_stats = jax.device_get(provider.get_normalization_stats("train"))
    parameters = {
        name: np.asarray(values).tolist()
        for name, values in sorted(host_stats.items())
    }
    return NormalizationProvenance(
        parameters=parameters,
        training_episode_ids=provider.get_split_episode_ids("train"),
    )


def collect_runtime_callables(runtime: Any) -> dict[str, Callable[..., Any]]:
    """Collect every Python callable that changes compiled experiment logic."""
    callables: dict[str, Callable[..., Any]] = {
        "algorithm.build_learner": runtime.resolved.algorithm_definition.build_learner,
        "algorithm.load_policy": runtime.resolved.algorithm_definition.load_policy,
        "algorithm.decode_policy_config": (
            runtime.resolved.algorithm_definition.decode_policy_config
        ),
        "environment.type": type(runtime.environment),
        "network.type": type(runtime.environment.network),
    }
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
            if name in locked_versions
            and installed[name] not in locked_versions[name]
        },
    }


def _array_spec(spec: Any) -> dict[str, Any]:
    return {"shape": list(spec.shape), "dtype": str(spec.dtype)}


def _type_name(value: type[Any]) -> str:
    return f"{value.__module__}:{value.__qualname__}"
