"""Shared config loading helpers for training and evaluation runners."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
import sys
from typing import Any, TypeVar

from sageflex.algorithms.catalog import get_algorithm
from sageflex.envs.registry import BUILTIN_ENVS

ConfigT = TypeVar("ConfigT")


def _load_raw_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path).resolve()
    local_source = path.parent / "local_source"
    import_root = local_source if local_source.is_dir() else path.parent
    isolated_modules = (
        _local_source_module_names(local_source)
        if local_source.is_dir()
        else ()
    )
    previous_modules = {
        name: sys.modules.pop(name)
        for name in isolated_modules
        if name in sys.modules
    }
    previous_dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(import_root))
    try:
        spec = importlib.util.spec_from_file_location("cfg", path)
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load config module from {config_path!r}."
            )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return dict(mod.config)
    finally:
        sys.path.pop(0)
        sys.dont_write_bytecode = previous_dont_write_bytecode
        for name in isolated_modules:
            sys.modules.pop(name, None)
        sys.modules.update(previous_modules)


def _local_source_module_names(local_source: Path) -> tuple[str, ...]:
    """Return captured module names from parents to children for isolation."""
    names: set[str] = set()
    for path in local_source.rglob("*.py"):
        relative = path.relative_to(local_source)
        parts = relative.parts[:-1]
        if path.name != "__init__.py":
            parts = (*parts, path.stem)
        for length in range(1, len(parts) + 1):
            names.add(".".join(parts[:length]))
    return tuple(sorted(names, key=lambda name: (name.count("."), name)))


def _populate_dataclass(
    config_cls: type[ConfigT],
    raw_config: dict[str, Any],
    *,
    source_path: str | None = None,
) -> ConfigT:
    field_names = {
        field.name
        for field in fields(config_cls)
        if field.metadata.get("artifact", True)
    }
    unknown_fields = sorted(set(raw_config) - field_names)
    if unknown_fields:
        raise ValueError(f"Unknown config fields: {unknown_fields}")
    values = deepcopy(raw_config)
    agent_configs = values.get("agent_configs")
    if agent_configs is None:
        raise ValueError("config.agent_configs must be provided in the config file.")
    if not isinstance(agent_configs, list) or not agent_configs:
        raise ValueError("config.agent_configs must be a non-empty list.")
    values["num_agents"] = len(agent_configs)
    config = config_cls(**values, source_path=source_path)

    if not isinstance(config.env_name, str) or config.env_name not in BUILTIN_ENVS:
        available = ", ".join(BUILTIN_ENVS)
        raise ValueError(
            f"Unknown config.env_name={config.env_name!r}. Available environments: "
            f"{available}."
        )

    if type(config.episodes_per_batch) is not int or config.episodes_per_batch < 1:
        if config.episodes_per_batch == 0:
            raise ValueError("config.episodes_per_batch must be set by the user.")
        raise ValueError("config.episodes_per_batch must be a positive integer.")

    if type(config.episode_length) is not int or config.episode_length < 1:
        raise ValueError("config.episode_length must be a positive integer.")

    if not isinstance(config.profile_data, dict) or not config.profile_data:
        raise ValueError("config.profile_data must be a non-empty dict.")

    if type(config.data_storage) is not str or config.data_storage not in {
        "auto",
        "memory",
        "disk",
    }:
        raise ValueError(
            "config.data_storage must be 'auto', 'memory', or 'disk'."
        )

    for name in (
        "seed",
        "split_seed",
        "evaluation_seed",
    ):
        value = getattr(config, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"config.{name} must be a non-negative integer.")
    for name in (
        "chunk_updates",
        "checkpoint_every_chunks",
        "validation_every_chunks",
    ):
        value = getattr(config, name)
        if type(value) is not int or value <= 0:
            raise ValueError(f"config.{name} must be a positive integer.")
    if type(config.debug_per_update) is not bool:
        raise TypeError("config.debug_per_update must be bool.")
    if not isinstance(config.selection_metric, str) or not config.selection_metric:
        raise ValueError("config.selection_metric must be non-empty text.")
    if config.selection_direction not in {"minimize", "maximize"}:
        raise ValueError(
            "config.selection_direction must be 'minimize' or 'maximize'."
        )
    if not isinstance(config.run_root, str) or not config.run_root:
        raise ValueError("config.run_root must be a non-empty string.")
    if config.run_name is not None and (
        not isinstance(config.run_name, str) or not config.run_name
    ):
        raise ValueError("config.run_name must be None or a non-empty string.")
    if config.run_name is not None and (
        config.run_name in {".", ".."}
        or "/" in config.run_name
        or "\\" in config.run_name
    ):
        raise ValueError("config.run_name must be one filesystem name.")
    if config.tracking_mode not in {"disabled", "offline", "online"}:
        raise ValueError(
            "config.tracking_mode must be 'disabled', 'offline', or 'online'."
        )
    if not isinstance(config.tracking_project, str) or not config.tracking_project:
        raise ValueError("config.tracking_project must be non-empty text.")
    if config.tracking_entity is not None and (
        not isinstance(config.tracking_entity, str) or not config.tracking_entity
    ):
        raise ValueError("config.tracking_entity must be non-empty text or None.")
    if config.tracking_mode != "disabled" and config.tracking_entity is None:
        raise ValueError(
            "W&B offline/online tracking requires an explicit tracking_entity."
        )

    if hasattr(config, "policy_variant") and not isinstance(
        config.policy_variant,
        str,
    ):
        raise TypeError("config.policy_variant must be a string.")
    return config


def load_config(config_path: str) -> Any:
    source_path = str(Path(config_path).resolve())
    raw_config = _load_raw_config(source_path)
    entry = get_algorithm(raw_config.get("algorithm"))
    return _populate_dataclass(
        entry.config_type,
        raw_config,
        source_path=source_path,
    )
