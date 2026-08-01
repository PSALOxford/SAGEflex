"""Shared config loading helpers for training and evaluation runners."""

from __future__ import annotations

import importlib.util
from dataclasses import fields
from typing import Any, TypeVar

from sageflex.algorithms.catalog import get_algorithm
from sageflex.envs.registry import BUILTIN_ENVS

ConfigT = TypeVar("ConfigT")


def _load_raw_config(config_path: str) -> dict[str, Any]:
    spec = importlib.util.spec_from_file_location("cfg", config_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load config module from {config_path!r}.")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.config)


def _populate_dataclass(config_cls: type[ConfigT], raw_config: dict[str, Any]) -> ConfigT:
    config = config_cls()
    field_names = {field.name for field in fields(config_cls)}
    unknown_fields = sorted(set(raw_config) - field_names)
    if unknown_fields:
        raise ValueError(f"Unknown config fields: {unknown_fields}")
    for key, value in raw_config.items():
        setattr(config, key, value)

    if getattr(config, "agent_configs", None) is None:
        raise ValueError("config.agent_configs must be provided in the config file.")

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

    if hasattr(config, "policy_variant"):
        if not isinstance(config.policy_variant, str):
            raise TypeError("config.policy_variant must be a string.")
    if hasattr(config, "num_agents"):
        config.num_agents = len(config.agent_configs)
    return config


def load_config(config_path: str) -> Any:
    raw_config = _load_raw_config(config_path)
    entry = get_algorithm(raw_config.get("algorithm"))
    return _populate_dataclass(entry.config_type, raw_config)
