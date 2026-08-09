"""Strict construction of built-in and explicit project-local environments."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Final

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.device_catalog import AgentSpec, DeviceSpec
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.hems import HEMS
from sageflex.envs.tools.env_base import SAGEflexBase
from sageflex.envs.tools.interface import validate_env
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC, EnvLogic
from sageflex.envs.trans_distnet_env import TransDistNetEnv


BUILTIN_ENVS: Final = MappingProxyType(
    {
        "distnet": DistNetEnv,
        "hems": HEMS,
        "trans_distnet": TransDistNetEnv,
    }
)

_REQUIRED_CONFIG_FIELDS = (
    "action_nbins",
    "action_type",
    "agent_configs",
    "dt",
    "env_kwargs",
    "env_name",
    "episode_length",
    "hours",
    "network_name",
)
_FACTORY_ARGUMENTS = {
    "action_nbins",
    "action_type",
    "agent_configs",
    "dt",
    "episode_provider",
    "hours",
    "mode",
    "network_name",
}
_CUSTOM_ENV_NAME = re.compile(r"[a-z][a-z0-9_]*")


def resolve_environment_type(config: Any) -> type[SAGEflexBase]:
    """Resolve one built-in or explicit project-local environment class."""
    env_name = getattr(config, "env_name", None)
    environment_type = getattr(config, "environment_type", None)
    if environment_type is None:
        if not isinstance(env_name, str) or env_name not in BUILTIN_ENVS:
            available = ", ".join(BUILTIN_ENVS)
            raise ValueError(
                f"Unknown config.env_name={env_name!r}. Available environments: "
                f"{available}."
            )
        return BUILTIN_ENVS[env_name]

    if not isinstance(environment_type, type):
        raise TypeError("config.environment_type must be an environment class.")
    if not issubclass(environment_type, SAGEflexBase):
        raise TypeError(
            "config.environment_type must inherit sageflex.envs.SAGEflexBase."
        )
    qualified_name = getattr(environment_type, "__qualname__", "")
    if not qualified_name or "<locals>" in qualified_name:
        raise TypeError(
            "config.environment_type must be a module-level class, not a "
            "function-local class."
        )
    if (
        not isinstance(env_name, str)
        or _CUSTOM_ENV_NAME.fullmatch(env_name) is None
    ):
        raise ValueError(
            "A project-local config.env_name must match "
            "'[a-z][a-z0-9_]*'."
        )
    if env_name in BUILTIN_ENVS:
        raise ValueError(
            f"Project-local environment_type cannot replace built-in name "
            f"{env_name!r}. Choose a unique config.env_name."
        )
    if environment_type in BUILTIN_ENVS.values():
        builtin_name = next(
            name for name, env_type in BUILTIN_ENVS.items()
            if env_type is environment_type
        )
        raise ValueError(
            f"Built-in {environment_type.__name__} must use "
            f"config.env_name={builtin_name!r} without environment_type."
        )
    return environment_type


def resolve_env_specs(config: Any) -> tuple[AgentSpec, tuple[DeviceSpec, ...]]:
    """Resolve the same class-level profile specs used by environment build."""
    env_type = resolve_environment_type(config)
    env_kwargs = getattr(config, "env_kwargs", None)
    if not isinstance(env_kwargs, dict):
        raise TypeError("config.env_kwargs must be a dict.")
    env_logic = env_kwargs.get("env_logic", DEFAULT_ENV_LOGIC)
    if not isinstance(env_logic, EnvLogic):
        raise TypeError("config.env_kwargs['env_logic'] must be an EnvLogic.")
    agent_spec = (
        env_logic.agent_spec
        if env_type.agent_spec is None
        else env_type.agent_spec
    )
    device_specs = (
        env_logic.device_specs
        if env_type.device_specs is None
        else env_type.device_specs
    )
    return agent_spec, device_specs


def make_env(
    config: Any,
    *,
    mode: str,
    episode_provider: BaseEpisodeProvider,
):
    """Build the exact environment class selected by ``config``."""
    if mode not in ("train", "test"):
        raise ValueError("mode must be exactly 'train' or 'test'.")

    missing_fields = [
        field_name
        for field_name in _REQUIRED_CONFIG_FIELDS
        if not hasattr(config, field_name)
    ]
    if missing_fields:
        raise ValueError(f"Environment config is missing fields: {missing_fields}")

    env_type = resolve_environment_type(config)

    network_name = config.network_name
    if not isinstance(network_name, str) or not network_name.strip():
        raise ValueError("config.network_name must be a non-empty string.")

    env_kwargs = config.env_kwargs
    if not isinstance(env_kwargs, dict):
        raise TypeError("config.env_kwargs must be a dict.")
    if not isinstance(episode_provider, BaseEpisodeProvider):
        raise TypeError("episode_provider must implement BaseEpisodeProvider.")
    conflicting_kwargs = sorted(_FACTORY_ARGUMENTS.intersection(env_kwargs))
    if conflicting_kwargs:
        raise ValueError(
            "config.env_kwargs cannot override factory arguments: "
            f"{conflicting_kwargs}"
        )

    env = env_type(
        agent_configs=config.agent_configs,
        hours=config.hours,
        dt=config.dt,
        mode=mode,
        network_name=network_name,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
        episode_provider=episode_provider,
        **env_kwargs,
    )
    if int(env.episode_length) != int(config.episode_length):
        raise ValueError(
            f"Derived config.episode_length={config.episode_length} does not "
            f"match the environment horizon {env.episode_length}. The "
            "environment must preserve config.hours and config.dt."
        )
    validate_env(env)
    return env
