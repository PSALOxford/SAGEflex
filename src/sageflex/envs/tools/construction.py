"""Build environments selected directly by Python configuration."""

from __future__ import annotations

from typing import Any

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.device_catalog import AgentSpec, DeviceSpec
from sageflex.envs.tools.env_base import SAGEflexBase
from sageflex.envs.tools.interface import validate_env
from sageflex.envs.tools.logic import DEFAULT_ENV_LOGIC, EnvLogic


_REQUIRED_CONFIG_FIELDS = (
    "discrete_action_bins",
    "action_type",
    "agent_configs",
    "dt",
    "environment",
    "environment_options",
    "episode_length",
    "hours",
    "network_name",
)
_CONSTRUCTION_ARGUMENTS = {
    "discrete_action_bins",
    "action_type",
    "agent_configs",
    "dt",
    "episode_provider",
    "hours",
    "data_split",
    "network_name",
}


def require_environment_class(config: Any) -> type[SAGEflexBase]:
    """Return the explicit module-level environment class from one config."""
    environment_class = getattr(config, "environment", None)
    if not isinstance(environment_class, type):
        raise TypeError(
            "config.environment must be an environment class imported "
            "or defined by the Python config."
        )
    if not issubclass(environment_class, SAGEflexBase):
        raise TypeError(
            "config.environment must inherit sageflex.envs.SAGEflexBase."
        )
    qualified_name = environment_class.__qualname__
    if "<locals>" in qualified_name:
        raise TypeError(
            "config.environment must be a module-level class, not a "
            "function-local class."
        )
    return environment_class


def resolve_environment_profile_specs(
    config: Any,
    environment_class: type[SAGEflexBase],
) -> tuple[AgentSpec, tuple[DeviceSpec, ...]]:
    """Resolve the class-level profile specs used by environment construction."""
    environment_options = getattr(config, "environment_options", None)
    if not isinstance(environment_options, dict):
        raise TypeError("config.environment_options must be a dict.")
    env_logic = environment_options.get("env_logic", DEFAULT_ENV_LOGIC)
    if not isinstance(env_logic, EnvLogic):
        raise TypeError("config.environment_options['env_logic'] must be an EnvLogic.")
    agent_spec = (
        env_logic.agent_spec
        if environment_class.agent_spec is None
        else environment_class.agent_spec
    )
    device_specs = (
        env_logic.device_specs
        if environment_class.device_specs is None
        else environment_class.device_specs
    )
    return agent_spec, device_specs


def build_environment(
    config: Any,
    *,
    data_split: str,
    episode_provider: BaseEpisodeProvider,
) -> SAGEflexBase:
    """Build the exact environment class referenced by ``config``."""
    if data_split not in ("train", "test"):
        raise ValueError("data_split must be exactly 'train' or 'test'.")

    missing_fields = [
        field_name
        for field_name in _REQUIRED_CONFIG_FIELDS
        if not hasattr(config, field_name)
    ]
    if missing_fields:
        raise ValueError(f"Environment config is missing fields: {missing_fields}")

    environment_class = require_environment_class(config)
    network_name = config.network_name
    if not isinstance(network_name, str) or not network_name.strip():
        raise ValueError("config.network_name must be a non-empty string.")

    environment_options = config.environment_options
    if not isinstance(environment_options, dict):
        raise TypeError("config.environment_options must be a dict.")
    if not isinstance(episode_provider, BaseEpisodeProvider):
        raise TypeError("episode_provider must implement BaseEpisodeProvider.")
    conflicting_kwargs = sorted(_CONSTRUCTION_ARGUMENTS.intersection(environment_options))
    if conflicting_kwargs:
        raise ValueError(
            "config.environment_options cannot override construction arguments: "
            f"{conflicting_kwargs}"
        )

    env = environment_class(
        agent_configs=config.agent_configs,
        hours=config.hours,
        dt=config.dt,
        data_split=data_split,
        network_name=network_name,
        action_type=config.action_type,
        discrete_action_bins=config.discrete_action_bins,
        episode_provider=episode_provider,
        **environment_options,
    )
    if int(env.episode_length) != int(config.episode_length):
        raise ValueError(
            f"Derived config.episode_length={config.episode_length} does not "
            f"match the environment horizon {env.episode_length}. The "
            "environment must preserve config.hours and config.dt."
        )
    validate_env(env)
    return env
