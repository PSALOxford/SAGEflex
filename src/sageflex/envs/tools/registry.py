"""Strict construction of the built-in SAGEflex environments."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Final

from sageflex.data.providers import BaseEpisodeProvider
from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.hems import HEMS
from sageflex.envs.tools.interface import validate_env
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
    "env_kwargs",
    "env_name",
    "episode_length",
    "network_name",
)
_FACTORY_ARGUMENTS = {
    "action_nbins",
    "action_type",
    "agent_configs",
    "episode_provider",
    "mode",
    "network_name",
}


def make_env(
    config: Any,
    *,
    mode: str,
    episode_provider: BaseEpisodeProvider,
):
    """Build the exact built-in environment named by ``config.env_name``."""
    if mode not in ("train", "test"):
        raise ValueError("mode must be exactly 'train' or 'test'.")

    missing_fields = [
        field_name
        for field_name in _REQUIRED_CONFIG_FIELDS
        if not hasattr(config, field_name)
    ]
    if missing_fields:
        raise ValueError(f"Environment config is missing fields: {missing_fields}")

    env_name = config.env_name
    if not isinstance(env_name, str) or env_name not in BUILTIN_ENVS:
        available = ", ".join(BUILTIN_ENVS)
        raise ValueError(
            f"Unknown config.env_name={env_name!r}. Available environments: "
            f"{available}."
        )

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

    env_type = BUILTIN_ENVS[env_name]
    env = env_type(
        agent_configs=config.agent_configs,
        mode=mode,
        network_name=network_name,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
        episode_provider=episode_provider,
        **env_kwargs,
    )
    if int(env.episode_length) != int(config.episode_length):
        raise ValueError(
            f"config.episode_length={config.episode_length} does not match the "
            f"environment horizon {env.episode_length}. Set env_kwargs['hours'] "
            "and env_kwargs['dt'] consistently."
        )
    validate_env(env)
    return env
