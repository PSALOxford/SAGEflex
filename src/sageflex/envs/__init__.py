"""Environment exports and factory helpers."""

from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.differentiability import (
    DifferentiabilitySignature,
    DISTNET_V0_DIFFERENTIABILITY,
    HEMS_V0_ACTION_DIFFERENTIABILITY,
    TRANSDISTNET_V0_DIFFERENTIABILITY,
)
from sageflex.envs.environment_definition import (
    AccountingOutput,
    CoreTransition,
    DEFAULT_ENVIRONMENT_DEFINITION,
    EnvironmentDefinition,
    NetworkStateUpdate,
    NetworkStep,
    TelemetryField,
    TransitionContext,
)
from sageflex.envs.hems import HEMS
from sageflex.envs.interface import EnvInterfaceError, validate_env
from sageflex.envs.layout import AgentDeviceMapping
from sageflex.envs.registry import ENVS, register_env
from sageflex.envs.trans_distnet_env import TransDistNetEnv


__all__ = (
    "AccountingOutput",
    "AgentDeviceMapping",
    "CoreTransition",
    "DEFAULT_ENVIRONMENT_DEFINITION",
    "DISTNET_V0_DIFFERENTIABILITY",
    "DifferentiabilitySignature",
    "DistNetEnv",
    "ENVS",
    "EnvironmentDefinition",
    "EnvInterfaceError",
    "HEMS",
    "HEMS_V0_ACTION_DIFFERENTIABILITY",
    "NetworkStateUpdate",
    "NetworkStep",
    "TelemetryField",
    "TransDistNetEnv",
    "TRANSDISTNET_V0_DIFFERENTIABILITY",
    "TransitionContext",
    "make_training_env",
    "register_env",
    "validate_env",
)


def make_training_env(config, mode: str):
    env_name = getattr(config, "env_name", None)
    network_name = str(config.network_name).strip()
    if not network_name:
        raise ValueError("config.network_name must be provided.")

    if env_name is None:
        env_key = network_name.lower()
        env_cls = ENVS.get(env_key, DistNetEnv)
    else:
        env_key = str(env_name).strip().lower()
        if not env_key:
            raise ValueError("config.env_name must not be empty when provided.")
        if env_key not in ENVS:
            registered = ", ".join(sorted(ENVS))
            raise ValueError(
                f"Unknown config.env_name={env_name!r}. Registered environments: {registered}"
            )
        env_cls = ENVS[env_key]

    common_kwargs = dict(
        agent_configs=config.agent_configs,
        mode=mode,
        network_name=network_name,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
        episode_provider=getattr(config, "episode_provider", None),
    )
    common_kwargs.update(dict(getattr(config, "env_kwargs", {}) or {}))

    env = env_cls(**common_kwargs)
    if int(env.episode_length) != int(config.episode_length):
        raise ValueError(
            f"config.episode_length={config.episode_length} does not match the "
            f"environment horizon {env.episode_length}. Set env_kwargs['hours'] "
            "and env_kwargs['dt'] consistently."
        )
    validate_env(env)
    return env
