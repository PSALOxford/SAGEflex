"""Environment exports and factory helpers."""

from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.hems import HEMS
from sageflex.envs.interface import EnvInterfaceError, validate_env
from sageflex.envs.registry import ENVS, register_env


def make_training_env(config, mode: str):
    network_name = str(config.network_name).strip().lower()
    if not network_name:
        raise ValueError("config.network_name must be provided.")

    # Look up a registered env class by name; unknown names (e.g. "ieee13", "ieee33")
    # fall through to DistNetEnv which receives network_name as a topology selector.
    # Custom envs can be registered with @register_env("my_env") and selected via
    # config.network_name = "my_env".
    env_cls = ENVS.get(network_name, DistNetEnv)

    common_kwargs = dict(
        agent_configs=config.agent_configs,
        mode=mode,
        network_name=config.network_name,
        data_size=config.data_size,
        test_prop=config.test_prop,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
    )

    env = env_cls(**common_kwargs)
    validate_env(env)
    return env


__all__ = [
    "DistNetEnv",
    "HEMS",
    "make_training_env",
    "EnvInterfaceError",
    "validate_env",
    "register_env",
]
