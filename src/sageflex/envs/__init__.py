"""Environment exports and factory helpers."""

from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.hems import HEMS
from sageflex.envs.interface import EnvInterfaceError, validate_env
from sageflex.envs.registry import ENVS, register_env
from sageflex.envs.trans_distnet_env import TransDistNetEnv


def make_training_env(config, mode: str):
    env_name = getattr(config, "env_name", None)
    env_key = str(env_name if env_name is not None else config.network_name).strip().lower()
    network_name = str(config.network_name).strip()
    if not env_key:
        raise ValueError("config.env_name or config.network_name must be provided.")
    if not network_name:
        raise ValueError("config.network_name must be provided.")

    # Look up a registered env class by name; unknown feeder names (e.g. "ieee13")
    # fall through to DistNetEnv, which receives network_name as the topology
    # selector. Custom envs can use config.env_name while network_name keeps its
    # feeder/topology meaning.
    env_cls = ENVS.get(env_key, DistNetEnv)

    common_kwargs = dict(
        agent_configs=config.agent_configs,
        mode=mode,
        network_name=config.network_name,
        data_size=config.data_size,
        test_prop=config.test_prop,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
    )
    common_kwargs.update(dict(getattr(config, "env_kwargs", {}) or {}))

    env = env_cls(**common_kwargs)
    validate_env(env)
    return env


__all__ = [
    "DistNetEnv",
    "HEMS",
    "TransDistNetEnv",
    "make_training_env",
    "EnvInterfaceError",
    "validate_env",
    "register_env",
]
