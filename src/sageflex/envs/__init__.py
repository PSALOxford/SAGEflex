"""Environment exports and factory helpers."""

from sageflex.envs.distnet_env import DistNetEnv
from sageflex.envs.hems import HEMS


def make_training_env(config, mode: str):
    network_name = str(config.network_name).strip().lower()
    if not network_name:
        raise ValueError("config.network_name must be provided.")

    common_kwargs = dict(
        agent_configs=config.agent_configs,
        mode=mode,
        network_name=config.network_name,
        data_size=config.data_size,
        test_prop=config.test_prop,
        action_type=config.action_type,
        action_nbins=config.action_nbins,
    )

    if network_name == "hems":
        return HEMS(**common_kwargs)
    return DistNetEnv(**common_kwargs)


__all__ = ["DistNetEnv", "HEMS", "make_training_env"]
