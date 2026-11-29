"""Train MAPPO on the same battery-arbitrage problem as IPPO."""

from sageflex.algorithms.mappo import MAPPO
from ippo_arbitrage import config as ippo_config


config = {
    **ippo_config,
    "algorithm": MAPPO,
    "critic_input_mode": "joint_obs_plus_local",
    "run_name": "mappo_arbitrage",
}
