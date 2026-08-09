"""Minimal MAPPO smoke config for the grouped-agent HEMS environment."""

from ippo_hems_smoke import config as ippo_config


config = {
    **ippo_config,
    "algorithm": "mappo",
    "critic_input_mode": "joint_obs_plus_local",
}
