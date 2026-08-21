"""Minimal MAPPO smoke config for the grouped-agent HEMS environment."""

from sageflex.algorithms.mappo import MAPPO_DEFINITION
from ippo_smoke import config as ippo_config


config = {
    "data_path": "hems",
    **ippo_config,
    "algorithm": MAPPO_DEFINITION,
    "profile_assignments": {
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {
                "demand": "shared",
                "solar": "shared",
                "heat_pump": "shared",
            },
            "network": {},
        },
        "assignment_seed": 42,
    },
    "critic_input_mode": "joint_obs_plus_local",
}
