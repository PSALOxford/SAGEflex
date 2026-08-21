"""Complete local MAPPO/HEMS run with a centralized value function."""

from sageflex.algorithms.mappo import MAPPO_DEFINITION
from ippo import config as base_config


config = {
    "data_path": "hems",
    **base_config,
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
    "hidden_dim": 16,
    "agent_parameter_groups": {
        "home_0": "shared_home_policy",
        "home_1": "shared_home_policy",
        "home_2": "shared_home_policy",
    },
    "tracking_mode": "disabled",
    "run_name": "mappo_hems_500",
}
