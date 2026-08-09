"""Complete local MAPPO/HEMS run with a centralized value function."""

from ippo_hems import config as base_config


config = {
    **base_config,
    "algorithm": "mappo",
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
