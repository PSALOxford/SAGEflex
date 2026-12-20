"""Complete local IPPO/HEMS run used for algorithm comparisons."""

from tests.configs.hems.ippo import config as base_config


config = {
    **base_config,
    "data_path": "hems",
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
    "hidden_dims": (16, 16),
    "agent_parameter_groups": {
        "home_0": "shared_home_policy",
        "home_1": "shared_home_policy",
        "home_2": "shared_home_policy",
    },
    "tracking_mode": "disabled",
    "run_name": "ippo_hems_500",
}
