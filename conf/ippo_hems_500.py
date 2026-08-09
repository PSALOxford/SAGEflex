"""Complete local IPPO/HEMS run used for algorithm comparisons."""

from ippo_hems import config as base_config


config = {
    **base_config,
    "hidden_dim": 16,
    "agent_parameter_groups": {
        "home_0": "shared_home_policy",
        "home_1": "shared_home_policy",
        "home_2": "shared_home_policy",
    },
    "tracking_mode": "disabled",
    "run_name": "ippo_hems_500",
}
