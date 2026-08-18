"""Unconstrained baseline for hierarchical case14 + IEEE13 TransDistNet."""

from copy import deepcopy

from prdl_mappo import config as constrained_config


network_constraint_names = (
    "distribution_voltage",
    "transmission_voltage",
    "transmission_lineflow",
)

config = deepcopy(constrained_config)
config["data_path"] = "trans_distnet"
config["profile_assignments"] = {
    # Required: create and verify this package before training.
    "assignment": {
        "agents": "shared",
        "devices": {
            "demand": "shared",
            "solar": "shared",
            "heat_pump": "shared",
        },
        "network": {
            "distribution_demand": "shared",
            "transmission_demand": "shared",
        },
    },
    "assignment_seed": 42,
}
config["run_name"] = "network_unconstrained"
config["dual_learning_rates"] = dict(constrained_config["dual_learning_rates"])
for name in network_constraint_names:
    config["dual_learning_rates"][name] = 0.0
