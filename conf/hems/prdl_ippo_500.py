"""Complete 500-update primal-dual IPPO experiment for HEMS."""

from sageflex.algorithms.ippo import PRDL_IPPO_DEFINITION
from ippo_500 import config as ippo_config


config = {
    **ippo_config,
    "data_path": "hems",
    "algorithm": PRDL_IPPO_DEFINITION,
    "feasibility_tolerance": 1e-3,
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
    "dual_learning_rates": {
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 0.0,
        "substation": 150.0,
    },
    # 20 dual updates x 25 policy updates = 500 policy updates.
    "dual_updates": 20,
    "policy_updates_per_dual_update": 25,
    "run_name": "prdl_ippo_hems_500",
}

# These fields belong only to fixed-penalty IPPO.
del config["constraint_penalties"]
del config["training_updates"]
