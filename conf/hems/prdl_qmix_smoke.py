"""One-update primal-dual QMIX/HEMS smoke experiment."""

from sageflex.algorithms.qmix import PRDL_QMIX_DEFINITION
from qmix_smoke import config as qmix_config


config = {
    **qmix_config,
    "data_path": "hems",
    "algorithm": PRDL_QMIX_DEFINITION,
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
    "dual_updates": 1,
    "policy_updates_per_dual_update": 1,
    "run_name": "prdl_qmix_hems_smoke",
}

del config["constraint_penalties"]
del config["training_updates"]
