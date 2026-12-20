"""Minimal primal-dual MAPPO smoke config for HEMS."""

from sageflex.algorithms.mappo import PRDL_MAPPO
from tests.configs.hems.mappo_smoke import config as mappo_config


config = {
    **mappo_config,
    "data_path": "hems",
    "algorithm": PRDL_MAPPO,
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
    "constraint_penalties": {},
    "dual_learning_rates": {
        "soc_step": 1.0,
        "soc_end": 1.0,
        "temp_step": 1.0,
        "temp_end": 1.0,
        "gen_ramp": 0.0,
        "substation": 1.0,
    },
    "dual_updates": 1,
    "policy_updates_per_dual_update": 1,
}
config.pop("training_updates")
