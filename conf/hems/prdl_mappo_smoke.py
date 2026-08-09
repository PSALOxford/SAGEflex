"""Minimal primal-dual MAPPO smoke config for HEMS."""

from mappo_smoke import config as mappo_config


config = {
    "data_path": "hems",
    **mappo_config,
    "algorithm": "prdl-mappo",
    "feasibility_tolerance": 1e-3,
    "profile_data": {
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
    "constraint_coeffs": {},
    "constraint_lrs": {
        "soc_step": 1.0,
        "soc_end": 1.0,
        "temp_step": 1.0,
        "temp_end": 1.0,
        "gen_ramp": 0.0,
        "substation": 1.0,
    },
    "num_dual_iterations": 1,
    "primal_steps_per_dual": 1,
}
config.pop("num_primal_steps")
