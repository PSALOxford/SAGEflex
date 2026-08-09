"""Complete 500-update primal-dual IPPO experiment for HEMS."""

from ippo_500 import config as ippo_config


config = {
    "data_path": "hems",
    **ippo_config,
    "algorithm": "prdl-ippo",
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
    "constraint_lrs": {
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 0.0,
        "substation": 150.0,
        "network_failure": 0.0,
    },
    # 20 dual updates x 25 policy updates = 500 policy updates.
    "num_dual_iterations": 20,
    "primal_steps_per_dual": 25,
    "run_name": "prdl_ippo_hems_500",
}

# These fields belong only to fixed-penalty IPPO.
del config["constraint_coeffs"]
del config["num_primal_steps"]
