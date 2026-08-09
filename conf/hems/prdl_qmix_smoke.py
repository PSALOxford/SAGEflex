"""One-update primal-dual QMIX/HEMS smoke experiment."""

from qmix_smoke import config as qmix_config


config = {
    "data_path": "hems",
    **qmix_config,
    "algorithm": "prdl-qmix",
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
    "num_dual_iterations": 1,
    "primal_steps_per_dual": 1,
    "run_name": "prdl_qmix_hems_smoke",
}

del config["constraint_coeffs"]
del config["num_primal_steps"]
