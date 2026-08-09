"""One-update primal-dual QMIX/HEMS smoke experiment."""

from qmix_smoke import config as qmix_config


config = {
    **qmix_config,
    "algorithm": "prdl-qmix",
    "constraint_regime": "hard",
    "feasibility_tolerance": 1e-3,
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
