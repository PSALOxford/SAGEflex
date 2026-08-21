"""Standalone-comparable IEEE-123 primal-dual GradMA experiment."""

from sageflex.algorithms.gradma import PRDL_GRADMA_DEFINITION
from prdl_gradmap_ieee123 import _standalone_comparison_config


config = {
    **_standalone_comparison_config(),
    "algorithm": PRDL_GRADMA_DEFINITION,
    "learning_rate": 2e-3,
    "entropy_coefficient": 0.01,
    "initial_log_std": -2.0,
    "dual_updates": 20,
    "policy_updates_per_dual_update": 60,
    "dual_learning_rates": {
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "voltage": 150.0,
    },
    "hidden_dim": 16,
    "activation": "tanh",
    "checkpoint_interval_chunks": 120,
    "validation_interval_chunks": 120,
    "run_name": "prdl_gradma_ieee123_1000_agents",
}
