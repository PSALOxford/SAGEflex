"""Primal-dual GradMA baseline for the IEEE-13 comparison."""

from sageflex.algorithms.gradma import PRDL_GRADMA
from prdl_gradmap_ieee13 import _comparison_config


config = {
    **_comparison_config(),
    "algorithm": PRDL_GRADMA,
    "learning_rate": 2e-3,
    "entropy_coefficient": 0.01,
    "initial_log_std": -2.0,
    # None uses num_parallel_envs; a larger integer multiple accumulates
    # gradients across parallel groups before one clipping/Adam step.
    "episode_batch_size": None,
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
    "hidden_dims": (16,),
    "activation": "tanh",
    "run_name": "prdl_gradma_ieee13_10_agents",
}
