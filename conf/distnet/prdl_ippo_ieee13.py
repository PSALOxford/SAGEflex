"""Primal-dual IPPO baseline for the shared 10-agent IEEE-13 comparison."""

from sageflex.algorithms.ippo import PRDL_IPPO_DEFINITION
from prdl_gradmap_ieee13 import _comparison_config


config = {
    **_comparison_config(),
    "algorithm": PRDL_IPPO_DEFINITION,
    "learning_rate": 5e-4,
    "dual_updates": 40,
    "policy_updates_per_dual_update": 30,
    "dual_learning_rates": {
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "voltage": 150.0,
    },
    "gamma": 0.9999,
    "gae_lambda": 0.95,
    "ppo_epochs": 80,
    "num_minibatches": 1,
    "clip_epsilon": 0.2,
    "entropy_coefficient": 0.005,
    "value_loss_coefficient": 0.25,
    "initial_log_std": 0.0,
    "hidden_dim": 16,
    "activation": "tanh",
    "anneal_learning_rate": False,
    "agent_parameter_groups": {},
    "run_name": "prdl_ippo_ieee13_10_agents",
}
