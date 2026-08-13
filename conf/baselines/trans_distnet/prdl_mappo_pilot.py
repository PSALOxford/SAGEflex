"""Case14 + IEEE13 prdl-mappo practical-pilot science baseline.

This uses the default coupled-network task, not the manually stressed demo
case. The budget calibrates the protocol and does not claim convergence.
"""

from sageflex.envs import TransDistNetEnv
from sageflex.experiments.example_fleets import heterogeneous_grid_agent_configs
from sageflex.envs.trans_distnet_env import EnvParams


SCIENCE_INTENT = {
    "baseline_id": "trans-distnet-prdl-mappo-pilot-v2",
    "budget_tier": "practical_pilot",
    "claim": "protocol calibration; convergence is not claimed",
    "differentiability": "pending",
}


config = dict(
    data_path="trans_distnet",
    algorithm="prdl-mappo",
    critic_input_mode="global_state_plus_local",
    feasibility_tolerance=1e-3,
    environment=TransDistNetEnv,
    network_name="ieee13",
    action_type="continuous",
    seed=3,
    split_seed=20260801,
    evaluation_seed=314159,
    selection_strategy="validation",
    validation_seeds=(271828, 161803, 577215),
    hours=24,
    dt=0.25,
    profile_data={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {"distribution_demand": "shared", "transmission_demand": "shared"},
        },
        "assignment_seed": 42,
    },
    data_storage="auto",
    learning_rate=1e-3,
    num_parallel_envs=16,
    num_dual_iterations=6,
    primal_steps_per_dual=10,
    ppo_epochs=4,
    num_minibatches=4,
    chunk_updates=10,
    checkpoint_every_chunks=1,
    validation_every_chunks=2,
    validation_prop=0.25,
    test_prop=0.25,
    tracking_mode="disabled",
    tracking_entity=None,
    constraint_lrs={
        "soc_step": 150.0,
        "soc_end": 150.0,
        "temp_step": 150.0,
        "temp_end": 150.0,
        "gen_ramp": 150.0,
        "distribution_voltage": 150.0,
        "transmission_voltage": 150.0,
        "transmission_lineflow": 150.0,
        "network_failure": 0.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.003,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    env_kwargs={
        "env_params": EnvParams(
            feeder_base_load_scale=0.2,
            distribution_pf_mode="forward",
        ),
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)
