"""Minimal TransDistNet prdl-mappo smoke config."""

from sageflex.envs import TransDistNetEnv
from sageflex.experiments.example_fleets import heterogeneous_grid_agent_configs
from sageflex.envs.trans_distnet_env import EnvParams


# The primal-dual trainer vmaps rollouts over batch_size, so this is the
# number of parallel environment episodes collected per primal update.
parallel_envs = 1
constraint_lrs = {
    "soc_step": 0.0,
    "soc_end": 0.0,
    "temp_step": 0.0,
    "temp_end": 0.0,
    "gen_ramp": 0.0,
    "distribution_voltage": 1000.0,
    "transmission_voltage": 0.0,
    "transmission_lineflow": 2000.0,
}

config = dict(
    data_path="trans_distnet",
    algorithm="prdl-mappo",
    critic_input_mode="global_state_plus_local",
    feasibility_tolerance=1e-3,
    environment=TransDistNetEnv,
    network_name="ieee13",
    action_type="continuous",
    action_nbins=5,
    seed=11,
    selection_strategy="final",
    validation_seeds=(),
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
    learning_rate=1e-3,
    num_parallel_envs=parallel_envs,
    num_dual_iterations=1,
    primal_steps_per_dual=1,
    ppo_epochs=1,
    num_minibatches=1,
    test_prop=4 / 8,
    run_name="smoke",
    constraint_lrs=constraint_lrs,
    gamma=0.9999,
    gae_lambda=0.95,
    clip_eps=0.2,
    ent_coef=0.002,
    vf_coef=0.25,
    max_grad_norm=0.5,
    init_log_std=0.0,
    env_kwargs={
        "env_params": EnvParams(
            feeder_base_load_scale=0.2,
            distribution_pf_mode="forward",
            transmission_v_min=0.94,
            transmission_v_max=1.06,
            transmission_line_mva_limit=158.0,
        ),
    },
    agent_configs=heterogeneous_grid_agent_configs(),
)
