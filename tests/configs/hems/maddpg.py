"""HEMS configuration for testing the EV project's MADDPG learner."""

from sageflex.envs import HEMS

from algorithms.maddpg import MADDPG

config = dict(
    data_path="tutorial_maddpg_24h",
    algorithm=MADDPG,
    environment=HEMS,
    network_name="hems",
    action_type="continuous",
    seed=42,
    training_episode_order_seed=42,
    evaluation_seed=12345,
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,
    num_parallel_envs=64,
    total_updates=500,
    steps_per_environment_per_update=96,
    gradient_steps_per_update=80,
    hidden_dims=(64, 64),
    actor_hidden_dims=None,  # e.g. (128, 64, 32)
    critic_hidden_dims=None,  # e.g. (256, 128)
    actor_learning_rate=3e-4,
    critic_learning_rate=1e-3,
    replay_capacity=262_144,
    replay_batch_size=4096,
    n_step=8,
    uniform_warmup_updates=1,
    exploration_initial_std=0.10,
    exploration_final_std=0.02,
    exploration_decay_updates=200,
    target_tau=0.005,
    gamma=0.9999,
    max_gradient_norm=0.5,
    validation_fraction=2 / 8,
    updates_per_chunk=10,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=5,
    data_storage="memory",
    tracking_mode="disabled",
    runs_directory="runs",
    constraint_penalties={
        "soc_step": 100.0,
        "soc_end": 100.0,
        "temp_step": 100.0,
        "temp_end": 100.0,
        "gen_ramp": 0.0,
        "pcc": 100.0,
    },
    profile_assignments={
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
    agent_configs=[dict(
        agent_name="home",
        devices=[dict(type="battery", device_name="battery")],
    )],
)
