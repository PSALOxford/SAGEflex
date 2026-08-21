"""Short IPPO experiment for the custom-environment tutorial."""

from sageflex.algorithms.ippo import IPPO_DEFINITION

from research_hems import StartupLockoutHEMS


config = dict(
    data_path="tutorial_custom_env",
    algorithm=IPPO_DEFINITION,
    environment=StartupLockoutHEMS,
    network_name="hems",
    action_type="continuous",
    seed=7,
    training_episode_order_seed=11,
    evaluation_seed=13,
    selection_strategy="final",
    validation_seeds=(),
    hours=2,
    dt=0.25,
    num_parallel_envs=2,
    steps_per_environment_per_update=8,
    training_updates=3,
    ppo_epochs=1,
    num_minibatches=1,
    learning_rate=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    activation="tanh",
    hidden_dim=16,
    anneal_learning_rate=False,
    test_fraction=0.25,
    validation_fraction=0.0,
    updates_per_chunk=1,
    checkpoint_interval_chunks=1,
    validation_interval_chunks=1,
    data_storage="memory",
    tracking_mode="disabled",
    runs_directory="runs",
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    profile_assignments={
        "assignment": {
            "agents": "unique",
            "devices": {"demand": "unique", "solar": "unique"},
            "network": {},
        },
        "assignment_seed": 7,
    },
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="large_battery",
                    capacity=10.0,
                    max_power=4.0,
                    end_soc_target=5.0,
                ),
                dict(
                    type="battery",
                    device_name="small_battery",
                    capacity=6.0,
                    max_power=2.0,
                    end_soc_target=3.0,
                ),
                dict(
                    type="fixed_load",
                    device_name="always_on_load",
                    power_kW=0.5,
                ),
                dict(type="demand", device_name="demand", peak_power_kW=4.0),
                dict(type="solar", device_name="solar", peak_power_kW=3.0),
            ],
        )
    ],
)
