"""Compact IPPO config for the grouped-agent HEMS environment."""

from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS


config = dict(
    # Required subpath below repository data/. Examples: "hems" or
    # "case-studies/hems". Run `sageflex init-data --config <this file>`.
    data_path="hems",
    algorithm=IPPO,
    environment=HEMS,
    network_name="hems",
    action_type="discrete",  # 'continuous' or 'discrete'
    discrete_action_bins=5,
    seed=42,
    tracking_mode="disabled",  # 'disabled', 'offline', or 'online'
    tracking_entity=None,  # Required only for offline/online W&B tracking.
    tracking_project="sageflex",
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,  # hours per step = 15 minutes; episode_length resolves to 96
    profile_assignments={
        # Assignment options are "shared", "unique", or
        # "sample_with_replacement". One assignment is fixed for the run.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared", "heat_pump": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    # Number of vectorized environment instances stepped simultaneously.
    num_parallel_envs=500,
    steps_per_environment_per_update=96,
    training_updates=500,
    ppo_epochs=80,
    num_minibatches=1,
    validation_interval_chunks=5,
    validation_fraction=2 / 8,
    test_fraction=2 / 8,
    constraint_penalties={
        "soc_step": 50.0,
        "soc_end": 50.0,
        "temp_step": 50.0,
        "temp_end": 50.0,
        "gen_ramp": 0.0,
        "substation": 50.0,
    },
    gamma=0.9999,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    entropy_coefficient=0.002,
    value_loss_coefficient=0.25,
    max_gradient_norm=0.5,
    initial_log_std=0.0,
    activation="tanh",
    hidden_dims=(16, 16),
    # Optional actor/critic overrides; None uses hidden_dims.
    actor_hidden_dims=None,  # e.g. (128, 64, 32)
    critic_hidden_dims=None,  # e.g. (256, 128)
    anneal_learning_rate=False,
    agent_configs=[
        dict(
            agent_name="home_0",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=8.0,
                    max_power=3.5,
                    end_soc_target=4.0,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.8,
                    p_rated_ref=3.8,
                    c_th=2.0,
                    r_th=5.0,
                    cop=2.25,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_1",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=9.0,
                    max_power=4.0,
                    end_soc_target=4.5,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=4.0,
                    p_rated_ref=4.0,
                    c_th=2.1,
                    r_th=5.2,
                    cop=2.2,
                    theta_r=20.0,
                    end_temp_target=20.0,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="home_2",
            devices=[
                dict(
                    type="battery",
                    device_name="battery_main",
                    capacity=7.5,
                    max_power=3.2,
                    end_soc_target=3.75,
                ),
                dict(
                    type="heat_pump",
                    device_name="heat_pump_main",
                    p_rated=3.6,
                    p_rated_ref=3.6,
                    c_th=1.9,
                    r_th=4.8,
                    cop=2.3,
                    theta_r=19.5,
                    end_temp_target=19.5,
                    deadband=1.0,
                ),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)

# Quick editing guide -------------------------------------------------------
# data_path: "hems" -> <repository>/data/hems
#            "case-studies/hems" -> <repository>/data/case-studies/hems
# action_type: "continuous" or "discrete"; discrete also uses discrete_action_bins.
# assignment: "shared", "unique", or "sample_with_replacement" per group.
# data_storage: "auto", "memory", or "disk".
# selection_strategy: "validation" selects the best checkpoint; "final" uses
# the last checkpoint and requires validation_fraction=0 and validation_seeds=().
# tracking_mode: "disabled", "offline", or "online". Offline/online also
# require tracking_entity. The algorithm name automatically selects "soft".
