"""Minimal mixed-device IPPO smoke config for initialized HEMS data."""

from sageflex.algorithms.ippo import IPPO_DEFINITION
from sageflex.envs import HEMS


config = dict(
    data_path="hems",
    algorithm=IPPO_DEFINITION,
    environment=HEMS,
    network_name="hems",
    action_type="discrete",
    discrete_action_bins=5,
    seed=42,
    selection_strategy="final",
    validation_seeds=(),
    hours=1,
    dt=0.25,
    profile_assignments={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "unique",
            "devices": {"demand": "unique", "solar": "unique", "heat_pump": "unique"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
    num_parallel_envs=1,
    steps_per_environment_per_update=4,
    training_updates=1,
    ppo_epochs=1,
    num_minibatches=1,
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
    hidden_dim=16,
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
    ],
)
