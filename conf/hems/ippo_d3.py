"""IPPO config for 3-agent discrete HEMS (1 battery per home, 5-bin discrete actions).

This config uses factored categorical actions with five bins per battery.
Compare the complete fleet and training settings before comparing results
with ``conf/hems/ippo.py``.
"""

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
    selection_strategy="validation",
    validation_seeds=(101, 202, 303),
    hours=24,
    dt=0.25,
    profile_assignments={
        # Required: create and verify this package before training.
        "assignment": {
            "agents": "shared",
            "devices": {"demand": "shared", "solar": "shared"},
            "network": {},
        },
        "assignment_seed": 42,
    },
    learning_rate=3e-4,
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
        "temp_step": 0.0,     # no heat pump in this config
        "temp_end": 0.0,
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
            agent_name="bat_0",
            devices=[
                dict(type="battery", device_name="battery_main",
                     capacity=8.0, max_power=3.5, end_soc_target=4.0),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="bat_1",
            devices=[
                dict(type="battery", device_name="battery_main",
                     capacity=9.0, max_power=4.0, end_soc_target=4.5),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
        dict(
            agent_name="bat_2",
            devices=[
                dict(type="battery", device_name="battery_main",
                     capacity=7.5, max_power=3.2, end_soc_target=3.75),
                dict(type="demand", device_name="demand_main", peak_power_kW=4.0),
                dict(type="solar", device_name="solar_main", peak_power_kW=3.0),
            ],
        ),
    ],
)
