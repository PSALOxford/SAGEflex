"""Train MAPPO on the two charging sites."""

import os

from sageflex.algorithms.mappo import MAPPO
from sageflex.envs.distnet_env import EnvironmentParameters
from charging_env import ChargingEnv


config = dict(
    algorithm=MAPPO, environment=ChargingEnv, network_name="ieee13",
    environment_options=dict(environment_parameters=EnvironmentParameters(capacity_scale=1.0)),
    hours=24, dt=1.0, action_type="continuous",
    data_path="tutorial_ev_sessions",
    profile_assignments=dict(
        assignment=dict(
            agents="shared", devices=dict(demand="shared", charger="unique"),
            network=dict(distribution_demand="shared"),
        ),
        assignment_seed=42,
    ),
    agent_configs=[
        dict(agent_name=name, devices=[
            dict(type="charger", device_name="ev", capacity=60.0, max_power=7.2, net_index=node),
            dict(type="demand", device_name="site", peak_power_kW=5.0, net_index=node),
        ])
        for name, node in [("West", 0), ("East", 33)]
    ],
    constraint_penalties=dict(voltage=5000.0, site_import=18000.0, departure_soc=4500.0),
    seed=42, evaluation_seed=1001, training_episode_order_seed=42,
    hidden_dims=(32, 32), learning_rate=0.002,
    num_parallel_envs=256, steps_per_environment_per_update=24,
    training_updates=400, updates_per_chunk=5, validation_interval_chunks=4,
    selection_strategy="validation", validation_seeds=(101,),
    validation_fraction=0.25, test_fraction=0.25,
    runs_directory=os.getenv("SAGEFLEX_TUTORIAL_OUTPUT_ROOT", "runs/charging"),
)
if os.getenv("SAGEFLEX_TUTORIAL_MODE") == "ci":
    config.update(num_parallel_envs=4, training_updates=2, updates_per_chunk=1, validation_interval_chunks=1)
