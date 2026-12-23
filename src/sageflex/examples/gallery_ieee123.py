"""GradMAP gallery: 60 agents on IEEE123, sparse Y and JAX native direct solves."""

from copy import deepcopy

from sageflex.examples.gallery_ieee13 import config as ieee13_config
from sageflex.examples.gallery_clock_features import ClockDistribution
from sageflex.envs.distnet_env import EnvironmentParameters
from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs

agents = []
for group in range(20):
    for agent in heterogeneous_grid_agent_configs():
        agent["agent_name"] = f"group_{group}_{agent['agent_name']}"
        agents.append(agent)

config = deepcopy(ieee13_config)
config.update(
    environment=ClockDistribution,
    training_updates=400,
    num_parallel_envs=64,
    hidden_dims=(32, 32),
    validation_interval_chunks=2,
    checkpoint_interval_chunks=2,
    network_name="ieee123",
    run_name="gallery_ieee123",
    agent_configs=agents,
    environment_options={"environment_parameters": EnvironmentParameters(
        capacity_scale=1.0, feeder_base_load_scale=0.2,
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="native_lu",
        distribution_derivative="implicit",
    )},
)
config["profile_assignments"]["assignment"]["devices"]["heat_pump"] = "shared"
