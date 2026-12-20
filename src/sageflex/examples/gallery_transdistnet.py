"""GradMAP gallery: case30 and three IEEE13 feeders, native LU on both layers."""

from copy import deepcopy

from sageflex.examples.gallery_hems import config as hems_config
from sageflex.examples.gallery_clock_features import ClockCoupled
from sageflex.envs.trans_distnet_env import DistributionFeeder, EnvironmentParameters
from sageflex.agents.example_fleets import heterogeneous_grid_agent_configs

agents = []
feeders = []
for name, bus in (("A", 7), ("B", 21), ("C", 30)):
    group = heterogeneous_grid_agent_configs()
    for agent in group:
        agent["agent_name"] = f"{name}_{agent['agent_name']}"
    agents.extend(group)
    feeders.append(DistributionFeeder(name, tuple(agent["agent_name"] for agent in group),
                                      transmission_bus=bus, power_scale=15.0))

config = deepcopy(hems_config)
config.update(
    environment=ClockCoupled,
    training_updates=400,
    num_parallel_envs=64,
    hidden_dims=(32, 32),
    validation_interval_chunks=2,
    checkpoint_interval_chunks=2,
    network_name="ieee13",
    run_name="gallery_transdistnet",
    agent_configs=agents,
    environment_options={
        "transmission_case": "case30",
        "distribution_feeders": tuple(feeders),
        "environment_parameters": EnvironmentParameters(
            capacity_scale=1.0, feeder_base_load_scale=0.2,
            distribution_power_flow="implicit_zbus",
            distribution_linear_solver="native_lu",
            distribution_derivative="implicit",
            transmission_linear_solver="native_lu",
            transmission_line_constraint="current",
        ),
    },
)
config["constraint_penalties"].pop("substation")
config["constraint_penalties"].update(
    distribution_voltage=50.0, transmission_voltage=50.0, transmission_current=50.0,
)
config["profile_assignments"]["assignment"]["network"] = {
    "distribution_demand": "shared", "transmission_demand": "shared",
}
