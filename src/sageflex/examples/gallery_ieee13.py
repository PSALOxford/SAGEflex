"""GradMAP gallery: IEEE13, sparse Y and JAX native direct solves."""

from copy import deepcopy

from sageflex.examples.gallery_hems import config as hems_config
from sageflex.envs import DistNetEnv
from sageflex.envs.distnet_env import EnvironmentParameters

config = deepcopy(hems_config)
config.update(
    environment=DistNetEnv,
    network_name="ieee13",
    run_name="gallery_ieee13",
    agent_configs=[
        dict(agent_name=f"site_{index}", devices=[
            dict(type="battery", device_name="storage", capacity=360.0,
                 max_power=160.0, end_soc_target=180.0),
            dict(type="demand", device_name="demand", peak_power_kW=160.0),
            dict(type="solar", device_name="solar", peak_power_kW=120.0),
        ]) for index in range(10)
    ],
    environment_options={"environment_parameters": EnvironmentParameters(
        capacity_scale=1.0, feeder_base_load_scale=0.2,
        distribution_power_flow="implicit_zbus",
        distribution_linear_solver="native_lu",
        distribution_derivative="implicit",
    )},
)
config["constraint_penalties"].pop("substation")
config["constraint_penalties"]["voltage"] = 50.0
config["profile_assignments"]["assignment"]["network"] = {"distribution_demand": "shared"}
config["profile_assignments"]["assignment"]["devices"].pop("heat_pump")
