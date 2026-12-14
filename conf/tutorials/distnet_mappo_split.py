"""Give site C two independent battery commands at the original bus."""

from sageflex.algorithms.mappo import MAPPO
from three_sites import training_case

config = training_case("distribution", MAPPO)
config["run_name"] = "distribution_mappo_split"
devices = config["agent_configs"][2]["devices"]
battery = devices[0]
devices[:1] = [
    dict(battery, device_name=name, capacity=600.0, max_power=150.0, end_soc_target=300.0)
    for name in ("west_bank", "east_bank")
]
