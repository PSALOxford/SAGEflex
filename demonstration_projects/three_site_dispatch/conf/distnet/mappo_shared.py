from sageflex.algorithms.mappo import MAPPO
from sageflex.examples.three_sites import training_case

config = training_case("distribution", MAPPO, split_battery=True, share_parameters=True)
