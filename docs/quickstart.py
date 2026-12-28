"""Run a short CPU version of Tutorial 2.01."""

import sageflex
from sageflex.algorithms.ippo import IPPO
from sageflex.envs import HEMS
from sageflex.examples import three_site_dispatch

config = three_site_dispatch(HEMS, IPPO)
config.learning_rate = 0.001
config.training_updates = 2
config.num_parallel_envs = 4
config.agent_configs[0]["devices"][0]["capacity"] = 2000.0

training = sageflex.train(config)
evaluation = sageflex.evaluate(training.run_directory, data_path="three_sites/test", evaluation_seeds=(1001,))

figure = sageflex.plot_dispatch(training.run_directory, evaluation_seed=1001, episode_index=0)
print(f"Run directory: {training.run_directory}")
print(f"Mean test cost: {evaluation.aggregate.economic_cost_mean:.4f}")
print(f"Dispatch plot: {figure}")
